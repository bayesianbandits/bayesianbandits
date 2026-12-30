package bayesianbandits

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
)

// A Row is what one arm is scored on: a row of the matrix Python's learner is
// given, after any pipeline steps. Values[i] is in column Features[i], counted
// from 0, and columns not listed are zero: for a row of zeros, Features is empty
// but not nil. With Features nil, Values holds every column. Many arms take less time when their rows list features in one order.
type Row struct {
	Features []int
	Values   []float64
}

// A Learner is a model Python trained, ready to draw from. It never changes, so
// requests can share one.
type Learner struct {
	model   model
	classes []any
	steps   bool // whether Python changes its rows first
	rng     *rand.Rand
}

// WithRand is this learner with its own source of random numbers, so that a test
// can repeat its draws. It and its posteriors are for one goroutine at a time.
func (l *Learner) WithRand(rng *rand.Rand) *Learner {
	next := *l
	next.rng = rng
	return &next
}

type model interface {
	// at works out how the rows' rewards are distributed.
	at(rows []Row) (law, error)
}

type law interface {
	// fill makes size draws, out[row][draw], or for a Dirichlet model
	// out[row][draw*classes+class].
	fill(out [][]float64, size int, chance variates)
}

// LoadLearner reads a model that Python wrote with save_state(learner, path).
// It reads only the arrays that drawing needs, and refuses a learner whose Python class
// draws in its own way.
func LoadLearner(path string) (*Learner, error) {
	return load(path, newLearner)
}

// A builder makes a model from a file's state and serving data.
type builder[M any] func(file *tensorFile, state, serving json.RawMessage) (*M, error)

func load[M any](path string, build builder[M]) (*M, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	model, err := read(file, info.Size(), build)
	if err != nil {
		return nil, fmt.Errorf("bayesianbandits: %s: %w", path, err)
	}
	return model, nil
}

func read[M any](r io.ReaderAt, size int64, build builder[M]) (*M, error) {
	file, err := openTensors(r, size)
	if err != nil {
		return nil, err
	}
	if file.metadata["format"] != "bayesianbandits.state" {
		return nil, errors.New("not written by save_state")
	}
	if v := file.metadata["version"]; v != "1" {
		return nil, fmt.Errorf("file version %q, and this release reads version 1", v)
	}
	if file.metadata["serving"] == "" {
		return nil, errors.New("holds only a state_dict, so save it again with the current Python release")
	}
	return build(file, []byte(file.metadata["state"]), []byte(file.metadata["serving"]))
}

// newLearner builds one learner from its part of the state and of the serving
// data.
func newLearner(file *tensorFile, state, serving json.RawMessage) (*Learner, error) {
	var kind struct{ Family string }
	if err := json.Unmarshal(state, &kind); err != nil {
		return nil, fmt.Errorf("state: %w", err)
	}
	if kind.Family == "" {
		return nil, errors.New("holds an agent, not one learner, so load it as one")
	}
	var block *struct {
		V     int
		Steps bool
	}
	if err := json.Unmarshal(serving, &block); err != nil {
		return nil, fmt.Errorf("serving data: %w", err)
	}
	if block == nil {
		return nil, errors.New("the learner or an arm has a Python class that does this in its own way, so only Python can")
	}
	if block.V != 1 {
		return nil, fmt.Errorf("serving data version %d, and this release reads version 1", block.V)
	}
	out := &Learner{steps: block.Steps}
	var err error
	switch kind.Family {
	case "gaussian":
		out.model, err = newGaussian(file, serving)
	case "gamma":
		out.model, err = newGamma(file, state)
	case "dirichlet":
		out.model, out.classes, err = newDirichlet(file, state)
	default:
		err = errors.New("this release does not know it")
	}
	if err != nil {
		return nil, fmt.Errorf("%s model: %w", kind.Family, err)
	}
	return out, nil
}

// Classes is a Dirichlet classifier's labels, in the order of a draw's
// probabilities, each a string, a float64, a bool or nil. There are none for the
// other models.
func (l *Learner) Classes() []any {
	return append([]any(nil), l.classes...)
}

// Posterior works out how the rows' expected rewards are distributed, once for
// any number of draws. With one learner for every arm, pass a row per arm: a
// linear model then draws its weights once for all of them.
func (l *Learner) Posterior(rows []Row) (*Posterior, error) {
	p, err := l.at(rows)
	if err != nil {
		return nil, fmt.Errorf("bayesianbandits: %w", err)
	}
	return p, nil
}

func (l *Learner) at(rows []Row) (*Posterior, error) {
	if len(rows) == 0 {
		return nil, errors.New("no rows to draw for")
	}
	for i, row := range rows {
		if row.Features != nil && len(row.Features) != len(row.Values) {
			return nil, fmt.Errorf("row %d has %d features and %d values", i, len(row.Features), len(row.Values))
		}
		for _, x := range row.Values {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				return nil, fmt.Errorf("row %d holds %v", i, x)
			}
		}
	}
	law, err := l.model.at(rows)
	if err != nil {
		return nil, err
	}
	return &Posterior{law, len(rows), max(len(l.classes), 1), l.rng}, nil
}

// A Posterior is the distribution of some rows' expected rewards. It is for one
// goroutine at a time.
type Posterior struct {
	law     law
	rows    int
	outputs int
	rng     *rand.Rand
}

// Sample makes size draws of every row, samples[row][draw]. They are expected
// rewards, so those of a logit model are chances between 0 and 1. A Dirichlet
// classifier's draw is a probability for each class, so draw d of a row is
// samples[row][d*n:(d+1)*n] with n classes.
func (p *Posterior) Sample(size int) ([][]float64, error) {
	if size < 1 {
		return nil, fmt.Errorf("bayesianbandits: size must be positive, got %d", size)
	}
	out := newTable(p.rows, size*p.outputs)
	p.law.fill(out, size, from(p.rng))
	return out, nil
}
