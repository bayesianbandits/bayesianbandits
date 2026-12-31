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

// Row holds the features for a single prediction.
//
// Use the same values in the same order as in Python. If you used a pipeline,
// these are the values after the last transformation. For example, for a
// learner with three features you might pass
//
//	Row{Values: []float64{1, 0, 0.5}}
//
// What if we have thousands of features and almost all of them are zero? We
// can specify just the nonzero values and their column indices. The following
// row has a 1 in column 0, a 0.5 in column 70,000 and zeros everywhere else.
//
//	Row{Features: []int{0, 70_000}, Values: []float64{1, 0.5}}
//
// If Features is nil, you'll get an error for a row with the wrong number of
// values. If you supply Features and forget a column, it will be 0 and you
// won't get an error. To specify a row of all zeros, use an empty, non-nil
// Features slice.
//
// Features and Values must have the same length when Features is non-nil. If
// you list a column more than once, its values are added together. Pulls are
// faster if you list the features in the same order for each row.
type Row struct {
	Features []int
	Values   []float64
}

// Learner estimates the expected outcome of pulling an arm given a row of
// features.
//
// Usually you'll let the agent choose an arm. If you're interested in the
// click-through rate of a particular ad, for example, you can use
// [Learner.Sample] to see both the estimate and how uncertain you are about
// it.
//
// You can share a learner across goroutines unless you supply your own random
// number generator with [Learner.WithRand].
type Learner struct {
	model   model
	classes []any
	steps   bool // whether Python changes its rows first
	rng     *rand.Rand
}

// WithRand returns a copy of the learner that uses rng for sampling.
//
// You can use a fixed seed to reproduce a sequence of draws in a test. Only
// one goroutine at a time can use the copy. Pass nil to go back to the
// default generator in [math/rand/v2].
func (l *Learner) WithRand(rng *rand.Rand) *Learner {
	next := *l
	next.rng = rng
	return &next
}

type model interface {
	// check finds a row the model cannot take, or that does not go with the
	// others.
	check(rows []Row) *badRow
	// at works out how the rewards of rows, some that passed check together,
	// are distributed.
	at(rows []Row) law
}

type badRow struct {
	row  int
	what string // such as "has 3 features, not 4"
}

func bad(row int, format string, args ...any) *badRow {
	return &badRow{row, fmt.Sprintf(format, args...)}
}

type law interface {
	// fill makes size draws, out[row][draw], or for a Dirichlet model
	// out[row][draw*classes+class].
	fill(out [][]float64, size int, chance variates)
	// cost estimates how long size draws take, in additions.
	cost(size int) int
}

// LoadLearner loads a single [Learner] saved in Python with
// save_state(learner, path).
//
// If you saved an agent, load it with [LoadAgent], [LoadContextualAgent] or
// [LoadLipschitzContextualAgent] and call its Learner method.
//
// Since the file doesn't include the steps of a LearnerPipeline, pass the
// transformed rows to [Learner.Sample]. LoadLearner returns an error if your
// Python class implements its own sampling method that Go can't reproduce.
func LoadLearner(path string) (*Learner, error) {
	return load(path, newLearner)
}

// ReadLearner loads a [Learner] from r given the file size in bytes.
//
// For example, if you have the file in a byte slice b, you can call
//
//	learner, err := bayesianbandits.ReadLearner(bytes.NewReader(b), int64(len(b)))
//
// The learner doesn't use r after ReadLearner returns. See [LoadLearner] for
// what to save in Python.
func ReadLearner(r io.ReaderAt, size int64) (*Learner, error) {
	return read(r, size, newLearner)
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
	model, err := parse(file, info.Size(), build)
	if err != nil {
		return nil, fmt.Errorf("bayesianbandits: %s: %w", path, err)
	}
	return model, nil
}

func read[M any](r io.ReaderAt, size int64, build builder[M]) (*M, error) {
	model, err := parse(r, size, build)
	if err != nil {
		return nil, fmt.Errorf("bayesianbandits: %w", err)
	}
	return model, nil
}

func parse[M any](r io.ReaderAt, size int64, build builder[M]) (*M, error) {
	file, err := openTensors(r, size)
	if err != nil {
		return nil, err
	}
	if file.metadata["format"] != "bayesianbandits.state" {
		return nil, errors.New("not written by save_state")
	}
	if v := file.metadata["version"]; v != "1" {
		return nil, fmt.Errorf("file version %q, and this release of the Go module reads version 1", v)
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
		return nil, errors.New("holds an agent, not one learner")
	}
	var block *struct {
		V     int
		Steps bool
	}
	if err := json.Unmarshal(serving, &block); err != nil {
		return nil, fmt.Errorf("serving data: %w", err)
	}
	if block == nil {
		return nil, errors.New("the Python class of the learner or arm draws in a way of its own, so only Python can")
	}
	if block.V != 1 {
		return nil, fmt.Errorf("serving data version %d, and this release of the Go module reads version 1", block.V)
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

// Classes returns the class labels of a DirichletClassifier in the order
// their probabilities appear in each draw.
//
// For example, if the labels are "no" and "yes", the second probability in
// each draw is the probability of "yes". A label can be a string, float64,
// bool or nil. Classes returns nil for all other learners.
func (l *Learner) Classes() []any {
	return append([]any(nil), l.classes...)
}

// Sample returns size draws from the learner's distribution for each row.
//
// For most learners, out[d][i] is draw d for rows[i]. With link="logit" in
// Python, for example, each draw is a probability between 0 and 1. The more
// the draws vary for a given row, the less certain we are about that
// probability.
//
// The rows in out[d] are sampled together so you can compare them, except for
// GammaRegressor and DirichletClassifier, which sample each row
// independently.
//
// For a DirichletClassifier with n classes, out[d][i*n+c] is the probability
// of class c for rows[i] in draw d. See [Learner.Classes] for the order of
// the classes.
//
// Sample returns an error if size is less than 1, rows is empty or any [Row]
// is invalid.
func (l *Learner) Sample(rows []Row, size int) ([][]float64, error) {
	if size < 1 {
		return nil, fmt.Errorf("bayesianbandits: size must be positive, got %d", size)
	}
	if len(rows) == 0 {
		return nil, errors.New("bayesianbandits: no rows to draw for")
	}
	if bad := l.check(rows); bad != nil {
		return nil, fmt.Errorf("bayesianbandits: row %d %s", bad.row, bad.what)
	}
	p := l.at(rows)
	out, k := newTable(size, p.rows*p.outputs), p.outputs
	// a model fills one row after the other, so turn some draws round at a time
	block := min(size, max(fewestDraws, drawCells/(p.rows*k)))
	table, chance := newTable(p.rows, block*k), from(l.rng)
	for first := 0; first < size; first += block {
		some := out[first:min(first+block, size)]
		for r := range table {
			table[r] = table[r][:len(some)*k]
		}
		p.law.fill(table, len(some), chance)
		for r, draws := range table {
			for d, row := range some {
				copy(row[r*k:], draws[d*k:(d+1)*k])
			}
		}
	}
	return out, nil
}

func (l *Learner) check(rows []Row) *badRow {
	for i, row := range rows {
		if row.Features != nil && len(row.Features) != len(row.Values) {
			return bad(i, "has %d features and %d values", len(row.Features), len(row.Values))
		}
		for j, x := range row.Values {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				if row.Features != nil {
					j = row.Features[j]
				}
				return bad(i, "has %v for feature %d", x, j)
			}
		}
	}
	return l.model.check(rows)
}

func (l *Learner) at(rows []Row) *posterior {
	return &posterior{l.model.at(rows), len(rows), max(len(l.classes), 1)}
}

// A posterior is how some rows' expected rewards are distributed. It is worked
// out once for any number of draws, and is for one goroutine at a time.
type posterior struct {
	law     law
	rows    int
	outputs int // numbers in a row's draw
}

// sample makes size draws of every row, out[row][draw*outputs+output].
func (p *posterior) sample(size int, chance variates) [][]float64 {
	out := newTable(p.rows, size*p.outputs)
	p.law.fill(out, size, chance)
	return out
}
