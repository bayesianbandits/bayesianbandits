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

// A Row is a row of X, the matrix that Python's learner is given, after any
// pipeline steps. Values[i] is in column Features[i], counted from 0, and
// columns not listed are zero: for a row of zeros, Features is empty but not
// nil. One listed twice adds up. With Features nil, Values holds every column.
// Many rows take less time when they list features in one order.
type Row struct {
	Features []int
	Values   []float64
}

// A Learner is a model Python trained, ready to draw from. It never changes, so
// any number of goroutines can share one, except one that WithRand made.
type Learner struct {
	model   model
	classes []any
	steps   bool // whether Python changes its rows first
	rng     *rand.Rand
}

// WithRand is this learner with its own source of random numbers, so that a test
// can repeat its draws. It is for one goroutine at a time, unlike others. For
// nil the numbers are Go's own again.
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

// LoadLearner reads a model that Python wrote with save_state(learner, path).
// It reads only the arrays that drawing needs, and refuses a learner whose
// Python class draws in its own way. Pipeline steps are not in the file: Sample
// takes the rows they make.
func LoadLearner(path string) (*Learner, error) {
	return load(path, newLearner)
}

// ReadLearner is LoadLearner for a file of size bytes that is somewhere else,
// such as in memory: ReadLearner(bytes.NewReader(b), int64(len(b))). It has read
// all it needs when it returns.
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

// Classes is a Dirichlet classifier's labels, in the order of a draw's
// probabilities, each a string, a float64, a bool or nil. There are none for the
// other models.
func (l *Learner) Classes() []any {
	return append([]any(nil), l.classes...)
}

// Sample makes size draws of every row's expected reward, out[draw][row], so
// those of a logit model are chances between 0 and 1. A linear model draws its
// weights once for all the rows. A Dirichlet classifier's draw is a probability
// for each class: that of class c is out[draw][row*n+c] with n classes.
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
