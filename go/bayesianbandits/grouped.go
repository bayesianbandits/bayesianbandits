package bayesianbandits

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
)

// The Gamma and Dirichlet models have one feature, and keep a posterior for
// each of its values. A value never seen has the prior.
type grouped struct {
	groups map[float64][]float64
	prior  []float64
}

type gammaModel struct{ grouped }     // shape and rate
type dirichletModel struct{ grouped } // a concentration for each class

func newGamma(file *tensorFile, state json.RawMessage) (*gammaModel, error) {
	var s struct {
		Prior struct {
			V           int
			Alpha, Beta float64
		}
		Posterior *struct {
			V           int
			Groups      []json.RawMessage
			Alpha, Beta reference
		}
	}
	if err := json.Unmarshal(state, &s); err != nil {
		return nil, err
	}
	if s.Prior.V != 1 || s.Posterior != nil && s.Posterior.V != 1 {
		return nil, errors.New("a version this release does not read")
	}
	if s.Posterior == nil {
		m, err := newGrouped([]float64{s.Prior.Alpha, s.Prior.Beta}, nil, nil)
		return &gammaModel{m}, err
	}
	shapes, _, err := file.floats(s.Posterior.Alpha, 1)
	if err != nil {
		return nil, err
	}
	rates, _, err := file.floats(s.Posterior.Beta, 1)
	if err != nil {
		return nil, err
	}
	if len(shapes) != len(rates) {
		return nil, fmt.Errorf("%d shapes and %d rates", len(shapes), len(rates))
	}
	both := make([]float64, 0, 2*len(shapes))
	for i, shape := range shapes {
		both = append(both, shape, rates[i])
	}
	m, err := newGrouped([]float64{s.Prior.Alpha, s.Prior.Beta}, s.Posterior.Groups, both)
	return &gammaModel{m}, err
}

func newDirichlet(file *tensorFile, state json.RawMessage) (*dirichletModel, []any, error) {
	var s struct {
		Prior struct {
			V       int
			Classes []json.RawMessage
			Alpha   reference
		}
		Posterior *struct {
			V      int
			Groups []json.RawMessage
			Alpha  reference
		}
	}
	if err := json.Unmarshal(state, &s); err != nil {
		return nil, nil, err
	}
	if s.Prior.V != 1 || s.Posterior != nil && s.Posterior.V != 1 {
		return nil, nil, errors.New("a version this release does not read")
	}
	prior, _, err := file.floats(s.Prior.Alpha, 1)
	if err != nil {
		return nil, nil, err
	}
	if len(prior) == 0 || len(prior) != len(s.Prior.Classes) {
		return nil, nil, fmt.Errorf("%d classes and %d concentrations", len(s.Prior.Classes), len(prior))
	}
	classes := make([]any, len(prior))
	for i, text := range s.Prior.Classes {
		if err := readLabel(text, &classes[i]); err != nil {
			return nil, nil, fmt.Errorf("class %w", err)
		}
	}
	var groups []json.RawMessage
	var values []float64
	if s.Posterior != nil {
		groups = s.Posterior.Groups
		var shape []int64
		values, shape, err = file.floats(s.Posterior.Alpha, 2)
		if err != nil {
			return nil, nil, err
		}
		if shape[1] != int64(len(prior)) {
			return nil, nil, fmt.Errorf("concentrations of shape %v for %d classes", shape, len(prior))
		}
	}
	m, err := newGrouped(prior, groups, values)
	return &dirichletModel{m}, classes, err
}

// newGrouped gives each group its row of values, which must all be positive.
func newGrouped(prior []float64, groups []json.RawMessage, values []float64) (grouped, error) {
	n := len(prior)
	m := grouped{make(map[float64][]float64, len(groups)), prior}
	if len(values) != n*len(groups) {
		return m, fmt.Errorf("%d numbers for %d groups", len(values), len(groups))
	}
	if err := errors.Join(checkPositive(prior...), checkPositive(values...)); err != nil {
		return m, err
	}
	for i, group := range groups {
		text := string(group)
		switch text { // Python's True is a 1 to it too
		case "true":
			text = "1"
		case "false":
			text = "0"
		}
		key, err := strconv.ParseFloat(text, 64)
		if err != nil {
			return m, fmt.Errorf("group %w", err)
		}
		if rounded(text, key, 64) {
			return m, fmt.Errorf("group %s is too large", group)
		}
		if _, repeated := m.groups[key]; repeated {
			return m, fmt.Errorf("group %s is repeated", group)
		}
		m.groups[key] = values[i*n : (i+1)*n]
	}
	return m, nil
}

// readLabel reads an arm's token or a class. It fails rather than make another
// number of one.
func readLabel[T any](text json.RawMessage, label *T) error {
	// null leaves a T that cannot be nil as it was, and a list cannot be a key
	if any(*label) != nil && string(text) == "null" || text[0] == '[' || text[0] == '{' {
		return fmt.Errorf("%s is not a %v", text, reflect.TypeFor[T]())
	}
	if err := json.Unmarshal(text, label); err != nil {
		return fmt.Errorf("%s: %w", text, err)
	}
	if x := reflect.ValueOf(*label); x.IsValid() && x.CanFloat() && rounded(string(text), x.Float(), x.Type().Bits()) {
		return fmt.Errorf("%s would be rounded as a %T", text, *label)
	}
	return nil
}

// rounded is whether x is not the number in text but one near it. Python's whole
// numbers can have any number of digits, and a float32 has fewer than its floats.
func rounded(text string, x float64, bits int) bool {
	if bits == 32 {
		want, _ := strconv.ParseFloat(text, 64)
		short, _ := strconv.ParseFloat(strconv.FormatFloat(x, 'g', -1, 32), 64)
		// 0.1 is the short form of a float32
		if x != want && (short != want || want == math.Trunc(want)) {
			return true
		}
	}
	return !strings.ContainsAny(text, ".eE") && strconv.FormatFloat(x, 'f', 0, 64) != text
}

func checkPositive(parameters ...float64) error {
	for _, x := range parameters {
		if !(x > 0) || math.IsInf(x, 0) {
			return fmt.Errorf("parameter %v is not positive", x)
		}
	}
	return nil
}

// find is each row's parameters.
func (m *grouped) check(rows []Row) *badRow {
	for i, row := range rows {
		if row.Features == nil && len(row.Values) != 1 {
			return bad(i, "has %d features, and the model has 1", len(row.Values))
		}
		for _, feature := range row.Features {
			if feature != 0 {
				return bad(i, "has feature %d, and the model has only feature 0", feature)
			}
		}
	}
	return nil
}

// find is the parameters of each row's group.
func (m *grouped) find(rows []Row) [][]float64 {
	out := make([][]float64, len(rows))
	for i, row := range rows {
		group := 0.0
		for _, x := range row.Values {
			group += x
		}
		var seen bool
		if out[i], seen = m.groups[group]; !seen {
			out[i] = m.prior
		}
	}
	return out
}

func (m *gammaModel) at(rows []Row) law     { return gammaLaw(m.find(rows)) }
func (m *dirichletModel) at(rows []Row) law { return dirichletLaw(m.find(rows)) }

type gammaLaw [][]float64

func (l gammaLaw) cost(size int) int { return size * gammaCost * len(l) }

func (l gammaLaw) fill(out [][]float64, size int, chance variates) {
	for i, p := range l {
		for draw := range out[i] {
			out[i][draw] = chance.gamma(p[0]) / p[1]
		}
	}
}

type dirichletLaw [][]float64

func (l dirichletLaw) cost(size int) int { return size * gammaCost * len(l) * len(l[0]) }

func (l dirichletLaw) fill(out [][]float64, size int, chance variates) {
	for i, concentration := range l {
		n := len(concentration)
		for draw := range size {
			chance.dirichlet(concentration, out[i][draw*n:(draw+1)*n])
		}
	}
}
