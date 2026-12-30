package bayesianbandits

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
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
			Groups      []json.Number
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
			Classes []any
			Alpha   reference
		}
		Posterior *struct {
			V      int
			Groups []json.Number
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
	var groups []json.Number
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
	return &dirichletModel{m}, s.Prior.Classes, err
}

// newGrouped gives each group its row of values, which must all be positive.
func newGrouped(prior []float64, groups []json.Number, values []float64) (grouped, error) {
	n := len(prior)
	m := grouped{make(map[float64][]float64, len(groups)), prior}
	if len(values) != n*len(groups) {
		return m, fmt.Errorf("%d numbers for %d groups", len(values), len(groups))
	}
	if err := errors.Join(checkPositive(prior...), checkPositive(values...)); err != nil {
		return m, err
	}
	for i, group := range groups {
		key, err := strconv.ParseFloat(group.String(), 64)
		if err != nil {
			return m, fmt.Errorf("group %s: %w", group, err)
		}
		if rounded(group.String(), key) {
			return m, fmt.Errorf("group %s is too large", group)
		}
		if _, repeated := m.groups[key]; repeated {
			return m, fmt.Errorf("group %s is repeated", group)
		}
		m.groups[key] = values[i*n : (i+1)*n]
	}
	return m, nil
}

// rounded is whether x may be a neighbour of the whole number in text. Python
// tells those this large apart, and a float64 does not.
func rounded(text string, x float64) bool {
	return !strings.ContainsAny(text, ".eE") && math.Abs(x) >= 1<<53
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
func (m *grouped) find(rows []Row) ([][]float64, error) {
	out := make([][]float64, len(rows))
	for i, row := range rows {
		if row.Features == nil && len(row.Values) != 1 {
			return nil, fmt.Errorf("row %d has %d features, and this model has 1", i, len(row.Values))
		}
		group := 0.0
		for j, x := range row.Values {
			if row.Features != nil && row.Features[j] != 0 {
				return nil, fmt.Errorf("row %d has feature %d, and this model has only feature 0", i, row.Features[j])
			}
			group += x
		}
		var seen bool
		if out[i], seen = m.groups[group]; !seen {
			out[i] = m.prior
		}
	}
	return out, nil
}

func (m *gammaModel) at(rows []Row) (law, error) {
	found, err := m.find(rows)
	return gammaLaw(found), err
}

func (m *dirichletModel) at(rows []Row) (law, error) {
	found, err := m.find(rows)
	return dirichletLaw(found), err
}

type gammaLaw [][]float64

func (l gammaLaw) fill(out [][]float64, size int, chance variates) {
	for i, p := range l {
		for draw := range out[i] {
			out[i][draw] = chance.gamma(p[0]) / p[1]
		}
	}
}

type dirichletLaw [][]float64

func (l dirichletLaw) fill(out [][]float64, size int, chance variates) {
	for i, concentration := range l {
		n := len(concentration)
		for draw := range size {
			chance.dirichlet(concentration, out[i][draw*n:(draw+1)*n])
		}
	}
}
