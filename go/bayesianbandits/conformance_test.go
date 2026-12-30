package bayesianbandits

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// folder holds the answers every language is held to; see its README.
const folder = "../../conformance"

// number reads the NaN and infinities JSON has no way to write.
type number float64

func (n *number) UnmarshalJSON(text []byte) error {
	value, err := strconv.ParseFloat(strings.Trim(string(text), `"`), 64)
	*n = number(value)
	return err
}

type testCase struct {
	ID          string
	Policy      string
	Parameters  json.RawMessage
	TopK        *int       `json:"top_k"`
	Samples     [][]number `json:"samples"`
	MoreSamples [][]number `json:"more_samples"`
	Decisions   []decision
	Expect      struct {
		Pick          *int
		Picks         []int
		Probabilities json.RawMessage
	}
}

type decision struct {
	Uniform  *float64
	Integer  *int
	Below    int
	Choose   []int
	From     int
	Weighted []int
	Weights  []float64

	ChiSquare     float64 `json:"chi_square"`
	DF            float64
	Gamma         *float64
	Shape         float64
	Dirichlet     []float64
	Concentration []float64
}

// build makes a case's policy. A parameter the Go policy does not have fails.
func build(t testing.TB, name string, text json.RawMessage) Policy {
	read := func(parameters any) {
		decoder := json.NewDecoder(bytes.NewReader(text))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(parameters); err != nil {
			t.Fatal(err)
		}
	}
	var policy Policy
	var err error
	switch name {
	case "ThompsonSampling":
		var p struct {
			PropensitySamples int `json:"propensity_samples"`
		}
		read(&p)
		policy, err = NewThompsonSampling(p.PropensitySamples)
	case "UpperConfidenceBound":
		var p struct {
			Alpha   float64
			Samples int
		}
		read(&p)
		policy, err = NewUpperConfidenceBound(p.Alpha, p.Samples)
	case "EpsilonGreedy":
		var p struct {
			Epsilon float64
			Samples int
		}
		read(&p)
		policy, err = NewEpsilonGreedy(p.Epsilon, p.Samples)
	case "EXP3A":
		var p struct {
			Gamma, Eta float64
			Samples    int
		}
		read(&p)
		policy, err = NewEXP3A(p.Gamma, p.Eta, p.Samples)
	case "InformationDirectedSampling":
		var p struct{ Samples int }
		read(&p)
		policy, err = NewInformationDirectedSampling(p.Samples)
	default:
		t.Fatalf("no Go policy called %s", name)
	}
	if err != nil {
		t.Fatal(err)
	}
	return policy
}

// replay hands out a case's decisions, checking what is asked of each.
type replay struct {
	t    *testing.T
	left []decision
}

func (r *replay) next(kind string, ok func(decision) bool) decision {
	r.t.Helper()
	if len(r.left) == 0 || !ok(r.left[0]) {
		r.t.Fatalf("asked for %s, recorded decisions left: %+v", kind, r.left)
	}
	d := r.left[0]
	r.left = r.left[1:]
	return d
}

func (r *replay) uniform() float64 {
	return *r.next("a uniform", func(d decision) bool { return d.Uniform != nil }).Uniform
}

func (r *replay) integer(below int) int {
	return *r.next(fmt.Sprintf("an integer below %d", below), func(d decision) bool {
		return d.Integer != nil && d.Below == below
	}).Integer
}

func (r *replay) choose(n, k int) []int {
	return r.next(fmt.Sprintf("%d of %d", k, n), func(d decision) bool {
		return d.From == n && len(d.Choose) == k
	}).Choose
}

func (r *replay) weighted(weights []float64, k int) []int {
	return r.next(fmt.Sprintf("%d weighted by %v", k, weights), func(d decision) bool {
		return len(d.Weighted) == k && near(weights, d.Weights)
	}).Weighted
}

func (r *replay) normals([]float64) { r.t.Fatal("asked for normals") }

func (r *replay) chiSquare(float64) float64 {
	r.t.Fatal("asked for a chi-square")
	return 0
}

func (r *replay) gamma(shape float64) float64 {
	return *r.next(fmt.Sprintf("a gamma of shape %v", shape), func(d decision) bool {
		return d.Gamma != nil && within(shape, d.Shape, 1)
	}).Gamma
}

func (r *replay) dirichlet(concentration, out []float64) {
	copy(out, r.next(fmt.Sprintf("a dirichlet of %v", concentration), func(d decision) bool {
		return near(concentration, d.Concentration) && len(d.Dirichlet) == len(out)
	}).Dirichlet)
}

func near(got, want []float64) bool {
	for i := range got {
		if len(got) != len(want) || !(math.Abs(got[i]-want[i]) <= 1e-9) {
			return false
		}
	}
	return len(got) == len(want)
}

func floats(table [][]number, from, to int) [][]float64 {
	out := make([][]float64, len(table))
	for arm, row := range table {
		for _, x := range row[from:to] {
			out[arm] = append(out[arm], float64(x))
		}
	}
	return out
}

func readJSON(t *testing.T, path string, into any) {
	t.Helper()
	text, err := os.ReadFile(path)
	if err == nil {
		err = json.Unmarshal(text, into)
	}
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

// alone is the draws of a single context, draws[arm][draw], as a policy takes
// them.
func alone(draws [][]float64) [][][]float64 {
	out := make([][][]float64, len(draws))
	for arm, row := range draws {
		out[arm] = [][]float64{row}
	}
	return out
}

func TestCases(t *testing.T) {
	files, err := filepath.Glob(filepath.Join(folder, "policies", "*.json"))
	if err != nil || len(files) == 0 {
		t.Fatal("no cases found", err)
	}
	for _, file := range files {
		var cases []testCase
		readJSON(t, file, &cases)
		for _, c := range cases {
			t.Run(c.ID, func(t *testing.T) { runCase(t, c) })
		}
	}
}

func runCase(t *testing.T, c testCase) {
	policy := build(t, c.Policy, c.Parameters)
	topK, wantPicks, wantProbabilities := 0, c.Expect.Picks, [][]float64{nil}
	into := any(&wantProbabilities[0])
	if c.TopK == nil {
		wantPicks = []int{*c.Expect.Pick}
	} else {
		topK, into = *c.TopK, &wantProbabilities
	}
	if err := json.Unmarshal(c.Expect.Probabilities, into); err != nil {
		t.Fatal(err)
	}
	used := 0
	draw := func(size int) ([][][]float64, error) {
		used += size
		return alone(floats(c.MoreSamples, used-size, used)), nil
	}

	samples := floats(c.Samples, 0, len(c.Samples[0]))
	if n := policy.SamplesNeeded(); n != len(samples[0]) {
		t.Errorf("needs %d draws, want %d", n, len(samples[0]))
	}
	defer func() {
		if before := floats(c.Samples, 0, len(c.Samples[0])); fmt.Sprint(samples) != fmt.Sprint(before) {
			t.Error("changed the caller's draws")
		}
	}()
	for _, probabilities := range []bool{true, false} {
		rng := &replay{t, c.Decisions}
		var slates [][]int
		var tables [][][]float64
		var err error
		if p, ok := policy.(decider); ok {
			slates, tables, err = decideEach(p, alone(samples), topK, rng, probabilities)
		} else if probabilities {
			slates, tables, err = policy.SelectWithProbabilities(alone(samples), nil, draw, topK)
		} else {
			slates, err = policy.Select(alone(samples), nil, topK)
		}
		if err != nil {
			t.Fatal(err)
		}
		picks := slates[0]
		if fmt.Sprint(picks) != fmt.Sprint(wantPicks) {
			t.Errorf("picked %v, want %v", picks, wantPicks)
		}
		if len(rng.left) > 0 {
			t.Errorf("decisions not used: %+v", rng.left)
		}
		if !probabilities {
			return
		}
		got := tables[0]
		if len(got) != len(wantProbabilities) {
			t.Fatalf("%d slots, want %d", len(got), len(wantProbabilities))
		}
		for slot := range got {
			if !near(got[slot], wantProbabilities[slot]) {
				t.Errorf("slot %d probabilities %v, want %v", slot, got[slot], wantProbabilities[slot])
			}
		}
	}
}
