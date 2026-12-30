package bayesianbandits

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
)

type agentCase struct {
	ID         string
	Agent      string
	File       string
	Features   int
	Tokens     []any
	Rows       [][][2]float64
	Policy     *string
	Parameters json.RawMessage
	Reward     string
	TopK       *int `json:"top_k"`
	Decisions  []decision
	Expect     struct {
		Refused       bool
		Pick          any
		Picks         []any
		Probabilities json.RawMessage
		Mean          []float64
		Covariance    [][]float64
	}
}

func agentCases(t testing.TB) []agentCase { return readCases[agentCase](t, "agents") }

// k is the case's top_k as the agents pass it on.
func (c agentCase) k() int {
	if c.TopK == nil {
		return oneArm
	}
	return *c.TopK
}

// reward is the case's reward function, as the README describes it.
func (c agentCase) reward(t testing.TB) Reward[any] {
	perArm := func(change func(price float64, row []float64)) Reward[any] {
		return func(tokens []any, samples [][]float64) [][]float64 {
			for i, row := range samples {
				change(tokens[i].(float64), row)
			}
			return samples
		}
	}
	switch c.Reward {
	case "":
		return nil
	case "price":
		return perArm(func(price float64, row []float64) { scale(row, price) })
	case "price to 2":
		return perArm(func(price float64, row []float64) {
			for i := range row {
				if row[i] *= price; price > 2 {
					row[i] = math.Inf(-1)
				}
			}
		})
	case "share":
		return func(_ []any, samples [][]float64) [][]float64 {
			for draw := range samples[0] {
				total := 0.0
				for _, row := range samples {
					total += row[draw]
				}
				for _, row := range samples {
					row[draw] /= total
				}
			}
			return samples
		}
	case "class":
		return func(_ []any, samples [][]float64) [][]float64 {
			const classes = 3
			for i, row := range samples {
				for draw := range len(row) / classes {
					row[draw] = row[draw*classes+1] + 2*row[draw*classes+2]
				}
				samples[i] = row[:len(row)/classes]
			}
			return samples
		}
	}
	t.Fatalf("no reward called %q", c.Reward)
	return nil
}

// loaded is any of the agents with a case's rows and reward put in.
type loaded struct {
	*chooser[any]
	at func() ([]*Posterior, error)

	// the public methods, on the agent with its own random numbers
	pull     func(*rand.Rand) (any, error)
	topK     func(*rand.Rand, int) ([]any, error)
	both     func(*rand.Rand) (any, []float64, error)
	topKBoth func(*rand.Rand, int) ([]any, [][]float64, error)
}

func (c agentCase) load(t testing.TB, policy Policy) (loaded, error) {
	path, rows := modelPath(c.File), makeRows(c.Rows, c.Features, true)
	switch c.Agent {
	case "Agent":
		a, err := LoadAgent[any](path, policy)
		if err != nil {
			return loaded{}, err
		}
		a = a.WithReward(c.reward(t))
		return loaded{&a.arms.chooser, func() ([]*Posterior, error) { return a.posteriors, nil },
			func(r *rand.Rand) (any, error) { return a.WithRand(r).Pull() },
			func(r *rand.Rand, k int) ([]any, error) { return a.WithRand(r).PullTopK(k) },
			func(r *rand.Rand) (any, []float64, error) { return a.WithRand(r).PullWithProbabilities() },
			func(r *rand.Rand, k int) ([]any, [][]float64, error) {
				return a.WithRand(r).PullTopKWithProbabilities(k)
			},
		}, nil
	case "ContextualAgent":
		a, err := LoadContextualAgent[any](path, policy)
		if err != nil {
			return loaded{}, err
		}
		a = a.WithReward(c.reward(t))
		return loaded{&a.chooser, func() ([]*Posterior, error) { return a.at(rows[0]) },
			func(r *rand.Rand) (any, error) { return a.WithRand(r).Pull(rows[0]) },
			func(r *rand.Rand, k int) ([]any, error) { return a.WithRand(r).PullTopK(rows[0], k) },
			func(r *rand.Rand) (any, []float64, error) { return a.WithRand(r).PullWithProbabilities(rows[0]) },
			func(r *rand.Rand, k int) ([]any, [][]float64, error) {
				return a.WithRand(r).PullTopKWithProbabilities(rows[0], k)
			},
		}, nil
	case "LipschitzContextualAgent":
		a, err := LoadLipschitzContextualAgent[any](path, policy)
		if err != nil {
			return loaded{}, err
		}
		a = a.WithReward(c.reward(t))
		return loaded{&a.chooser, func() ([]*Posterior, error) { return a.at(rows) },
			func(r *rand.Rand) (any, error) { return a.WithRand(r).Pull(rows) },
			func(r *rand.Rand, k int) ([]any, error) { return a.WithRand(r).PullTopK(rows, k) },
			func(r *rand.Rand) (any, []float64, error) { return a.WithRand(r).PullWithProbabilities(rows) },
			func(r *rand.Rand, k int) ([]any, [][]float64, error) {
				return a.WithRand(r).PullTopKWithProbabilities(rows, k)
			},
		}, nil
	}
	return loaded{}, fmt.Errorf("no agent called %s", c.Agent)
}

// replay is what the public methods come down to, with the learners' chance to
// be given.
func (l loaded) replay(k int, chance variates, probabilities bool) ([]any, [][]float64, error) {
	posteriors, err := l.at()
	if err != nil {
		return nil, nil, err
	}
	return l.choose(posteriors, k, chance, probabilities)
}

// call is the public method for what is asked, with its answer as replay's.
func (l loaded) call(rng *rand.Rand, k int, probabilities bool) (arms []any, table [][]float64, err error) {
	switch {
	case k != oneArm && probabilities:
		return l.topKBoth(rng, k)
	case k != oneArm:
		arms, err = l.topK(rng, k)
		return arms, nil, err
	case probabilities:
		arm, row, err := l.both(rng)
		return []any{arm}, [][]float64{row}, err
	}
	arm, err := l.pull(rng)
	return []any{arm}, nil, err
}

// replayed makes a policy take its choices from a case.
type replayed struct {
	Policy
	left *replay
}

type decider interface {
	decide(samples [][]float64, topK int, rng decisions, probabilities bool) ([]int, [][]float64, error)
}

func (p replayed) Select(samples [][]float64, topK int, rng *rand.Rand) ([]int, error) {
	if d, ok := p.Policy.(decider); ok {
		picks, _, err := d.decide(samples, topK, p.left, false)
		return picks, err
	}
	return p.Policy.Select(samples, topK, rng)
}

func (p replayed) SelectWithProbabilities(samples [][]float64, topK int, rng *rand.Rand, draw DrawFunc) ([]int, [][]float64, error) {
	if d, ok := p.Policy.(decider); ok {
		return d.decide(samples, topK, p.left, true)
	}
	return p.Policy.SelectWithProbabilities(samples, topK, rng, draw)
}

// watch keeps the rewards it is given.
type watch struct{ rewards [][]float64 }

func (*watch) SamplesNeeded() int { return batch }
func (w *watch) Select(samples [][]float64, _ int, _ *rand.Rand) ([]int, error) {
	w.rewards = samples
	return []int{0}, nil
}
func (w *watch) SelectWithProbabilities([][]float64, int, *rand.Rand, DrawFunc) ([]int, [][]float64, error) {
	return nil, nil, errors.New("not asked for")
}

// eachArm hands out unit normals, and to each learner in turn its chi-square.
type eachArm struct {
	known
	asked int
}

func (k *eachArm) chiSquare(df float64) float64 {
	d := k.c.Decisions[k.asked/batch]
	if k.asked++; !within(df, d.DF, 1) {
		k.t.Fatalf("asked for a chi-square of %v, recorded %+v", df, d)
	}
	return d.ChiSquare
}

func TestAgentCases(t *testing.T) {
	for _, c := range agentCases(t) {
		t.Run(c.ID, func(t *testing.T) {
			left := &replay{t, nil}
			seen := &watch{}
			var policy Policy = seen
			if c.Policy != nil {
				policy = replayed{build(t, *c.Policy, c.Parameters), left}
			}
			agent, err := c.load(t, policy)
			if c.Expect.Refused {
				if err == nil {
					t.Fatal("loaded an agent this language cannot draw from")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(agent.tokens, c.Tokens) {
				t.Errorf("arms %v, want %v", agent.tokens, c.Tokens)
			}
			if c.Policy == nil {
				chance := &eachArm{known: known{t: t, c: drawCase{Decisions: c.Decisions}}}
				if _, _, err := agent.replay(oneArm, chance, false); err != nil {
					t.Fatal(err)
				}
				compareRewards(t, c, seen.rewards)
				return
			}
			want := c.Expect.Picks
			probabilities := [][]float64{nil}
			into := any(&probabilities)
			if c.TopK == nil {
				want, into = []any{c.Expect.Pick}, &probabilities[0]
			}
			if err := json.Unmarshal(c.Expect.Probabilities, into); err != nil {
				t.Fatal(err)
			}
			left.left = c.Decisions
			picks, got, err := agent.replay(c.k(), left, true)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(picks, want) {
				t.Errorf("picked %v, want %v", picks, want)
			}
			if len(left.left) > 0 {
				t.Errorf("decisions not used: %+v", left.left)
			}
			if len(got) != len(probabilities) {
				t.Fatalf("%d slots, want %d", len(got), len(probabilities))
			}
			for slot := range got {
				if !near(got[slot], probabilities[slot]) {
					t.Errorf("slot %d probabilities %v, want %v", slot, got[slot], probabilities[slot])
				}
			}
		})
	}
}

func compareRewards(t *testing.T, c agentCase, rewards [][]float64) {
	const last = batch - 1 // the draw that is the mean
	want := c.Expect.Covariance
	for i, row := range rewards {
		if !within(row[last], c.Expect.Mean[i], 1) {
			t.Errorf("arm %v has mean %v, want %v", c.Tokens[i], row[last], c.Expect.Mean[i])
		}
		for j, other := range rewards {
			got := 0.0
			for d := range row {
				got += (row[d] - row[last]) * (other[d] - other[last])
			}
			if math.Abs(got-want[i][j]) > 1e-9*math.Sqrt(want[i][i]*want[j][j]) {
				t.Errorf("arms %v and %v have covariance %v, want %v", c.Tokens[i], c.Tokens[j], got, want[i][j])
			}
		}
	}
}

// TestPullsUseTheGivenRandomness holds the public methods to what the cases
// check.
func TestPullsUseTheGivenRandomness(t *testing.T) {
	for _, c := range agentCases(t) {
		if c.Policy == nil || c.Expect.Refused {
			continue
		}
		agent, err := c.load(t, build(t, *c.Policy, c.Parameters))
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range []int{0, oneArm} {
			_, err := agent.topK(nil, k)
			if _, _, both := agent.topKBoth(nil, k); err == nil || both == nil {
				t.Errorf("%s: no error for a slate of %d", c.ID, k)
			}
		}
		seeded := func() *rand.Rand { return rand.New(rand.NewPCG(3, 4)) }
		for _, probabilities := range []bool{false, true} {
			agent.rng = seeded()
			want, table, err := agent.replay(c.k(), random{agent.rng}, probabilities)
			if err != nil {
				t.Fatal(err)
			}
			got, gotTable, err := agent.call(seeded(), c.k(), probabilities)
			if err != nil || !reflect.DeepEqual(got, want) || !reflect.DeepEqual(gotTable, table) {
				t.Errorf("%s: %v %v, want %v %v, error %v", c.ID, got, gotTable, want, table, err)
			}
			if slots := max(1, min(c.k(), len(c.Tokens))); len(got) != slots {
				t.Errorf("%s: picked %v for %d slots", c.ID, got, slots)
			}
		}
	}
}

func findAgent(t testing.TB, id string) agentCase {
	for _, c := range agentCases(t) {
		if c.ID == id {
			return c
		}
	}
	t.Fatalf("no case called %s", id)
	return agentCase{}
}

// TestPicksFollowThePosterior pulls with real random numbers, and compares how
// often each arm is picked with the probabilities reported.
func TestPicksFollowThePosterior(t *testing.T) {
	const pulls = 20_000
	policy, err := NewThompsonSampling(pulls)
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"agents-normal-law", "agents-contextual-normal-law", "agents-lipschitz-nig-law"} {
		c := findAgent(t, id)
		agent, err := c.load(t, policy)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(5, 6))
		_, table, err := agent.topKBoth(rng, 2)
		if err != nil {
			t.Fatal(err)
		}
		counts := newTable(2, len(c.Tokens))
		for range pulls {
			picks, err := agent.topK(rng, 2)
			if err != nil {
				t.Fatal(err)
			}
			for slot, token := range picks {
				counts[slot][slices.Index(c.Tokens, token)]++
			}
		}
		for slot, row := range counts {
			for arm, n := range row {
				if gap := math.Abs(n/pulls - table[slot][arm]); gap > 0.02 {
					t.Errorf("%s: slot %d has arm %v in %v of pulls, reported %v", id, slot, c.Tokens[arm], n/pulls, table[slot][arm])
				}
			}
		}
	}
}

// keeping is a policy that still reads its draws after asking for more, and that
// needs random numbers.
type keeping struct{ *ThompsonSampling }

func (keeping) SelectWithProbabilities(samples [][]float64, _ int, rng *rand.Rand, draw DrawFunc) ([]int, [][]float64, error) {
	rng.Float64()
	before := fmt.Sprint(samples)
	more, err := draw(1)
	if err != nil {
		return nil, nil, err
	}
	if fmt.Sprint(samples) != before || fmt.Sprint(more) == before {
		return nil, nil, errors.New("the draws to decide from changed")
	}
	return []int{0}, [][]float64{{1, 0, 0}}, nil
}

func TestPolicyKeepsItsDraws(t *testing.T) {
	agent, err := findAgent(t, "agents-lipschitz-nig-law").load(t, keeping{&ThompsonSampling{1}})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := agent.both(nil); err != nil {
		t.Error(err)
	}
}

// between makes an agent of numbered arms that share a learner.
func between(learner *Learner, arms int, policy Policy) *LipschitzContextualAgent[int] {
	tokens := make([]int, arms)
	for i := range tokens {
		tokens[i] = i
	}
	return &LipschitzContextualAgent[int]{chooser[int]{tokens: tokens, policy: policy}, learner}
}

// TestTwinArms has arms that rounding must not decide between, since the first
// of the same arms wins every draw, and arms that it must tell apart. The last
// arm of each case is the one that is counted.
func TestTwinArms(t *testing.T) {
	const draws = 10_000
	_, fitted := findCase(t, "draws-normal-fill-many")
	few, many := independent(t), fitted
	dense := func(values ...float64) Row { return Row{Values: values} }
	x, y := dense(1, 1, 3, 0), dense(0, 0, 0, 1)
	wide := func(pairs map[int]float64) Row {
		row := dense(make([]float64, many.model.(*gaussian).width)...)
		for f, v := range pairs {
			row.Values[f] = v
		}
		return row
	}
	a, b, c := wide(map[int]float64{0: 1}), wide(map[int]float64{0: 1, 1: 1}), wide(map[int]float64{2: 1, 3: -1, 4: 1})
	for name, c := range map[string]struct {
		learner *Learner
		rows    []Row
		last    float64 // the last arm's probability
	}{
		"the same":              {few, []Row{x, x}, 0},
		"after another":         {few, []Row{y, x, x}, 0},
		"around another":        {few, []Row{x, y, x}, 0},
		"in another order":      {few, []Row{x, {[]int{2, 0, 1}, []float64{3, 1, 1}}}, 0},
		"in parts":              {few, []Row{x, {[]int{0, 1, 1, 2, 3, 3}, []float64{1, 0.3, 0.7, 3, 1, -1}}}, 0},
		"in parts both":         {few, []Row{{[]int{0, 0, 0}, []float64{0.1, 0.2, 0.3}}, {[]int{0, 0, 0}, []float64{0.3, 0.2, 0.1}}}, 0},
		"in parts that cancel":  {many, []Row{{[]int{1, 1, 1, 1, 2, 2}, []float64{0.1, -0.1, 0.2, -0.2, 1, -1}}, {Features: []int{}}}, 0},
		"in parts of all sizes": {few, []Row{{[]int{0, 0, 0}, []float64{1e16, 1, -1e16}}, dense(1)}, 0},
		"in tiny parts":         {few, []Row{{[]int{0, 0, 0, 0}, []float64{3, -3, 0x1.8000000000000p-52, -0x1.4000000000000p-105}}, {[]int{0, 0, 0, 0}, []float64{3, 0x1.8000000000000p-52, -3, -0x1.4000000000000p-105}}}, 0},
		"with a mean":           {many, []Row{a, b, c, b}, 0},
		"apart by a small part": {few, []Row{dense(1e9, 1, 0), dense(1e9, 0, 1)}, 0.5},
		"nearly the same":       {few, []Row{x, dense(1, 1, 3.000000001, 0)}, 0.5},
	} {
		last := len(c.rows) - 1
		agent := between(c.learner, len(c.rows), &ThompsonSampling{draws}).WithRand(rand.New(rand.NewPCG(1, 2)))
		_, probabilities, err := agent.PullWithProbabilities(c.rows)
		if err != nil {
			t.Fatal(err)
		}
		wins := 0.0
		for range draws {
			pick, err := agent.Pull(c.rows)
			if err != nil {
				t.Fatal(err)
			}
			if pick == last {
				wins++
			}
		}
		for _, got := range []float64{probabilities[last], wins / draws} {
			if math.Abs(got-c.last) > 0.1*c.last {
				t.Errorf("%s: the last arm has %v, want %v", name, got, c.last)
			}
		}
	}
}

// TestMixedOutputs has a classifier, with several numbers per draw, between two
// arms with one.
func TestMixedOutputs(t *testing.T) {
	one := []Row{{Values: []float64{1}}}
	var posteriors []*Posterior
	for _, id := range []string{"draws-gamma-all", "draws-dirichlet-all", "draws-gamma-all"} {
		_, learner := findCase(t, id)
		p, err := learner.Posterior(one)
		if err != nil {
			t.Fatal(err)
		}
		posteriors = append(posteriors, p)
	}
	const draws = 50
	c := &chooser[string]{tokens: []string{"a", "b", "c"}, policy: &ThompsonSampling{draws}}
	again := random{rand.New(rand.NewPCG(1, 2))}
	c.reward = func(_ []string, samples [][]float64) [][]float64 {
		size := len(samples[0])
		for i, p := range posteriors {
			want := newTable(1, size*p.outputs)
			if p.law.fill(want, size, again); !slices.Equal(samples[i], want[0]) {
				t.Errorf("arm %d was given %v, want %v", i, samples[i], want[0])
			}
		}
		if len(samples[1]) != 3*size || len(samples[2]) != size {
			t.Fatalf("%d, %d and %d numbers", size, len(samples[1]), len(samples[2]))
		}
		for d := range size {
			if total := sum(samples[1][3*d:][:3]); math.Abs(total-1) > 1e-12 {
				t.Errorf("draw %d of %d: the classes' probabilities add up to %v", d, size, total)
			}
		}
		samples[1] = samples[1][:size]
		return samples
	}
	if _, _, err := c.choose(posteriors, oneArm, from(rand.New(rand.NewPCG(1, 2))), true); err != nil {
		t.Fatal(err)
	}
}

func TestAgentIsShared(t *testing.T) {
	for _, id := range []string{"agents-normal-law", "agents-contextual-normal-law", "agents-lipschitz-nig-law"} {
		agent, err := findAgent(t, id).load(t, &ThompsonSampling{300})
		if err != nil {
			t.Fatal(err)
		}
		pull := func(seed uint64) string {
			picks, table, err := agent.topKBoth(rand.New(rand.NewPCG(seed, 0)), 2)
			return fmt.Sprint(picks, table, err)
		}
		var group sync.WaitGroup
		for worker := range uint64(8) {
			group.Add(1)
			go func() {
				defer group.Done()
				for i := range uint64(20) {
					if _, err := agent.pull(nil); err != nil {
						t.Error(err)
					}
					if pull(i) != pull(i) {
						t.Errorf("%s worker %d: the same seed pulled differently", id, worker)
					}
				}
			}()
		}
		group.Wait()
	}
}

// never is a reward that must not be asked for.
func never(t *testing.T) Reward[int] {
	return func([]int, [][]float64) [][]float64 {
		t.Error("drew for a pull that cannot be")
		return nil
	}
}

func TestBadPulls(t *testing.T) {
	policy := &ThompsonSampling{10}
	contextual, err := LoadContextualAgent[any](modelPath("agent-contextual-normal.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	shared, err := LoadLipschitzContextualAgent[int](modelPath("agent-lipschitz-nig.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	classes, err := LoadAgent[int](modelPath("agent-dirichlet.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	rows := []Row{{Values: make([]float64, 4)}, {Values: make([]float64, 4)}, {Values: make([]float64, 4)}}
	returns := func(out ...[]float64) Reward[int] {
		return func([]int, [][]float64) [][]float64 { return out }
	}
	chooses := func(chances [][]float64, picks ...int) *LipschitzContextualAgent[int] {
		next := *shared
		next.policy = fixed{policy, picks, chances}
		return &next
	}
	one := []float64{1}
	for name, c := range map[string]struct {
		pull func() error
		says string
	}{
		"context too narrow": {func() error { _, err := contextual.Pull(Row{Values: one}); return err }, "arm 2: "},
		"row missing":        {func() error { _, err := shared.Pull(rows[:2]); return err }, "2 rows for 3 arms"},
		"empty slate":        {func() error { _, err := shared.WithReward(never(t)).PullTopK(rows, 0); return err }, "at least 1"},
		"negative slate": {func() error {
			_, _, err := shared.WithReward(never(t)).PullTopKWithProbabilities(rows, oneArm)
			return err
		}, "at least 1"},
		"reward missing": {func() error { _, err := shared.WithReward(returns(one, one)).Pull(rows); return err }, "2 arms, not 3"},
		"reward too long": {func() error {
			_, _, err := shared.WithReward(returns(one, one, []float64{1, 2})).PullWithProbabilities(rows)
			return err
		}, "arm 2 has 2 rewards for 1 draws"},
		"no reward for classes": {func() error { _, err := classes.Pull(); return err }, "needs WithReward"},
		"no draws": {func() error {
			none := *shared
			none.policy = &UpperConfidenceBound{}
			_, err := none.Pull(rows)
			return err
		}, "asked for 0 draws"},
		"policy without a choice":              {func() error { _, err := chooses(nil).Pull(rows); return err }, "chose 0 arms"},
		"policy without probabilities":         {func() error { _, _, err := chooses(nil, 0).PullWithProbabilities(rows); return err }, "chose 1 arms, with probabilities for 0"},
		"policy with a short slate":            {func() error { _, err := chooses(nil, 0).PullTopK(rows, 2); return err }, "chose 1 arms, with probabilities for 0, not 2"},
		"policy with a longer slate than arms": {func() error { _, err := chooses(nil, 0, 1, 2, 0).PullTopK(rows, 4); return err }, "not 3"},
		"policy past the last arm":             {func() error { _, err := chooses(nil, 3).Pull(rows); return err }, "chose arm 3 of 3"},
		"policy before the first arm":          {func() error { _, err := chooses(nil, -1).Pull(rows); return err }, "chose arm -1 of 3"},
		"policy with a probability missing": {func() error {
			_, _, err := chooses([][]float64{{1, 0}}, 0).PullWithProbabilities(rows)
			return err
		}, "2 probabilities for 3 arms"},
	} {
		if err := c.pull(); err == nil || !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s: error %v, want one about %q", name, err, c.says)
		}
	}
	if shared.Learner() == nil || contextual.Learner("b") != contextual.learners[1] || contextual.Learner("z") != nil || len(classes.Learner(20).Classes()) != 3 || classes.Learner(20) != classes.arms.learners[1] || classes.Learner(99) != nil {
		t.Error("wrong learner")
	}
	if labels := classes.Learner(20).Classes(); labels[0] == "changed" {
		t.Fatal("the test needs another label")
	} else if labels[0] = "changed"; classes.Learner(20).Classes()[0] == "changed" {
		t.Error("the caller changed a learner's classes")
	}
	shared.Tokens()[0], contextual.Tokens()[0], classes.Tokens()[0] = 9, 9, 9
	if shared.Tokens()[0] == 9 || contextual.Tokens()[0] == 9 || classes.Tokens()[0] == 9 {
		t.Error("the caller changed an agent's tokens")
	}
}

// fixed is a policy with the same answer every time.
type fixed struct {
	*ThompsonSampling
	picks   []int
	chances [][]float64
}

func (p fixed) Select([][]float64, int, *rand.Rand) ([]int, error) { return p.picks, nil }
func (p fixed) SelectWithProbabilities([][]float64, int, *rand.Rand, DrawFunc) ([]int, [][]float64, error) {
	return p.picks, p.chances, nil
}

// TestSettings has rewards that decide the pull, on each kind of agent.
func TestSettings(t *testing.T) {
	policy := &ThompsonSampling{10}
	row := Row{Values: make([]float64, 4)}
	independent, err := LoadAgent[any](modelPath("agent-gamma.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	contextual, err := LoadContextualAgent[any](modelPath("agent-contextual-normal.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	shared, err := LoadLipschitzContextualAgent[any](modelPath("agent-lipschitz-nig.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	t.Run("Agent", func(t *testing.T) {
		checkSettings(t, independent, func(a *Agent[any]) *chooser[any] { return &a.arms.chooser }, (*Agent[any]).Pull)
	})
	t.Run("ContextualAgent", func(t *testing.T) {
		checkSettings(t, contextual, func(a *ContextualAgent[any]) *chooser[any] { return &a.chooser },
			func(a *ContextualAgent[any]) (any, error) { return a.Pull(row) })
	})
	t.Run("LipschitzContextualAgent", func(t *testing.T) {
		checkSettings(t, shared, func(a *LipschitzContextualAgent[any]) *chooser[any] { return &a.chooser },
			func(a *LipschitzContextualAgent[any]) (any, error) { return a.Pull([]Row{row, row, row}) })
	})
}

type settable[A any] interface {
	WithReward(Reward[any]) A
	WithRand(*rand.Rand) A
	Tokens() []any
}

func checkSettings[A settable[A]](t *testing.T, agent A, inside func(A) *chooser[any], pull func(A) (any, error)) {
	tokens := agent.Tokens()
	calls := 0
	prefer := func(arm int) Reward[any] {
		return func(tokens []any, samples [][]float64) [][]float64 {
			calls++
			for i := range samples {
				samples[i][0] = 0
				tokens[i] = "changed"
			}
			samples[arm][0] = 1
			return samples
		}
	}
	first := agent.WithReward(prefer(1))
	second := first.WithReward(prefer(0))
	for i, c := range []struct {
		agent A
		want  any
	}{{first, tokens[1]}, {second, tokens[0]}, {first, tokens[1]}} {
		if got, err := pull(c.agent); err != nil || got != c.want {
			t.Errorf("pull %d: %v, %v, want %v", i, got, err, c.want)
		}
	}
	if calls != 3 {
		t.Errorf("%d calls of the reward for 3 pulls", calls)
	}
	if inside(agent).reward != nil || inside(first.WithReward(nil)).reward != nil {
		t.Error("an agent without a reward has one")
	}
	rng := rand.New(rand.NewPCG(1, 2))
	seeded := first.WithRand(rng)
	if inside(agent).rng != nil || inside(first).rng != nil || inside(seeded).rng != rng || inside(seeded).reward == nil {
		t.Error("random numbers were put on the wrong agent")
	}
	if inside(seeded.WithReward(prefer(0))).rng != rng || inside(seeded.WithReward(nil)).rng != rng {
		t.Error("a new reward lost the random numbers")
	}
	if own := seeded.WithRand(nil); inside(own).rng != nil || inside(own).reward == nil {
		t.Error("the random numbers cannot be taken away")
	}
}

// TestWithLeavesTheAgentAlone also pulls with the numbers that are used when
// none are given.
func TestWithLeavesTheAgentAlone(t *testing.T) {
	rows := []Row{{Values: []float64{1}}, {Values: []float64{1}}}
	learner := independent(t)
	agent := between(learner, 2, &ThompsonSampling{10})
	first := func(_ []int, samples [][]float64) [][]float64 {
		samples[1][0] = math.Inf(-1)
		return samples
	}
	second := func(_ []int, samples [][]float64) [][]float64 {
		samples[0][0] = math.Inf(-1)
		return samples
	}
	agent.WithRand(rand.New(rand.NewPCG(1, 2)))
	changed := agent.WithReward(first).WithRand(rand.New(rand.NewPCG(1, 2)))
	other := changed.WithReward(second)
	if a, _ := changed.Pull(rows); a != 0 {
		t.Errorf("picked %v, which its reward rules out", a)
	}
	if a, _ := other.Pull(rows); a != 1 {
		t.Errorf("picked %v, which the second reward rules out", a)
	}
	if agent.reward != nil || agent.rng != nil || other.rng != changed.rng || other.WithRand(nil).reward == nil {
		t.Error("a setting was put on the wrong agent")
	}
	if learner.WithRand(changed.rng); learner.rng != nil {
		t.Error("changed the learner")
	}
	draws := map[float64]bool{}
	for range 100 {
		p, err := learner.Posterior(rows[:1])
		if err != nil {
			t.Fatal(err)
		}
		samples, err := p.Sample(1)
		if err != nil {
			t.Fatal(err)
		}
		draws[samples[0][0]] = true
	}
	if len(draws) != 100 {
		t.Errorf("%d different draws in 100", len(draws))
	}
}

func TestTokensAreRead(t *testing.T) {
	policy := &ThompsonSampling{10}
	try := func(tokens string, load func(f *openFile) error) error {
		f := takeApart(t, "agent-lipschitz-nig.safetensors")
		f.replace(t, "state", `"arms": [3, 1, 2]`, `"arms": `+tokens)
		return load(f)
	}
	for _, c := range []struct {
		tokens string
		load   func(f *openFile) error
		says   string // of the error, if there should be one
	}{
		{`[1, 2.5]`, as[float64](t, policy, 1, 2.5), ""},
		{`["a", "b"]`, as[string](t, policy, "a", "b"), ""},
		{`[9007199254740993, 9007199254740992]`, as[int64](t, policy, 9007199254740993, 9007199254740992), ""},
		{`[null, "a", 1.5, false]`, as[any](t, policy, nil, "a", 1.5, false), ""},
		{`[1e+16]`, as[float64](t, policy, 1e16), ""},
		{`[9007199254740993]`, as[float64](t, policy), "too large"},
		{`[9007199254740993]`, as[any](t, policy), "too large"},
		{`[9007199254740993]`, as[price](t, policy), "too large"},
		{`[-9007199254740993]`, as[any](t, policy), "too large"},
		{`[16777217]`, as[float32](t, policy), "too large"},
		{`[16777217]`, as[ounces](t, policy), "too large"},
		{`[1000000000000000128, 9223372036854775808]`, as[float64](t, policy, 1000000000000000128, 1<<63), ""},
		{`[9007199254740992, 16777216, 0]`, as[price](t, policy, 1<<53, 1<<24, 0), ""},
		{`[16777216, 0.1]`, as[float32](t, policy, 1<<24, 0.1), ""},
		{`["a"]`, as[*string](t, policy), "pointers"},
		{`[1.5]`, as[int](t, policy), "arm token 1.5"},
		{`["1"]`, as[int](t, policy), `arm token "1"`},
		{`[null]`, as[float64](t, policy), "null is not a float64"},
		{`[1, 1.0]`, as[float64](t, policy), "repeated"},
		{`[[1]]`, as[any](t, policy), "[1] is not a"},
		{`[{"a": 1}]`, as[any](t, policy), "is not a"},
		{`[]`, as[any](t, policy), "no arms"},
		{`{}`, as[any](t, policy), "arms: json"},
		{`[1]`, as[any](t, nil), "no policy"},
	} {
		err := try(c.tokens, c.load)
		if c.says == "" && err != nil || c.says != "" && (err == nil || !strings.Contains(err.Error(), c.says)) {
			t.Errorf("tokens %s: error %v, want %q", c.tokens, err, c.says)
		}
	}
}

type price float64
type ounces float32

// as reads an agent whose tokens are T, and compares them.
func as[T comparable](t *testing.T, policy Policy, want ...T) func(f *openFile) error {
	return func(f *openFile) error {
		text := f.bytes(t)
		agent, err := read(bytes.NewReader(text), int64(len(text)), func(file *tensorFile, state, serving json.RawMessage) (*LipschitzContextualAgent[T], error) {
			return newLipschitzContextualAgent[T](file, state, serving, policy)
		})
		if err == nil && !slices.Equal(agent.Tokens(), want) {
			return fmt.Errorf("tokens %v, want %v", agent.Tokens(), want)
		}
		return err
	}
}

func TestWrongAgentsAreRefused(t *testing.T) {
	policy := &ThompsonSampling{10}
	loaders := map[string]func(path string) error{
		"learner":    func(path string) error { _, err := LoadLearner(path); return err },
		"agent":      func(path string) error { _, err := LoadAgent[any](path, policy); return err },
		"contextual": func(path string) error { _, err := LoadContextualAgent[any](path, policy); return err },
		"lipschitz":  func(path string) error { _, err := LoadLipschitzContextualAgent[any](path, policy); return err },
	}
	for _, c := range []struct{ file, loader, says string }{
		{"agent-normal", "learner", "holds an agent"},
		{"agent-lipschitz-nig", "learner", "holds an agent"},
		{"nig", "agent", "holds one learner"},
		{"nig", "contextual", "holds one learner"},
		{"nig", "lipschitz", "holds one learner"},
		{"agent-lipschitz-nig", "agent", "share one learner"},
		{"agent-lipschitz-nig", "contextual", "share one learner"},
		{"agent-normal", "lipschitz", "has its own learner"},
		{"agent-contextual-normal", "agent", "without contexts: arm 2"},
		{"agent-normal", "contextual", ""},
	} {
		err := loaders[c.loader](modelPath(c.file + ".safetensors"))
		if (err == nil) != (c.says == "") || err != nil && !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s as %s: error %v, want %q", c.file, c.loader, err, c.says)
		}
	}
	for name, damage := range map[string]struct {
		part, old, new, says string
	}{
		"later agent":   {"state", `{"v": 1, "arms"`, `{"v": 2, "arms"`, "version 2"},
		"later serving": {"serving", `{"v": 1, "arms"`, `{"v": 3, "arms"`, "version 3"},
		"arm missing":   {"serving", `"arms": [{"v": 1}, `, `"arms": [`, "3 arms and serving data for 2"},
		"arms of text":  {"serving", `"arms": [`, `"arms": "all", "was": [`, "arms: json"},
		"own draws":     {"serving", `"arms": [{"v": 1}, `, `"arms": [null, `, `arm "b": the learner or an arm`},
	} {
		f := takeApart(t, "agent-gamma.safetensors")
		f.replace(t, damage.part, damage.old, damage.new)
		text := f.bytes(t)
		_, err := read(bytes.NewReader(text), int64(len(text)), func(file *tensorFile, state, serving json.RawMessage) (*Agent[any], error) {
			return newAgent[any](file, state, serving, policy)
		})
		if err == nil || !strings.Contains(err.Error(), damage.says) {
			t.Errorf("%s: error %v, want one about %q", name, err, damage.says)
		}
	}
	// an agent without contexts makes its own rows, and the others are given theirs
	f := takeApart(t, "agent-gamma.safetensors")
	f.replace(t, "serving", `"arms": [{"v": 1}, {"v": 1}, `, `"arms": [{"v": 1}, {"v": 1, "steps": true}, `)
	text := f.bytes(t)
	_, err := read(bytes.NewReader(text), int64(len(text)), func(file *tensorFile, state, serving json.RawMessage) (*Agent[any], error) {
		return newAgent[any](file, state, serving, policy)
	})
	if err == nil || !strings.Contains(err.Error(), "arm a has pipeline steps") {
		t.Errorf("pipeline: error %v", err)
	}
	_, err = read(bytes.NewReader(text), int64(len(text)), func(file *tensorFile, state, serving json.RawMessage) (*ContextualAgent[any], error) {
		return newContextualAgent[any](file, state, serving, policy)
	})
	if err != nil {
		t.Errorf("pipeline with contexts: error %v", err)
	}
	if _, err := LoadAgent[any](modelPath("none"), policy); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("no file: error %v", err)
	}
}
