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
	Contexts   int            // 0 for one, whose answer is then not in a list
	Rows       [][][2]float64 // arm by arm, if each has its own
	Policy     *string
	Parameters json.RawMessage
	Reward     string
	TopK       *int `json:"top_k"`
	Decisions  []decision
	Expect     struct {
		Refused       bool
		Pick, Picks   json.RawMessage
		Probabilities json.RawMessage
		Mean          []float64
		Covariance    [][]float64
	}
}

// agentCases are the recorded cases, but for those whose reward function
// support.json says Go leaves out.
func agentCases(t testing.TB) []agentCase {
	text, err := os.ReadFile("../../conformance/support.json")
	if err != nil {
		t.Fatal(err)
	}
	var leftOut map[string]map[string]string
	if err := json.Unmarshal(text, &leftOut); err != nil {
		t.Fatal(err)
	}
	return slices.DeleteFunc(readCases[agentCase](t, "agents"), func(c agentCase) bool {
		return leftOut["go"]["reward."+c.Reward] != ""
	})
}

// k is the case's top_k as the agents pass it on.
func (c agentCase) k() int {
	if c.TopK == nil {
		return oneArm
	}
	return *c.TopK
}

// answer reads the case's picks and probabilities, for every context.
func (c agentCase) answer(t *testing.T) (picks [][]any, probabilities [][][]float64) {
	read := func(text json.RawMessage, into any) {
		if err := json.Unmarshal(text, into); err != nil {
			t.Fatal(err)
		}
	}
	each := func(text json.RawMessage) []json.RawMessage {
		if c.Contexts == 0 {
			return []json.RawMessage{text}
		}
		var out []json.RawMessage
		read(text, &out)
		return out
	}
	texts := c.Expect.Picks
	if c.TopK == nil {
		texts = c.Expect.Pick
	}
	for _, text := range each(texts) {
		slate := []any{nil}
		if c.TopK == nil {
			read(text, &slate[0])
		} else {
			read(text, &slate)
		}
		picks = append(picks, slate)
	}
	for _, text := range each(c.Expect.Probabilities) {
		table := [][]float64{nil}
		if c.TopK == nil {
			read(text, &table[0])
		} else {
			read(text, &table)
		}
		probabilities = append(probabilities, table)
	}
	return picks, probabilities
}

// reward is the case's reward function, as the README describes it.
func reward[C any](t testing.TB, name string) Reward[C, any] {
	perArm := func(change func(price float64, row []float64)) Reward[C, any] {
		return func(_ C, arms []any, draws [][]float64) error {
			for i, row := range draws {
				change(arms[i].(float64), row)
			}
			return nil
		}
	}
	switch name {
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
		return func(_ C, _ []any, draws [][]float64) error {
			for draw := range draws[0] {
				total := 0.0
				for _, row := range draws {
					total += row[draw]
				}
				for _, row := range draws {
					row[draw] /= total
				}
			}
			return nil
		}
	case "price above 1":
		return func(context C, arms []any, draws [][]float64) error {
			for i, row := range draws {
				if any(context).(Row).Values[0] > 1 {
					scale(row, arms[i].(float64))
				}
			}
			return nil
		}
	case "class":
		return func(_ C, _ []any, draws [][]float64) error {
			const classes = 3
			for i, row := range draws {
				for draw := range len(row) / classes {
					row[draw] = row[draw*classes+1] + 2*row[draw*classes+2]
				}
				draws[i] = row[:len(row)/classes]
			}
			return nil
		}
	}
	t.Fatalf("no reward called %q", name)
	return nil
}

// loaded is any of the agents with a case's rows and reward put in.
type loaded struct {
	tokens []any

	// replay is what the public methods come down to, with the learners' chance
	// to be given.
	replay func(r *rand.Rand, k int, chance variates, probabilities bool) ([][]any, [][][]float64, error)

	// the public methods, on the agent with its own random numbers
	pull     func(*rand.Rand) ([]any, error)
	topK     func(*rand.Rand, int) ([][]any, error)
	both     func(*rand.Rand) ([]any, [][]float64, error)
	topKBoth func(*rand.Rand, int) ([][]any, [][][]float64, error)
}

// puller is an agent whose pulls take contexts.
type puller[C, A any] interface {
	WithReward(Reward[C, any]) A
	WithRand(*rand.Rand) A
	Tokens() []any
	Pull([]C) ([]any, error)
	PullTopK([]C, int) ([][]any, error)
	PullWithProbabilities([]C) ([]any, [][]float64, error)
	PullTopKWithProbabilities([]C, int) ([][]any, [][][]float64, error)
}

func ready[C any, A puller[C, A]](t testing.TB, c agentCase, a A, contexts []C, inside func(A) (chooser[C, any], func() (scorer, error))) loaded {
	if c.Reward != "" {
		a = a.WithReward(reward[C](t, c.Reward))
	}
	return loaded{a.Tokens(),
		func(r *rand.Rand, k int, chance variates, probabilities bool) ([][]any, [][][]float64, error) {
			chooser, prepare := inside(a.WithRand(r))
			if _, real := chance.(random); !real {
				prepare = together(prepare)
			}
			return chooser.choose(contexts, prepare, k, chance, probabilities)
		},
		func(r *rand.Rand) ([]any, error) { return a.WithRand(r).Pull(contexts) },
		func(r *rand.Rand, k int) ([][]any, error) { return a.WithRand(r).PullTopK(contexts, k) },
		func(r *rand.Rand) ([]any, [][]float64, error) { return a.WithRand(r).PullWithProbabilities(contexts) },
		func(r *rand.Rand, k int) ([][]any, [][][]float64, error) {
			return a.WithRand(r).PullTopKWithProbabilities(contexts, k)
		},
	}
}

// flat is a law that costs the same for any rows, so that contexts share it.
type flat struct{ law }

func (flat) cost(int) int { return 1 }

// together keeps contexts from taking turns, since a case has them in one draw.
func together(prepare func() (scorer, error)) func() (scorer, error) {
	return func() (scorer, error) {
		at, err := prepare()
		return func(first, last int) []*posterior {
			posteriors := at(first, last)
			for _, p := range posteriors {
				p.law = flat{p.law}
			}
			return posteriors
		}, err
	}
}

// given are contexts by number, and their featurizer the case's rows.
func given(contexts int) []int {
	out := make([]int, contexts)
	for i := range out {
		out[i] = i
	}
	return out
}

// givenRows takes the rows arm by arm, each with all of its contexts.
func givenRows[T comparable](rows []Row) ArmFeaturizer[int, T] {
	return func(context int, arms []T) (own []Row, _ error) {
		for arm := range arms {
			own = append(own, rows[arm*(len(rows)/len(arms))+context])
		}
		return own, nil
	}
}

func (c agentCase) load(t testing.TB, policy Policy) (loaded, error) {
	path, rows := modelPath(c.File), makeRows(c.Rows, c.Features, true)
	switch c.Agent {
	case "Agent":
		a, err := LoadAgent[any](path, policy)
		if err != nil {
			return loaded{}, err
		}
		if c.Reward != "" {
			a = a.WithReward(reward[Row](t, c.Reward))
		}
		return loaded{a.Tokens(),
			func(r *rand.Rand, k int, chance variates, probabilities bool) ([][]any, [][][]float64, error) {
				a := a.WithRand(r)
				return a.arms.choose(noContext(), a.prepare, k, chance, probabilities)
			},
			func(r *rand.Rand) ([]any, error) { return a.WithRand(r).Pull() },
			func(r *rand.Rand, k int) ([][]any, error) { return a.WithRand(r).PullTopK(k) },
			func(r *rand.Rand) ([]any, [][]float64, error) { return a.WithRand(r).PullWithProbabilities() },
			func(r *rand.Rand, k int) ([][]any, [][][]float64, error) {
				return a.WithRand(r).PullTopKWithProbabilities(k)
			},
		}, nil
	case "ContextualAgent":
		a, err := LoadContextualAgent[any](path, policy)
		if err != nil {
			return loaded{}, err
		}
		return ready(t, c, a, rows, func(a *ContextualAgent[any]) (chooser[Row, any], func() (scorer, error)) {
			return a.chooser, func() (scorer, error) { return a.prepare(rows) }
		}), nil
	case "LipschitzContextualAgent":
		contexts := given(max(c.Contexts, 1))
		a, err := LoadLipschitzContextualAgent(path, policy, givenRows[any](rows))
		if err != nil {
			return loaded{}, err
		}
		return ready(t, c, a, contexts, func(a *LipschitzContextualAgent[int, any]) (chooser[int, any], func() (scorer, error)) {
			return a.chooser, func() (scorer, error) { return a.prepare(contexts) }
		}), nil
	}
	return loaded{}, fmt.Errorf("no agent called %s", c.Agent)
}

// call is the public method for what is asked, with its answer as replay's.
func (l loaded) call(rng *rand.Rand, k int, probabilities bool) (slates [][]any, table [][][]float64, err error) {
	switch {
	case k != oneArm && probabilities:
		return l.topKBoth(rng, k)
	case k != oneArm:
		slates, err = l.topK(rng, k)
		return slates, nil, err
	}
	var arms []any
	var rows [][]float64
	if probabilities {
		arms, rows, err = l.both(rng)
	} else {
		arms, err = l.pull(rng)
	}
	for _, arm := range arms {
		slates = append(slates, []any{arm})
	}
	for _, row := range rows {
		table = append(table, [][]float64{row})
	}
	return slates, table, err
}

// replayed makes a policy take its choices from a case.
type replayed struct {
	ProbabilityPolicy
	left *replay
}

func (p replayed) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	if d, ok := p.ProbabilityPolicy.(decider); ok {
		picks, _, err := decideEach(d, samples, topK, p.left, false)
		return picks, err
	}
	return p.ProbabilityPolicy.Select(samples, rng, topK)
}

func (p replayed) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, draw DrawFunc, topK int) ([][]int, [][][]float64, error) {
	if d, ok := p.ProbabilityPolicy.(decider); ok {
		return decideEach(d, samples, topK, p.left, true)
	}
	return p.ProbabilityPolicy.SelectWithProbabilities(samples, rng, draw, topK)
}

// watch keeps the rewards it is given, arm by arm.
type watch struct{ rewards [][]float64 }

func (*watch) SamplesNeeded() int { return batch }
func (w *watch) Select(samples [][][]float64, _ *rand.Rand, _ int) ([][]int, error) {
	w.rewards = slices.Concat(samples...)
	picks := make([][]int, len(samples[0]))
	for i := range picks {
		picks[i] = []int{0}
	}
	return picks, nil
}
func (w *watch) SelectWithProbabilities([][][]float64, *rand.Rand, DrawFunc, int) ([][]int, [][][]float64, error) {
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
				if _, _, err := agent.replay(nil, oneArm, chance, false); err != nil {
					t.Fatal(err)
				}
				compareRewards(t, c, seen.rewards)
				return
			}
			want, probabilities := c.answer(t)
			left.left = c.Decisions
			picks, got, err := agent.replay(nil, c.k(), left, true)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(picks, want) {
				t.Errorf("picked %v, want %v", picks, want)
			}
			if len(left.left) > 0 {
				t.Errorf("decisions not used: %+v", left.left)
			}
			if len(got) != max(c.Contexts, 1) || len(got) != len(probabilities) {
				t.Fatalf("%d contexts, want %d", len(got), len(probabilities))
			}
			for i, slots := range got {
				if len(slots) != len(probabilities[i]) {
					t.Fatalf("%d slots, want %d", len(slots), len(probabilities[i]))
				}
				for slot := range slots {
					if !near(slots[slot], probabilities[i][slot]) {
						t.Errorf("context %d slot %d probabilities %v, want %v", i, slot, slots[slot], probabilities[i][slot])
					}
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
			t.Errorf("row %v has mean %v, want %v", i, row[last], c.Expect.Mean[i])
		}
		for j, other := range rewards {
			got := 0.0
			for d := range row {
				got += (row[d] - row[last]) * (other[d] - other[last])
			}
			if !(math.Abs(got-want[i][j]) <= 1e-9*math.Sqrt(want[i][i]*want[j][j])) {
				t.Errorf("rows %v and %v have covariance %v, want %v", i, j, got, want[i][j])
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
			rng := seeded()
			want, table, err := agent.replay(rng, c.k(), random{rng}, probabilities)
			if err != nil {
				t.Fatal(err)
			}
			if !probabilities {
				table = nil
			}
			got, gotTable, err := agent.call(seeded(), c.k(), probabilities)
			if err != nil || !reflect.DeepEqual(got, want) || !reflect.DeepEqual(gotTable, table) {
				t.Errorf("%s: %v %v, want %v %v, error %v", c.ID, got, gotTable, want, table, err)
			}
			if slots := max(1, min(c.k(), len(c.Tokens))); len(got) != max(c.Contexts, 1) || len(got[0]) != slots {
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
	policy := ThompsonSampling{pulls}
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
			slates, err := agent.topK(rng, 2)
			if err != nil {
				t.Fatal(err)
			}
			for slot, token := range slates[0] {
				counts[slot][slices.Index(c.Tokens, token)]++
			}
		}
		for slot, row := range counts {
			for arm, n := range row {
				if gap := math.Abs(n/pulls - table[0][slot][arm]); !(gap <= 0.02) {
					t.Errorf("%s: slot %d has arm %v in %v of pulls, reported %v", id, slot, c.Tokens[arm], n/pulls, table[0][slot][arm])
				}
			}
		}
	}
}

// TestContextsShareADraw pulls for two contexts that are the same, which one draw
// of the weights cannot tell apart, and for others, which it links.
func TestContextsShareADraw(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	row, other := Row{Values: []float64{1, -0.5, 0, 2}}, Row{Values: []float64{0, 2, 1, 0}}
	contextual, err := LoadContextualAgent[any](modelPath("agent-contextual-normal.safetensors"), ThompsonSampling{5})
	if err != nil {
		t.Fatal(err)
	}
	_, learner := findCase(t, "draws-normal-unfitted-few")
	shared := between(learner, 2, ThompsonSampling{5})
	picked := map[any]int{}
	for range 200 {
		arms, err := contextual.WithRand(rng).Pull([]Row{row, other, row})
		if err != nil {
			t.Fatal(err)
		}
		again, _, err := contextual.WithRand(rng).PullWithProbabilities([]Row{row, other, row})
		if err != nil {
			t.Fatal(err)
		}
		if arms[0] != arms[2] || again[0] != again[2] {
			t.Fatalf("picked %v and %v for contexts of which the first is the last", arms, again)
		}
		picked[arms[0]]++
		// the arms of the second context are the other way round
		pair, err := shared.WithRand(rng).Pull([][]Row{{row, other}, {other, row}})
		if err != nil {
			t.Fatal(err)
		}
		swapped, _, err := shared.WithRand(rng).PullWithProbabilities([][]Row{{row, other}, {other, row}})
		if err != nil {
			t.Fatal(err)
		}
		if pair[0] == pair[1] || swapped[0] == swapped[1] {
			t.Fatalf("picked %v and %v from two arms and from the same ones swapped", pair, swapped)
		}
	}
	if len(picked) < 2 {
		t.Errorf("always picked %v", picked)
	}
	// so many that the later draws are for a group of them at a time
	many := make([][]Row, drawCells/2/fewestDraws+3)
	for i := range many {
		if many[i] = []Row{row, other}; i%3 == 0 {
			many[i] = []Row{other, row}
		}
	}
	for range 10 {
		arms, probabilities, err := shared.WithRand(rng).PullWithProbabilities(many)
		if err != nil {
			t.Fatal(err)
		}
		if len(arms) != len(many) || len(probabilities) != len(many) {
			t.Fatalf("%d answers and %d probabilities for %d contexts", len(arms), len(probabilities), len(many))
		}
		for i := range many {
			if first := i % 3; arms[i] != arms[first] || arms[1] == arms[0] {
				t.Fatalf("context %d got arm %d, but context %d, which is the same, arm %d", i, arms[i], first, arms[first])
			}
		}
	}
}

// TestBatchIsEachContext compares the probabilities for several contexts with
// those for each alone, without a reward function and with one that depends on
// the context. A policy that decides from many draws has them for few contexts
// at a time.
func TestBatchIsEachContext(t *testing.T) {
	seeded := func() *rand.Rand { return rand.New(rand.NewPCG(9, 9)) }
	contexts := []Row{{Values: []float64{1, -0.5, 0, 2}}, {Values: []float64{0, 2, 1, 0}}, {Features: []int{3}, Values: []float64{-1}}}
	worth := func(context Row, arms []any, draws [][]float64) error {
		for i, row := range draws { // another arm gains in each context
			for draw := range row {
				row[draw] += float64((i + len(context.Values)) % len(arms))
			}
		}
		return nil
	}
	for name, c := range map[string]struct {
		policy Policy
		noise  float64
	}{
		"ThompsonSampling":            {ThompsonSampling{100_000}, 0.01},
		"UpperConfidenceBound":        {UpperConfidenceBound{0.7, 20_001}, 0},
		"UpperConfidenceBound, pairs": {UpperConfidenceBound{0.7, 8000}, 0}, // the contexts in groups of two
		"UpperConfidenceBound, whole": {UpperConfidenceBound{0.7, 5000}, 0},
		"EXP3A":                       {EXP3A{0.1, 1, 50_000}, 0.01},
		"InformationDirectedSampling": {InformationDirectedSampling{200_000}, 0.12}, // its shares are a ratio of small numbers
	} {
		contextual, err := LoadContextualAgent[any](modelPath("agent-contextual-normal.safetensors"), c.policy)
		if err != nil {
			t.Fatal(err)
		}
		// arm i has the features after the i-th
		shift := func(context Row, arms []any) (rows []Row, _ error) {
			for arm := range arms {
				row := Row{Features: []int{}}
				for f, v := range context.Values {
					if context.Features != nil {
						f = context.Features[f]
					}
					row.Features, row.Values = append(row.Features, (f+arm)%4), append(row.Values, v)
				}
				rows = append(rows, row)
			}
			return rows, nil
		}
		shared, err := LoadLipschitzContextualAgent(modelPath("agent-lipschitz-nig.safetensors"), c.policy, shift)
		if err != nil {
			t.Fatal(err)
		}
		for kind, pull := range map[string]func(contexts []Row, reward Reward[Row, any]) ([][]any, [][][]float64, error){
			"ContextualAgent": func(contexts []Row, reward Reward[Row, any]) ([][]any, [][][]float64, error) {
				return contextual.WithRand(seeded()).WithReward(reward).PullTopKWithProbabilities(contexts, 2)
			},
			"LipschitzContextualAgent": func(contexts []Row, reward Reward[Row, any]) ([][]any, [][][]float64, error) {
				return shared.WithRand(seeded()).WithReward(reward).PullTopKWithProbabilities(contexts, 2)
			},
		} {
			for how, reward := range map[string]Reward[Row, any]{"draws": nil, "rewards": worth} {
				_, all, err := pull(contexts, reward)
				if err != nil {
					t.Fatal(err)
				}
				for i := range contexts {
					_, alone, err := pull(contexts[i:i+1], reward)
					if err != nil {
						t.Fatal(err)
					}
					for slot, row := range alone[0] {
						for arm, want := range row {
							if got := all[i][slot][arm]; !(math.Abs(got-want) <= c.noise) {
								t.Errorf("%s %s by %s: context %d slot %d arm %d has probability %.3f in a batch and %.3f alone", name, kind, how, i, slot, arm, got, want)
							}
						}
					}
				}
			}
		}
	}
}

// TestManyContexts repeats three contexts until they take turns in groups.
func TestManyContexts(t *testing.T) {
	_, learner := findCase(t, "draws-normal-unfitted-few")
	rng := rand.New(rand.NewPCG(1, 2))
	a, b := Row{Values: []float64{1, -0.5, 0, 2}}, Row{Values: []float64{0, 2, 1, 0}}
	three := [][]Row{{a, b}, {b, a}, {a, a}}
	for name, c := range map[string]struct{ draws, contexts int }{
		"groups":                       {2000, 2*drawCells/2/fewestDraws + 5},
		"more contexts than drawCells": {20, drawCells/2 + 1},
	} {
		agent := between(learner, 2, ThompsonSampling{c.draws}).WithRand(rng)
		many := make([][]Row, c.contexts)
		for i := range many {
			many[i] = three[i%3]
		}
		arms, table, err := agent.PullWithProbabilities(many)
		if err != nil {
			t.Fatal(name, err)
		}
		want := []float64{0.5, 0.5, 1} // of the first arm, which wins a tie
		for i := range many {
			if far := math.Abs(table[i][0] - want[i%3]); arms[i] != arms[i%3] || !(far <= 4/math.Sqrt(float64(c.draws))) {
				t.Fatalf("%s: context %d got arm %d with %v, and arm %d is the first's with %v", name, i, arms[i], table[i], arms[i%3], want[i%3])
			}
		}
	}
	contextual, err := LoadContextualAgent[any](modelPath("agent-contextual-normal.safetensors"), ThompsonSampling{5})
	if err != nil {
		t.Fatal(err)
	}
	same := make([]Row, 1000)
	for i := range same {
		same[i] = a
	}
	for range 10 {
		arms, err := contextual.WithRand(rng).Pull(same)
		if err != nil || len(arms) != len(same) {
			t.Fatal(len(arms), err)
		}
		for i := range arms {
			if arms[i] != arms[0] {
				t.Fatalf("context %d got arm %v, and the first, which is the same, %v", i, arms[i], arms[0])
			}
		}
	}
}

// TestGroupsFollowTheCost has contexts whose arms use the same features, whose
// weights cost less to draw once, and contexts with features of their own.
func TestGroupsFollowTheCost(t *testing.T) {
	const arms, contexts, each = 20, 100, 4
	g := &gaussian{link: "identity", width: -1, first: []int{0}}
	for j := range contexts * arms * each {
		g.features, g.rows = append(g.features, j), append(g.rows, int32(j))
		g.mean, g.start = append(g.mean, 0), append(g.start, len(g.below))
		for i := j; i < (j/each+1)*each; i++ {
			g.below, g.values = append(g.below, int32(i)), append(g.values, 1)
		}
		g.first = append(g.first, len(g.values))
	}
	block := func(of func(context, arm int) int) func(context, arm int) Row {
		return func(context, arm int) Row {
			row := Row{Values: []float64{1, float64(context), -1, float64(arm)}}
			for f := range each {
				row.Features = append(row.Features, of(context, arm)*each+f)
			}
			return row
		}
	}
	shared := block(func(_, arm int) int { return arm % 2 })
	own := block(func(context, arm int) int { return context*arms + arm })
	group := func(_, arm int) Row { return Row{Values: []float64{float64(arm)}} }
	gamma, err := LoadLearner(modelPath("gamma.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	emptyEvery := func(n int) func(context, arm int) Row {
		return func(context, arm int) Row {
			if context%n == 0 {
				return Row{Features: []int{}}
			}
			return shared(context, arm)
		}
	}
	partly := func(context, arm int) Row { // one feature for all contexts, in blocks of their own
		i := (context*arms + arm) * each
		return Row{Features: []int{arm * each, i + 1, i + 2}, Values: []float64{1, 1, 1}}
	}
	unfitted := &gaussian{link: "identity", width: -1, first: []int{0}}
	unfitted.rest.sd = 1
	for _, c := range []struct {
		name   string
		model  model
		policy Policy
		size   int // of a pull with probabilities
		row    func(context, arm int) Row
		want   int
	}{
		{"shared features", g, UpperConfidenceBound{0.7, 100}, 100, shared, drawCells / arms / 100},
		{"own features", g, UpperConfidenceBound{0.7, 100}, 100, own, 1},
		{"the same cost either way", gamma.model, UpperConfidenceBound{0.7, 100}, 100, group, 1},
		{"shared features, one draw to decide", g, ThompsonSampling{1000}, 1, shared, contexts},
		{"own features, one draw to decide", g, ThompsonSampling{1000}, 1, own, 1},
		{"a first context without features", g, ThompsonSampling{1000}, 1, emptyEvery(contexts), contexts},
		{"every fifth context without features", g, ThompsonSampling{1000}, 1, emptyEvery(5), contexts},
		{"many draws to make a root for", unfitted, ThompsonSampling{1000}, 1, partly, 1},
		{"few draws to make a root for", unfitted, ThompsonSampling{20}, 1, partly, contexts},
		{"more draws than fit", g, UpperConfidenceBound{0.7, drawCells}, drawCells, shared, 1},
	} {
		a := &LipschitzContextualAgent[int, int]{chooser[int, int]{tokens: given(arms), policy: c.policy}, &Learner{model: c.model},
			func(context int, arms []int) (rows []Row, _ error) {
				for arm := range arms {
					rows = append(rows, c.row(context, arm))
				}
				return rows, nil
			}}
		at, err := a.prepare(given(contexts))
		if err != nil {
			t.Fatal(err)
		}
		if got := a.group(at, contexts, c.size); got != c.want {
			t.Errorf("%s: %d contexts at a time, want %d", c.name, got, c.want)
		}
	}
}

// padding is a policy that appends to a context's draws.
type padding struct{ ProbabilityPolicy }

func (p padding) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, draw DrawFunc, topK int) ([][]int, [][][]float64, error) {
	pad(samples)
	return p.ProbabilityPolicy.SelectWithProbabilities(samples, rng, func(size int) ([][][]float64, error) {
		more, err := draw(size)
		pad(more)
		return more, err
	}, topK)
}

// pad appends to the slices it is given, and leaves what they hold alone.
func pad(samples [][][]float64) {
	for _, rows := range samples {
		_ = append(rows, []float64{math.Inf(-1)})
		for _, row := range rows {
			_ = append(row, math.Inf(-1))
		}
	}
}

// TestSlicesEndWithTheirDraws has callbacks that append to what they are given,
// which must not reach another arm, context or group.
func TestSlicesEndWithTheirDraws(t *testing.T) {
	_, learner := findCase(t, "draws-normal-unfitted-few")
	rows := []Row{{Values: []float64{1, -0.5, 0, 2}}, {Values: []float64{0, 2, 1, 0}}}
	contexts := make([][]Row, drawCells/2/fewestDraws+3)
	for i := range contexts {
		contexts[i] = []Row{rows[i%2], rows[1-i%2]}
	}
	numbered := func(_ []Row, _ []int, draws [][]float64) error {
		for arm, row := range draws {
			for draw := range row {
				row[draw] = float64(arm)
			}
		}
		pad([][][]float64{draws})
		return nil
	}
	arms, table, err := between(learner, 2, ThompsonSampling{20}).WithReward(numbered).PullWithProbabilities(contexts[:3])
	if err != nil {
		t.Fatal(err)
	}
	for i := range arms {
		if arms[i] != 1 || table[i][1] != 1 {
			t.Errorf("context %d: picked arm %d with %v, want the arm worth more", i, arms[i], table[i])
		}
	}
	agent := between(learner, 2, padding{ThompsonSampling{1}}).WithReward(func(_ []Row, _ []int, draws [][]float64) error {
		whole := []float64{0, 1} // of one draw
		draws[0], draws[1] = whole[:1], whole[1:]
		return nil
	})
	arms, table, err = agent.PullWithProbabilities(contexts[:3])
	if want := "[1 1 1] [[0 1] [0 1] [0 1]] <nil>"; fmt.Sprint(arms, table, err) != want {
		t.Errorf("rewards in one piece of memory: %v %v %v, want %s", arms, table, err, want)
	}
	for seed := range uint64(6) { // either arm can be the one that wins anyway
		seeded := func(policy Policy) string {
			arms, table, err := between(learner, 2, policy).WithRand(rand.New(rand.NewPCG(seed, 4))).PullWithProbabilities(contexts)
			return fmt.Sprint(arms, table, err)
		}
		if seeded(padding{ThompsonSampling{20}}) != seeded(whole{ThompsonSampling{20}}) {
			t.Error("a policy that appends to its draws changed the answers")
		}
	}
}

// TestWidthIsOneForAPull has a model never fitted, which takes the width of the
// rows it is given, with groups of one context.
func TestWidthIsOneForAPull(t *testing.T) {
	_, learner := findCase(t, "draws-normal-unfitted-few")
	short, long, beyond := Row{Values: []float64{1}}, Row{Values: []float64{1, 2}}, Row{Features: []int{1}, Values: []float64{2}}
	for _, samples := range []int{10, drawCells} {
		for _, odd := range []Row{long, beyond} {
			policy := UpperConfidenceBound{0.7, samples}
			_, err := between(learner, 2, policy).Pull([][]Row{{short, short}, {short, odd}})
			if err == nil || !strings.Contains(err.Error(), "the row of context 1 for arm 1 has") {
				t.Errorf("%d draws, %v: error %v", samples, odd, err)
			}
			own := &ContextualAgent[int]{chooser[Row, int]{tokens: given(2), policy: policy}, []*Learner{learner, learner}}
			if _, err := own.Pull([]Row{short, odd}); err == nil || !strings.Contains(err.Error(), "the row of context 1 for arm 0 has") {
				t.Errorf("%d draws, %v, arms with their own learner: error %v", samples, odd, err)
			}
		}
	}
}

// keeping is a policy that still reads its draws after asking for more, and that
// needs random numbers.
type keeping struct{ ThompsonSampling }

func (keeping) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, draw DrawFunc, _ int) ([][]int, [][][]float64, error) {
	rng.Float64()
	before := fmt.Sprint(samples)
	more, err := draw(1)
	if err != nil {
		return nil, nil, err
	}
	if _, err := draw(300); err != nil {
		return nil, nil, err
	}
	if more, err = draw(2); err != nil {
		return nil, nil, err
	}
	if fmt.Sprint(samples) != before || fmt.Sprint(more) == before {
		return nil, nil, errors.New("the draws to decide from changed")
	}
	return [][]int{{0}}, [][][]float64{{{1, 0, 0}}}, nil
}

func TestPolicyKeepsItsDraws(t *testing.T) {
	agent, err := findAgent(t, "agents-lipschitz-nig-law").load(t, keeping{ThompsonSampling{1}})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := agent.both(nil); err != nil {
		t.Error(err)
	}
}

// between makes an agent of numbered arms that share a learner. A context is a
// row for each of them.
func between(learner *Learner, arms int, policy Policy) *LipschitzContextualAgent[[]Row, int] {
	featurize := func(context []Row, _ []int) ([]Row, error) { return context, nil }
	return &LipschitzContextualAgent[[]Row, int]{chooser[[]Row, int]{tokens: given(arms), policy: policy}, learner, featurize}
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
		agent := between(c.learner, len(c.rows), ThompsonSampling{draws}).WithRand(rand.New(rand.NewPCG(1, 2)))
		_, probabilities, err := agent.PullWithProbabilities([][]Row{c.rows})
		if err != nil {
			t.Fatal(err)
		}
		wins := 0.0
		for range draws {
			picks, err := agent.Pull([][]Row{c.rows})
			if err != nil {
				t.Fatal(err)
			}
			if picks[0] == last {
				wins++
			}
		}
		for _, got := range []float64{probabilities[0][last], wins / draws} {
			if !(math.Abs(got-c.last) <= 0.1*c.last) {
				t.Errorf("%s: the last arm has %v, want %v", name, got, c.last)
			}
		}
	}
}

// TestMixedOutputs has a classifier, with several numbers per draw, between two
// arms with one.
func TestMixedOutputs(t *testing.T) {
	one := []Row{{Values: []float64{1}}}
	var posteriors []*posterior
	for _, id := range []string{"draws-gamma-all", "draws-dirichlet-all", "draws-gamma-all"} {
		_, learner := findCase(t, id)
		p := learner.at(one)
		posteriors = append(posteriors, p)
	}
	const draws = 50
	c := &chooser[int, string]{tokens: []string{"a", "b", "c"}, policy: ThompsonSampling{draws}}
	again := random{rand.New(rand.NewPCG(1, 2))}
	c.reward = func(_ int, _ []string, samples [][]float64) error {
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
			if total := sum(samples[1][3*d:][:3]); !(math.Abs(total-1) <= 1e-12) {
				t.Errorf("draw %d of %d: the classes' probabilities add up to %v", d, size, total)
			}
		}
		samples[1] = samples[1][:size]
		return nil
	}
	prepare := func() (scorer, error) { return func(int, int) []*posterior { return posteriors }, nil }
	if _, _, err := c.choose(given(1), prepare, oneArm, from(rand.New(rand.NewPCG(1, 2))), true); err != nil {
		t.Fatal(err)
	}
}

// TestCallbacksKeepTheOrder has callbacks that change the arms they are given,
// which the next context must not see.
func TestCallbacksKeepTheOrder(t *testing.T) {
	want := []int{3, 1, 2}
	var featurized, rewarded []int
	saw := func(contexts *[]int, context int, arms []int) {
		if !slices.Equal(arms, want) {
			t.Errorf("context %d: arms %v, want %v", context, arms, want)
		}
		*contexts = append(*contexts, context)
		slices.Sort(arms)
	}
	agent, err := LoadLipschitzContextualAgent(modelPath("agent-lipschitz-nig.safetensors"), ThompsonSampling{5}, func(context int, arms []int) ([]Row, error) {
		saw(&featurized, context, arms)
		row := Row{Values: make([]float64, 4)}
		return []Row{row, row, row}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	agent = agent.WithReward(func(context int, arms []int, draws [][]float64) error {
		saw(&rewarded, context, arms)
		return nil
	})
	if _, err := agent.Pull(given(3)); err != nil || !slices.Equal(featurized, given(3)) || !slices.Equal(rewarded, given(3)) {
		t.Errorf("made features for contexts %v and rewards for %v, error %v", featurized, rewarded, err)
	}
	if _, _, err := agent.PullWithProbabilities(given(3)); err != nil || !slices.Equal(agent.Tokens(), want) {
		t.Errorf("arms %v, error %v", agent.Tokens(), err)
	}
}

func TestAgentIsShared(t *testing.T) {
	for _, id := range []string{"agents-normal-law", "agents-contextual-normal-law", "agents-lipschitz-nig-law"} {
		agent, err := findAgent(t, id).load(t, ThompsonSampling{300})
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
func never(t *testing.T) Reward[int, int] {
	return func(int, []int, [][]float64) error {
		t.Error("drew for a pull that cannot be")
		return nil
	}
}

func TestBadPulls(t *testing.T) {
	policy := ThompsonSampling{10}
	contextual, err := LoadContextualAgent[any](modelPath("agent-contextual-normal.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	row := Row{Values: make([]float64, 4)}
	zeros := func(int, []int) ([]Row, error) { return []Row{row, row, row}, nil }
	shared, err := LoadLipschitzContextualAgent(modelPath("agent-lipschitz-nig.safetensors"), policy, zeros)
	if err != nil {
		t.Fatal(err)
	}
	classes, err := LoadAgent[int](modelPath("agent-dirichlet.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	byGroup, err := LoadContextualAgent[int](modelPath("agent-dirichlet.safetensors"), UpperConfidenceBound{0.7, 40_000})
	if err != nil {
		t.Fatal(err)
	}
	_, unfitted := findCase(t, "draws-normal-unfitted-few")
	type agent = LipschitzContextualAgent[int, int]
	with := func(change func(*agent)) *agent {
		next := *shared
		change(&next)
		return &next
	}
	longer := func(context, arm int) *agent { // one reward has a number too many
		return shared.WithReward(func(given int, _ []int, draws [][]float64) error {
			if given == context {
				draws[arm] = append(draws[arm], 1)
			}
			return nil
		})
	}
	chooses := func(chances [][][]float64, picks ...[]int) *agent {
		return with(func(a *agent) { a.policy = fixed{policy, picks, chances} })
	}
	featurizes := func(last []Row, err error) *agent { // in context 1, and zeros before it
		return with(func(a *agent) {
			a.featurize = func(context int, arms []int) ([]Row, error) {
				if context < 1 {
					return zeros(context, arms)
				}
				return last, err
			}
		})
	}
	pull := func(a *agent, contexts int) func() error {
		return func() error { _, err := a.Pull(given(contexts)); return err }
	}
	both := func(a *agent, contexts int) func() error {
		return func() error { _, _, err := a.PullWithProbabilities(given(contexts)); return err }
	}
	broken := errors.New("no such reader")
	narrow := Row{Values: []float64{1}}
	for name, c := range map[string]struct {
		pull func() error
		says string
	}{
		"context too narrow":       {func() error { _, err := contextual.Pull([]Row{narrow}); return err }, "the row of context 0 for arm 2 has 1 features, not 4"},
		"later context too narrow": {func() error { _, err := contextual.Pull([]Row{row, narrow}); return err }, "the row of context 1 for arm 2 has 1 features, not 4"},
		"no contexts":              {func() error { _, err := contextual.Pull(nil); return err }, "no contexts"},
		"no contexts to featurize": {pull(with(func(a *agent) {
			a.featurize = func(int, []int) ([]Row, error) { t.Error("made features for no contexts"); return nil, nil }
		}), 0), "no contexts"},
		"row missing":           {pull(featurizes([]Row{row, row}, nil), 2), "the arm featurizer returned 2 rows for 3 arms in context 1"},
		"featurizer that fails": {pull(featurizes(nil, broken), 2), "arm featurizer, context 1: no such reader"},
		"context bad in a later group": {pull(with(func(a *agent) {
			a.policy, a.featurize = EXP3A{0, 1, 30_000}, givenRows[int]([]Row{row, row, row, narrow, row, row})
		}), 2), "the row of context 1 for arm 1 has 1 features, not 4"},
		"row too many": {pull(featurizes([]Row{row, row, row, row}, nil), 2), "the arm featurizer returned 4 rows for 3 arms in context 1"},
		"arm of another width": {func() error {
			next := *contextual
			next.learners = []*Learner{contextual.learners[1], contextual.learners[1], shared.learner}
			next.learners[0] = unfitted
			_, err := next.Pull([]Row{narrow})
			return err
		}, "the row of context 0 for arm b has 1 features, not 4"},
		"classes without a reward in groups": {func() error {
			_, err := byGroup.Pull([]Row{narrow, narrow})
			return err
		}, "needs WithReward"},
		"policy that fails":                {pull(shared.WithPolicy(refusing{policy, broken}), 3), "no such reader"},
		"no policy":                        {pull(shared.WithPolicy(nil), 1), "bayesianbandits: no policy given"},
		"bare policy":                      {pull(shared.WithPolicy(EpsilonGreedy{}), 1), "bayesianbandits: EpsilonGreedy: samples must be positive, got 0 (NewEpsilonGreedy has a default)"},
		"policy that has no probabilities": {both(shared.WithReward(never(t)).WithPolicy(struct{ Policy }{policy}), 1), "no probabilities, since struct { bayesianbandits.Policy } has no SelectWithProbabilities"},
		"empty slate":                      {func() error { _, err := shared.WithReward(never(t)).PullTopK(given(1), 0); return err }, "at least 1"},
		"negative slate": {func() error {
			_, _, err := shared.WithReward(never(t)).PullTopKWithProbabilities(given(1), oneArm)
			return err
		}, "at least 1"},
		"reward too long":                          {both(longer(0, 2), 1), "left 2 numbers for arm 2 in context 0, not one for each of 1 draws"},
		"later reward too long":                    {pull(longer(1, 0), 2), "left 2 numbers for arm 3 in context 1, not one for each of 1 draws"},
		"no reward for classes":                    {func() error { _, err := classes.Pull(); return err }, "needs WithReward"},
		"no draws":                                 {pull(with(func(a *agent) { a.policy = noDraws{policy} }), 1), "asked for 0 draws"},
		"no more draws":                            {both(with(func(a *agent) { a.policy = noMore{policy} }), 1), "asked for 0 draws"},
		"policy without a choice":                  {pull(chooses(nil, nil), 1), "chose 0 arms"},
		"policy without a context":                 {pull(chooses(nil, []int{0}), 2), "chose in 1 contexts, with probabilities in 0, not 2"},
		"policy without a context's probabilities": {both(chooses(nil, []int{0}), 1), "chose in 1 contexts, with probabilities in 0, not 1"},
		"policy without probabilities":             {both(chooses([][][]float64{nil}, []int{0}), 1), "gave probabilities for 0 places, not 1"},
		"policy with a short slate":                {func() error { _, err := chooses(nil, []int{0}).PullTopK(given(1), 2); return err }, "chose 1 arms in a context, not 2"},
		"policy with a longer slate than arms":     {func() error { _, err := chooses(nil, []int{0, 1, 2, 0}).PullTopK(given(1), 4); return err }, "not 3"},
		"policy with a later slate short":          {pull(chooses(nil, []int{0}, nil), 2), "chose 0 arms in a context, not 1"},
		"policy with a later place missing": {func() error {
			_, _, err := chooses([][][]float64{{{1, 0, 0}, {1}}}, []int{0, 1}).PullTopKWithProbabilities(given(1), 2)
			return err
		}, "1 probabilities for 3 arms"},
		"policy with a later context's probability missing": {both(chooses([][][]float64{{{1, 0, 0}}, {{1}}}, []int{0}, []int{0}), 2), "1 probabilities for 3 arms"},
		"policy past the last arm":                          {pull(chooses(nil, []int{3}), 1), "chose arm 3 of 3"},
		"policy before the first arm":                       {pull(chooses(nil, []int{-1}), 1), "chose arm -1 of 3"},
		"policy with a probability missing":                 {both(chooses([][][]float64{{{1, 0}}}, []int{0}), 1), "2 probabilities for 3 arms"},
	} {
		if err := c.pull(); err == nil || !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s: error %v, want one about %q", name, err, c.says)
		}
	}
	fails := shared.WithReward(func(int, []int, [][]float64) error { return broken })
	if err := pull(fails, 1)(); !errors.Is(err, broken) || !strings.Contains(err.Error(), "reward function, context 0") {
		t.Errorf("the reward function's error is lost in %v", err)
	}
	for contexts, policy := range map[int]Policy{
		3:                       EXP3A{0, 1, 30_000}, // whose first draws are for one context at a time
		drawCells / fewestDraws: policy,              // whose later draws are for a group at a time
	} {
		last := contexts - 1
		late := with(func(a *agent) { a.policy = policy }).WithReward(func(context int, _ []int, draws [][]float64) error {
			if context == last && len(draws[0]) > 1 {
				return broken
			}
			return nil
		})
		if err := both(late, contexts)(); !errors.Is(err, broken) || !strings.Contains(err.Error(), fmt.Sprintf("reward function, context %d:", last)) {
			t.Errorf("%T: error %v for context %d", policy, err, last)
		}
	}
	if err := pull(featurizes(nil, broken), 2)(); !errors.Is(err, broken) {
		t.Errorf("the featurizer's error is lost in %v", err)
	}
	if shared.Learner() == nil || contextual.Learner("b").model != contextual.learners[1].model || contextual.Learner("z") != nil || len(classes.Learner(20).Classes()) != 3 || classes.Learner(20).model != classes.arms.learners[1].model || classes.Learner(99) != nil {
		t.Error("wrong learner")
	}
	*shared.Learner(), *contextual.Learner("b") = Learner{}, Learner{}
	if shared.Learner().model == nil || contextual.Learner("b").model == nil {
		t.Error("the caller changed an agent's learner")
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

// refusing is a policy that stops with an error.
type refusing struct {
	ThompsonSampling
	err error
}

func (p refusing) Select([][][]float64, *rand.Rand, int) ([][]int, error) { return nil, p.err }

// whole is a policy of the caller's, and so has a pull in one piece.
type whole struct{ ProbabilityPolicy }

// mine is one that embeds a policy of this package, and so has its methods.
type mine struct {
	UpperConfidenceBound
	t        *testing.T
	contexts int
}

func (p mine) Select(samples [][][]float64, _ *rand.Rand, _ int) ([][]int, error) {
	if len(samples[0]) != p.contexts {
		p.t.Errorf("%d contexts in a call, want all %d", len(samples[0]), p.contexts)
	}
	picks := make([][]int, len(samples[0]))
	for i, draws := range samples[0] {
		if draws[0] != float64(i) {
			p.t.Fatalf("context %v in the place of %d", draws[0], i)
		}
		picks[i] = []int{i % len(samples)}
	}
	return picks, nil
}

func (p mine) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, _ DrawFunc, topK int) ([][]int, [][][]float64, error) {
	picks, err := p.Select(samples, rng, topK)
	chances := make([][][]float64, len(picks))
	for i := range chances {
		chances[i] = newTable(1, len(samples))
	}
	return picks, chances, err
}

// TestOwnPolicyHasTheWholePull has more draws than contexts go together for. The
// order of the random numbers tells whether a pointer's contexts take turns too.
func TestOwnPolicyHasTheWholePull(t *testing.T) {
	_, learner := findCase(t, "draws-normal-unfitted-few")
	contexts := make([][]Row, 200)
	for i := range contexts {
		contexts[i] = []Row{{Values: []float64{1, 0, 0, 2}}, {Values: []float64{0, 2, 1, 0}}}
	}
	policy := mine{UpperConfidenceBound{7, 1000}, t, len(contexts)} // its own Select has no use for the 7
	if _, err := LoadAgent[any](modelPath("agent-gamma.safetensors"), policy); err != nil {
		t.Error(err)
	}
	calls := 0
	agent := between(learner, 2, ThompsonSampling{10}).WithReward(func(_ []Row, _ []int, draws [][]float64) error {
		draws[0][0] = float64(calls)
		calls++
		return nil
	}).WithPolicy(policy)
	for _, pull := range []func() ([]int, error){
		func() ([]int, error) { return agent.Pull(contexts) },
		func() ([]int, error) { arms, _, err := agent.PullWithProbabilities(contexts); return arms, err },
	} {
		calls = 0
		arms, err := pull()
		if err != nil {
			t.Fatal(err)
		}
		for i, arm := range arms {
			if arm != i%2 {
				t.Fatalf("arm %d in context %d", arm, i)
			}
		}
	}
	seeded := func(policy Policy) string {
		arms, table, err := between(learner, 2, policy).WithRand(rand.New(rand.NewPCG(1, 2))).PullWithProbabilities(contexts)
		return fmt.Sprint(arms, table, err)
	}
	thompson, greedy := ThompsonSampling{1000}, EpsilonGreedy{0.5, 1000}
	if seeded(&thompson) != seeded(thompson) || seeded(&greedy) != seeded(greedy) || seeded(whole{greedy}) == seeded(greedy) {
		t.Error("a pointer to a policy of this package is taken for one of the caller's")
	}
}

// noDraws asks for no draws.
type noDraws struct{ ThompsonSampling }

func (noDraws) SamplesNeeded() int { return 0 }

// noMore asks for more draws, but none.
type noMore struct{ ThompsonSampling }

func (noMore) SelectWithProbabilities(_ [][][]float64, _ *rand.Rand, draw DrawFunc, _ int) ([][]int, [][][]float64, error) {
	_, err := draw(0)
	return nil, nil, err
}

// fixed is a policy with the same answer every time.
type fixed struct {
	ThompsonSampling
	picks   [][]int
	chances [][][]float64
}

func (p fixed) Select([][][]float64, *rand.Rand, int) ([][]int, error) { return p.picks, nil }
func (p fixed) SelectWithProbabilities([][][]float64, *rand.Rand, DrawFunc, int) ([][]int, [][][]float64, error) {
	return p.picks, p.chances, nil
}

// TestSettings has rewards that decide the pull, on each kind of agent.
func TestSettings(t *testing.T) {
	policy := ThompsonSampling{10}
	row := Row{Values: make([]float64, 4)}
	independent, err := LoadAgent[any](modelPath("agent-gamma.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	contextual, err := LoadContextualAgent[any](modelPath("agent-contextual-normal.safetensors"), policy)
	if err != nil {
		t.Fatal(err)
	}
	shared, err := LoadLipschitzContextualAgent(modelPath("agent-lipschitz-nig.safetensors"), policy, func(_ Row, arms []any) ([]Row, error) {
		for i := range arms {
			arms[i] = "changed"
		}
		return []Row{row, row, row}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Run("Agent", func(t *testing.T) {
		checkSettings(t, independent, func(a *Agent[any]) *chooser[Row, any] { return &a.arms.chooser }, (*Agent[any]).Pull)
	})
	t.Run("ContextualAgent", func(t *testing.T) {
		checkSettings(t, contextual, func(a *ContextualAgent[any]) *chooser[Row, any] { return &a.chooser },
			func(a *ContextualAgent[any]) ([]any, error) { return a.Pull([]Row{row}) })
	})
	t.Run("LipschitzContextualAgent", func(t *testing.T) {
		checkSettings(t, shared, func(a *LipschitzContextualAgent[Row, any]) *chooser[Row, any] { return &a.chooser },
			func(a *LipschitzContextualAgent[Row, any]) ([]any, error) { return a.Pull([]Row{row}) })
	})
}

type settable[A any] interface {
	WithPolicy(Policy) A
	WithReward(Reward[Row, any]) A
	WithRand(*rand.Rand) A
	Tokens() []any
}

func checkSettings[A settable[A]](t *testing.T, agent A, inside func(A) *chooser[Row, any], pull func(A) ([]any, error)) {
	tokens := agent.Tokens()
	calls := 0
	prefer := func(arm int) Reward[Row, any] {
		return func(context Row, arms []any, draws [][]float64) error {
			calls++
			if len(context.Values) == 0 {
				t.Errorf("given the context %v", context)
			}
			for i := range draws {
				draws[i][0] = 0
				arms[i] = "changed"
			}
			draws[arm][0] = 1
			return nil
		}
	}
	first := agent.WithReward(prefer(1))
	second := first.WithReward(prefer(0))
	for i, c := range []struct {
		agent A
		want  any
	}{{first, tokens[1]}, {second, tokens[0]}, {first, tokens[1]}} {
		if got, err := pull(c.agent); err != nil || len(got) != 1 || got[0] != c.want {
			t.Errorf("pull %d: %v, %v, want %v", i, got, err, c.want)
		}
	}
	if calls != 3 {
		t.Errorf("%d calls of the reward for 3 pulls", calls)
	}
	if got, err := pull(first.WithPolicy(fixed{picks: [][]int{{0}}})); err != nil || got[0] != tokens[0] || calls != 4 {
		t.Errorf("with another policy: %v, %v after %d rewards, want %v after 4", got, err, calls, tokens[0])
	}
	if got, err := pull(first); err != nil || got[0] != tokens[1] {
		t.Errorf("another policy was put on the agent itself: %v, %v", got, err)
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
	agent := between(learner, 2, ThompsonSampling{10})
	first := func(_ []Row, _ []int, draws [][]float64) error {
		draws[1][0] = math.Inf(-1)
		return nil
	}
	second := func(_ []Row, _ []int, draws [][]float64) error {
		draws[0][0] = math.Inf(-1)
		return nil
	}
	agent.WithRand(rand.New(rand.NewPCG(1, 2)))
	changed := agent.WithReward(first).WithRand(rand.New(rand.NewPCG(1, 2)))
	other := changed.WithReward(second)
	if a, _ := changed.Pull([][]Row{rows}); a[0] != 0 {
		t.Errorf("picked %v, which its reward rules out", a)
	}
	if a, _ := other.Pull([][]Row{rows}); a[0] != 1 {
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
		samples, err := learner.Sample(rows[:1], 1)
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
	policy := ThompsonSampling{10}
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
		{`[9007199254740993]`, as[float64](t, policy), "rounded"},
		{`[9007199254740993]`, as[any](t, policy), "rounded"},
		{`[9007199254740993]`, as[price](t, policy), "rounded"},
		{`[-9007199254740993]`, as[any](t, policy), "rounded"},
		{`[16777217]`, as[float32](t, policy), "rounded"},
		{`[16777217.0]`, as[float32](t, policy), "rounded"},
		{`[100000010.0, -100000010.0]`, as[float32](t, policy), "rounded"}, // short forms
		{`[1e+16]`, as[float32](t, policy), "rounded"},
		{`[0.30000000000000004]`, as[float32](t, policy), "rounded"},
		{`[0.10000000149011612]`, as[float32](t, policy, 0.1), ""},
		{`[16777217]`, as[ounces](t, policy), "rounded"},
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
		agent, err := ReadLipschitzContextualAgent(bytes.NewReader(text), int64(len(text)), policy, givenRows[T](nil))
		if err == nil && !slices.Equal(agent.Tokens(), want) {
			return fmt.Errorf("tokens %v, want %v", agent.Tokens(), want)
		}
		return err
	}
}

func TestWrongAgentsAreRefused(t *testing.T) {
	policy := ThompsonSampling{10}
	loaders := map[string]func(path string) error{
		"learner":    func(path string) error { _, err := LoadLearner(path); return err },
		"agent":      func(path string) error { _, err := LoadAgent[any](path, policy); return err },
		"contextual": func(path string) error { _, err := LoadContextualAgent[any](path, policy); return err },
		"lipschitz": func(path string) error {
			_, err := LoadLipschitzContextualAgent(path, policy, givenRows[any](nil))
			return err
		},
		"without a featurizer": func(path string) error {
			_, err := LoadLipschitzContextualAgent[int, any](path, policy, nil)
			return err
		},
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
		{"agent-lipschitz-nig", "without a featurizer", "no arm featurizer"},
		{"agent-contextual-normal", "agent", "has to be a ContextualAgent: the row of context 0 for arm 2 has"},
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
		"own draws":     {"serving", `"arms": [{"v": 1}, `, `"arms": [null, `, `arm "b": the Python class of the learner or arm`},
	} {
		f := takeApart(t, "agent-gamma.safetensors")
		f.replace(t, damage.part, damage.old, damage.new)
		text := f.bytes(t)
		_, err := ReadAgent[any](bytes.NewReader(text), int64(len(text)), policy)
		if err == nil || !strings.Contains(err.Error(), damage.says) {
			t.Errorf("%s: error %v, want one about %q", name, err, damage.says)
		}
	}
	// an agent without contexts makes its own rows, and the others are given theirs
	f := takeApart(t, "agent-gamma.safetensors")
	f.replace(t, "serving", `"arms": [{"v": 1}, {"v": 1}, `, `"arms": [{"v": 1}, {"v": 1, "steps": true}, `)
	text := f.bytes(t)
	_, err := ReadAgent[any](bytes.NewReader(text), int64(len(text)), policy)
	if err == nil || !strings.Contains(err.Error(), "arm a has pipeline steps") {
		t.Errorf("pipeline: error %v", err)
	}
	_, err = ReadContextualAgent[any](bytes.NewReader(text), int64(len(text)), policy)
	if err != nil {
		t.Errorf("pipeline with contexts: error %v", err)
	}
	if _, err := LoadAgent[any](modelPath("none"), policy); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("no file: error %v", err)
	}
}
