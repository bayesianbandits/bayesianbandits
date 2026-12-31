package bayesianbandits

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
)

// normalContexts are normalDraws for one context.
func normalContexts(arms, size int, rng *rand.Rand) [][][]float64 {
	return alone(normalDraws(arms, size, rng))
}

// normalDraws draws arms whose means fall and whose spreads grow, so that
// every policy has a real choice.
func normalDraws(arms, size int, rng *rand.Rand) [][]float64 {
	out := newTable(arms, size)
	for arm, row := range out {
		for i := range row {
			row[i] = (0.5+float64(arm))*rng.NormFloat64() - 0.4*float64(arm)
		}
	}
	return out
}

// TestPicksFollowProbabilities plays each policy many times, with requests
// sharing it, and compares how often arms were picked to what it reported.
func TestPicksFollowProbabilities(t *testing.T) {
	const workers, rounds = 4, 20_000
	policies := map[string]ProbabilityPolicy{
		"thompson":        ThompsonSampling{workers * rounds},
		"epsilon-greedy":  EpsilonGreedy{0.4, 20},
		"exp3a":           EXP3A{0.1, 1, 20},
		"exp3a-underflow": EXP3A{0, 1e5, 20},
		"ids":             InformationDirectedSampling{20},
	}
	for name, policy := range policies {
		for _, topK := range []int{0, 1, 3, 5} {
			t.Run(fmt.Sprintf("%s-top-%d", name, topK), func(t *testing.T) {
				t.Parallel()
				const arms = 5
				draw := func(rng *rand.Rand) DrawFunc {
					return func(size int) ([][][]float64, error) { return normalContexts(arms, size, rng), nil }
				}
				rng := rand.New(rand.NewPCG(1, uint64(topK)))
				samples := normalContexts(arms, policy.SamplesNeeded(), rng)
				_, tables, err := policy.SelectWithProbabilities(samples, rng, draw(rng), topK)
				if err != nil {
					t.Fatal(err)
				}
				want := tables[0]
				counts := make([][][]float64, workers)
				rng = rand.New(rand.NewPCG(3, 3))
				plain, err := policy.Select(samples, rng, topK)
				if err != nil {
					t.Fatal(err)
				}
				rng = rand.New(rand.NewPCG(3, 3))
				if picks, _, err := policy.SelectWithProbabilities(samples, rng, draw(rng), topK); !reflect.DeepEqual(picks, plain) {
					t.Errorf("Select picked %v, SelectWithProbabilities %v: %v", plain, picks, err)
				}
				var wait sync.WaitGroup
				for w := range counts {
					counts[w] = newTable(len(want), arms)
					wait.Add(1)
					go func() {
						defer wait.Done()
						rng := rand.New(rand.NewPCG(2, uint64(w)))
						samples := samples
						for i := 0; i < rounds; i++ {
							if name == "thompson" { // its chance is in the draw
								samples, _ = draw(rng)(1)
							}
							slates, err := policy.Select(samples, rng, topK)
							if err != nil || len(slates) != 1 || len(slates[0]) != len(want) {
								t.Errorf("picked %v: %v", slates, err)
								return
							}
							picks := slates[0]
							addPicks(counts[w], picks, 1)
							if slices.Sort(picks); len(slices.Compact(picks)) != len(want) {
								t.Error("an arm was picked twice")
								return
							}
						}
					}()
				}
				wait.Wait()
				for slot := range want {
					for arm, p := range want[slot] {
						got := 0.0
						for _, c := range counts {
							got += c[slot][arm] / (workers * rounds)
						}
						// both sides of Thompson's comparison are counts
						if error := math.Sqrt(2 * p * (1 - p) / (workers * rounds)); !(math.Abs(got-p) <= 5*error+1e-4) {
							t.Errorf("slot %d arm %d picked %.4f of the time, reported %.4f", slot, arm, got, p)
						}
					}
				}
			})
		}
	}
}

// TestOnePlace has slates of one arm, which are the arm that is picked alone.
func TestOnePlace(t *testing.T) {
	samples := alone([][]float64{{3, 1, 2, 0}, {2, 3, 0, 1}, {0, 2, 3, 1}, {1, 0, 1, 3}})
	for name, policy := range map[string]ProbabilityPolicy{
		"ThompsonSampling":            ThompsonSampling{10},
		"UpperConfidenceBound":        UpperConfidenceBound{0.7, 4},
		"EpsilonGreedy":               EpsilonGreedy{0.5, 4},
		"EXP3A":                       EXP3A{0.1, 1, 4},
		"InformationDirectedSampling": InformationDirectedSampling{4},
	} {
		for seed := range uint64(100) {
			one, err := policy.Select(samples, rand.New(rand.NewPCG(1, seed)), 0)
			if err != nil {
				t.Fatal(err)
			}
			slate, err := policy.Select(samples, rand.New(rand.NewPCG(1, seed)), 1)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(one, slate) {
				t.Fatalf("%s, seed %d: picked %v, and %v for a slate of one", name, seed, one, slate)
			}
		}
	}
}

// TestNoTableForPicks checks that only a caller who asks for probabilities pays
// for a table of them. InformationDirectedSampling needs its own to pick.
func TestNoTableForPicks(t *testing.T) {
	samples := [][]float64{{3}, {2}, {0}, {1}}
	for _, policy := range []decider{UpperConfidenceBound{0.7, 1}, EpsilonGreedy{0.5, 1}, EXP3A{0.1, 1, 1}} {
		_, table, err := policy.decide(samples, 2, from(nil), false)
		if table != nil || err != nil {
			t.Errorf("%T: table %v, error %v", policy, table, err)
		}
	}
}

// TestContexts gives the policies several contexts, which they have to treat as
// they do each alone.
func TestContexts(t *testing.T) {
	const arms, contexts, slots = 4, 3, 2
	rng := rand.New(rand.NewPCG(4, 4))
	table := func(size int) [][][]float64 { // arms × contexts × draws
		out := make([][][]float64, arms)
		for arm := range out {
			out[arm] = normalDraws(contexts, size, rng)
			if arm < contexts { // each context has a best arm of its own
				for i := range out[arm][arm] {
					out[arm][arm][i] += 3
				}
			}
		}
		return out
	}
	of := func(draws [][][]float64, i int) [][][]float64 { // context i of them
		out := make([][][]float64, arms)
		for arm := range out {
			out[arm] = draws[arm][i : i+1]
		}
		return out
	}
	for name, policy := range map[string]ProbabilityPolicy{
		"ThompsonSampling":            ThompsonSampling{50},
		"UpperConfidenceBound":        UpperConfidenceBound{0.7, 9},
		"EpsilonGreedy":               EpsilonGreedy{0.5, 9},
		"EXP3A":                       EXP3A{0.1, 1, 9},
		"InformationDirectedSampling": InformationDirectedSampling{9},
	} {
		samples, more := table(policy.SamplesNeeded()), table(50)
		draw := func(draws [][][]float64) DrawFunc {
			return func(size int) ([][][]float64, error) { return draws, nil }
		}
		seeded := func() *rand.Rand { return rand.New(rand.NewPCG(5, 5)) }
		picks, chances, err := policy.SelectWithProbabilities(samples, seeded(), draw(more), slots)
		if err != nil {
			t.Fatal(err)
		}
		plain, err := policy.Select(samples, seeded(), slots)
		if err != nil || !reflect.DeepEqual(plain, picks) {
			t.Errorf("%s: Select picked %v, SelectWithProbabilities %v: %v", name, plain, picks, err)
		}
		turns := seeded()
		for i := range contexts {
			slate, table, err := policy.SelectWithProbabilities(of(samples, i), turns, draw(of(more, i)), slots)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(slate[0], picks[i]) || !reflect.DeepEqual(table[0], chances[i]) {
				t.Errorf("%s: context %d alone got %v %v, and with the others %v %v", name, i, slate[0], table[0], picks[i], chances[i])
			}
		}
		if slices.Equal(chances[0][0], chances[1][0]) {
			t.Errorf("%s: two contexts have the same probabilities %v", name, chances[0][0])
		}
	}
}

// TestRandomSlates counts whole slates: TestPicksFollowProbabilities would miss
// slots that are each right but depend on each other wrongly.
func TestRandomSlates(t *testing.T) {
	rng := random{rand.New(rand.NewPCG(1, 1))}
	weights := []float64{0.5, 0.3, 0.2, 0}
	const rounds = 100_000
	chosen, drawn := map[[2]int]float64{}, map[[2]int]float64{}
	for i := 0; i < rounds; i++ {
		chosen[[2]int(rng.choose(4, 2))] += 1. / rounds
		drawn[[2]int(rng.weighted(weights, 2))] += 1. / rounds
	}
	for i, w := range weights {
		for j, v := range weights {
			even, weighted := 1./12, w*v/(1-w)
			if i == j {
				even, weighted = 0, 0
			}
			if got := chosen[[2]int{i, j}]; !(math.Abs(got-even) <= 0.005) {
				t.Errorf("chose %d then %d %.4f of the time, want %.4f", i, j, got, even)
			}
			if got := drawn[[2]int{i, j}]; !(math.Abs(got-weighted) <= 0.0075) {
				t.Errorf("drew %d then %d %.4f of the time, want %.4f", i, j, got, weighted)
			}
		}
	}
	// what is left after the first pick can be the smallest number there is
	tiny := []float64{0, math.SmallestNonzeroFloat64, 1, math.SmallestNonzeroFloat64, 0}
	for i := 0; i < 1000; i++ {
		if got := rng.weighted(tiny, 3); got[0] != 2 || got[1]+got[2] != 4 || got[1] == got[2] {
			t.Fatalf("drew %v from %v", got, tiny)
		}
	}
	if got := pickByWeight([]float64{0, 1}, 0); got != 1 {
		t.Errorf("picked %d, which has no weight", got)
	}
}

func TestThompsonSamplingDrawsInBatches(t *testing.T) {
	const draws = drawCells + 2 // the last batch is a short one
	policy := ThompsonSampling{draws}
	asked := 0
	samples := [][][]float64{{{1}, {1}, {1}}, {{0}, {0}, {0}}}
	_, probabilities, err := policy.SelectWithProbabilities(samples, nil, func(size int) ([][][]float64, error) {
		asked += size
		if 6*size > drawCells {
			t.Errorf("asked for %d draws at once", size)
		}
		return [][][]float64{newTable(3, size), newTable(3, size)}, nil
	}, 0)
	if err != nil || asked != draws || probabilities[2][0][0] != 1 {
		t.Errorf("asked for %d draws, probabilities %v, error %v", asked, probabilities, err)
	}
}

// TestThompsonSamplingDrawsForManyContexts has more scores in one draw than a
// batch should hold.
func TestThompsonSamplingDrawsForManyContexts(t *testing.T) {
	const contexts, draws = drawCells/2 + 1, fewestDraws + 1
	var asked []int
	_, _, err := ThompsonSampling{draws}.SelectWithProbabilities([][][]float64{newTable(contexts, 1), newTable(contexts, 1)}, nil, func(size int) ([][][]float64, error) {
		if asked = append(asked, size); size < 1 {
			return nil, errors.New("asked for none")
		}
		return [][][]float64{newTable(contexts, size), newTable(contexts, size)}, nil
	}, 0)
	if err != nil || !slices.Equal(asked, []int{fewestDraws, 1}) {
		t.Errorf("asked for %v draws, error %v", asked, err)
	}
}

// TestFastPaths compares the policies' shortcuts with sorting every row and
// ranking every draw, mostly on so few different scores that many
// are tied.
func TestFastPaths(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 9))
	for i := range 6000 {
		arms, size := 1+rng.IntN(30), 1+rng.IntN(30)
		scores := 3 + i%4*3
		if i%50 == 0 {
			size, scores = 1000+rng.IntN(500), 1000
		}
		ties := newTable(arms, size)
		for _, row := range ties {
			for j := range row {
				row[j] = float64(rng.IntN(scores))
			}
		}
		topK := rng.IntN(5)
		slots := max(1, min(topK, arms))

		alpha := []float64{0, 0.5, 0.68, 1}[rng.IntN(4)]
		quantiles := make([]float64, arms)
		for arm, row := range ties {
			row = slices.Clone(row)
			slices.Sort(row)
			at := float64(alpha * float64(size-1))
			low, high := row[int(at)], row[int(math.Ceil(at))]
			quantiles[arm] = low + (high-low)*(at-math.Floor(at))
		}
		picks, err := UpperConfidenceBound{alpha, size}.Select(alone(ties), nil, topK)
		if want := rank(quantiles, slots); err != nil || !slices.Equal(picks[0], want) {
			t.Fatalf("quantile %v of %v: picked %v, want %v, error %v", alpha, ties, picks, want, err)
		}

		first := newTable(arms, 1)
		wins := newTable(slots, arms)
		addPicks(wins, rankDraw(first, 0, slots), 1)
		for draw := range size {
			addPicks(wins, rankDraw(ties, draw, slots), 1)
		}
		_, got, err := ThompsonSampling{size}.SelectWithProbabilities(alone(first), nil, func(int) ([][][]float64, error) { return alone(ties), nil }, topK)
		if err != nil {
			t.Fatal(err)
		}
		for slot := range wins {
			if scale(wins[slot], 1/float64(size+1)); !near(got[0][slot], wins[slot]) {
				t.Fatalf("draws %v: slot %d probabilities %v, want %v", ties, slot, got[0][slot], wins[slot])
			}
		}
	}
}

// TestQuantile checks partitioning against sorting, with ties, NaN and
// infinities.
func TestQuantile(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	odd := []float64{math.NaN(), math.Inf(1), math.Inf(-1), 0, 1, 2}
	for i := 0; i < 20_000; i++ {
		x := make([]float64, 1+rng.IntN(40)+300*(i%100/99))
		for j := range x {
			if x[j] = rng.NormFloat64(); i%2 == 0 {
				x[j] = odd[rng.IntN(len(odd))]
			}
		}
		k := rng.IntN(len(x))
		sorted := slices.Clone(x)
		slices.SortFunc(sorted, func(a, b float64) int {
			if below(a, b) {
				return -1
			} else if below(b, a) {
				return 1
			}
			return 0
		})
		if partition(x, k); x[k] != sorted[k] && !math.IsNaN(sorted[k]) {
			t.Fatalf("got %v in place %d, want %v", x[k], k, sorted[k])
		}
		for j, v := range x {
			if j < k && below(x[k], v) || j > k && below(v, x[k]) {
				t.Fatalf("%v is on the wrong side of place %d: %v", v, k, x)
			}
		}
	}
}

func TestQuantileOfInfiniteDraws(t *testing.T) {
	if got := quantile([]float64{math.Inf(1), 1}, 0.5); !math.IsNaN(got) {
		t.Errorf("halfway from 1 to infinity is %v, and numpy says NaN", got)
	}
}

// TestNilIsGosOwnRandomness gives every policy nil for its random numbers.
func TestNilIsGosOwnRandomness(t *testing.T) {
	samples := normalContexts(6, 20, rand.New(rand.NewPCG(1, 1)))
	for _, policy := range []ProbabilityPolicy{
		ThompsonSampling{10}, UpperConfidenceBound{0.7, 20}, EpsilonGreedy{0.9, 20},
		EXP3A{0.5, 1, 20}, InformationDirectedSampling{20},
	} {
		draw := func(n int) ([][][]float64, error) { return normalContexts(6, n, rand.New(rand.NewPCG(2, 2))), nil }
		for range 50 {
			if _, err := policy.Select(samples, nil, 2); err != nil {
				t.Error(err)
			}
			if _, _, err := policy.SelectWithProbabilities(samples, nil, draw, 2); err != nil {
				t.Error(err)
			}
		}
	}
}

// TestDefaults compares the settings with Python's, and with each one changed.
func TestDefaults(t *testing.T) {
	for _, c := range []struct{ got, want Policy }{
		{NewThompsonSampling(), ThompsonSampling{10_000}},
		{NewThompsonSampling().WithPropensitySamples(3), ThompsonSampling{3}},
		{NewUpperConfidenceBound(), UpperConfidenceBound{0.68, 1000}},
		{NewUpperConfidenceBound().WithAlpha(0), UpperConfidenceBound{0, 1000}},
		{NewUpperConfidenceBound().WithSamples(3), UpperConfidenceBound{0.68, 3}},
		{NewEpsilonGreedy(), EpsilonGreedy{0.1, 1000}},
		{NewEpsilonGreedy().WithEpsilon(0), EpsilonGreedy{0, 1000}},
		{NewEpsilonGreedy().WithSamples(3), EpsilonGreedy{0.1, 3}},
		{NewEXP3A(), EXP3A{0, 1, 100}},
		{NewEXP3A().WithGamma(0.5), EXP3A{0.5, 1, 100}},
		{NewEXP3A().WithEta(2), EXP3A{0, 2, 100}},
		{NewEXP3A().WithSamples(3), EXP3A{0, 1, 3}},
		{NewInformationDirectedSampling(), InformationDirectedSampling{1000}},
		{NewInformationDirectedSampling().WithSamples(3), InformationDirectedSampling{3}},
	} {
		if c.got != c.want {
			t.Errorf("got %#v, want %#v", c.got, c.want)
		}
	}
}

func TestBadInput(t *testing.T) {
	nan := math.NaN()
	for says, policy := range map[string]ProbabilityPolicy{
		"ThompsonSampling: propensity samples must be positive, got 0 (NewThompsonSampling has a default)":             ThompsonSampling{},
		"UpperConfidenceBound: alpha must be in [0, 1], got 1.5":                                                       UpperConfidenceBound{1.5, 10},
		"UpperConfidenceBound: alpha must be in [0, 1], got NaN":                                                       UpperConfidenceBound{nan, 10},
		"UpperConfidenceBound: samples must be positive, got 0 (NewUpperConfidenceBound has a default)":                UpperConfidenceBound{},
		"EpsilonGreedy: epsilon must be in [0, 1], got -0.1":                                                           EpsilonGreedy{-0.1, 10},
		"EpsilonGreedy: epsilon must be in [0, 1], got NaN":                                                            EpsilonGreedy{nan, 10},
		"EpsilonGreedy: samples must be positive, got 0 (NewEpsilonGreedy has a default)":                              EpsilonGreedy{},
		"EXP3A: gamma must be in [0, 1], got 2":                                                                        EXP3A{2, 1, 10},
		"EXP3A: eta must be positive and finite, got 0":                                                                EXP3A{0, 0, 10},
		"EXP3A: eta must be positive and finite, got -1":                                                               EXP3A{0, -1, 10},
		"EXP3A: eta must be positive and finite, got +Inf":                                                             EXP3A{0, math.Inf(1), 10},
		"EXP3A: eta must be positive and finite, got NaN":                                                              EXP3A{0, nan, 10},
		"EXP3A: samples must be positive, got 0 (NewEXP3A has a default)":                                              EXP3A{},
		"InformationDirectedSampling: samples must be positive, got 0 (NewInformationDirectedSampling has a default)":  InformationDirectedSampling{},
		"InformationDirectedSampling: samples must be positive, got -2 (NewInformationDirectedSampling has a default)": InformationDirectedSampling{-2},
	} {
		draw := func(n int) ([][][]float64, error) { return alone(newTable(2, n)), nil }
		if _, _, err := policy.SelectWithProbabilities(alone([][]float64{{1}, {2}}), nil, draw, 0); err == nil || err.Error() != "bayesianbandits: "+says {
			t.Errorf("%#v: error %v, want %q", policy, err, says)
		}
		if _, err := policy.Select(alone([][]float64{{1}, {2}}), nil, 0); err == nil || err.Error() != "bayesianbandits: "+says {
			t.Errorf("%#v: error %v without probabilities, want %q", policy, err, says)
		}
		if _, err := LoadAgent[any](modelPath("agent-gamma.safetensors"), policy); err == nil || !strings.HasSuffix(err.Error(), ".safetensors: "+says) {
			t.Errorf("%#v: error %v when loading an agent, want %q", policy, err, says)
		}
	}

	rng := rand.New(rand.NewPCG(1, 1))
	thompson := ThompsonSampling{10}
	exp3a := EXP3A{0, 1, 2}
	two := alone([][]float64{{1}, {2}})
	for name, c := range map[string]struct {
		policy  ProbabilityPolicy
		samples [][][]float64
		topK    int
		draw    DrawFunc
		says    string
	}{
		"no arms":              {exp3a, nil, 0, nil, "no draws"},
		"no contexts":          {exp3a, [][][]float64{{}, {}}, 0, nil, "no draws"},
		"no draws":             {exp3a, alone([][]float64{{}, {}}), 0, nil, "no draws"},
		"uneven draws":         {exp3a, alone([][]float64{{1, 2}, {1}}), 0, nil, "arm 1 has 1 draws, arm 0 has 2"},
		"later arm longer":     {exp3a, alone([][]float64{{1}, {1, 2}}), 0, nil, "arm 1 has 2 draws, arm 0 has 1"},
		"later context uneven": {exp3a, [][][]float64{{{1, 2}, {1, 2}}, {{1, 2}, {1}}}, 0, nil, "arm 1 has 1 draws, arm 0 has 2"},
		"new draws uneven later": {thompson, [][][]float64{{{1}, {1}}, {{2}, {2}}}, 0, func(n int) ([][][]float64, error) {
			return [][][]float64{newTable(2, n), {make([]float64, n), {1}}}, nil
		}, "arm 1 has 1 draws"},
		"uneven contexts":  {exp3a, [][][]float64{{{1}}, {{1}, {2}}}, 0, nil, "arm 1 has draws for 2 contexts, arm 0 for 1"},
		"negative topK":    {exp3a, alone([][]float64{{1, 2}}), -1, nil, "topK must be"},
		"no draw":          {thompson, two, 0, nil, "needs draw"},
		"too few draws":    {thompson, two, 0, func(int) ([][][]float64, error) { return alone(newTable(2, 1)), nil }, "for 10 draws, got 1"},
		"too few arms":     {thompson, two, 0, func(n int) ([][][]float64, error) { return alone(newTable(1, n)), nil }, "2 arms in 1 contexts"},
		"too few contexts": {thompson, [][][]float64{{{1}, {1}}, {{2}, {2}}}, 0, func(n int) ([][][]float64, error) { return alone(newTable(2, n)), nil }, "2 arms in 2 contexts"},
		"uneven new draws": {thompson, two, 0, func(n int) ([][][]float64, error) { return [][][]float64{newTable(1, n), newTable(1, 1)}, nil }, "arm 1 has 1 draws"},
		"failed draw":      {thompson, two, 0, func(int) ([][][]float64, error) { return nil, fmt.Errorf("failed") }, "failed"},
	} {
		if _, _, err := c.policy.SelectWithProbabilities(c.samples, rng, c.draw, c.topK); err == nil || !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s: error %v, want one about %q", name, err, c.says)
		}
	}
}

func BenchmarkPolicies(b *testing.B) {
	policies := []struct {
		name   string
		policy ProbabilityPolicy
	}{
		{"thompson", ThompsonSampling{10_000}},
		{"ucb", UpperConfidenceBound{0.68, 1000}},
		{"epsilon-greedy", EpsilonGreedy{0.1, 1000}},
		{"exp3a", EXP3A{0, 1, 100}},
		{"ids", InformationDirectedSampling{1000}},
	}
	for _, arms := range []int{10, 100} {
		for _, p := range policies {
			rng := rand.New(rand.NewPCG(1, 1))
			samples := newTable(arms, p.policy.SamplesNeeded())
			more := newTable(arms, drawCells/arms)
			for arm := range samples {
				mean := rng.NormFloat64() / 2
				for _, row := range [][]float64{samples[arm], more[arm]} {
					for i := range row {
						row[i] = mean + rng.NormFloat64()
					}
				}
			}
			batch, contexts := alone(newTable(arms, 0)), alone(samples)
			draw := func(size int) ([][][]float64, error) {
				for arm := range batch {
					batch[arm][0] = more[arm][:size]
				}
				return batch, nil
			}
			for _, topK := range []int{0, 5} {
				name := fmt.Sprintf("%s/arms=%d/top=%d", p.name, arms, topK)
				b.Run(name+"/select", func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						p.policy.Select(contexts, rng, topK)
					}
				})
				b.Run(name+"/probabilities", func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						p.policy.SelectWithProbabilities(contexts, rng, draw, topK)
					}
				})
			}
		}
	}
}
