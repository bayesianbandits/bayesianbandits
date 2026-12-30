package bayesianbandits

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
)

func must[T Policy](policy T, err error) Policy {
	if err != nil {
		panic(err)
	}
	return policy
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
	policies := map[string]Policy{
		"thompson":        must(NewThompsonSampling(workers * rounds)),
		"epsilon-greedy":  must(NewEpsilonGreedy(0.4, 20)),
		"exp3a":           must(NewEXP3A(0.1, 1, 20)),
		"exp3a-underflow": must(NewEXP3A(0, 1e5, 20)),
		"ids":             must(NewInformationDirectedSampling(20)),
	}
	for name, policy := range policies {
		for _, topK := range []int{0, 1, 3, 5} {
			t.Run(fmt.Sprintf("%s-top-%d", name, topK), func(t *testing.T) {
				t.Parallel()
				const arms = 5
				draw := func(rng *rand.Rand) DrawFunc {
					return func(size int) ([][]float64, error) { return normalDraws(arms, size, rng), nil }
				}
				rng := rand.New(rand.NewPCG(1, uint64(topK)))
				samples := normalDraws(arms, policy.SamplesNeeded(), rng)
				_, want, err := policy.SelectWithProbabilities(samples, topK, rng, draw(rng))
				if err != nil {
					t.Fatal(err)
				}
				counts := make([][][]float64, workers)
				rng = rand.New(rand.NewPCG(3, 3))
				plain, err := policy.Select(samples, topK, rng)
				if err != nil {
					t.Fatal(err)
				}
				rng = rand.New(rand.NewPCG(3, 3))
				if picks, _, err := policy.SelectWithProbabilities(samples, topK, rng, draw(rng)); !slices.Equal(picks, plain) {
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
							picks, err := policy.Select(samples, topK, rng)
							if err != nil || len(picks) != len(want) {
								t.Errorf("picked %v: %v", picks, err)
								return
							}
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
						if error := math.Sqrt(2 * p * (1 - p) / (workers * rounds)); math.Abs(got-p) > 5*error+1e-4 {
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
	samples := [][]float64{{3, 1, 2, 0}, {2, 3, 0, 1}, {0, 2, 3, 1}, {1, 0, 1, 3}}
	for name, policy := range map[string]Policy{
		"ThompsonSampling":            &ThompsonSampling{10},
		"UpperConfidenceBound":        &UpperConfidenceBound{0.7, 4},
		"EpsilonGreedy":               &EpsilonGreedy{0.5, 4},
		"EXP3A":                       &EXP3A{0.1, 1, 4},
		"InformationDirectedSampling": &InformationDirectedSampling{4},
	} {
		for seed := range uint64(100) {
			alone, err := policy.Select(samples, 0, rand.New(rand.NewPCG(1, seed)))
			if err != nil {
				t.Fatal(err)
			}
			slate, err := policy.Select(samples, 1, rand.New(rand.NewPCG(1, seed)))
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(alone, slate) {
				t.Fatalf("%s, seed %d: picked %v, and %v for a slate of one", name, seed, alone, slate)
			}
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
			if got := chosen[[2]int{i, j}]; math.Abs(got-even) > 0.005 {
				t.Errorf("chose %d then %d %.4f of the time, want %.4f", i, j, got, even)
			}
			if got := drawn[[2]int{i, j}]; math.Abs(got-weighted) > 0.0075 {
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
	const draws = propensityCells + 2 // the last batch is a short one
	policy := must(NewThompsonSampling(draws))
	asked := 0
	_, probabilities, err := policy.SelectWithProbabilities([][]float64{{1}, {0}}, 0, nil, func(size int) ([][]float64, error) {
		asked += size
		if 2*size > propensityCells {
			t.Errorf("asked for %d draws at once", size)
		}
		return newTable(2, size), nil
	})
	if err != nil || asked != draws || probabilities[0][0] != 1 {
		t.Errorf("asked for %d draws, probabilities %v, error %v", asked, probabilities, err)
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
		picks, err := must(NewUpperConfidenceBound(alpha, size)).Select(ties, topK, nil)
		if want := rank(quantiles, slots); err != nil || !slices.Equal(picks, want) {
			t.Fatalf("quantile %v of %v: picked %v, want %v, error %v", alpha, ties, picks, want, err)
		}

		first := newTable(arms, 1)
		wins := newTable(slots, arms)
		addPicks(wins, rankDraw(first, 0, slots), 1)
		for draw := range size {
			addPicks(wins, rankDraw(ties, draw, slots), 1)
		}
		_, got, err := must(NewThompsonSampling(size)).SelectWithProbabilities(first, topK, nil, func(int) ([][]float64, error) { return ties, nil })
		if err != nil {
			t.Fatal(err)
		}
		for slot := range wins {
			if scale(wins[slot], 1/float64(size+1)); !near(got[slot], wins[slot]) {
				t.Fatalf("draws %v: slot %d probabilities %v, want %v", ties, slot, got[slot], wins[slot])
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
	samples := normalDraws(6, 20, rand.New(rand.NewPCG(1, 1)))
	for _, policy := range []Policy{
		must(NewThompsonSampling(10)), must(NewUpperConfidenceBound(0.7, 20)), must(NewEpsilonGreedy(0.9, 20)),
		must(NewEXP3A(0.5, 1, 20)), must(NewInformationDirectedSampling(20)),
	} {
		draw := func(n int) ([][]float64, error) { return normalDraws(6, n, rand.New(rand.NewPCG(2, 2))), nil }
		for range 50 {
			if _, err := policy.Select(samples, 2, nil); err != nil {
				t.Error(err)
			}
			if _, _, err := policy.SelectWithProbabilities(samples, 2, nil, draw); err != nil {
				t.Error(err)
			}
		}
	}
}

func TestBadInput(t *testing.T) {
	nan := math.NaN()
	for name, make := range map[string]func() error{
		"propensity samples": func() error { _, err := NewThompsonSampling(0); return err },
		"alpha":              func() error { _, err := NewUpperConfidenceBound(1.5, 10); return err },
		"alpha NaN":          func() error { _, err := NewUpperConfidenceBound(nan, 10); return err },
		"epsilon":            func() error { _, err := NewEpsilonGreedy(-0.1, 10); return err },
		"gamma":              func() error { _, err := NewEXP3A(2, 1, 10); return err },
		"eta":                func() error { _, err := NewEXP3A(0, 0, 10); return err },
		"eta infinite":       func() error { _, err := NewEXP3A(0, math.Inf(1), 10); return err },
		"eta NaN":            func() error { _, err := NewEXP3A(0, nan, 10); return err },
		"samples":            func() error { _, err := NewInformationDirectedSampling(0); return err },
	} {
		if make() == nil {
			t.Errorf("%s: no error", name)
		}
	}

	rng := rand.New(rand.NewPCG(1, 1))
	thompson := must(NewThompsonSampling(10))
	exp3a := must(NewEXP3A(0, 1, 2))
	for name, c := range map[string]struct {
		policy  Policy
		samples [][]float64
		topK    int
		draw    DrawFunc
	}{
		"no arms":       {exp3a, nil, 0, nil},
		"no draws":      {exp3a, [][]float64{{}, {}}, 0, nil},
		"uneven draws":  {exp3a, [][]float64{{1, 2}, {1}}, 0, nil},
		"negative topK": {exp3a, [][]float64{{1, 2}}, -1, nil},
		"no draw":       {thompson, [][]float64{{1}, {2}}, 0, nil},
		"too few draws": {thompson, [][]float64{{1}, {2}}, 0, func(int) ([][]float64, error) { return newTable(2, 1), nil }},
		"too few arms":  {thompson, [][]float64{{1}, {2}}, 0, func(n int) ([][]float64, error) { return newTable(1, n), nil }},
		"count of zero": {&ThompsonSampling{}, [][]float64{{1}, {2}}, 0, func(n int) ([][]float64, error) { return newTable(2, n), nil }},
		"failed draw":   {thompson, [][]float64{{1}, {2}}, 0, func(int) ([][]float64, error) { return nil, fmt.Errorf("failed") }},
	} {
		if _, _, err := c.policy.SelectWithProbabilities(c.samples, c.topK, rng, c.draw); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func BenchmarkPolicies(b *testing.B) {
	policies := []struct {
		name   string
		policy Policy
	}{
		{"thompson", must(NewThompsonSampling(10_000))},
		{"ucb", must(NewUpperConfidenceBound(0.68, 1000))},
		{"epsilon-greedy", must(NewEpsilonGreedy(0.1, 1000))},
		{"exp3a", must(NewEXP3A(0, 1, 100))},
		{"ids", must(NewInformationDirectedSampling(1000))},
	}
	for _, arms := range []int{10, 100} {
		for _, p := range policies {
			rng := rand.New(rand.NewPCG(1, 1))
			samples := newTable(arms, p.policy.SamplesNeeded())
			more := newTable(arms, propensityCells/arms)
			for arm := range samples {
				mean := rng.NormFloat64() / 2
				for _, row := range [][]float64{samples[arm], more[arm]} {
					for i := range row {
						row[i] = mean + rng.NormFloat64()
					}
				}
			}
			batch := make([][]float64, arms)
			draw := func(size int) ([][]float64, error) {
				for arm := range batch {
					batch[arm] = more[arm][:size]
				}
				return batch, nil
			}
			for _, topK := range []int{0, 5} {
				name := fmt.Sprintf("%s/arms=%d/top=%d", p.name, arms, topK)
				b.Run(name+"/select", func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						p.policy.Select(samples, topK, rng)
					}
				})
				b.Run(name+"/probabilities", func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						p.policy.SelectWithProbabilities(samples, topK, rng, draw)
					}
				})
			}
		}
	}
}
