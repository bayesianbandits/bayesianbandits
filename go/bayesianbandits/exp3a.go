package bayesianbandits

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

// EXP3A samples arms at random, giving more weight to arms with higher mean
// rewards.
//
// Suppose we're setting prices and a competitor changes their prices in
// response to ours. EXP3A is useful in adversarial settings like this one, or
// more generally when rewards change faster than our learners can keep up.
//
// By default, an arm with mean reward r gets a weight proportional to
// exp(eta * r). You can mix in a uniform distribution with [EXP3A.WithGamma].
// If you've used EXP3A in Python, ix_gamma only affects learning, so you
// won't need it here.
//
// See [NewEXP3A] for the defaults and [Policies] for a comparison with the
// other policies.
//
// [Policies]: https://bayesianbandits.readthedocs.io/en/latest/math/policies.html
type EXP3A struct {
	gamma, eta float64
	samples    int
}

// NewEXP3A returns an [EXP3A] policy with gamma set to 0, eta set to 1 and
// 100 draws per arm.
func NewEXP3A() EXP3A { return EXP3A{gamma: 0, eta: 1, samples: 100} }

// WithGamma returns a copy of the policy that distributes a fraction gamma of
// the total weight evenly among the arms.
//
// If we pull one arm at a time, setting gamma to 0.2 has the same effect
// as picking uniformly at random one time in five and using the original
// weights otherwise. For a slate, we sample without replacement using the
// combined weights. Valid values of gamma range from 0 to 1, inclusive.
func (p EXP3A) WithGamma(gamma float64) EXP3A {
	p.gamma = gamma
	return p
}

// WithEta returns a copy of the policy with eta set to the given positive,
// finite value.
//
// Larger values favor arms with higher mean rewards. For example, if you're
// using an eta of 1 with rewards between 0 and 1, you'd need an eta of 0.01
// to get the same probabilities after rescaling the rewards to range from 0
// to 100.
func (p EXP3A) WithEta(eta float64) EXP3A {
	p.eta = eta
	return p
}

// WithSamples returns a copy of the policy with the given number of draws per
// arm. Averaging fewer draws speeds up a pull but gives you a less precise
// estimate of the mean reward.
func (p EXP3A) WithSamples(samples int) EXP3A {
	p.samples = samples
	return p
}

func (p EXP3A) check() error {
	if !(p.gamma >= 0 && p.gamma <= 1) {
		return fmt.Errorf("EXP3A: gamma must be in [0, 1], got %v", p.gamma)
	}
	if err := checkCount("EXP3A", "samples", p.samples); err != nil {
		return err
	}
	if !(p.eta > 0) || math.IsInf(p.eta, 1) {
		return fmt.Errorf("EXP3A: eta must be positive and finite, got %v", p.eta)
	}
	return nil
}

// SamplesNeeded tells the agent how many draws to average per arm for each
// context.
func (p EXP3A) SamplesNeeded() int { return p.samples }

// Select returns the indices of the arms sampled without replacement, in the
// order they were drawn. See [Policy] for how to index samples.
func (p EXP3A) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

// SelectWithProbabilities returns the arm indices and the probability of each
// arm occupying each position. See [ProbabilityPolicy] for how to index the
// result.
func (p EXP3A) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, _ DrawFunc, topK int) ([][]int, [][][]float64, error) {
	return decideEach(p, samples, topK, from(rng), true)
}

func (p EXP3A) decide(samples [][]float64, topK int, rng decisions, probabilities bool) ([]int, [][]float64, error) {
	slots, err := checkSamples(samples, topK)
	if err != nil {
		return nil, nil, err
	}
	weights := means(samples)
	best := math.Inf(-1)
	for arm, mean := range weights {
		if math.IsNaN(mean) {
			weights[arm] = math.Inf(-1)
		}
		best = max(best, weights[arm])
	}
	total := 0.0
	for arm, mean := range weights {
		gap := 0.0
		if mean != best { // the best can be infinite, and Inf - Inf is NaN
			gap = mean - best
		}
		weights[arm] = math.Exp(p.eta * gap)
		total += weights[arm]
	}
	for arm := range weights {
		weights[arm] = weights[arm]*(1-p.gamma)/total + p.gamma/float64(len(weights))
	}
	var picks []int
	if topK == 0 {
		picks = []int{pickByWeight(weights, rng.uniform())}
	} else {
		picks = drawSlate(weights, slots, rng)
	}
	if !probabilities {
		return picks, nil, nil
	}
	return picks, slotProbabilities(weights, slots), nil
}

// drawSlate draws k arms without replacement. When weights have underflowed to
// zero and fewer than k are left, those arms all play, with the rest picked
// evenly, in random order.
func drawSlate(weights []float64, k int, rng decisions) []int {
	var positive, zero []int
	for arm, w := range weights {
		if w > 0 {
			positive = append(positive, arm)
		} else {
			zero = append(zero, arm)
		}
	}
	if len(positive) >= k {
		return rng.weighted(weights, k)
	}
	for _, i := range rng.choose(len(zero), k-len(positive)) {
		positive = append(positive, zero[i])
	}
	slate := make([]int, k)
	for slot, i := range rng.choose(k, k) {
		slate[slot] = positive[i]
	}
	return slate
}

// slotProbabilities is each arm's probability of each slot of drawSlate.
//
// Drawing without replacement is a race: arm a finishes at an exponential time
// with rate weights[a], and slots fill in finishing order. Arm a takes slot m
// when it finishes with exactly m others ahead, so its probability is the
// integral over a's finishing time of that chance, by the trapezoid rule in
// log time. ahead[a][m] and behind[a][m] are the chances that m of the arms
// before a, and from a on, have finished.
func slotProbabilities(weights []float64, k int) [][]float64 {
	arms := len(weights)
	out := newTable(k, arms)
	copy(out[0], weights)
	if k == 1 {
		return out
	}
	positive := 0
	for _, w := range weights {
		if w > 0 {
			positive++
		}
	}
	if positive < k {
		for _, slot := range out {
			for arm, w := range weights {
				slot[arm] = 1 / float64(k)
				if w == 0 {
					slot[arm] *= float64(k-positive) / float64(arms-positive)
				}
			}
		}
		return out
	}

	// from before anything finishes until the k-th likeliest surely has
	sorted := slices.Clone(weights)
	slices.Sort(sorted)
	start, end := math.Log(1e-6), math.Log(40)-logOf(sorted[arms-k])
	// slot k's curve is about 1/sqrt(k) wide in log time
	logStep := 1 / math.Sqrt(float64(max(k, 16)))
	points := int(math.Ceil((end-start)/logStep)) + 1
	step := (end - start) / float64(points-1)

	ahead, behind := newTable(arms+1, k), newTable(arms+1, k)
	ahead[0][0], behind[arms][0] = 1, 1
	density, waiting, finished := make([]float64, arms), make([]float64, arms), make([]float64, arms)
	for point := 0; point < points; point++ {
		logTime := start + float64(point)*step
		scale := step
		if point == 0 || point == points-1 {
			scale /= 2
		}
		// half the time, twice: a tiny k-th weight takes it past the largest float
		half := math.Exp(logTime / 2)
		for arm, w := range weights {
			rate := min(w*half*half, 700) // capped where the arm surely finished
			if rate < 0.5 {               // take the small one from 1, to lose no digits
				finished[arm] = -math.Expm1(-rate)
				waiting[arm] = 1 - finished[arm]
			} else {
				waiting[arm] = math.Exp(-rate)
				finished[arm] = 1 - waiting[arm]
			}
			density[arm] = rate * waiting[arm] * scale
		}
		for arm := 0; arm < arms; arm++ {
			finish(ahead[arm+1], ahead[arm], waiting[arm], finished[arm])
		}
		for arm := arms - 1; arm >= 0; arm-- {
			finish(behind[arm], behind[arm+1], waiting[arm], finished[arm])
		}
		for arm, d := range density {
			before, after := ahead[arm], behind[arm+1]
			for m := 1; m < k; m++ {
				both := 0.0
				for i, p := range before[:m+1] {
					both += p * after[m-i]
				}
				out[m][arm] += d * both
			}
		}
	}
	return out
}

// logOf is math.Log, which is wrong on amd64 for numbers below 2e-308.
func logOf(x float64) float64 {
	fraction, exponent := math.Frexp(x)
	return math.Log(fraction) + float64(exponent)*math.Ln2
}

// finish adds one arm to the counts, given its chances of still running and of
// having finished.
func finish(next, counts []float64, waiting, finished float64) {
	fewer := 0.0
	for m, chance := range counts {
		next[m] = chance*waiting + fewer*finished
		fewer = chance
	}
}
