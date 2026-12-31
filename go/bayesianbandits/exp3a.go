package bayesianbandits

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

// EXP3A plays arms at random, in proportion to exp(eta * mean) mixed with a
// uniform choice.
//
// Python's ix_gamma is only for learning.
type EXP3A struct {
	gamma, eta float64
	samples    int
}

// NewEXP3A makes the policy with a gamma of 0, an eta of 1 and 100 samples.
func NewEXP3A() EXP3A { return EXP3A{gamma: 0, eta: 1, samples: 100} }

// WithGamma returns the policy with another share of the uniform choice mixed
// in, from 0 to 1.
func (p EXP3A) WithGamma(gamma float64) EXP3A {
	p.gamma = gamma
	return p
}

// WithEta returns the policy with another eta, which has to be positive. More
// favors the arms with the best means more.
func (p EXP3A) WithEta(eta float64) EXP3A {
	p.eta = eta
	return p
}

// WithSamples returns the policy with each mean over another number of draws.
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

func (p EXP3A) SamplesNeeded() int { return p.samples }

func (p EXP3A) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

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
