package bayesianbandits

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
)

// EXP3A plays arms at random, in proportion to exp(eta * mean) mixed with a
// uniform choice.
type EXP3A struct {
	gamma, eta float64
	samples    int
}

// NewEXP3A makes the policy: gamma mixes in the uniform distribution (Python's
// default is 0), eta sharpens the weights (1), and samples is the draws each
// mean is over (100). Python's ix_gamma is only for learning.
func NewEXP3A(gamma, eta float64, samples int) (*EXP3A, error) {
	if !(gamma >= 0 && gamma <= 1) {
		return nil, fmt.Errorf("bayesianbandits: gamma must be in [0, 1], got %v", gamma)
	}
	if !(eta > 0) || math.IsInf(eta, 1) {
		return nil, fmt.Errorf("bayesianbandits: eta must be positive and finite, got %v", eta)
	}
	if err := checkCount(samples); err != nil {
		return nil, err
	}
	return &EXP3A{gamma, eta, samples}, nil
}

func (p *EXP3A) SamplesNeeded() int { return p.samples }

func (p *EXP3A) Select(samples [][]float64, topK int, rng *rand.Rand) ([]int, error) {
	picks, _, err := p.decide(samples, topK, random{rng}, false)
	return picks, err
}

func (p *EXP3A) SelectWithProbabilities(samples [][]float64, topK int, rng *rand.Rand, _ DrawFunc) ([]int, [][]float64, error) {
	return p.decide(samples, topK, random{rng}, true)
}

func (p *EXP3A) decide(samples [][]float64, topK int, rng decisions, probabilities bool) ([]int, [][]float64, error) {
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
	const logStep = 0.25 // relative error 1e-10 up to 16 slots, 1e-6 at 30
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
	sorted := append([]float64(nil), weights...)
	sort.Sort(sort.Reverse(sort.Float64Slice(sorted)))
	start, end := math.Log(1e-6), math.Log(40)-logOf(sorted[k-1])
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
