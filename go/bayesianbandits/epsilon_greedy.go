package bayesianbandits

import (
	"fmt"
	"math/rand/v2"
)

// EpsilonGreedy pulls the arm with the highest mean reward unless it
// explores, in which case it picks an arm uniformly at random.
//
// One nice thing about this policy is how easy it is to explain. Suppose
// we're choosing between two ads and set epsilon to 0.1. We'll pick the ad
// with the higher estimated click-through rate 90% of the time and choose
// between the two at random the other 10%. Since half of those random
// choices also go to the higher scoring ad, it has a 95% chance of being
// served given these estimates.
//
// One downside is that we keep exploring at the same rate regardless of how
// certain we are that one ad performs poorly.
//
// See [NewEpsilonGreedy] for the defaults and [Policies] for a comparison
// with the other policies.
//
// [Policies]: https://bayesianbandits.readthedocs.io/en/latest/math/policies.html
type EpsilonGreedy struct {
	epsilon float64
	samples int
}

// NewEpsilonGreedy returns an [EpsilonGreedy] policy with epsilon set to 0.1
// and 1,000 draws per arm.
func NewEpsilonGreedy() EpsilonGreedy {
	return EpsilonGreedy{epsilon: 0.1, samples: 1000}
}

// WithEpsilon returns a copy of the policy that explores with probability
// epsilon.
//
// For example, with epsilon set to 0.2, you'd pick uniformly at random on
// average once every five pulls. Valid values range from 0 to 1, inclusive.
func (p EpsilonGreedy) WithEpsilon(epsilon float64) EpsilonGreedy {
	p.epsilon = epsilon
	return p
}

// WithSamples returns a copy of the policy with the given number of draws per
// arm. Averaging fewer draws speeds up a pull but gives you a less precise
// estimate of the mean reward.
func (p EpsilonGreedy) WithSamples(samples int) EpsilonGreedy {
	p.samples = samples
	return p
}

func (p EpsilonGreedy) check() error {
	if !(p.epsilon >= 0 && p.epsilon <= 1) {
		return fmt.Errorf("EpsilonGreedy: epsilon must be in [0, 1], got %v", p.epsilon)
	}
	return checkCount("EpsilonGreedy", "samples", p.samples)
}

// SamplesNeeded tells the agent how many draws to average per arm for each
// context.
func (p EpsilonGreedy) SamplesNeeded() int { return p.samples }

// Select returns the arm indices in order of decreasing mean reward unless
// the policy explores, in which case it samples the entire slate uniformly
// without replacement. See [Policy] for how to index samples.
func (p EpsilonGreedy) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

// SelectWithProbabilities returns the arm indices and the probability of each
// arm occupying each position.
//
// With n arms, each has probability epsilon/n in every position, plus
// 1 - epsilon in the position it would occupy if we didn't explore.
func (p EpsilonGreedy) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, _ DrawFunc, topK int) ([][]int, [][][]float64, error) {
	return decideEach(p, samples, topK, from(rng), true)
}

func (p EpsilonGreedy) decide(samples [][]float64, topK int, rng decisions, probabilities bool) ([]int, [][]float64, error) {
	slots, err := checkSamples(samples, topK)
	if err != nil {
		return nil, nil, err
	}
	arms := len(samples)
	best := rank(means(samples), slots)
	picks := best
	if rng.uniform() < p.epsilon {
		if topK == 0 {
			picks = []int{rng.integer(arms)}
		} else {
			picks = rng.choose(arms, slots)
		}
	}
	if !probabilities {
		return picks, nil, nil
	}
	table := newTable(slots, arms)
	for _, slot := range table {
		for arm := range slot {
			slot[arm] = p.epsilon / float64(arms)
		}
	}
	addPicks(table, best, 1-p.epsilon)
	return picks, table, nil
}
