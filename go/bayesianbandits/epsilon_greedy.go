package bayesianbandits

import (
	"fmt"
	"math/rand/v2"
)

// EpsilonGreedy plays the arms with the best means, or, with probability
// epsilon, arms picked at random.
type EpsilonGreedy struct {
	epsilon float64
	samples int
}

// NewEpsilonGreedy makes the policy with an epsilon of 0.1 and 1000 samples.
func NewEpsilonGreedy() EpsilonGreedy {
	return EpsilonGreedy{epsilon: 0.1, samples: 1000}
}

// WithEpsilon returns the policy with another chance of exploring, from 0 to 1.
func (p EpsilonGreedy) WithEpsilon(epsilon float64) EpsilonGreedy {
	p.epsilon = epsilon
	return p
}

// WithSamples returns the policy with each mean over another number of draws.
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

func (p EpsilonGreedy) SamplesNeeded() int { return p.samples }

func (p EpsilonGreedy) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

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
