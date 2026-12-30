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

// NewEpsilonGreedy makes the policy: epsilon is the chance of exploring
// (Python's default is 0.1) and samples the draws each mean is over (1000).
func NewEpsilonGreedy(epsilon float64, samples int) (*EpsilonGreedy, error) {
	if !(epsilon >= 0 && epsilon <= 1) {
		return nil, fmt.Errorf("bayesianbandits: epsilon must be in [0, 1], got %v", epsilon)
	}
	if err := checkCount(samples); err != nil {
		return nil, err
	}
	return &EpsilonGreedy{epsilon, samples}, nil
}

func (p *EpsilonGreedy) SamplesNeeded() int { return p.samples }

func (p *EpsilonGreedy) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

func (p *EpsilonGreedy) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, _ DrawFunc, topK int) ([][]int, [][][]float64, error) {
	return decideEach(p, samples, topK, from(rng), true)
}

func (p *EpsilonGreedy) decide(samples [][]float64, topK int, rng decisions, _ bool) ([]int, [][]float64, error) {
	slots, err := checkSamples(samples, topK)
	if err != nil {
		return nil, nil, err
	}
	arms := len(samples)
	picks := rank(means(samples), slots)
	probabilities := newTable(slots, arms)
	for _, slot := range probabilities {
		for arm := range slot {
			slot[arm] = p.epsilon / float64(arms)
		}
	}
	addPicks(probabilities, picks, 1-p.epsilon)
	if rng.uniform() < p.epsilon {
		if topK == 0 {
			picks = []int{rng.integer(arms)}
		} else {
			picks = rng.choose(arms, slots)
		}
	}
	return picks, probabilities, nil
}
