package bayesianbandits

import (
	"cmp"
	"fmt"
	"math/rand/v2"
)

// EpsilonGreedy plays the arms with the best means, or, with probability
// epsilon, arms picked at random.
type EpsilonGreedy struct {
	// Epsilon is the chance of exploring, so with 0 it never does. Python's
	// default is 0.1.
	Epsilon float64
	// Samples is how many draws each mean is over, or 1000 if it is 0.
	Samples int
}

func (p EpsilonGreedy) check() error {
	if !(p.Epsilon >= 0 && p.Epsilon <= 1) {
		return fmt.Errorf("EpsilonGreedy.Epsilon must be in [0, 1], got %v", p.Epsilon)
	}
	return checkCount("EpsilonGreedy.Samples", p.Samples)
}

func (p EpsilonGreedy) SamplesNeeded() int { return cmp.Or(p.Samples, 1000) }

func (p EpsilonGreedy) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

func (p EpsilonGreedy) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, _ DrawFunc, topK int) ([][]int, [][][]float64, error) {
	return decideEach(p, samples, topK, from(rng), true)
}

func (p EpsilonGreedy) decide(samples [][]float64, topK int, rng decisions, _ bool) ([]int, [][]float64, error) {
	slots, err := checkSamples(samples, topK)
	if err != nil {
		return nil, nil, err
	}
	arms := len(samples)
	picks := rank(means(samples), slots)
	probabilities := newTable(slots, arms)
	for _, slot := range probabilities {
		for arm := range slot {
			slot[arm] = p.Epsilon / float64(arms)
		}
	}
	addPicks(probabilities, picks, 1-p.Epsilon)
	if rng.uniform() < p.Epsilon {
		if topK == 0 {
			picks = []int{rng.integer(arms)}
		} else {
			picks = rng.choose(arms, slots)
		}
	}
	return picks, probabilities, nil
}
