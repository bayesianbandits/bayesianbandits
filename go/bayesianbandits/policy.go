package bayesianbandits

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// DrawFunc returns size additional draws for each arm and context in a pull.
//
// samples[a][i][j] is draw j for arm a in context i. Use the draws before
// calling the function again, since the next call can reuse the same memory.
type DrawFunc func(size int) ([][][]float64, error)

// Policy determines which arms to pull given draws of the reward for each
// arm.
//
// Suppose we've shown one ad thousands of times and another just a handful of
// times. How often should we serve the second ad to find out if it has a
// higher click-through rate? The five built-in policies handle this tradeoff
// differently.
//
//   - [ThompsonSampling] is a good place to start.
//   - [UpperConfidenceBound] lets you favor arms you're less certain about.
//   - [EpsilonGreedy] explores uniformly at random a fixed fraction of the time.
//   - [InformationDirectedSampling] is useful when pulling one arm tells you
//     quite a bit about the others.
//   - [EXP3A] is useful when the rewards change in ways the learners can't
//     keep up with.
//
// You'll generally want to use the same policy and parameters you used in
// Python. The defaults are the same, and unless you trained with [EXP3A], you
// can change the policy independently of the learners. See [Policies] for a
// comparison.
//
// The agent calls SamplesNeeded and Select for you. Loading an agent or
// pulling an arm returns an error if a built-in policy has an invalid
// parameter, e.g., a sample count less than 1.
//
// If you write your own policy, the agent passes you all the contexts in a
// pull at once, in order. This lets you vary a parameter by context, as in
// the example below.
//
// The agent keeps the slices you return and can reuse the memory in samples
// as soon as you return. If you share the agent across goroutines, they can
// call your policy concurrently.
//
// [Policies]: https://bayesianbandits.readthedocs.io/en/latest/math/policies.html
type Policy interface {
	// SamplesNeeded returns the number of draws the agent should make per arm
	// for each context. The pull fails if you ask for fewer than one.
	SamplesNeeded() int

	// Select returns the indices of the arms to pull for each context.
	//
	// samples[a][i][j] is draw j for arm a in context i. Return the indices
	// for context i in picks[i], best first. When topK is 0, choose one arm
	// per context. For positive topK, choose that many distinct arms or all
	// the arms if there are fewer. The built-in policies return an error for
	// negative topK.
	//
	// The agent always supplies rng. If you call a built-in policy directly,
	// you can pass nil to use the default generator in [math/rand/v2].
	Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error)
}

// ProbabilityPolicy is a [Policy] that also returns the probability of
// pulling each arm.
//
// When you ask for probabilities, the agent calls SelectWithProbabilities in
// place of Select. All five built-in policies implement ProbabilityPolicy. If
// yours doesn't, the pull returns an error.
//
// If you embed a built-in policy and implement Select, make sure to implement
// SelectWithProbabilities as well. Otherwise the embedded policy will choose
// the arms whenever you ask for probabilities.
type ProbabilityPolicy interface {
	Policy

	// SelectWithProbabilities returns the arm indices as in Select and the
	// probability of each arm occupying each position.
	//
	// probabilities[i][p][a] is the probability of pulling arm a in position
	// p for context i. You can call draw for additional samples. Of the
	// built-in policies, only [ThompsonSampling] needs draw, so you can pass
	// nil for the others.
	SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, draw DrawFunc, topK int) ([][]int, [][][]float64, error)
}

// builtIn tells whether a policy is one of those here. One that embeds them has
// their methods, so it takes the types to tell.
func builtIn(policy Policy) bool {
	switch policy.(type) {
	case ThompsonSampling, EpsilonGreedy, UpperConfidenceBound, EXP3A, InformationDirectedSampling,
		*ThompsonSampling, *EpsilonGreedy, *UpperConfidenceBound, *EXP3A, *InformationDirectedSampling:
		return true
	}
	return false
}

func checkPolicy(policy Policy) error {
	if policy == nil {
		return errors.New("no policy given")
	}
	if builtIn(policy) {
		return policy.(interface{ check() error }).check()
	}
	return nil
}

// drawCells caps the rewards held at once if they can be split: 512 KiB. Many
// arms and contexts need more, since fewer than fewestDraws draws at a time would
// be slow, and so do the classes of a Dirichlet model.
const drawCells, fewestDraws = 1 << 16, 16

// A decider is a policy that settles one context at a time, from
// draws[arm][draw].
type decider interface {
	check() error
	decide(draws [][]float64, topK int, rng decisions, probabilities bool) ([]int, [][]float64, error)
}

func decideEach(p decider, samples [][][]float64, topK int, rng decisions, probabilities bool) ([][]int, [][][]float64, error) {
	if err := p.check(); err != nil {
		return nil, nil, fmt.Errorf("bayesianbandits: %w", err)
	}
	return eachContext(samples, func(_ int, draws [][]float64) ([]int, [][]float64, error) {
		return p.decide(draws, topK, rng, probabilities)
	})
}

// eachContext collects what decide says of every context.
func eachContext(samples [][][]float64, decide func(context int, draws [][]float64) ([]int, [][]float64, error)) ([][]int, [][][]float64, error) {
	if len(samples) == 0 || len(samples[0]) == 0 {
		return nil, nil, errors.New("bayesianbandits: no draws to choose from")
	}
	contexts := len(samples[0])
	for arm, rows := range samples {
		if len(rows) != contexts {
			return nil, nil, fmt.Errorf("bayesianbandits: arm %d has draws for %d contexts, arm 0 for %d", arm, len(rows), contexts)
		}
	}
	picks, probabilities := make([][]int, contexts), make([][][]float64, contexts)
	draws := make([][]float64, len(samples))
	for i := range contexts {
		for arm, rows := range samples {
			draws[arm] = rows[i]
		}
		var err error
		if picks[i], probabilities[i], err = decide(i, draws); err != nil {
			return nil, nil, err
		}
	}
	return picks, probabilities, nil
}

// checkSamples reports the number of slots to fill in one context, or what is
// wrong.
func checkSamples(samples [][]float64, topK int) (int, error) {
	if len(samples[0]) == 0 {
		return 0, errors.New("bayesianbandits: no draws to choose from")
	}
	for arm, row := range samples {
		if len(row) != len(samples[0]) {
			return 0, fmt.Errorf("bayesianbandits: arm %d has %d draws, arm 0 has %d", arm, len(row), len(samples[0]))
		}
	}
	if topK < 0 {
		return 0, fmt.Errorf("bayesianbandits: topK must be 0 or more, got %d", topK)
	}
	return min(max(topK, 1), len(samples)), nil
}

func checkCount(policy, name string, n int) error {
	if n < 1 {
		return fmt.Errorf("%s: %s must be positive, got %d (New%[1]s has a default)", policy, name, n)
	}
	return nil
}

// A ranking is the best arms offered so far, best first, up to the capacity of
// arms. Ties go to the arm offered first, and a NaN score counts as -Inf.
type ranking struct {
	arms   []int
	scores []float64
}

func newRanking(size int) ranking {
	return ranking{make([]int, 0, size), make([]float64, 0, size)}
}

// bar is the score an arm has to beat to get in, and whether there is one yet.
func (r *ranking) bar() (float64, bool) {
	if len(r.arms) < cap(r.arms) {
		return 0, false
	}
	return r.scores[len(r.scores)-1], true
}

func (r *ranking) offer(arm int, score float64) {
	if math.IsNaN(score) {
		score = math.Inf(-1)
	}
	if bar, full := r.bar(); !full {
		r.arms, r.scores = append(r.arms, arm), append(r.scores, score)
	} else if !(score > bar) {
		return
	}
	at := len(r.arms) - 1
	for ; at > 0 && score > r.scores[at-1]; at-- {
		r.arms[at], r.scores[at] = r.arms[at-1], r.scores[at-1]
	}
	r.arms[at], r.scores[at] = arm, score
}

// rank is the k best arms by score.
func rank(scores []float64, k int) []int {
	best := newRanking(k)
	for arm, score := range scores {
		best.offer(arm, score)
	}
	return best.arms
}

// means is each arm's mean draw.
func means(samples [][]float64) []float64 {
	out := make([]float64, len(samples))
	for arm, row := range samples {
		out[arm] = sum(row) / float64(len(row))
	}
	return out
}

// sum keeps eight running totals, since each addition waits for the last one
// to the same total.
func sum(x []float64) float64 {
	var a, b, c, d, e, f, g, h float64
	for ; len(x) >= 8; x = x[8:] {
		a += x[0]
		b += x[1]
		c += x[2]
		d += x[3]
		e += x[4]
		f += x[5]
		g += x[6]
		h += x[7]
	}
	for _, v := range x {
		a += v
	}
	return ((a + b) + (c + d)) + ((e + f) + (g + h))
}

// newTable is a zeroed rows-by-columns table.
func newTable(rows, columns int) [][]float64 {
	return split(make([]float64, rows*columns), rows, columns)
}

func split(cells []float64, rows, columns int) [][]float64 {
	out := make([][]float64, rows)
	for i := range out {
		// appending to a row must not reach the next one
		out[i] = cells[i*columns : (i+1)*columns : (i+1)*columns]
	}
	return out
}

// addPicks adds weight to each slot's picked arm.
func addPicks(probabilities [][]float64, picks []int, weight float64) {
	for slot, arm := range picks {
		probabilities[slot][arm] += weight
	}
}
