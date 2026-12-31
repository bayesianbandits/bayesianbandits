// Package bayesianbandits pulls from agents that the Python library
// bayesianbandits trained. The calls are Python's.
//
// Python writes its agent with save_state(agent, "agent.safetensors"). The file
// has the learners and the arms' tokens, and a program gives the rest:
//
//	policy := bayesianbandits.NewThompsonSampling()
//	agent, err := bayesianbandits.LoadLipschitzContextualAgent("agent.safetensors", policy, featurize)
//	...
//	articles, err := agent.Pull(readers) // one for each reader
//	articles, probabilities, err := agent.PullWithProbabilities(readers)
//	slates, err := agent.PullTopK(readers, 3)
//
// Here featurize is an ArmFeaturizer, which makes the features Python's makes.
// LoadAgent and LoadContextualAgent are for Python's other two agents, and
// WithReward is for a reward function.
//
// Agents and learners never change, so any number of goroutines can share them,
// except those WithRand made. To take a new file, load it and replace the
// pointer to the agent. What a pull returns is the caller's to keep and change.
//
// Underneath, LoadLearner reads a single model, whose Sample makes draws, and a
// Policy chooses arms from them. The README has a whole program, and the answers in
// the repository's conformance folder hold both languages to the same behaviour.
package bayesianbandits

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// DrawFunc makes size fresh posterior draws for the contexts being decided,
// samples[arm][context][draw]. The policy is done with them before it asks
// again, so they can be reused.
type DrawFunc func(size int) ([][][]float64, error)

// A Policy chooses arms from posterior draws, samples[arm][context][draw].
// Agents call it, so most programs only make one of those here. NewThompsonSampling
// and the like have Python's defaults, With methods return a policy with one
// setting changed, and loading an agent checks them all. An agent always gives its
// policy a *rand.Rand, and without an agent nil stands for the numbers of
// math/rand/v2 itself.
//
// A policy of your own gets all contexts of a pull in one call, in order, so it
// can hold something for each of them: give it to the agent with WithPolicy just
// before the pull. The draws are gone once a method returns, but the agent keeps
// what it returned, so make new tables each time. Goroutines that share an agent
// call its policy at the same time.
type Policy interface {
	// SamplesNeeded is how many draws an agent makes of each arm in a context.
	SamplesNeeded() int

	// Select returns picks[context][slot]: one arm for each context when topK
	// is 0, and otherwise a slate of min(topK, arms) different arms, best slot
	// first. The arms that EpsilonGreedy explores are in random order.
	Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error)
}

// A ProbabilityPolicy can also say how likely its choices were. All policies here
// are one, and pulls with probabilities need one. A policy of your own that embeds
// one of these needs a SelectWithProbabilities of its own too, or in those pulls
// the embedded policy chooses.
type ProbabilityPolicy interface {
	Policy

	// SelectWithProbabilities also returns the probability each arm had of
	// each slot, probabilities[context][slot][arm]. Only ThompsonSampling calls
	// draw, so the others accept nil.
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
