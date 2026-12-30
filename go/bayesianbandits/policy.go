// Package bayesianbandits chooses arms the way the Python library
// bayesianbandits does, for services that serve models Python trained.
//
// Python writes its agent with save_state(agent, "agent.safetensors"). A service
// loads it once:
//
//	policy, err := bayesianbandits.NewThompsonSampling(10_000)
//	...
//	agent, err := bayesianbandits.LoadLipschitzContextualAgent[string]("agent.safetensors", policy)
//
// and pulls for each request, with a row of features for each arm:
//
//	arms := agent.Tokens()
//	rows := make([]bayesianbandits.Row, len(arms))
//	for i, arm := range arms {
//		rows[i] = features(user, arm) // as Python makes them
//	}
//	arm, probabilities, err := agent.PullWithProbabilities(rows)
//	...
//	chance := probabilities[slices.Index(arms, arm)] // to log
//
// LoadAgent and LoadContextualAgent are for Python's other two agents. PullTopK
// chooses a slate, and WithReward has a reward function for one request. Agents,
// learners and policies never change, so any number of goroutines can share
// them. To take a new file, load it and replace the pointer to the agent.
//
// Underneath, LoadLearner reads a single model, whose Posterior makes draws, and
// a Policy chooses arms from them. The README has a whole server, and the
// answers in the repository's conformance folder hold both languages to the same
// behaviour.
package bayesianbandits

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// DrawFunc makes size fresh posterior draws for the context being decided,
// one row per arm. The policy is done with them before it asks again, so the
// rows can be reused.
type DrawFunc func(size int) ([][]float64, error)

// A Policy chooses arms from posterior draws, samples[arm][draw]. Agents call
// it, so most programs only make one. The policies here never change after they
// are made, so requests can share one. An agent always gives them a *rand.Rand,
// and without an agent nil stands for the numbers of math/rand/v2 itself.
//
// A policy of your own needs both Select methods, also if it embeds one of
// these: otherwise the probabilities are those of the embedded policy's choices.
type Policy interface {
	// SamplesNeeded is how many draws of each arm an agent makes for a choice.
	SamplesNeeded() int

	// Select chooses one arm when topK is 0, and otherwise a slate of
	// min(topK, arms) different arms, best slot first. The arms that
	// EpsilonGreedy explores are in random order.
	Select(samples [][]float64, topK int, rng *rand.Rand) ([]int, error)

	// SelectWithProbabilities also returns the probability each arm had of
	// each slot, probabilities[slot][arm]. Only ThompsonSampling calls draw,
	// so the others accept nil.
	SelectWithProbabilities(samples [][]float64, topK int, rng *rand.Rand, draw DrawFunc) ([]int, [][]float64, error)
}

// checkSamples reports the number of slots to fill, or what is wrong.
func checkSamples(samples [][]float64, topK int) (int, error) {
	if len(samples) == 0 || len(samples[0]) == 0 {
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

func checkCount(samples int) error {
	if samples < 1 {
		return fmt.Errorf("bayesianbandits: samples must be positive, got %d", samples)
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
