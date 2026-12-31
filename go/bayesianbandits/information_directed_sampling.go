package bayesianbandits

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"
)

// InformationDirectedSampling weighs the reward we expect to forgo by pulling
// an arm against what we'd learn about which arm is best.
//
// Suppose we're using a [LipschitzContextualAgent] to set prices. Since all
// the prices share a learner, trying one price can tell us quite a bit about
// how the others would perform. It might be worth forgoing some revenue to
// find out.
//
// If every draw for an arm is -Inf or NaN, the policy only pulls it once it's
// run out of other arms. Among the remaining arms, it treats any infinite
// value or NaN as an overflow and replaces that draw for all arms with a
// randomly chosen finite draw. If there isn't one, it treats all the
// remaining arms as tied.
//
// See [NewInformationDirectedSampling] for the defaults and [Policies] for a
// comparison with the other policies.
//
// [Policies]: https://bayesianbandits.readthedocs.io/en/latest/math/policies.html
type InformationDirectedSampling struct{ samples int }

// NewInformationDirectedSampling returns an [InformationDirectedSampling]
// policy that uses 1,000 draws per arm.
func NewInformationDirectedSampling() InformationDirectedSampling {
	return InformationDirectedSampling{samples: 1000}
}

// WithSamples returns a copy of the policy with the given number of draws per
// arm. Using fewer draws speeds up a pull but gives you less precise
// estimates of the cost and benefit of exploring.
func (p InformationDirectedSampling) WithSamples(samples int) InformationDirectedSampling {
	p.samples = samples
	return p
}

func (p InformationDirectedSampling) check() error {
	return checkCount("InformationDirectedSampling", "samples", p.samples)
}

// SamplesNeeded tells the agent how many draws to make per arm for each
// context.
func (p InformationDirectedSampling) SamplesNeeded() int { return p.samples }

// Select returns the indices of the chosen arms in the order the policy pulls
// them. For each position the policy can randomize between two of the
// remaining arms.
func (p InformationDirectedSampling) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

// SelectWithProbabilities returns the arm indices and the probability of each
// arm occupying each position.
//
// For example, the probability the agent reports for the second position
// accounts for every arm that could have come first.
func (p InformationDirectedSampling) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, _ DrawFunc, topK int) ([][]int, [][][]float64, error) {
	return decideEach(p, samples, topK, from(rng), true)
}

// A path is a set of arms still unplayed, and the chance of reaching it.
type path struct {
	alive  []bool
	weight float64

	winners []int32 // each draw's best arm, or tied, before played was
	played  int32   // the last arm played
}

const tied = -1

// without is the path after arm is played with the given chance.
func (p path) without(arm int, chance float64) path {
	alive := slices.Clone(p.alive)
	alive[arm] = false
	return path{alive, p.weight * chance, p.winners, int32(arm)}
}

func (p InformationDirectedSampling) decide(samples [][]float64, topK int, rng decisions, probabilities bool) ([]int, [][]float64, error) {
	slots, err := checkSamples(samples, topK)
	if err != nil {
		return nil, nil, err
	}
	live := make([]int, 0, len(samples))
	var ruledOut []int
	for arm, row := range samples {
		if slices.ContainsFunc(row, func(x float64) bool { return x > math.Inf(-1) }) {
			live = append(live, arm)
		} else {
			ruledOut = append(ruledOut, arm)
		}
	}
	if len(ruledOut) == 0 {
		picks, table := fillSlots(samples, slots, rng, probabilities)
		return picks, table, nil
	}
	picks, table := make([]int, 0, slots), newTable(slots, len(samples))
	if len(live) > 0 {
		rows := make([][]float64, len(live))
		for i, arm := range live {
			rows[i] = samples[arm]
		}
		chosen, chances := fillSlots(rows, min(slots, len(live)), rng, probabilities)
		for slot, i := range chosen {
			picks = append(picks, live[i])
			for i, chance := range chances[slot] {
				table[slot][live[i]] = chance
			}
		}
	}
	for _, arm := range ruledOut[:slots-len(picks)] {
		table[len(picks)][arm] = 1
		picks = append(picks, arm)
		rng.uniform() // every slot takes one, as in Python
	}
	return picks, table, nil
}

// fillSlots chooses from arms that are all in play.
func fillSlots(samples [][]float64, slots int, rng decisions, probabilities bool) ([]int, [][]float64) {
	samples = finiteDraws(samples, rng)
	picks := make([]int, slots)
	table := newTable(slots, len(samples))
	alive := make([]bool, len(samples))
	for arm := range alive {
		alive[arm] = true
	}
	// paths[0] is the one being played; the rest are only for probabilities
	paths := []path{{alive: alive, weight: 1, winners: findWinners(samples)}}
	e := newEstimator(samples)
	for slot := range picks {
		var next []path
		for i, from := range paths {
			if slot > 0 {
				from.winners = updateWinners(samples, from)
			}
			mix := bestMixture(e.values(from))
			table[slot][mix.a] += from.weight * mix.q
			table[slot][mix.b] += from.weight * (1 - mix.q)
			a, b := from.without(mix.a, mix.q), from.without(mix.b, 1-mix.q)
			if mix.a == mix.b {
				a.weight, b.weight = from.weight, 0
			}
			if i == 0 {
				picks[slot] = mix.a
				if !(rng.uniform() < mix.q) {
					picks[slot] = mix.b
					a, b = b, a
				}
			}
			next = merge(merge(next, a), b)
		}
		paths = next
		if !probabilities {
			paths = next[:1]
		}
	}
	return picks, table
}

// merge adds a path, or its weight when the same arms are left in another.
func merge(paths []path, add path) []path {
	if add.weight == 0 && len(paths) > 0 {
		return paths
	}
	for i := range paths {
		if slices.Equal(paths[i].alive, add.alive) {
			paths[i].weight += add.weight
			return paths
		}
	}
	return append(paths, add)
}

// finiteDraws replaces each draw in which any arm overflowed by a random draw
// in which none did, for every arm, so one overflow cannot fix the decision.
// With no such draw every arm becomes zero, a tie.
func finiteDraws(samples [][]float64, rng decisions) [][]float64 {
	var overflowed []bool
	for _, row := range samples {
		for i, x := range row {
			if x-x != 0 { // NaN or infinite
				if overflowed == nil {
					overflowed = make([]bool, len(row))
				}
				overflowed[i] = true
			}
		}
	}
	if overflowed == nil {
		return samples
	}
	var good, bad []int
	for i, o := range overflowed {
		if o {
			bad = append(bad, i)
		} else {
			good = append(good, i)
		}
	}
	out := newTable(len(samples), len(samples[0]))
	if len(good) == 0 {
		return out
	}
	for arm, row := range samples {
		copy(out[arm], row)
	}
	for _, i := range bad {
		from := good[rng.integer(len(good))]
		for arm := range out {
			out[arm][i] = samples[arm][from]
		}
	}
	return out
}

// findWinners is the best arm in each draw, one arm at a time in the order the
// draws lie in memory.
func findWinners(samples [][]float64) []int32 {
	best := slices.Clone(samples[0])
	winners := make([]int32, len(best))
	for arm, row := range samples[1:] {
		for i, x := range row[:len(best)] {
			if x < best[i] {
				continue
			}
			winners[i] = tied
			if x > best[i] {
				best[i], winners[i] = x, int32(arm+1)
			}
		}
	}
	return winners
}

// updateWinners looks again only at the draws the played arm won. A tie stays
// one: splitTie shares it between whoever is left.
func updateWinners(samples [][]float64, p path) []int32 {
	winners := slices.Clone(p.winners)
	for i, w := range winners {
		if w != p.played {
			continue
		}
		best := math.Inf(-1)
		for arm, row := range samples {
			if x := row[i]; p.alive[arm] && x >= best {
				winners[i] = tied
				if x > best {
					best, winners[i] = x, int32(arm)
				}
			}
		}
	}
	return winners
}

// An armValue is an unplayed arm's expected regret, and how far its mean moves
// (as a variance) on learning which unplayed arm is best.
type armValue struct {
	arm          int
	regret, gain float64
}

// An estimator estimates arm values from joint draws. It keeps its memory
// between calls.
type estimator struct {
	samples [][]float64
	wins    []float64 // how many draws each arm won: a tie splits a draw evenly
	column  []int32   // each winning arm's place among those that won any
	group   []int32   // the column of each draw's winner
	ties    []tie
	won     []float64 // wins by column
	given   []float64 // one arm's total over the draws each column won
	out     []armValue
}

// A tie is one winner's share of a tied draw.
type tie struct {
	draw, arm int
	share     float64
}

func newEstimator(samples [][]float64) *estimator {
	arms, draws := len(samples), len(samples[0])
	return &estimator{
		samples: samples,
		wins:    make([]float64, arms),
		column:  make([]int32, arms),
		group:   make([]int32, draws),
		out:     make([]armValue, 0, arms),
	}
}

// values estimates every unplayed arm. The result lasts until the next call.
func (e *estimator) values(p path) []armValue {
	clear(e.wins)
	e.ties = e.ties[:0]
	for i, w := range p.winners {
		if w == tied {
			e.splitTie(i, p.alive)
		} else {
			e.wins[w]++
		}
	}
	e.won = e.won[:0]
	for arm, n := range e.wins {
		if n > 0 {
			e.column[arm] = int32(len(e.won))
			e.won = append(e.won, n)
		}
	}
	// tied draws go to a spare column, and are added from ties instead
	spare := len(e.won)
	for i, w := range p.winners {
		e.group[i] = int32(spare)
		if w != tied {
			e.group[i] = e.column[w]
		}
	}
	given := append(e.given[:0], make([]float64, spare+1)...)
	e.given = given

	// Every total adds the same terms in the same order, so an arm that is
	// always best has a regret of exactly zero. A rounding error there would
	// turn its ratio from 0 to infinity.
	draws, best := float64(len(p.winners)), 0.0
	e.out = e.out[:0]
	for arm, row := range e.samples {
		if !p.alive[arm] {
			continue
		}
		clear(given)
		for i, g := range e.group[:len(row)] {
			given[g] += row[i]
		}
		for _, t := range e.ties {
			given[e.column[t.arm]] += row[t.draw] * t.share
		}
		total, gain := 0.0, 0.0
		for _, x := range given[:spare] {
			total += x
		}
		mean := total / draws
		for i, n := range e.won {
			moved := given[i]/n - mean
			gain += moved * moved * n / draws
		}
		if e.wins[arm] > 0 {
			best += given[e.column[arm]]
		}
		e.out = append(e.out, armValue{arm, total, gain})
	}
	for i := range e.out {
		e.out[i].regret = max(0, (best-e.out[i].regret)/draws)
	}
	return e.out
}

// splitTie shares a draw between the arms that are best in it.
func (e *estimator) splitTie(draw int, alive []bool) {
	best, first := math.Inf(-1), len(e.ties)
	for arm, row := range e.samples {
		if x := row[draw]; alive[arm] && x >= best {
			if x > best {
				best, e.ties = x, e.ties[:first]
			}
			e.ties = append(e.ties, tie{draw: draw, arm: arm})
		}
	}
	split := e.ties[first:]
	for i := range split {
		split[i].share = 1 / float64(len(split))
		e.wins[split[i].arm] += split[i].share
	}
}

// A mixture plays arm a with probability q and b otherwise.
type mixture struct {
	a, b int
	q    float64
}

// bestMixture minimizes regret squared over gain across all mixtures, which
// needs at most two arms. With nothing left to learn it is the arm with the
// least regret.
func bestMixture(values []armValue) mixture {
	least, single, ratio := 0, 0, math.Inf(1)
	for i, v := range values {
		if v.regret < values[least].regret {
			least = i
		}
		r := math.Inf(1)
		if v.regret == 0 {
			r = 0
		} else if v.gain > 0 {
			r = v.regret * v.regret / v.gain
		}
		if r < ratio {
			single, ratio = i, r
		}
	}
	if math.IsInf(ratio, 1) {
		single = least
	}
	best := mixture{values[single].arm, values[single].arm, 1}

	// only arms whose regret undercuts every arm with more gain can mix
	slices.SortStableFunc(values, func(a, b armValue) int { return cmp.Compare(b.gain, a.gain) })
	frontier := values[:0]
	for _, v := range values {
		if len(frontier) == 0 || v.regret < frontier[len(frontier)-1].regret {
			frontier = append(frontier, v)
		}
	}
	for i, a := range frontier {
		for _, b := range frontier[i+1:] {
			// the ratio at weight q on a is (regret*q + b.regret)^2 / (gain*q + b.gain)
			regret, gain := a.regret-b.regret, a.gain-b.gain
			q := (gain*b.regret - 2*regret*b.gain) / (regret * gain)
			if !(q > 0 && q < 1) || gain*q+b.gain <= 0 {
				continue
			}
			mixed := regret*q + b.regret
			if r := mixed * mixed / (gain*q + b.gain); r < ratio {
				best, ratio = mixture{a.arm, b.arm, q}, r
			}
		}
	}
	return best
}
