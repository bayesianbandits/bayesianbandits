package bayesianbandits

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// UpperConfidenceBound pulls the arm with the highest estimated quantile of
// the reward distribution.
//
// Suppose two ads have the same estimated click-through rate, but we've seen
// considerably fewer impressions of one of them. If we lined up the draws for
// each ad from lowest to highest and compared their 68th percentiles (the
// default), we'd tend to favor the ad we're less certain about.
//
// Since we make new draws on each pull, either ad can win if the two
// estimates are close.
//
// See [NewUpperConfidenceBound] for the defaults and [Policies] for a
// comparison with the other policies.
//
// [Policies]: https://bayesianbandits.readthedocs.io/en/latest/math/policies.html
type UpperConfidenceBound struct {
	alpha   float64
	samples int
}

// NewUpperConfidenceBound returns an [UpperConfidenceBound] policy with alpha
// set to 0.68 and 1,000 draws per arm.
func NewUpperConfidenceBound() UpperConfidenceBound {
	return UpperConfidenceBound{alpha: 0.68, samples: 1000}
}

// WithAlpha returns a copy of the policy that compares the alpha quantile of
// each arm's draws.
//
// You can use any alpha from 0 (the minimum) to 1 (the maximum). At 0.5 we're
// comparing medians, so there's no bonus for uncertainty. Increasing alpha
// above 0.5 tends to favor arms we're less certain about.
func (p UpperConfidenceBound) WithAlpha(alpha float64) UpperConfidenceBound {
	p.alpha = alpha
	return p
}

// WithSamples returns a copy of the policy with the given number of draws per
// arm. Fewer draws speed up a pull but give you a less precise estimate.
func (p UpperConfidenceBound) WithSamples(samples int) UpperConfidenceBound {
	p.samples = samples
	return p
}

func (p UpperConfidenceBound) check() error {
	if !(p.alpha >= 0 && p.alpha <= 1) {
		return fmt.Errorf("UpperConfidenceBound: alpha must be in [0, 1], got %v", p.alpha)
	}
	return checkCount("UpperConfidenceBound", "samples", p.samples)
}

// SamplesNeeded tells the agent how many draws to use to estimate each arm's
// quantile for a given context.
func (p UpperConfidenceBound) SamplesNeeded() int { return p.samples }

// Select returns the arm indices in decreasing order of their estimated
// quantiles. See [Policy] for how to index samples.
func (p UpperConfidenceBound) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	picks, _, err := decideEach(p, samples, topK, from(rng), false)
	return picks, err
}

// SelectWithProbabilities returns the arm indices and the probability of each
// arm occupying each position.
//
// Once the agent has made the draws, the ranking is deterministic, so each
// chosen arm has probability 1 in its position.
func (p UpperConfidenceBound) SelectWithProbabilities(samples [][][]float64, rng *rand.Rand, _ DrawFunc, topK int) ([][]int, [][][]float64, error) {
	return decideEach(p, samples, topK, from(rng), true)
}

func (p UpperConfidenceBound) decide(samples [][]float64, topK int, _ decisions, probabilities bool) ([]int, [][]float64, error) {
	slots, err := checkSamples(samples, topK)
	if err != nil {
		return nil, nil, err
	}
	best := newRanking(slots)
	// Keep the default 1,000 draws on the stack.
	var buf [1024]float64
	var scratch []float64
	if n := len(samples[0]); n > len(buf) {
		scratch = make([]float64, n)
	} else {
		scratch = buf[:n]
	}
	for arm, row := range samples {
		if bar, full := best.bar(); full && !canExceed(row, p.alpha, bar) {
			continue
		}
		copy(scratch, row)
		best.offer(arm, quantile(scratch, p.alpha))
	}
	if !probabilities {
		return best.arms, nil, nil
	}
	table := newTable(slots, len(samples))
	addPicks(table, best.arms, 1)
	return best.arms, table, nil
}

// canExceed is false when too few draws are above the bar for the quantile to
// be. One pass over the draws is much cheaper than finding the quantile.
func canExceed(x []float64, q, bar float64) bool {
	// The upper interpolation endpoint must exceed the bar.
	limit := int(math.Ceil(q * float64(len(x)-1)))
	within := 0
	i := 0
	for ; i+7 < len(x); i += 8 {
		within += atMost(x[i], bar) + atMost(x[i+1], bar) + atMost(x[i+2], bar) + atMost(x[i+3], bar)
		within += atMost(x[i+4], bar) + atMost(x[i+5], bar) + atMost(x[i+6], bar) + atMost(x[i+7], bar)
		if within > limit {
			return false
		}
	}
	for _, v := range x[i:] {
		within += atMost(v, bar)
	}
	return within <= limit
}

// NaNs rank above every bar, including +Inf.
func atMost(x, bar float64) int {
	if x <= bar {
		return 1
	}
	return 0
}

// quantile is numpy's linear quantile, with NaN as the largest value. It
// reorders x.
func quantile(x []float64, q float64) float64 {
	// float64 rounds it: arm64 would otherwise take low from the exact product
	position := float64(q * float64(len(x)-1))
	low := int(position)
	fraction := position - float64(low)
	partition(x, low)
	a := x[low]
	if fraction == 0 {
		return a
	}
	b := x[low+1]
	for _, v := range x[low+1:] {
		if !(v > b) {
			b = min(b, v) // propagate NaN even above the quantile
		}
	}
	if fraction >= 0.5 {
		return b - (b-a)*(1-fraction)
	}
	return a + (b-a)*fraction
}

// partition reorders x so that x[k] is where sorting would put it, with
// nothing larger before it and nothing smaller after.
func partition(x []float64, k int) {
	for len(x) > 1 {
		pivot := choosePivot(x, k)
		less := moveBelow(x, pivot)
		if k < less {
			x = x[:less]
			continue
		}
		if math.IsNaN(pivot) { // x[less:] is all NaNs
			return
		}
		if less > 0 {
			x, k = x[less:], k-less
			continue
		}
		// Only pay for an equality pass when the pivot was a minimum.
		// Removing all its copies guarantees progress, even on constant rows.
		same := 0
		for i, v := range x {
			if v == pivot {
				x[i], x[same] = x[same], v
				same++
			}
		}
		if k < same {
			return
		}
		x, k = x[same:], k-same
	}
}

func choosePivot(x []float64, k int) float64 {
	if len(x) >= 128 {
		// Estimate the requested rank on a small, spread-out sample.
		// Bias the pivot toward the middle to leave k on the short side.
		var sample [32]float64
		step := len(x) / len(sample)
		for i := range sample {
			sample[i] = x[i*step]
		}
		m := 4 + int(24*float64(k)/float64(len(x)))
		partition(sample[:], m)
		return sample[m]
	}
	// the middle of three is rarely a bad pivot
	a, pivot, c := x[0], x[len(x)/2], x[len(x)-1]
	if below(pivot, a) {
		a, pivot = pivot, a
	}
	if below(c, pivot) {
		if pivot = c; below(c, a) {
			pivot = a
		}
	}
	return pivot
}

// moveBelow moves what is below the pivot to the front and counts it.
// Handle a NaN pivot once so the usual loop needs only v < pivot.
// That comparison also puts NaN draws on the high side.
func moveBelow(x []float64, pivot float64) int {
	less := 0
	if math.IsNaN(pivot) {
		for i, v := range x {
			if !math.IsNaN(v) {
				x[less], x[i] = v, x[less]
				less++
			}
		}
		return less
	}
	for i, v := range x {
		x[i], x[less] = x[less], v
		one := 0
		if v < pivot {
			one = 1
		}
		less += one
	}
	return less
}

// below orders floats with NaN last.
func below(a, b float64) bool { return a < b || a == a && b != b }
