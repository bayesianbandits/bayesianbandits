package bayesianbandits

import "math/rand/v2"

// decisions are the random choices a policy makes. Tests replay recorded ones.
type decisions interface {
	// uniform is a number in [0, 1).
	uniform() float64
	// integer is a whole number in [0, below).
	integer(below int) int
	// choose is k different numbers below n in random order.
	choose(n, k int) []int
	// weighted is k different indices, each drawn in proportion to the
	// weights not drawn yet. At least k weights must be positive.
	weighted(weights []float64, k int) []int
}

type random struct{ *rand.Rand }

func (r random) uniform() float64      { return r.Float64() }
func (r random) integer(below int) int { return r.IntN(below) }
func (r random) choose(n, k int) []int { return r.Perm(n)[:k] }

func (r random) weighted(weights []float64, k int) []int {
	left := append([]float64(nil), weights...)
	picks := make([]int, k)
	for slot := range picks {
		picks[slot] = pickByWeight(left, r.Float64())
		left[picks[slot]] = 0
	}
	return picks
}

// pickByWeight is the first index whose cumulative weight passes the fraction
// u of the total. The weights can be so small that u*total would round to zero
// or to the total.
func pickByWeight(weights []float64, u float64) int {
	total := 0.0
	for _, w := range weights {
		total += w
	}
	cumulative := 0.0
	for i, w := range weights {
		cumulative += w
		if cumulative/total > u {
			return i
		}
	}
	return len(weights) - 1
}
