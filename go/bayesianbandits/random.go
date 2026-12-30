package bayesianbandits

import (
	"math"
	"math/rand/v2"
)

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

// variates are the random numbers a posterior draw is made of. Tests hand out
// known ones.
type variates interface {
	// normals fills z with standard normals.
	normals(z []float64)
	chiSquare(df float64) float64
	// gamma has rate 1.
	gamma(shape float64) float64
	dirichlet(concentration, out []float64)
}

type random struct{ *rand.Rand }

// from takes its numbers from math/rand/v2's own generator if rng is nil.
func from(rng *rand.Rand) random {
	if rng == nil {
		rng = rand.New(shared{})
	}
	return random{rng}
}

// shared is that generator, which any number of goroutines can use.
type shared struct{}

func (shared) Uint64() uint64 { return rand.Uint64() }

func (r random) uniform() float64      { return r.Float64() }
func (r random) integer(below int) int { return r.IntN(below) }

// choose shuffles as far as the k-th. For one it is the same as integer(n).
func (r random) choose(n, k int) []int {
	all := make([]int, n)
	for i := range all {
		all[i] = i
	}
	for i := range k {
		j := i + r.IntN(n-i)
		all[i], all[j] = all[j], all[i]
	}
	return all[:k]
}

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

func (r random) normals(z []float64) {
	for i := range z {
		z[i] = r.NormFloat64()
	}
}

func (r random) chiSquare(df float64) float64 { return 2 * r.gamma(df/2) }

func (r random) gamma(shape float64) float64 {
	x, logScale := r.gammaParts(shape)
	if logScale == 0 {
		return x
	}
	return x * math.Exp(logScale)
}

// gammaParts is a gamma variate as x*exp(logScale), since one with a small
// shape is often too small for a float64. Marsaglia and Tsang (2000).
func (r random) gammaParts(shape float64) (x, logScale float64) {
	if shape < 1 {
		// a variate of shape+1 times a uniform to the power 1/shape
		logScale = -r.ExpFloat64() / shape
		shape++
	}
	d := shape - 1.0/3
	c := 1 / math.Sqrt(9*d)
	for {
		z := r.NormFloat64()
		v := 1 + c*z
		if v <= 0 {
			continue
		}
		v = v * v * v
		if u := r.Float64(); u < 1-0.0331*z*z*z*z || math.Log(u) < z*z/2+d*(1-v+math.Log(v)) {
			return d * v, logScale
		}
	}
}

func (r random) dirichlet(concentration, out []float64) {
	largest := math.Inf(-1)
	for i, shape := range concentration {
		x, logScale := r.gammaParts(shape)
		out[i] = math.Log(x) + logScale
		largest = max(largest, out[i])
	}
	total := 0.0
	for i, x := range out {
		out[i] = math.Exp(x - largest)
		total += out[i]
	}
	for i := range out {
		out[i] /= total
	}
}
