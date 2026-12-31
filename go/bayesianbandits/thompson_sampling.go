package bayesianbandits

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// ThompsonSampling draws one reward per arm and pulls the arm with the
// highest draw.
//
// Suppose we've served an ad three times and haven't gotten a single click.
// How certain are we that it has a lower click-through rate than the other
// ad? With so few impressions, the draws for the first ad can vary quite a
// bit, so we'll still serve it some of the time.
//
// As we collect more data and become more certain about which ad is better,
// we'll serve it almost all the time. Thompson sampling is usually a good
// first choice.
//
// See [NewThompsonSampling] for the defaults and [Policies] for a comparison
// with the other policies.
//
// [Policies]: https://bayesianbandits.readthedocs.io/en/latest/math/policies.html
type ThompsonSampling struct{ propensitySamples int }

// NewThompsonSampling returns a [ThompsonSampling] policy that uses 10,000
// extra draws to estimate the probability of pulling each arm. See
// [ThompsonSampling.WithPropensitySamples].
func NewThompsonSampling() ThompsonSampling {
	return ThompsonSampling{propensitySamples: 10_000}
}

// WithPropensitySamples returns a copy of the policy that uses n extra draws
// to estimate selection probabilities, also called propensities.
//
// We only make these draws if you ask for probabilities, and by then
// we've already chosen the arm. With 10,000 extra draws we're typically
// within 0.01 of the true probability. Using 1,000 is faster and usually
// gets us within 0.03.
//
// We count the draw that determined the choice, so the chosen arm's estimated
// probability is at least 1/(n+1). If you weight observations by
// 1/probability to evaluate another policy, you'll give too little weight to
// choices whose true probability falls below that minimum.
func (p ThompsonSampling) WithPropensitySamples(n int) ThompsonSampling {
	p.propensitySamples = n
	return p
}

func (p ThompsonSampling) extraDraws() int { return p.propensitySamples }

func (p ThompsonSampling) check() error {
	return checkCount("ThompsonSampling", "propensity samples", p.propensitySamples)
}

// SamplesNeeded returns 1 since the agent only needs one draw per arm to make
// a choice.
func (p ThompsonSampling) SamplesNeeded() int { return 1 }

// Select returns the arm indices in decreasing order of the first draw for
// each arm. See [Policy] for how to index samples.
func (p ThompsonSampling) Select(samples [][][]float64, _ *rand.Rand, topK int) ([][]int, error) {
	if err := p.check(); err != nil {
		return nil, fmt.Errorf("bayesianbandits: %w", err)
	}
	picks, _, err := eachContext(samples, func(_ int, draws [][]float64) ([]int, [][]float64, error) {
		slots, err := checkSamples(draws, topK)
		if err != nil {
			return nil, nil, err
		}
		return rankDraw(draws, 0, slots), nil, nil
	})
	return picks, err
}

// rankDraw is the k best arms in one draw.
func rankDraw(samples [][]float64, draw, k int) []int {
	best := newRanking(k)
	for arm, row := range samples {
		best.offer(arm, row[draw])
	}
	return best.arms
}

// SelectWithProbabilities returns the arm indices and estimates the
// probability of each arm occupying each position.
//
// We count how often each arm occupies each position across the original
// draw and the extra samples we get from draw. Since the original draw
// counts, the probability of the arm we chose for each position is always
// positive. SelectWithProbabilities returns an error if draw is nil.
func (p ThompsonSampling) SelectWithProbabilities(samples [][][]float64, _ *rand.Rand, draw DrawFunc, topK int) ([][]int, [][][]float64, error) {
	picks, err := p.Select(samples, nil, topK)
	if err != nil {
		return nil, nil, err
	}
	if draw == nil {
		return nil, nil, errors.New("bayesianbandits: ThompsonSampling needs draw to estimate probabilities")
	}
	arms, contexts, slots, extra := len(samples), len(picks), len(picks[0]), p.extraDraws()
	wins := make([][][]float64, contexts)
	for i, slate := range picks {
		wins[i] = newTable(slots, arms)
		addPicks(wins[i], slate, 1)
	}
	batch := min(extra, max(fewestDraws, drawCells/(arms*contexts)))
	counter := newWinCounter(slots)
	for left := extra; left > 0; left -= batch {
		size := min(batch, left)
		more, err := draw(size)
		if err != nil {
			return nil, nil, err
		}
		if len(more) != arms || len(more[0]) != contexts {
			return nil, nil, fmt.Errorf("bayesianbandits: asked draw for %d arms in %d contexts, and it gave others", arms, contexts)
		}
		_, _, err = eachContext(more, func(i int, draws [][]float64) ([]int, [][]float64, error) {
			if _, err := checkSamples(draws, 0); err != nil {
				return nil, nil, err
			}
			if len(draws[0]) != size {
				return nil, nil, fmt.Errorf("bayesianbandits: asked draw for %d draws, got %d", size, len(draws[0]))
			}
			counter.count(draws, wins[i])
			return nil, nil, nil
		})
		if err != nil {
			return nil, nil, err
		}
	}
	for _, table := range wins {
		for _, slot := range table {
			for arm := range slot {
				slot[arm] /= float64(extra + 1)
			}
		}
	}
	return picks, wins, nil
}

// countBlock is how many draws are ranked at once, so that their best arms stay
// in the nearest cache.
const countBlock = 128

// A winCounter ranks the arms in many draws. It goes through a block of draws
// one arm at a time, in the order they lie in memory.
type winCounter struct {
	slots int
	best  []scored  // each draw's best arms so far, slots of them in a row
	bar   []float64 // each draw's last score in best
}

type scored struct {
	score float64
	arm   int
}

func newWinCounter(slots int) *winCounter {
	return &winCounter{slots, make([]scored, countBlock*slots), make([]float64, countBlock)}
}

// count adds each draw's ranking to wins[slot][arm].
func (c *winCounter) count(draws, wins [][]float64) {
	for start := 0; start < len(draws[0]); start += countBlock {
		end := min(start+countBlock, len(draws[0]))
		if c.slots == 1 {
			c.findBest(draws, start, end)
		} else {
			c.findSlates(draws, start, end)
		}
		for i := start; i < end; i++ {
			top := c.best[(i-start)*c.slots:][:c.slots]
			if top[len(top)-1].arm < 0 { // the rest are all NaN or -Inf
				addPicks(wins, rankDraw(draws, i, c.slots), 1)
				continue
			}
			for slot, s := range top {
				wins[slot][s.arm]++
			}
		}
	}
}

func (c *winCounter) findSlates(draws [][]float64, start, end int) {
	bar := c.bar[:end-start]
	for i := range bar {
		bar[i] = math.Inf(-1)
	}
	for i := range c.best {
		c.best[i] = scored{math.Inf(-1), -1}
	}
	for arm, row := range draws {
		for i, x := range row[start:end] {
			if !(x > bar[i]) {
				continue
			}
			// every score x beats moves down one, and x goes above them;
			// going through all of them avoids a branch on each
			top := c.best[i*c.slots:][:c.slots]
			at := len(top) - 1
			for j := len(top) - 2; j >= 0; j-- {
				pair := top[j : j+2]
				down := 0
				if x > pair[0].score {
					down = 1
				}
				pair[down] = pair[0]
				at -= down
			}
			top[at] = scored{x, arm}
			bar[i] = top[len(top)-1].score
		}
	}
}

func (c *winCounter) findBest(draws [][]float64, start, end int) {
	var arms [countBlock]int
	best, who := c.bar[:end-start], arms[:end-start]
	for i := range best {
		best[i], who[i] = math.Inf(-1), -1
	}
	for arm, row := range draws {
		row = row[start:end]
		if arm < 12 { // often a new best: too unpredictable to branch on
			for i, x := range row {
				bits, by := math.Float64bits(best[i]), who[i]
				if new := math.Float64bits(x); x > best[i] {
					bits, by = new, arm
				}
				best[i], who[i] = math.Float64frombits(bits), by
			}
			continue
		}
		for i, x := range row {
			if x > best[i] {
				best[i], who[i] = x, arm
			}
		}
	}
	for i, arm := range who {
		c.best[i] = scored{best[i], arm}
	}
}
