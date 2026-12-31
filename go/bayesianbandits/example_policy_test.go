package bayesianbandits_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

// explorer lets us use a different epsilon for each visitor in a single pull.
type explorer []float64

func (explorer) SamplesNeeded() int { return 1000 }

func (e explorer) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	if len(e) != len(samples[0]) {
		return nil, fmt.Errorf("%d epsilons for %d contexts", len(e), len(samples[0]))
	}
	var picks [][]int
	for i, epsilon := range e {
		// We'll pass EpsilonGreedy the draws for all the arms, but
		// only for visitor i, so we can use that visitor's epsilon.
		context := make([][][]float64, len(samples))
		for arm := range samples {
			context[arm] = samples[arm][i : i+1]
		}
		pick, err := bayesianbandits.NewEpsilonGreedy().WithEpsilon(epsilon).Select(context, rng, topK)
		if err != nil {
			return nil, err
		}
		picks = append(picks, pick...)
	}
	return picks, nil
}

// ExamplePolicy varies how often we explore depending on whether we've
// seen a visitor before.
//
// Suppose we'd like to pick an ad at random for new visitors and show
// regulars the ad with the higher estimated click-through rate. Since
// our policy gets all the contexts in a pull at once, we can give it an
// epsilon for each visitor in the same order.
func ExamplePolicy() {
	agent, err := bayesianbandits.LoadContextualAgent[string]("testdata/ads.safetensors", bayesianbandits.NewThompsonSampling())
	if err != nil {
		panic(err)
	}
	onPhone := bayesianbandits.Row{Values: []float64{1, 1}}
	visitors := []bayesianbandits.Row{onPhone, onPhone, onPhone, onPhone, onPhone}
	explore := explorer{0, 0, 1, 1, 1} // two regulars followed by three new visitors
	rng := rand.New(rand.NewPCG(1, 2)) // so we can reproduce the output
	ads, err := agent.WithRand(rng).WithPolicy(explore).Pull(visitors)
	if err != nil {
		panic(err)
	}
	fmt.Println(ads)
	// Output: [discount discount adventure discount adventure]
}
