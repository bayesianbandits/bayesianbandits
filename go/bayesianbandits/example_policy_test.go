package bayesianbandits_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

// explorer is EpsilonGreedy with an epsilon for each context of a pull.
type explorer []float64

func (explorer) SamplesNeeded() int { return 1000 }

func (e explorer) Select(samples [][][]float64, rng *rand.Rand, topK int) ([][]int, error) {
	if len(e) != len(samples[0]) {
		return nil, fmt.Errorf("%d epsilons for %d contexts", len(e), len(samples[0]))
	}
	var picks [][]int
	for i, epsilon := range e {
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

// A policy of your own gets all contexts of a pull at once.
func ExamplePolicy() {
	features := func(_ string, prices []float64) ([]bayesianbandits.Row, error) {
		rows := make([]bayesianbandits.Row, len(prices))
		for i, price := range prices {
			rows[i].Values = []float64{price}
		}
		return rows, nil
	}
	agent, err := bayesianbandits.LoadLipschitzContextualAgent("../../conformance/models/agent-lipschitz-gamma.safetensors", bayesianbandits.NewThompsonSampling(), features)
	if err != nil {
		panic(err)
	}
	rng := rand.New(rand.NewPCG(1, 2)) // for the same output every time
	customers := []string{"regular", "regular", "new", "new", "new"}
	explore := explorer{0, 0, 1, 1, 1}
	prices, err := agent.WithRand(rng).WithPolicy(explore).Pull(customers)
	if err != nil {
		panic(err)
	}
	fmt.Println(prices)
	// Output: [1 1 2 1 3]
}
