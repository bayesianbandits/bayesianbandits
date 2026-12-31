package bayesianbandits_test

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

// ExampleContextualAgent uses the agent we saved at the end of the README
// quickstart to choose an ad for each of two visitors.
//
// Each ad has its own learner, but we pass both learners the same two
// features, [1, phone]. Notice that we end up serving "adventure" to both
// visitors, even though we were nearly twice as likely to serve "discount"
// to the visitor on a phone.
func ExampleContextualAgent() {
	agent, err := bayesianbandits.LoadContextualAgent[string]("testdata/ads.safetensors", bayesianbandits.NewThompsonSampling())
	if err != nil {
		panic(err)
	}
	visitors := []bayesianbandits.Row{
		{Values: []float64{1, 0}}, // phone = 0 for a visitor on a computer
		{Values: []float64{1, 1}}, // phone = 1 for a visitor on a phone
	}
	rng := rand.New(rand.NewPCG(1, 2)) // so we can reproduce the output
	ads, chances, err := agent.WithRand(rng).PullWithProbabilities(visitors)
	if err != nil {
		panic(err)
	}
	fmt.Println(agent.Tokens())
	for i := range visitors {
		fmt.Printf("%.2f, show %s\n", chances[i], ads[i])
	}
	// Output:
	// [adventure discount]
	// [0.77 0.23], show adventure
	// [0.34 0.66], show adventure
}

// ExampleReward_classes uses a reward function to maximize the number of
// items a customer buys.
//
// Suppose we're choosing between two page layouts and don't have any
// context. In Python, we gave each layout a DirichletClassifier to learn
// how often a customer buys 0, 1 or 2 items.
//
//	learner = DirichletClassifier({0: 1, 1: 1, 2: 1})
//
// Each draw gives us three probabilities. If we drew 0.5, 0.3 and 0.2,
// for example, we'd expect to sell 0 × 0.5 + 1 × 0.3 + 2 × 0.2 = 0.7 items.
// We'll do this calculation for each draw of each layout.
//
// The files in testdata come from testdata/make.py in the repository.
func ExampleReward_classes() {
	agent, err := bayesianbandits.LoadAgent[string]("testdata/layouts.safetensors", bayesianbandits.NewThompsonSampling())
	if err != nil {
		panic(err)
	}
	items := func(_ bayesianbandits.Row, layouts []string, draws [][]float64) error {
		for i, layout := range layouts {
			classes := agent.Learner(layout).Classes() // Python's 0, 1 and 2 are float64s here
			n := len(classes)
			size := len(draws[i]) / n
			for j := range size {
				expected := 0.0
				for c, class := range classes {
					expected += class.(float64) * draws[i][j*n+c]
				}
				// We've already used the probability at index j, so we
				// can overwrite it without affecting the next draw.
				draws[i][j] = expected
			}
			draws[i] = draws[i][:size] // keep just one reward per draw
		}
		return nil
	}
	rng := rand.New(rand.NewPCG(1, 2)) // so we can reproduce the output
	layouts, chances, err := agent.WithReward(items).WithRand(rng).PullWithProbabilities()
	if err != nil {
		panic(err)
	}
	fmt.Println(agent.Tokens())
	fmt.Printf("%.2f, use %s\n", chances[0], layouts[0])
	// Output:
	// [grid list]
	// [0.75 0.25], use grid
}

// ExampleLipschitzContextualAgent chooses a price for each customer to
// maximize revenue.
//
// Our arms are prices, and they share a learner that estimates the
// probability of a sale. In Python we constructed three features for
// each customer and price.
//
//	out[:, 0, i] = 1
//	out[:, 1, i] = customers[:, 0]  # 1 if the customer is a student
//	out[:, 2, i] = price / 10
//
// We're more likely to make a sale at a lower price, but how many more
// sales would we have to make at $5 to bring in as much revenue as we
// would at $10? We'll multiply each draw of the probability of a sale
// by the price to get the expected revenue per customer.
//
// The files in testdata come from testdata/make.py in the repository.
func ExampleLipschitzContextualAgent() {
	type customer struct {
		student bool
		budget  float64
	}
	features := func(c customer, prices []float64) ([]bayesianbandits.Row, error) {
		student := 0.0
		if c.student {
			student = 1
		}
		rows := make([]bayesianbandits.Row, len(prices))
		for i, price := range prices {
			rows[i].Values = []float64{1, student, price / 10}
		}
		return rows, nil
	}
	revenue := func(c customer, prices []float64, sales [][]float64) error {
		for i, price := range prices {
			for j := range sales[i] {
				sales[i][j] *= price
				if price > c.budget {
					sales[i][j] = math.Inf(-1) // rule out prices over budget
				}
			}
		}
		return nil
	}
	agent, err := bayesianbandits.LoadLipschitzContextualAgent("testdata/prices.safetensors", bayesianbandits.NewThompsonSampling(), features)
	if err != nil {
		panic(err)
	}
	rng := rand.New(rand.NewPCG(1, 2)) // so we can reproduce the output
	customers := []customer{{student: false, budget: 10}, {student: true, budget: 50}}
	prices, chances, err := agent.WithReward(revenue).WithRand(rng).PullWithProbabilities(customers)
	if err != nil {
		panic(err)
	}
	fmt.Println(agent.Tokens())
	for i := range customers {
		fmt.Printf("%.2f, ask %v\n", chances[i], prices[i])
	}
	// Output:
	// [5 10 20]
	// [0.00 1.00 0.00], ask 10
	// [0.00 0.44 0.56], ask 20
}

// ExampleLearner_Sample estimates the click-through rate of "discount"
// for visitors on phones.
//
// How certain are we about that estimate? Let's look at the middle 90%
// of the draws from the ad's learner.
func ExampleLearner_Sample() {
	agent, err := bayesianbandits.LoadContextualAgent[string]("testdata/ads.safetensors", bayesianbandits.NewThompsonSampling())
	if err != nil {
		panic(err)
	}
	rng := rand.New(rand.NewPCG(1, 2)) // so we can reproduce the output
	onPhone := bayesianbandits.Row{Values: []float64{1, 1}}
	draws, err := agent.Learner("discount").WithRand(rng).Sample([]bayesianbandits.Row{onPhone}, 1000)
	if err != nil {
		panic(err)
	}
	// Since we passed in just one row, draws[i][0] is our ith draw
	// of the click-through rate for visitors on phones.
	slices.SortFunc(draws, func(a, b []float64) int { return cmp.Compare(a[0], b[0]) })
	fmt.Printf("%.0f%% of visitors on a phone click, or anything from %.0f%% to %.0f%%\n",
		100*draws[500][0], 100*draws[50][0], 100*draws[950][0])
	// Output: 50% of visitors on a phone click, or anything from 20% to 80%
}
