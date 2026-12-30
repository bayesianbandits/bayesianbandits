package bayesianbandits_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

func ExampleLoadLearner() {
	learner, err := bayesianbandits.LoadLearner("../../conformance/models/nig.safetensors")
	if err != nil {
		panic(err)
	}
	// the features Python would give the learner, after any pipeline steps
	row := bayesianbandits.Row{Features: []int{0, 5}, Values: []float64{1, 0.2}}
	rng := rand.New(rand.NewPCG(1, 2)) // for the same output every time
	posterior, err := learner.WithRand(rng).Posterior([]bayesianbandits.Row{row})
	if err != nil {
		panic(err)
	}
	samples, err := posterior.Sample(1000)
	if err != nil {
		panic(err)
	}
	slices.Sort(samples[0])
	fmt.Printf("between %.1f and %.1f with probability 0.9\n", samples[0][50], samples[0][950])
	// Output: between -0.5 and 0.5 with probability 0.9
}

func ExampleReward_classes() {
	policy, err := bayesianbandits.NewThompsonSampling(1000)
	if err != nil {
		panic(err)
	}
	// each arm has a DirichletClassifier for how many items a customer buys
	agent, err := bayesianbandits.LoadAgent[int]("../../conformance/models/agent-dirichlet.safetensors", policy)
	if err != nil {
		panic(err)
	}
	bought := func(arms []int, samples [][]float64) [][]float64 {
		for i, arm := range arms {
			classes := agent.Learner(arm).Classes()
			draws := len(samples[i]) / len(classes)
			for draw := range draws {
				total := 0.0
				for c, chance := range samples[i][draw*len(classes):][:len(classes)] {
					total += chance * classes[c].(float64)
				}
				samples[i][draw] = total // before what is still to be read
			}
			samples[i] = samples[i][:draws]
		}
		return samples
	}
	rng := rand.New(rand.NewPCG(1, 2)) // for the same output every time
	arm, probabilities, err := agent.WithReward(bought).WithRand(rng).PullWithProbabilities()
	if err != nil {
		panic(err)
	}
	fmt.Printf("arm %v, one of %v picked with probabilities %.2f\n", arm, agent.Tokens(), probabilities)
	// Output: arm 20, one of [10 20] picked with probabilities [0.37 0.63]
}

func ExampleLipschitzContextualAgent() {
	policy, err := bayesianbandits.NewThompsonSampling(1000)
	if err != nil {
		panic(err)
	}
	// Python's agent has a price for each arm, and learned what customers pay for
	agent, err := bayesianbandits.LoadLipschitzContextualAgent[float64]("../../conformance/models/agent-lipschitz-gamma.safetensors", policy)
	if err != nil {
		panic(err)
	}
	// one row per arm: here the price is the only feature
	prices := agent.Tokens()
	rows := make([]bayesianbandits.Row, len(prices))
	for i, price := range prices {
		rows[i] = bayesianbandits.Row{Values: []float64{price}}
	}
	// this customer is never charged more than 2
	const limit = 2
	revenue := func(prices []float64, samples [][]float64) [][]float64 {
		for i, price := range prices {
			for draw := range samples[i] {
				if samples[i][draw] *= price; price > limit {
					samples[i][draw] = math.Inf(-1)
				}
			}
		}
		return samples
	}
	rng := rand.New(rand.NewPCG(1, 2)) // for the same output every time
	price, probabilities, err := agent.WithReward(revenue).WithRand(rng).PullWithProbabilities(rows)
	if err != nil {
		panic(err)
	}
	fmt.Printf("charge %v, one of %v picked with probabilities %.2f\n", price, prices, probabilities)
	// Output: charge 1, one of [3 1 2] picked with probabilities [0.00 0.76 0.24]
}

// TestReadmeServer compiles the server in the README.
func TestReadmeServer(t *testing.T) {
	readme, err := os.ReadFile("README.md")
	if err != nil {
		t.Fatal(err)
	}
	_, server, _ := strings.Cut(string(readme), "```go\npackage main\n")
	server, _, found := strings.Cut(server, "```\n")
	if !found {
		t.Fatal("no server in the README")
	}
	here, err := filepath.Abs(".")
	if err != nil {
		t.Fatal(err)
	}
	const module = "github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
	folder := t.TempDir()
	for name, text := range map[string]string{
		"main.go": "package main\n" + server,
		"go.mod":  fmt.Sprintf("module server\n\ngo 1.22\n\nrequire %s v0.0.0\n\nreplace %s => %q\n", module, module, here),
	} {
		if err := os.WriteFile(filepath.Join(folder, name), []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	vet := exec.Command("go", "vet", ".")
	vet.Dir = folder
	if out, err := vet.CombinedOutput(); err != nil {
		t.Errorf("%v\n%s", err, out)
	}
}
