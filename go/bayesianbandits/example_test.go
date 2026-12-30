package bayesianbandits_test

import (
	"cmp"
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
	samples, err := learner.WithRand(rng).Sample([]bayesianbandits.Row{row}, 1000)
	if err != nil {
		panic(err)
	}
	slices.SortFunc(samples, func(a, b []float64) int { return cmp.Compare(a[0], b[0]) })
	fmt.Printf("between %.1f and %.1f with probability 0.9\n", samples[50][0], samples[950][0])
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
	bought := func(samples [][][]float64, arms []int, _ []bayesianbandits.Row) ([][][]float64, error) {
		for i, arm := range arms {
			classes := agent.Learner(arm).Classes()
			for context, row := range samples[i] {
				draws := len(row) / len(classes)
				for draw := range draws {
					total := 0.0
					for c, chance := range row[draw*len(classes):][:len(classes)] {
						total += chance * classes[c].(float64)
					}
					row[draw] = total // before what is still to be read
				}
				samples[i][context] = row[:draws]
			}
		}
		return samples, nil
	}
	rng := rand.New(rand.NewPCG(1, 2)) // for the same output every time
	arms, probabilities, err := agent.WithReward(bought).WithRand(rng).PullWithProbabilities()
	if err != nil {
		panic(err)
	}
	fmt.Printf("arm %v, one of %v picked with probabilities %.2f\n", arms[0], agent.Tokens(), probabilities[0])
	// Output: arm 20, one of [10 20] picked with probabilities [0.37 0.63]
}

func ExampleLipschitzContextualAgent() {
	policy, err := bayesianbandits.NewThompsonSampling(1000)
	if err != nil {
		panic(err)
	}
	type customer struct{ limit float64 } // the most to charge
	// The arms are prices, and what Python's agent learned depends on nothing else
	features := func(customers []customer, prices []float64) (rows []bayesianbandits.Row, err error) {
		for _, price := range prices {
			for range customers {
				rows = append(rows, bayesianbandits.Row{Values: []float64{price}})
			}
		}
		return rows, nil
	}
	revenue := func(samples [][][]float64, prices []float64, customers []customer) ([][][]float64, error) {
		for i, price := range prices {
			for j, customer := range customers {
				for draw := range samples[i][j] {
					if samples[i][j][draw] *= price; price > customer.limit {
						samples[i][j][draw] = math.Inf(-1)
					}
				}
			}
		}
		return samples, nil
	}
	agent, err := bayesianbandits.LoadLipschitzContextualAgent("../../conformance/models/agent-lipschitz-gamma.safetensors", policy, features)
	if err != nil {
		panic(err)
	}
	rng := rand.New(rand.NewPCG(1, 2)) // for the same output every time
	customers := []customer{{limit: 2}, {limit: 9}}
	prices, probabilities, err := agent.WithReward(revenue).WithRand(rng).PullWithProbabilities(customers)
	if err != nil {
		panic(err)
	}
	for i, price := range prices {
		fmt.Printf("charge %v, one of %v picked with probabilities %.2f\n", price, agent.Tokens(), probabilities[i])
	}
	// Output:
	// charge 1, one of [3 1 2] picked with probabilities [0.00 0.71 0.29]
	// charge 3, one of [3 1 2] picked with probabilities [0.71 0.21 0.08]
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
