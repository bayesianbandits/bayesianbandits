package main

import (
	"math"
	"testing"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

// TestLikePython compares the probability of recommending each article in
// Go with the estimate we saved in learn.py for the same reader.
//
// We wouldn't expect two pulls to give us the same article, even in
// Python. With 100,000 extra draws in each language, though, we'd expect
// the two estimates to be within 0.01 of one another most of the time.
func TestLikePython(t *testing.T) {
	policy := bayesianbandits.NewThompsonSampling().WithPropensitySamples(100_000)
	// We didn't use a reward function in learn.py, so we'll leave off
	// earnings here as well.
	agent, err := bayesianbandits.LoadLipschitzContextualAgent("agent.safetensors", policy, features)
	if err != nil {
		t.Fatal(err)
	}
	examples, err := readExamples("examples.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range examples {
		_, chances, err := agent.PullWithProbabilities([]reader{e.Reader})
		if err != nil {
			t.Fatal(err)
		}
		for i, name := range agent.Tokens() {
			if name != e.Articles[i] {
				t.Fatalf("article %d is %s, but %s in Python", i, name, e.Articles[i])
			}
			if got, want := chances[0][i], e.Chances[i]; math.Abs(got-want) > 0.01 {
				t.Errorf("%s for %+v: chance %.3f, but %.3f in Python", name, e.Reader, got, want)
			}
		}
	}
}
