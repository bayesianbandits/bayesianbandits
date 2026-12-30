package bayesianbandits

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// mistakes are plausible errors, each one edit to the source. TestCases has to
// fail with any of them in place, or the cases have a gap. The cases replay
// random.go's choices, so its own mistakes are for the tests that count what it does.
var mistakes = []struct{ name, file, right, wrong string }{
	{"tie to the later arm", "policy.go", "!(score > bar)", "!(score >= bar)"},
	{"tie in a slate to the later arm", "policy.go", "score > r.scores[at-1]", "score >= r.scores[at-1]"},
	{"NaN is the best score", "policy.go", "score = math.Inf(-1)", "score = math.Inf(1)"},
	{"slate longer than the arms", "policy.go", "return min(max(topK, 1), len(samples)), nil", "return max(topK, 1), nil"},

	{"deciding draw not counted", "thompson_sampling.go", "addPicks(wins, picks, 1)", "addPicks(wins, picks, 0)"},
	{"counts over one draw too few", "thompson_sampling.go", "float64(p.propensitySamples + 1)", "float64(p.propensitySamples)"},
	{"bar for the first slot, not the last", "thompson_sampling.go", "bar[i] = top[len(top)-1].score", "bar[i] = top[0].score"},
	{"draws without enough scores skipped", "thompson_sampling.go", "addPicks(wins, rankDraw(draws, i, c.slots), 1)", ""},
	{"last extra draw skipped", "thompson_sampling.go", "left > 0; left -= batch", "left > 1; left -= batch"},
	{"block after the first repeated", "thompson_sampling.go", "row[start:end] {", "row[:end-start] {"},
	{"new best kept with the wrong arm", "thompson_sampling.go", "math.Float64frombits(bits), by", "math.Float64frombits(bits), max(by, arm)"},

	{"lower order statistic", "upper_confidence_bound.go", "if fraction == 0 {", "if fraction >= 0 {"},
	{"quantile over n, not n-1", "upper_confidence_bound.go", "position := q * float64(len(x)-1)", "position := q * float64(len(x))"},
	{"arm skipped that could just win", "upper_confidence_bound.go", "return within <= limit", "return within < limit"},
	{"arm with NaN skipped", "upper_confidence_bound.go", "if x <= bar {", "if !(x > bar) {"},
	{"caller's draws reordered", "upper_confidence_bound.go", "copy(scratch, row)", "scratch = row"},
	{"wrong number of draws asked for", "upper_confidence_bound.go", "return p.samples }", "return 1 }"},
	{"NaN moved with the smallest", "upper_confidence_bound.go", "if v < pivot {", "if !(v >= pivot) {"},
	{"NaN above the quantile ignored", "upper_confidence_bound.go", "if !(v > b) {", "if v < b || b != b {"},

	{"greedy arm not explored", "epsilon_greedy.go", "addPicks(probabilities, picks, 1-p.epsilon)", "addPicks(probabilities, picks, 1-p.epsilon-p.epsilon/float64(arms))"},
	{"explores when it should not", "epsilon_greedy.go", "rng.uniform() < p.epsilon", "rng.uniform() > p.epsilon"},
	{"explores one arm of a slate", "epsilon_greedy.go", "picks = rng.choose(arms, slots)", "picks[0] = rng.integer(arms)"},

	{"draw counted twice in a mean", "policy.go", "h += x[7]", "h += x[6]"},
	{"no eta", "exp3a.go", "math.Exp(p.eta * gap)", "math.Exp(gap)"},
	{"overflowed best arm", "exp3a.go", "if mean != best {", "if true {"},
	{"NaN mean kept", "exp3a.go", "weights[arm] = math.Inf(-1)", "weights[arm] = mean"},
	{"gamma added, not mixed", "exp3a.go", "weights[arm]*(1-p.gamma)/total", "weights[arm]/total"},
	{"underflowed slates in weight order", "exp3a.go", "slate[slot] = positive[i]", "slate[slot] = positive[i*0+slot]"},
	{"underflowed slots all even", "exp3a.go", "if w == 0 {", "if w < 0 {"},
	{"first slot repeated", "exp3a.go", "out[m][arm] += d * both", "out[m][arm] = out[0][arm] + 0*d*both"},
	{"arm races itself", "exp3a.go", "after := ahead[arm], behind[arm+1]", "after := ahead[arm], behind[arm]"},
	{"time steps too long", "exp3a.go", "logStep = 0.25", "logStep = 0.3"},
	{"tiny weight overflows the clock", "exp3a.go", "w*half*half", "w*(half*half)"},

	{"tied draw to every winner", "information_directed_sampling.go", "split[i].share = 1 / float64(len(split))", "split[i].share = 1"},
	{"tied draw to the first winner", "information_directed_sampling.go", "if x < best[i] {", "if x <= best[i] {"},
	{"tied draw to the first winner of a later slot", "information_directed_sampling.go", "p.alive[arm] && x >= best", "p.alive[arm] && x > best"},
	{"winners kept after a slot", "information_directed_sampling.go", "if slot > 0 {", "if false {"},
	{"no regret but no zero ratio", "information_directed_sampling.go", "if v.regret == 0 {", "if v.regret < 0 {"},
	{"gain not centred", "information_directed_sampling.go", "moved := given[i]/n - mean", "moved := given[i]/n - 0*mean"},
	{"ratio without the square", "information_directed_sampling.go", "r = v.regret * v.regret / v.gain", "r = v.regret / v.gain"},
	{"never mixes", "information_directed_sampling.go", "if !(q > 0 && q < 1) ||", "if true ||"},
	{"mixture the wrong way round", "information_directed_sampling.go", "mixture{a.arm, b.arm, q}, r", "mixture{a.arm, b.arm, 1 - q}, r"},
	{"frontier keeps dominated arms", "information_directed_sampling.go", "cmp.Compare(b.gain, a.gain)", "cmp.Compare(a.gain, b.gain)"},
	{"played arm stays in the slate", "information_directed_sampling.go", "alive[arm] = false", "alive[arm] = true"},
	{"slots conditional on the slate played", "information_directed_sampling.go", "if !probabilities {", "if true {"},
	{"paths to the same arms overwritten", "information_directed_sampling.go", "paths[i].weight += add.weight", "paths[i].weight = add.weight"},
	{"overflow kept", "information_directed_sampling.go", "\tif overflowed == nil {\n\t\treturn samples", "\tif true {\n\t\treturn samples"},
	{"overflow replaced by the first draw", "information_directed_sampling.go", "good[rng.integer(len(good))]", "good[0*rng.integer(len(good))]"},
	{"overflow replaced in one arm only", "information_directed_sampling.go", "out[arm][i] = samples[arm][from]", "if math.IsNaN(out[arm][i]) || math.IsInf(out[arm][i], 0) {\nout[arm][i] = samples[arm][from]\n}"},
	{"least regret ignored once resolved", "information_directed_sampling.go", "single = least", "single = 0"},

	{"weights not rescaled after a pick", "random.go", "cumulative/total > u", "cumulative > u"},
	{"tiny weights rounded away", "random.go", "cumulative/total > u", "cumulative > u*total"},
	{"arm without weight picked", "random.go", "cumulative/total > u", "cumulative/total >= u"},
	{"arm drawn twice", "random.go", "left[picks[slot]] = 0", "left[picks[slot]] *= 1"},
	{"explores the first arms only", "random.go", "r.Perm(n)[:k]", "r.Perm(k)"},
	{"explores in runs", "random.go", "return r.Perm(n)[:k]", "p := r.Perm(n)[:k]; for i := range p { p[i] = (p[0] + i) % n }; return p"},
	{"last arm never explored", "random.go", "r.IntN(below)", "r.IntN(max(1, below-1))"},
}

func TestMistakesAreCaught(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the package once per mistake")
	}
	for _, m := range mistakes {
		t.Run(m.name, func(t *testing.T) {
			t.Parallel()
			source, err := os.ReadFile(m.file)
			if err != nil {
				t.Fatal(err)
			}
			if n := strings.Count(string(source), m.right); n != 1 {
				t.Fatalf("%q is in %s %d times, want once: update this mistake", m.right, m.file, n)
			}
			wrong := filepath.Join(t.TempDir(), m.file)
			overlay := filepath.Join(t.TempDir(), "overlay.json")
			path, _ := filepath.Abs(m.file)
			text, _ := json.Marshal(map[string]any{"Replace": map[string]string{path: wrong}})
			for name, content := range map[string][]byte{
				wrong:   []byte(strings.Replace(string(source), m.right, m.wrong, 1)),
				overlay: text,
			} {
				if err := os.WriteFile(name, content, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			test := "TestCases"
			if m.file == "random.go" {
				test = "Test(PicksFollowProbabilities|RandomSlates)"
			}
			out, err := exec.Command("go", "test", "-count=1", "-vet=off", "-timeout=60s", "-overlay", overlay, "-run", "^"+test+"$", ".").CombinedOutput()
			if err == nil {
				t.Errorf("%s passed", test)
			} else if !strings.Contains(string(out), "--- FAIL: Test") && !strings.Contains(string(out), "panic:") {
				t.Errorf("did not run:\n%s", out)
			}
		})
	}
}
