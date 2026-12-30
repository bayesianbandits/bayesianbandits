package bayesianbandits

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
)

type drawCase struct {
	ID        string
	File      string
	Features  int
	Rows      [][][2]float64
	Decisions []decision
	Expect    struct {
		Refused    bool
		Link       string
		Mean       []float64
		Covariance [][]float64
		Response   []float64
		Classes    []any
		Samples    json.RawMessage
	}
}

// readCases reads every case in one of the conformance folders.
func readCases[C any](t testing.TB, kind string) []C {
	files, err := filepath.Glob(filepath.Join(folder, kind, "*.json"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no %s cases found: %v", kind, err)
	}
	var out []C
	for _, file := range files {
		text, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var cases []C
		if err := json.Unmarshal(text, &cases); err != nil {
			t.Fatal(file, err)
		}
		out = append(out, cases...)
	}
	return out
}

func drawCases(t testing.TB) []drawCase { return readCases[drawCase](t, "draws") }

func modelPath(file string) string { return filepath.Join(folder, "models", file) }

func (c drawCase) rows(sparse bool) []Row { return makeRows(c.Rows, c.Features, sparse) }

// makeRows is a case's rows, sparse or with every feature.
func makeRows(cells [][][2]float64, features int, sparse bool) []Row {
	out := make([]Row, len(cells))
	for i, pairs := range cells {
		if out[i].Features = []int{}; !sparse {
			out[i] = Row{Values: make([]float64, features)}
		}
		for _, p := range pairs {
			if sparse {
				out[i].Features = append(out[i].Features, int(p[0]))
				out[i].Values = append(out[i].Values, p[1])
			} else {
				out[i].Values[int(p[0])] += p[1]
			}
		}
	}
	return out
}

// known hands out the case's decisions. Each normal is 1 in one draw and 0 in
// the others, so that draw's distance from the mean is one column of a square
// root of the covariance, and the last draw is the mean.
type known struct {
	t    *testing.T
	c    drawCase
	used int
}

func (k *known) normals(z []float64) {
	clear(z)
	if k.used >= len(z)-1 {
		k.t.Fatalf("more than %d normals", len(z)-1)
	}
	z[k.used] = 1
	k.used++
}

func (k *known) chiSquare(df float64) float64 {
	if len(k.c.Decisions) != 1 || !within(df, k.c.Decisions[0].DF, 1) {
		k.t.Fatalf("asked for a chi-square of %v, recorded %+v", df, k.c.Decisions)
	}
	return k.c.Decisions[0].ChiSquare
}

func (k *known) gamma(float64) float64    { panic("asked for a gamma") }
func (k *known) dirichlet(_, _ []float64) { panic("asked for a dirichlet") }

func within(got, want, scale float64) bool {
	return math.Abs(got-want) <= 1e-9*max(scale, math.Abs(want))
}

func TestDrawCases(t *testing.T) {
	for _, c := range drawCases(t) {
		t.Run(c.ID, func(t *testing.T) {
			learner, err := LoadLearner(modelPath(c.File))
			if c.Expect.Refused {
				if err == nil {
					t.Fatal("loaded a model this language cannot draw from")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if fmt.Sprint(learner.Classes()) != fmt.Sprint(c.Expect.Classes) {
				t.Errorf("classes %v, want %v", learner.Classes(), c.Expect.Classes)
			}
			for _, sparse := range []bool{true, false} {
				p, err := learner.Posterior(c.rows(sparse))
				if err != nil {
					t.Fatal(err)
				}
				if l, ok := p.law.(*gaussianLaw); ok {
					compareResponse(t, c, l)
				} else {
					compareSamples(t, c, p)
				}
			}
			// all the rows, then each one and each pair, which depend on less of L
			subsets := [][]int{nil}
			for i := range c.Expect.Mean {
				subsets[0] = append(subsets[0], i)
				subsets = append(subsets, []int{i})
				for j := range i + 1 {
					subsets = append(subsets, []int{j, i})
				}
			}
			for _, some := range subsets {
				var rows []Row
				for _, r := range some {
					rows = append(rows, c.rows(len(some)%2 == 0)[r])
				}
				if len(rows) > 0 {
					p, err := learner.Posterior(rows)
					if err != nil {
						t.Fatal(err)
					}
					l := p.law.(*gaussianLaw)
					compareLaw(t, c, some, "weights", l.fillFromWeights)
					l.reduce()
					compareLaw(t, c, some, "root", l.fillFromRoot)
				}
			}
		})
	}
}

type fill func(out [][]float64, size int, chance variates)

// compareLaw checks draws of the case's rows, of which out has only some.
func compareLaw(t *testing.T, c drawCase, some []int, route string, fill fill) {
	t.Helper()
	const draws = batch // more than any case has normals
	out := newTable(len(some), draws)
	fill(out, draws, &known{t: t, c: c})
	for i, r := range some {
		mean := out[i][draws-1]
		if want := c.Expect.Mean[r]; !within(mean, want, 1) {
			t.Errorf("rows %v by %s: row %d has mean %v, want %v", some, route, r, mean, want)
		}
		for j, q := range some {
			got := 0.0
			for d := range draws {
				got += (out[i][d] - mean) * (out[j][d] - out[j][draws-1])
			}
			want := c.Expect.Covariance
			if math.Abs(got-want[r][q]) > 1e-9*math.Sqrt(want[r][r]*want[q][q]) {
				t.Errorf("rows %v by %s: rows %d and %d have covariance %v, want %v", some, route, r, q, got, want[r][q])
			}
		}
	}
}

// noChance makes every draw the mean.
type noChance struct{ *known }

func (noChance) normals(z []float64) { clear(z) }

func compareResponse(t *testing.T, c drawCase, l *gaussianLaw) {
	out := newTable(len(c.Rows), 2)
	l.fill(out, 2, noChance{&known{t: t, c: c}})
	for i, want := range c.Expect.Response {
		for _, got := range out[i] {
			if !within(got, want, 0) && math.Abs(got-want) > 1e-300 {
				t.Errorf("row %d has response %v, want %v", i, got, want)
			}
		}
	}
}

func compareSamples(t *testing.T, c drawCase, p *Posterior) {
	const draws = 2
	out := newTable(p.rows, draws*p.outputs)
	r := &replay{t, c.Decisions}
	p.law.fill(out, draws, r)
	if len(r.left) > 0 {
		t.Errorf("decisions not used: %+v", r.left)
	}
	var want [][]float64
	if p.outputs == 1 {
		if err := json.Unmarshal(c.Expect.Samples, &want); err != nil {
			t.Fatal(err)
		}
	} else {
		var nested [][][]float64
		if err := json.Unmarshal(c.Expect.Samples, &nested); err != nil {
			t.Fatal(err)
		}
		for _, row := range nested {
			want = append(want, slices.Concat(row...))
		}
	}
	for i := range want {
		if !near(out[i], want[i]) {
			t.Errorf("row %d drew %v, want %v", i, out[i], want[i])
		}
	}
}

func findCase(t testing.TB, id string) (drawCase, *Learner) {
	for _, c := range drawCases(t) {
		if c.ID == id {
			learner, err := LoadLearner(modelPath(c.File))
			if err != nil {
				t.Fatal(err)
			}
			return c, learner
		}
	}
	t.Fatalf("no case called %s", id)
	return drawCase{}, nil
}

// counting gives draw n a chi-square of n+1 and every normal the value 1.
type counting struct {
	*known
	draws int
}

func (*counting) normals(z []float64) {
	for i := range z {
		z[i] = 1
	}
}

func (k *counting) chiSquare(float64) float64 {
	k.draws++
	return float64(k.draws)
}

// TestEveryDrawHasItsOwnNoise also shows that every place in the output is
// filled, since the cases stay within one batch.
func TestEveryDrawHasItsOwnNoise(t *testing.T) {
	const draws = 2*batch + 40
	for _, id := range []string{"draws-nig-few", "draws-nig-many"} {
		c, learner := findCase(t, id)
		p, err := learner.Posterior(c.rows(true))
		if err != nil {
			t.Fatal(err)
		}
		l := p.law.(*gaussianLaw)
		l.reduce()
		for route, fill := range map[string]fill{"weights": l.fillFromWeights, "root": l.fillFromRoot} {
			out := newTable(len(c.Rows), draws)
			fill(out, draws, &counting{})
			for r, row := range out {
				first := row[0] - c.Expect.Mean[r]
				for d, x := range row {
					if want := c.Expect.Mean[r] + first/math.Sqrt(float64(d+1)); !within(x, want, 1) {
						t.Fatalf("%s %s: row %d draw %d is %v, want %v", id, route, r, d, x, want)
					}
				}
			}
		}
	}
}

// TestSamplesFollowThePosterior uses real random numbers, many draws at once
// and one at a time.
func TestSamplesFollowThePosterior(t *testing.T) {
	const draws = 100_000
	for _, id := range []string{"draws-nig-few", "draws-nig-many"} {
		c, learner := findCase(t, id)
		rng := rand.New(rand.NewPCG(1, 2))
		p, err := learner.Posterior(c.rows(true))
		if err != nil {
			t.Fatal(err)
		}
		single := newTable(len(c.Rows), draws)
		for d := range draws {
			one, err := p.Sample(1, rng)
			if err != nil {
				t.Fatal(err)
			}
			for r := range one {
				single[r][d] = one[r][0]
			}
		}
		many, err := p.Sample(draws, rng)
		if err != nil {
			t.Fatal(err)
		}
		// the case's covariance is for one chi-square
		noise := c.Decisions[0]
		spread := noise.ChiSquare / (noise.DF - 2)
		for route, samples := range map[string][][]float64{"single": single, "many": many} {
			for i := range samples {
				for j := range i + 1 {
					covariance := 0.0
					for d := range draws {
						covariance += (samples[i][d] - c.Expect.Mean[i]) * (samples[j][d] - c.Expect.Mean[j]) / draws
					}
					full := c.Expect.Covariance
					limit := 0.025 * spread * math.Sqrt(full[i][i]*full[j][j])
					if math.Abs(covariance-spread*full[i][j]) > limit {
						t.Errorf("%s %s: rows %d and %d have covariance %.4f, want %.4f", id, route, i, j, covariance, spread*full[i][j])
					}
				}
			}
		}
	}
}

func TestOneDrawTakesOneSolve(t *testing.T) {
	c, learner := findCase(t, "draws-nig-few")
	p, err := learner.Posterior(c.rows(true))
	if err != nil {
		t.Fatal(err)
	}
	for _, size := range []int{1, 100} {
		if _, err := p.Sample(size, rand.New(rand.NewPCG(1, 1))); err != nil {
			t.Fatal(err)
		}
		if reduced := p.law.(*gaussianLaw).root != nil; reduced != (size > 1) {
			t.Errorf("%d draws: a solve per row %v", size, reduced)
		}
	}
}

// TestDependentRows factorizes covariances of more rows than features, whose
// pivots are rounding errors once the features run out.
func TestDependentRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	for range 3000 {
		rows, features := 3+rng.IntN(20), 1+rng.IntN(3)
		b, c := newTable(rows, features), newTable(rows, rows)
		for i := range b {
			for k := range b[i] {
				b[i][k] = rng.NormFloat64()
			}
			for j := range i + 1 {
				c[i][j] = dot(b[i], b[j])
			}
		}
		factorize(c)
		for i := range b {
			for j := range i + 1 {
				got, want := dot(c[i][:j+1], c[j][:j+1]), dot(b[i], b[j])
				if math.Abs(got-want) > 1e-9*math.Sqrt(dot(b[i], b[i])*dot(b[j], b[j])) {
					t.Fatalf("%d rows of %d features: covariance %v, want %v", rows, features, got, want)
				}
			}
		}
	}
}

// TestScratchFitsEveryModel uses one solver for models of different sizes, whose
// features are all independent.
func TestScratchFitsEveryModel(t *testing.T) {
	s := &solver{}
	for _, n := range []int{10, 200, 64, 130, 1000} {
		g := &gaussian{mean: make([]float64, n), values: make([]float64, n), first: make([]int, n+1)}
		for j := range n {
			g.values[j], g.first[j+1] = 1, j+1
			g.below, g.start = append(g.below, int32(j)), append(g.start, j)
		}
		if s.reach(g, []int32{int32(n - 1), 3}); !slices.Equal(s.reached, []int32{3, int32(n - 1)}) {
			t.Errorf("%d features: reached %v", n, s.reached)
		}
	}
}

func TestLearnerIsShared(t *testing.T) {
	c, learner := findCase(t, "draws-normal-fill-many")
	draw := func(seed uint64, size int) string {
		p, err := learner.Posterior(c.rows(seed%2 == 0))
		if err != nil {
			return err.Error()
		}
		samples, err := p.Sample(size, rand.New(rand.NewPCG(seed, 0)))
		return fmt.Sprint(samples, err)
	}
	var group sync.WaitGroup
	for worker := range uint64(8) {
		group.Add(1)
		go func() {
			defer group.Done()
			for i := range uint64(50) {
				if size := 1 + 9*int(i%2); draw(i, size) != draw(i, size) {
					t.Errorf("worker %d: the same seed drew differently", worker)
				}
			}
		}()
	}
	group.Wait()
}

func TestBadRows(t *testing.T) {
	_, normal := findCase(t, "draws-normal-few")
	_, unfitted := findCase(t, "draws-normal-unfitted-few")
	_, gamma := findCase(t, "draws-gamma-all")
	for name, c := range map[string]struct {
		learner *Learner
		rows    []Row
	}{
		"no rows":                 {normal, nil},
		"uneven":                  {normal, []Row{{[]int{1, 2}, []float64{1}}}},
		"NaN":                     {normal, []Row{{[]int{1}, []float64{math.NaN()}}}},
		"infinite":                {gamma, []Row{{nil, []float64{math.Inf(1)}}}},
		"feature past the end":    {normal, []Row{{[]int{12}, []float64{0}}}},
		"negative feature":        {unfitted, []Row{{[]int{-1}, []float64{1}}}},
		"too few features":        {normal, []Row{{nil, make([]float64, 11)}}},
		"grouped by two features": {gamma, []Row{{nil, []float64{1, 2}}}},
		"grouped by feature 1":    {gamma, []Row{{[]int{1}, []float64{1}}}},
	} {
		if _, err := c.learner.Posterior(c.rows); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	p, err := normal.Posterior([]Row{{}, {Features: []int{}}}[1:])
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Sample(0, rand.New(rand.NewPCG(1, 1))); err == nil {
		t.Error("no draws: no error")
	}
	if _, err := unfitted.Posterior([]Row{{[]int{math.MaxInt}, []float64{1}}}); err != nil {
		t.Errorf("a model never fitted takes any feature: %v", err)
	}
}

// gammaBelow is the probability that a gamma variate is below x.
func gammaBelow(shape, x float64) float64 {
	term := 1 / shape
	total := term
	for n := shape + 1; term > total*1e-15; n++ {
		term *= x / n
		total += term
	}
	logGamma, _ := math.Lgamma(shape)
	return total * math.Exp(shape*math.Log(x)-x-logGamma)
}

func TestRandomVariates(t *testing.T) {
	rng := random{rand.New(rand.NewPCG(3, 4))}
	const n = 100_000
	// Kolmogorov-Smirnov: the largest gap passes this once in 10,000 times
	limit := 2.23 / math.Sqrt(n)
	for _, shape := range []float64{0.03, 0.5, 0.999, 1, 2.3, 60} {
		for name, draw := range map[string]func() float64{
			"gamma":      func() float64 { return rng.gamma(shape) },
			"chi-square": func() float64 { return rng.chiSquare(2*shape) / 2 },
			"dirichlet": func() float64 { // times a gamma of the total, one part is a gamma
				var out [3]float64
				rng.dirichlet([]float64{1.5, shape, 0.2}, out[:])
				return out[1] * rng.gamma(shape+1.7)
			},
		} {
			x := make([]float64, n)
			for i := range x {
				x[i] = draw()
			}
			slices.Sort(x)
			gap := 0.0
			for i, v := range x {
				if v > 0 { // small shapes round to zero
					p := gammaBelow(shape, v)
					gap = max(gap, math.Abs(p-float64(i)/n), math.Abs(p-float64(i+1)/n))
				}
			}
			if gap > limit {
				t.Errorf("%s of shape %v is %.4f from its distribution, over %.4f", name, shape, gap, limit)
			}
		}
	}
	// every gamma underflows, and one class still wins
	first := 0.0
	for range n {
		var out [2]float64
		rng.dirichlet([]float64{1e-5, 3e-5}, out[:])
		if !(math.Abs(out[0]+out[1]-1) < 1e-12) {
			t.Fatalf("probabilities %v", out)
		}
		first += out[0] / n
	}
	if math.Abs(first-0.25) > 0.006 {
		t.Errorf("the first class has mean probability %.4f, want 0.25", first)
	}
}

func ExampleLoadLearner() {
	learner, err := LoadLearner("../../conformance/models/nig.safetensors")
	if err != nil {
		panic(err)
	}
	// the features Python would give the learner, after any pipeline steps
	row := Row{Features: []int{0, 5}, Values: []float64{1, 0.2}}
	posterior, err := learner.Posterior([]Row{row})
	if err != nil {
		panic(err)
	}
	samples, err := posterior.Sample(1000, rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		panic(err)
	}
	slices.Sort(samples[0])
	fmt.Printf("between %.1f and %.1f with probability 0.9\n", samples[0][50], samples[0][950])
	// Output: between -0.5 and 0.5 with probability 0.9
}
