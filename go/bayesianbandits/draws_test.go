package bayesianbandits

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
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
			if !reflect.DeepEqual(learner.Classes(), c.Expect.Classes) {
				t.Errorf("classes %v, want %v", learner.Classes(), c.Expect.Classes)
			}
			for _, sparse := range []bool{true, false} {
				p := learner.at(c.rows(sparse))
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
					p := learner.at(rows)
					l := p.law.(*gaussianLaw)
					compareLaw(t, c, some, "weights", fromWeights(l))
					compareLaw(t, c, some, "root", fromRoot(l))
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
			if !(math.Abs(got-want[r][q]) <= 1e-9*math.Sqrt(want[r][r]*want[q][q])) {
				t.Errorf("rows %v by %s: rows %d and %d have covariance %v, want %v", some, route, r, q, got, want[r][q])
			}
		}
	}
}

// noChance makes every draw the mean.
type noChance struct{ *known }

func (noChance) normals(z []float64) { clear(z) }

func compareResponse(t *testing.T, c drawCase, l *gaussianLaw) {
	for _, size := range []int{1, 2} {
		out := newTable(len(c.Rows), size)
		l.fill(out, size, noChance{&known{t: t, c: c}})
		for i, want := range c.Expect.Response {
			for _, got := range out[i] {
				if !within(got, want, 0) && !(math.Abs(got-want) <= 1e-300) {
					t.Errorf("row %d has response %v, want %v", i, got, want)
				}
			}
		}
	}
}

func compareSamples(t *testing.T, c drawCase, p *posterior) {
	const draws = 2
	r := &replay{t, c.Decisions}
	out := p.sample(draws, r)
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
		p := learner.at(c.rows(true))
		l := p.law.(*gaussianLaw)
		for route, fill := range map[string]fill{"weights": fromWeights(l), "root": fromRoot(l)} {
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
		p := learner.at(c.rows(true))
		chance := from(rand.New(rand.NewPCG(1, 2)))
		single := newTable(len(c.Rows), draws)
		for d := range draws {
			for r, row := range p.sample(1, chance) {
				single[r][d] = row[0]
			}
		}
		many := p.sample(draws, chance)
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
					if !(math.Abs(covariance-spread*full[i][j]) <= limit) {
						t.Errorf("%s %s: rows %d and %d have covariance %.4f, want %.4f", id, route, i, j, covariance, spread*full[i][j])
					}
				}
			}
		}
	}
}

// reached is a solver that has reached the law's features.
func reached(l *gaussianLaw) *solver {
	s := new(solver)
	s.reach(l.g, l.known)
	return s
}

// fromWeights and fromRoot are the two ways to draw.
func fromWeights(l *gaussianLaw) fill {
	return func(out [][]float64, size int, chance variates) {
		l.fillFromWeights(reached(l), out, size, chance)
	}
}

func fromRoot(l *gaussianLaw) fill {
	return func(out [][]float64, size int, chance variates) {
		s := reached(l)
		l.reduce(s)
		l.fillFromRoot(s, out, size, chance)
	}
}

func dot(x, y []float64) float64 {
	total := 0.0
	for i := range x {
		total += x[i] * y[i]
	}
	return total
}

func TestExtendClearsItsRow(t *testing.T) {
	s := &solver{columns: 3, cells: []float64{4, 4, 4, 4, 4, 4}[:0]}
	for range 2 {
		if row := s.extend(); !slices.Equal(row, make([]float64, 3)) {
			t.Errorf("a new row holds %v", row)
		}
	}
}

// TestRootIsMadeWhenItPays asks for a draw at a time, as for many arms.
func TestRootIsMadeWhenItPays(t *testing.T) {
	_, fitted := findCase(t, "draws-normal-fill-many")
	for name, c := range map[string]struct {
		learner            *Learner
		rows, from, listed int // each row has the listed features after from times its place
		after              int // draws, or 0 for never
	}{
		"few arms":              {fitted, 4, 3, 5, 4},
		"few features":          {fitted, 9, 0, 3, 3},
		"features of their own": {fitted, 12, 1, 1, 12},
		"many arms":             {fitted, 60, 1, 1, 0},
		"many arms, no factor":  {independent(t), 20, 1, 2, 0},
		"few features, a dense": {independent(t), 5, 0, 4, 1},
		"a slow solve":          {fitted, 36, 1, 2, 44},
		"many features each":    {independent(t), 40, 2, 2, 71},
	} {
		width := c.learner.model.(*gaussian).width
		if width < 0 {
			width = 100
		}
		rows := make([]Row, c.rows)
		for i := range rows {
			for j := range c.listed {
				rows[i].Features = append(rows[i].Features, (i*c.from+j)%width)
				rows[i].Values = append(rows[i].Values, float64(1+i*j%7))
			}
		}
		p := c.learner.at(rows)
		after := 0
		for d := 1; d <= 200 && after == 0; d++ {
			p.sample(1, from(nil))
			if p.law.(*gaussianLaw).root != nil {
				after = d
			}
		}
		if after != c.after {
			t.Errorf("%s: a root after %d draws, want %d", name, after, c.after)
		}
	}
}

func TestOneDrawTakesOneSolve(t *testing.T) {
	c, learner := findCase(t, "draws-nig-few")
	p := learner.at(c.rows(true))
	for _, size := range []int{1, 100} {
		p.sample(size, from(nil))
		if reduced := p.law.(*gaussianLaw).root != nil; reduced != (size > 1) {
			t.Errorf("%d draws: a solve per row %v", size, reduced)
		}
	}
	// features outside the factor take no solve, but a root of many rows does work
	rows := make([]Row, 20)
	for i := range rows {
		rows[i] = Row{Values: make([]float64, 30)}
		rows[i].Values[i], rows[i].Values[i+1] = 1, 1
	}
	p = independent(t).at(rows)
	p.sample(1, from(nil))
	if p.law.(*gaussianLaw).root != nil {
		t.Error("made a root for one draw")
	}
}

// TestWeightsTakeLittleMemory has far more features than draws.
func TestWeightsTakeLittleMemory(t *testing.T) {
	rows := make([]Row, 200)
	for i := range rows {
		for f := range 80 {
			rows[i].Features = append(rows[i].Features, 40*i+f)
			rows[i].Values = append(rows[i].Values, 1)
		}
	}
	p := independent(t).at(rows)
	chance := &longest{known: &known{t: t}}
	out := newTable(200, 199)
	p.law.fill(out, 199, chance)
	if weights := 8040 * chance.most; weights > 2*weightCells {
		t.Errorf("held %d weights at a time", weights)
	}
	for r, row := range out {
		for i, x := range row {
			if !within(x, 80*math.Sqrt(0.5), 80) {
				t.Fatalf("row %d has %v in draw %d", r, x, i)
			}
		}
	}
}

// longest finds the most normals asked for at a time. All of them are 1.
type longest struct {
	*known
	most int
}

func (l *longest) normals(z []float64) {
	l.most = max(l.most, len(z))
	for i := range z {
		z[i] = 1
	}
}

func TestFoldKeepsSmallDifferences(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	for i := range 3000 {
		columns, rows := 1+rng.IntN(12), rng.IntN(15)
		if i%1500 == 0 { // more than fold takes at a time
			columns, rows = 50, 1500
		}
		s := &solver{columns: columns}
		all := newTable(columns, columns) // a diagonal, and the table below it
		root := newTable(columns, columns)
		for i := range all {
			all[i][i] = float64(rng.IntN(2)) * rng.NormFloat64()
			root[i][i] = math.Abs(all[i][i])
		}
		apart := math.Pow(10, -float64(rng.IntN(18)))
		if rows > 15 {
			apart = 1
		}
		for range rows {
			if rows < 15 && rng.IntN(5) == 0 { // folding what there is so far changes nothing
				s.fold(root)
			}
			row := s.extend()
			for i := range row {
				if row[i] = rng.NormFloat64(); i > 0 && rng.IntN(3) > 0 {
					row[i] = row[rng.IntN(i)] + apart*row[i]
				}
			}
			all = append(all, slices.Clone(row))
		}
		s.fold(root)
		for range 5 {
			weights, limit := make([]float64, columns), 0.0
			for i := range weights {
				weights[i] = float64(rng.IntN(5) - 2)
			}
			length := func(rows [][]float64, transposed bool) float64 {
				total := 0.0
				for i := range rows {
					sum := 0.0
					for k, w := range weights {
						if transposed {
							sum += w * rows[k][i]
						} else {
							sum += w * rows[i][k]
						}
						limit += math.Abs(w)
					}
					total = math.Hypot(total, sum)
				}
				return total
			}
			if got, want := length(root, true), length(all, false); !(math.Abs(got-want) <= 1e-14*(1+limit)) {
				t.Fatalf("%d rows, %g apart: weighted by %v the deviation is %v, want %v", rows, apart, weights, got, want)
			}
		}
	}
}

// independent is a model whose weights all have mean 0 and precision 2.
func independent(t testing.TB) *Learner {
	_, learner := findCase(t, "draws-normal-unfitted-few")
	return learner
}

// unitDraws gives each row a column of a root of the covariance in each draw.
func unitDraws(t *testing.T, learner *Learner, rows []Row, root bool) [][]float64 {
	p := learner.at(rows)
	l := p.law.(*gaussianLaw)
	if root {
		out := newTable(len(rows), batch) // in one batch, more than there are rows
		l.reduce(reached(l))
		l.fillFromRoot(new(solver), out, batch, &known{t: t})
		return out
	}
	draws := len(l.known) + l.others + 1
	out := newTable(len(rows), draws)
	l.fillFromWeights(reached(l), out, draws, &known{t: t})
	return out
}

// TestNearlyEqualRows has an arm that depends on the small difference between
// two others.
func TestNearlyEqualRows(t *testing.T) {
	learner := independent(t)
	for k := range 60 {
		apart := math.Pow(10, float64(k)/6-10)
		rows := []Row{
			{Values: []float64{1, 0, 0, 0}},
			{Values: []float64{1, apart, 0, 0}},
			{Values: []float64{0, 1, 0.1, 0.1}},
			{Values: []float64{0, 1, 0.1, 0.1}},
		}[:3+k%2]
		for _, root := range []bool{true, false} {
			out := unitDraws(t, learner, rows, root)
			difference := make([]float64, len(out[0]))
			for i := range difference {
				difference[i] = out[1][i] - out[0][i]
			}
			if got := math.Sqrt(2 * dot(difference, difference)); !(math.Abs(got/apart-1) <= 1e-5) {
				t.Errorf("rows %g apart: their difference has deviation %g", apart, got)
			}
			for r, want := range []float64{1, 1 + apart*apart, 1.02, 1.02}[:len(out)] {
				if got := 2 * dot(out[r], out[r]); !within(got, want, 1) {
					t.Errorf("rows %g apart: row %d has variance %v, want %v", apart, r, got, want)
				}
			}
		}
	}
}

// TestIndependentFeatures compares covariances with the rows' own products, for
// features that one row, some rows or every row has. The larger ones take more
// than one fold.
func TestIndependentFeatures(t *testing.T) {
	learner := independent(t)
	rng := rand.New(rand.NewPCG(7, 8))
	for i := range 300 {
		n, features := 1+rng.IntN(8), 1+rng.IntN(30)
		if i%100 == 0 {
			n, features = 60, 1500
		}
		rows, full := make([]Row, n), newTable(n, features)
		for r := range rows {
			for f := range features {
				if have := rng.IntN(4); f%4 == 0 || f%4 == 1 && have == 0 || f%4 == 2 && r == f%n {
					full[r][f] = rng.NormFloat64()
				}
			}
			if rows[r] = (Row{Values: full[r]}); rng.IntN(2) == 0 {
				rows[r] = shuffled(rng, full[r])
			}
		}
		for _, root := range []bool{true, false} {
			if !root && features > 300 {
				continue // unitDraws needs all its draws in one batch
			}
			out := unitDraws(t, learner, rows, root)
			for r := range out {
				for q := range r + 1 {
					got, want := 2*dot(out[r], out[q]), dot(full[r], full[q])
					if !(math.Abs(got-want) <= 1e-12*(1+math.Sqrt(dot(full[r], full[r])*dot(full[q], full[q])))) {
						t.Fatalf("%d rows of %d features: rows %d and %d have covariance %v, want %v", n, features, r, q, got, want)
					}
				}
			}
		}
	}
}

// shuffled is a row with its features in any order, some of them in two parts.
func shuffled(rng *rand.Rand, values []float64) Row {
	row := Row{Features: []int{}}
	for _, f := range rng.Perm(len(values)) {
		if x := values[f]; rng.IntN(3) == 0 {
			row.Features = append(row.Features, f, f)
			row.Values = append(row.Values, 2*x, -x)
		} else if x != 0 {
			row.Features = append(row.Features, f)
			row.Values = append(row.Values, x)
		}
	}
	return row
}

// noNoise is a chi-square of so few degrees of freedom that it rounds to zero.
type noNoise struct{ *counting }

func (noNoise) chiSquare(float64) float64 { return 0 }

func TestSpreads(t *testing.T) {
	l := &gaussianLaw{g: &gaussian{a: 0.01, b: 2}}
	for square, want := range map[float64]float64{2: math.Sqrt2, 1e-20: 2e10, 0: 2 / math.Sqrt(5e-324)} {
		chance := &known{t: t, c: drawCase{Decisions: []decision{{DF: 0.02, ChiSquare: square}}}}
		if got := l.spreads(make([]float64, 1), chance)[0]; !(math.Abs(got/want-1) <= 1e-9) {
			t.Errorf("a chi-square of %v spreads by %v, want %v", square, got, want)
		}
	}
}

func TestNoiseStaysFinite(t *testing.T) {
	c, learner := findCase(t, "draws-nig-few")
	rows := append(c.rows(true), Row{Features: []int{}})
	for _, size := range []int{1, 200} {
		p := learner.at(rows)
		out := newTable(len(rows), size)
		p.law.fill(out, size, noNoise{&counting{}})
		for r, row := range out {
			for _, x := range row {
				if math.IsNaN(x) || math.IsInf(x, 0) || r == len(c.Rows) && x != 0 {
					t.Fatalf("%d draws: row %d drew %v", size, r, x)
				}
			}
		}
	}
}

// TestSampleIsWhole holds Sample to what the cases check, with the draws first
// as in Python, and keeps them apart.
func TestSampleIsWhole(t *testing.T) {
	for _, id := range []string{"draws-dirichlet-all", "draws-gamma-all", "draws-normal-few"} {
		c, learner := findCase(t, id)
		const size = 5
		got, err := learner.WithRand(rand.New(rand.NewPCG(1, 2))).Sample(c.rows(true), size)
		if err != nil {
			t.Fatal(err)
		}
		p := learner.at(c.rows(true))
		classes := max(1, len(learner.Classes()))
		want := newTable(size, len(c.Rows)*classes)
		for r, row := range p.sample(size, from(rand.New(rand.NewPCG(1, 2)))) {
			for draw := range size {
				copy(want[draw][r*classes:], row[draw*classes:][:classes])
			}
		}
		_ = append(got[0], 9)
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: drew %v, want %v", id, got, want)
		}
	}
}

// TestSampleInBlocks has more draws than are turned round at a time.
func TestSampleInBlocks(t *testing.T) {
	c, learner := findCase(t, "draws-dirichlet-all")
	rows, size := c.rows(true), drawCells
	draws, err := learner.WithRand(rand.New(rand.NewPCG(5, 6))).Sample(rows, size)
	if err != nil {
		t.Fatal(err)
	}
	seen, classes := map[float64]bool{}, len(learner.Classes())
	for draw, row := range draws {
		if len(row) != len(rows)*classes || seen[row[0]] {
			t.Fatalf("draw %d of %d has %d numbers, or is an earlier one", draw, size, len(row))
		}
		seen[row[0]] = true
		for r := range rows {
			total := 0.0
			for _, x := range row[r*classes:][:classes] {
				total += x
			}
			if !(math.Abs(total-1) <= 1e-9) {
				t.Fatalf("draw %d of row %d adds up to %v", draw, r, total)
			}
		}
	}
	if len(draws) != size {
		t.Errorf("%d draws, want %d", len(draws), size)
	}
}

func TestRepeatedFeatureAddsUp(t *testing.T) {
	_, learner := findCase(t, "draws-gamma-all")
	draw := func(row Row) string {
		return fmt.Sprint(learner.WithRand(rand.New(rand.NewPCG(1, 2))).Sample([]Row{row}, 1))
	}
	if got, want := draw(Row{[]int{0, 0}, []float64{1.5, 1}}), draw(Row{Values: []float64{2.5}}); got != want {
		t.Errorf("group 1.5 + 1 drew %v, group 2.5 %v", got, want)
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
		return fmt.Sprint(learner.WithRand(rand.New(rand.NewPCG(seed, 0))).Sample(c.rows(seed%2 == 0), size))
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
		"NaN in a later row":      {normal, []Row{{[]int{1}, []float64{1}}, {[]int{1}, []float64{math.NaN()}}}},
		"later row uneven":        {normal, []Row{{[]int{1}, []float64{1}}, {[]int{1, 2}, []float64{1}}}},
		"later group unknown":     {gamma, []Row{{nil, []float64{1}}, {nil, []float64{1, 2}}}},
		"infinite":                {gamma, []Row{{nil, []float64{math.Inf(1)}}}},
		"feature past the end":    {normal, []Row{{[]int{12}, []float64{0}}}},
		"negative feature":        {unfitted, []Row{{[]int{-1}, []float64{1}}}},
		"too few features":        {normal, []Row{{nil, make([]float64, 11)}}},
		"grouped by two features": {gamma, []Row{{nil, []float64{1, 2}}}},
		"grouped by feature 1":    {gamma, []Row{{[]int{1}, []float64{1}}}},
		"empty":                   {unfitted, []Row{{}}},
		"of two lengths":          {unfitted, []Row{{nil, []float64{1, 2}}, {nil, []float64{1}}}},
		"beyond the other row":    {unfitted, []Row{{[]int{1}, []float64{1}}, {nil, []float64{1}}}},
	} {
		if _, err := c.learner.Sample(c.rows, 1); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	zeros := []Row{{Features: []int{}}}
	if _, err := normal.Sample(zeros, 1); err != nil {
		t.Errorf("a row of zeros: %v", err)
	}
	if _, err := normal.Sample(zeros, 0); err == nil {
		t.Error("no draws: no error")
	}
	if _, err := unfitted.Sample([]Row{{[]int{math.MaxInt}, []float64{1}}}, 1); err != nil {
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
	var rng random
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
			rng = random{rand.New(rand.NewPCG(3, 4))}
			x := make([]float64, n)
			for i := range x {
				x[i] = draw()
			}
			slices.Sort(x)
			gap := 0.0
			for i, v := range x {
				if v != 0 { // small shapes round to zero
					p := gammaBelow(shape, v)
					gap = max(gap, math.Abs(p-float64(i)/n), math.Abs(p-float64(i+1)/n))
				}
			}
			if !(gap <= limit) {
				t.Errorf("%s of shape %v is %.4f from its distribution, over %.4f", name, shape, gap, limit)
			}
		}
	}
	// every gamma underflows, and one class still wins
	rng = random{rand.New(rand.NewPCG(3, 4))}
	first := 0.0
	for range n {
		var out [2]float64
		rng.dirichlet([]float64{1e-5, 3e-5}, out[:])
		if !(math.Abs(out[0]+out[1]-1) < 1e-12) {
			t.Fatalf("probabilities %v", out)
		}
		first += out[0] / n
	}
	if !(math.Abs(first-0.25) <= 0.006) {
		t.Errorf("the first class has mean probability %.4f, want 0.25", first)
	}
}
