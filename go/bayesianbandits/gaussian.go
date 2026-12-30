package bayesianbandits

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"sort"
	"sync"
)

// gaussian is a posterior over a linear model's weights. Python's _serving.py
// describes the data: the weights of some features depend on each other through
// L, the Cholesky factor of their precision, and all others are alike.
type gaussian struct {
	link  string
	width int // number of features, or -1 for any

	features []int     // the features L covers, in order
	rows     []int32   // the row of L each of them has
	mean     []float64 // by row of L

	// Column j of L is values[first[j]:first[j+1]], diagonal first, at rows
	// below[start[j]:]. A column often has the rows of the one before it but
	// for the first, and then points into the same list.
	values []float64
	first  []int
	below  []int32
	start  []int

	rest struct{ mean, sd float64 } // every other feature; sd is 0 with none
	a, b float64                    // of the noise variance; 0 if it is known
}

func newGaussian(file *tensorFile, serving json.RawMessage) (*gaussian, error) {
	var s struct {
		Link           string
		Width          *int
		Features, Mean reference
		Factor         struct{ Data, Indices, Indptr reference }
		Rest           *struct{ Mean, Precision float64 }
		Noise          *struct{ A, B float64 }
	}
	if err := json.Unmarshal(serving, &s); err != nil {
		return nil, err
	}
	g := &gaussian{link: s.Link, width: -1}
	if s.Link != "identity" && s.Link != "logit" && s.Link != "log" {
		return nil, fmt.Errorf("link %q is not known", s.Link)
	}
	if s.Width != nil {
		if g.width = *s.Width; g.width < 0 {
			return nil, fmt.Errorf("width %d", g.width)
		}
	}
	if s.Noise != nil {
		g.a, g.b = s.Noise.A, s.Noise.B
		if err := checkPositive(g.a, g.b); err != nil {
			return nil, err
		}
	}
	if err := g.readFactor(file, s.Factor.Data, s.Factor.Indices, s.Factor.Indptr); err != nil {
		return nil, err
	}
	var err error
	if g.mean, _, err = file.floats(s.Mean, 1); err != nil {
		return nil, err
	}
	if err := g.readFeatures(file, s.Features); err != nil {
		return nil, err
	}
	if s.Rest != nil {
		if err := checkPositive(s.Rest.Precision); err != nil {
			return nil, err
		}
		g.rest.mean, g.rest.sd = s.Rest.Mean, 1/math.Sqrt(s.Rest.Precision)
	} else if g.width != len(g.features) {
		return nil, errors.New("some features have no distribution")
	}
	return g, nil
}

func (g *gaussian) readFactor(file *tensorFile, data, indices, indptr reference) error {
	var err error
	if g.values, _, err = file.floats(data, 1); err != nil {
		return err
	}
	ends, err := file.open(indptr, 1, true)
	if err != nil {
		return err
	}
	rows, err := file.open(indices, 1, true)
	if err != nil {
		return err
	}
	n := ends.left - 1
	if n < 0 || n > math.MaxInt32 || rows.left != len(g.values) || ends.integer() != 0 {
		return errors.New("the factor's parts do not fit together")
	}
	g.first, g.start = make([]int, n+1), make([]int, n)
	var column []int32
	for j := range n {
		end := ends.integer()
		if end <= g.first[j] || end > len(g.values) || end-g.first[j] > n-j {
			return fmt.Errorf("column %d of the factor ends at %d", j, end)
		}
		g.first[j+1] = end
		column = column[:0]
		for last := j - 1; len(column) < end-g.first[j]; {
			i := rows.integer()
			if i <= last || i >= n || len(column) == 0 && i != j {
				return fmt.Errorf("column %d of the factor has row %d after %d", j, i, last)
			}
			column, last = append(column, int32(i)), i
		}
		if g.values[g.first[j]] <= 0 {
			return fmt.Errorf("the factor's diagonal is %v at %d", g.values[g.first[j]], j)
		}
		if j > 0 && slices.Equal(column, g.column(j - 1)[1:]) {
			g.start[j] = g.start[j-1] + 1
		} else {
			g.start[j] = len(g.below)
			g.below = append(g.below, column...)
		}
	}
	if g.first[n] != len(g.values) {
		return errors.New("the factor's parts do not fit together")
	}
	g.below = slices.Clone(g.below)
	return errors.Join(ends.err, rows.err)
}

// column is the rows of column j, itself first.
func (g *gaussian) column(j int) []int32 {
	return g.below[g.start[j]:][:g.first[j+1]-g.first[j]]
}

// continues is whether column j has the rows of the one before but for its first.
func (g *gaussian) continues(j int) bool {
	return j > 0 && g.start[j] == g.start[j-1]+1 && len(g.column(j)) == len(g.column(j-1))-1
}

func (g *gaussian) readFeatures(file *tensorFile, ref reference) error {
	x, err := file.open(ref, 1, true)
	if err != nil {
		return err
	}
	n := x.left
	if n != len(g.mean) || n != len(g.start) {
		return fmt.Errorf("%d features, %d means and %d columns", n, len(g.mean), len(g.start))
	}
	g.features, g.rows = make([]int, n), make([]int32, n)
	for i := range g.features {
		g.features[i], g.rows[i] = x.integer(), int32(i)
	}
	if x.err != nil {
		return x.err
	}
	sort.Sort((*byFeature)(g))
	for i, f := range g.features {
		if f < 0 || g.width >= 0 && f >= g.width || i > 0 && f == g.features[i-1] {
			return fmt.Errorf("feature %d is repeated or out of range", f)
		}
	}
	return nil
}

type byFeature gaussian

func (g *byFeature) Len() int           { return len(g.features) }
func (g *byFeature) Less(i, j int) bool { return g.features[i] < g.features[j] }
func (g *byFeature) Swap(i, j int) {
	g.features[i], g.features[j] = g.features[j], g.features[i]
	g.rows[i], g.rows[j] = g.rows[j], g.rows[i]
}

// gaussianLaw is the distribution of rows of features times the weights. Its
// draws come from whichever takes the fewest solves with L: one per draw, one
// per row, or one per feature of L the rows have between them.
type gaussianLaw struct {
	g    *gaussian
	mean []float64 // of each row, before the link

	// Row r is entries[ends[r-1]:ends[r]]. A feature's index counts from 0
	// for those of L, whose rows are known, and from -1 down for the rest.
	entries []entry
	ends    []int
	known   []int32
	others  int

	// root times standard normals has the rows' covariance. It is made when
	// first needed, and row r of a lower one ends after column r.
	root  [][]float64
	lower bool
}

type entry struct {
	index int32
	value float64
}

func (g *gaussian) at(rows []Row) (law, error) {
	l := &gaussianLaw{g: g, mean: make([]float64, len(rows)), ends: make([]int, len(rows))}
	total := 0
	for _, row := range rows {
		total += len(row.Values)
	}
	l.entries = make([]entry, 0, total)
	indices := make(map[int]int32)
	// arms tend to have the same feature in the same place
	var before []struct {
		feature int
		index   int32
	}
	for r, row := range rows {
		if row.Features == nil && g.width >= 0 && len(row.Values) != g.width {
			return nil, fmt.Errorf("row %d has %d features, and the model has %d", r, len(row.Values), g.width)
		}
		for i, x := range row.Values {
			feature := i
			if row.Features != nil {
				feature = row.Features[i]
			}
			if feature < 0 || g.width >= 0 && feature >= g.width {
				return nil, fmt.Errorf("row %d has feature %d, and the model has %d", r, feature, g.width)
			}
			if i == len(before) {
				before = append(before, struct {
					feature int
					index   int32
				}{-1, 0})
			}
			if x == 0 {
				continue
			}
			if before[i].feature != feature {
				index, met := indices[feature]
				if !met {
					index = l.meet(feature)
					indices[feature] = index
				}
				before[i].feature, before[i].index = feature, index
			}
			index := before[i].index
			l.entries = append(l.entries, entry{index, x})
			if index >= 0 {
				l.mean[r] += x * g.mean[l.known[index]]
			} else {
				l.mean[r] += x * g.rest.mean
			}
		}
		l.ends[r] = len(l.entries)
	}
	return l, nil
}

// meet gives a feature its index.
func (l *gaussianLaw) meet(feature int) int32 {
	if at, ok := slices.BinarySearch(l.g.features, feature); ok {
		l.known = append(l.known, l.g.rows[at])
		return int32(len(l.known) - 1)
	}
	l.others++
	return int32(-l.others)
}

func (l *gaussianLaw) row(r int) []entry {
	if r == 0 {
		return l.entries[:l.ends[0]]
	}
	return l.entries[l.ends[r-1]:l.ends[r]]
}

func (l *gaussianLaw) fill(out [][]float64, size int, chance variates) {
	if l.root == nil && size < min(len(l.known), len(l.mean)) {
		l.fillFromWeights(out, size, chance)
	} else {
		if l.root == nil {
			l.reduce()
		}
		l.fillFromRoot(out, size, chance)
	}
	for _, row := range out {
		invert(l.g.link, row)
	}
}

// invert turns scores into rewards.
func invert(link string, scores []float64) {
	switch link {
	case "logit":
		for i, x := range scores {
			scores[i] = 1 / (1 + math.Exp(-x))
		}
	case "log":
		for i, x := range scores {
			scores[i] = math.Exp(min(max(x, -700), 700))
		}
	}
}

// spreads fills out with a scale for each draw's own noise variance, which makes
// the draws follow a t distribution. Without a and b it returns nil.
func (l *gaussianLaw) spreads(out []float64, chance variates) []float64 {
	if l.g.a == 0 {
		return nil
	}
	for i := range out {
		out[i] = math.Sqrt(2 * l.g.b / chance.chiSquare(2*l.g.a))
	}
	return out
}

// scaledNormals fills z with one normal per draw.
func scaledNormals(z, spreads []float64, chance variates) {
	chance.normals(z)
	for i, s := range spreads {
		z[i] *= s
	}
}

// fillFromWeights draws the weights of the rows' features.
func (l *gaussianLaw) fillFromWeights(out [][]float64, size int, chance variates) {
	spreads := l.spreads(make([]float64, size), chance)
	s := solvers.Get().(*solver)
	defer solvers.Put(s)
	s.reach(l.g, l.known)
	s.reset(size)
	for i := range s.reached {
		scaledNormals(s.row(i), spreads, chance)
	}
	s.solveTransposed(l.g)
	rest := newTable(l.others, size)
	for _, z := range rest {
		scaledNormals(z, spreads, chance)
		for i := range z {
			z[i] *= l.g.rest.sd
		}
	}
	for r, row := range out {
		for i := range row {
			row[i] = l.mean[r]
		}
		for _, e := range l.row(r) {
			if e.index >= 0 {
				addScaled(row, s.row(int(s.place[l.known[e.index]])), e.value)
			} else {
				addScaled(row, rest[-1-e.index], e.value)
			}
		}
	}
}

// batch is how many draws fillFromRoot makes at a time, so that their normals
// stay in the processor's cache.
const batch = 128

func (l *gaussianLaw) fillFromRoot(out [][]float64, size int, chance variates) {
	s := solvers.Get().(*solver)
	defer solvers.Put(s)
	rows, columns := len(l.root[0]), min(size, batch)
	s.cells = slices.Grow(s.cells[:0], (rows+1)*columns)[:(rows+1)*columns]
	z, last := split(s.cells, rows, columns), s.cells[rows*columns:]
	for start := 0; start < size; start += batch {
		n := min(batch, size-start)
		spreads := l.spreads(last[:n], chance)
		for i := range z {
			z[i] = z[i][:n]
			scaledNormals(z[i], spreads, chance)
		}
		for r, row := range out {
			row = row[start : start+n]
			for i := range row {
				row[i] = l.mean[r]
			}
			weights := l.root[r]
			if l.lower {
				weights = weights[:r+1]
			}
			addProducts(row, weights, z)
		}
	}
}

// reduce makes root, a column per feature if the rows have fewer features than
// there are rows, and otherwise a square one.
func (l *gaussianLaw) reduce() {
	s := solvers.Get().(*solver)
	defer solvers.Put(s)
	s.reach(l.g, l.known)
	rows, known := len(l.mean), len(l.known)
	if known+l.others <= rows {
		s.reset(known)
		for i, row := range l.known {
			s.row(int(s.place[row]))[i] = 1
		}
		s.solve(l.g)
		each := s.crossProduct()
		factorize(each)
		l.root = newTable(rows, known+l.others)
		for r := range l.root {
			for _, e := range l.row(r) {
				if e.index >= 0 {
					addScaled(l.root[r][:e.index+1], each[e.index][:e.index+1], e.value)
				} else {
					l.root[r][known-1-int(e.index)] += e.value * l.g.rest.sd
				}
			}
		}
		return
	}
	s.reset(rows)
	others := make([][]entry, l.others) // the rows that have each, and its value
	for r := range rows {
		for _, e := range l.row(r) {
			if e.index >= 0 {
				s.row(int(s.place[l.known[e.index]]))[r] += e.value
				continue
			}
			having := &others[-1-e.index]
			if n := len(*having); n == 0 || (*having)[n-1].index != int32(r) {
				*having = append(*having, entry{index: int32(r)})
			}
			(*having)[len(*having)-1].value += e.value * l.g.rest.sd
		}
	}
	s.solve(l.g)
	l.root, l.lower = s.crossProduct(), true
	for _, having := range others {
		for i, p := range having {
			for _, q := range having[:i+1] {
				l.root[p.index][q.index] += p.value * q.value
			}
		}
	}
	factorize(l.root)
}

// factorize replaces the lower triangle of a covariance with its Cholesky
// factor. Rows that depend on each other, such as two arms with the same
// features, leave a pivot of zero but for rounding. A negative one becomes zero,
// and so does its column. A positive one is no smaller than the rounding error of
// the variance, so dividing by its root leaves the column small.
func factorize(c [][]float64) {
	for i, row := range c {
		for j := range row[:i] {
			if pivot := c[j][j]; pivot > 0 {
				row[j] = (row[j] - dot(row[:j], c[j][:j])) / pivot
			} else {
				row[j] = 0
			}
		}
		left := row[i] - dot(row[:i], row[:i])
		if left > 0 {
			row[i] = math.Sqrt(left)
		} else {
			row[i] = 0
		}
	}
}

// solver is the scratch space for solves with L. They touch only the rows that
// the features asked about depend on, which are few of all.
type solver struct {
	marks   []uint64 // a bit per row of L, all zero between uses
	reached []int32  // those rows, in order
	place   []int32  // where each is in reached
	cells   []float64
	columns int
}

// solvers is shared by all models, since an agent can have one for each arm.
var solvers = sync.Pool{New: func() any { return new(solver) }}

// reach finds the rows. It follows the entries of L: the elimination tree would
// miss rows where an entry cancelled out.
func (s *solver) reach(g *gaussian, from []int32) {
	words := len(g.mean)/64 + 1
	if words > len(s.marks) {
		s.marks, s.place = make([]uint64, words), make([]int32, words*64)
	}
	marks := s.marks[:words]
	for _, row := range from {
		marks[row/64] |= 1 << (row % 64)
	}
	s.reached = s.reached[:0]
	last := -2
	for w := range marks {
		for marks[w] != 0 {
			j := w*64 + bits.TrailingZeros64(marks[w])
			marks[w] &= marks[w] - 1
			s.place[j] = int32(len(s.reached))
			s.reached = append(s.reached, int32(j))
			if j != last+1 || !g.continues(j) { // or they are marked
				for _, i := range g.column(j)[1:] {
					marks[i/64] |= 1 << (i % 64)
				}
			}
			last = j
		}
	}
}

// reset makes a zeroed table with a row for each reached one.
func (s *solver) reset(columns int) {
	n := len(s.reached) * columns
	s.cells = slices.Grow(s.cells[:0], n)[:n]
	clear(s.cells)
	s.columns = columns
}

func (s *solver) row(i int) []float64 {
	return s.cells[i*s.columns : (i+1)*s.columns]
}

// solve replaces the table B with L⁻¹B.
func (s *solver) solve(g *gaussian) {
	var rows, values [4][]float64
	var by [4]float64
	for i := 0; i < len(s.reached); {
		// up to four columns in a row that share a list, so that each row
		// below them is read and written once
		n := 0
		for ; n < 4 && i+n < len(s.reached); n++ {
			j := int(s.reached[i+n])
			if n > 0 && (j != int(s.reached[i+n-1])+1 || !g.continues(j)) {
				break
			}
			rows[n], values[n] = s.row(i+n), g.values[g.first[j]:g.first[j+1]]
			for k := range n {
				addScaled(rows[n], rows[k], -values[k][n-k])
			}
			scale(rows[n], 1/values[n][0])
		}
		i += n
		if s.columns == 1 {
			s.subtract(g.column(int(s.reached[i-1]))[1:], values[:n], s.cells[i-n:i])
			continue
		}
		for k, below := range g.column(int(s.reached[i-1]))[1:] {
			for c := range n {
				by[c] = -values[c][k+n-c]
			}
			addProducts(s.row(int(s.place[below])), by[:n], rows[:n])
		}
	}
}

// subtract is the last part of solve without its calls, for a table of one
// column. An agent whose arms each have a learner makes one for each.
func (s *solver) subtract(below []int32, values [][]float64, x []float64) {
	n, m := len(x), len(below)
	if n == 4 {
		p, q, u, v := x[0], x[1], x[2], x[3]
		a, b, c, d := values[0][4:][:m], values[1][3:][:m], values[2][2:][:m], values[3][1:][:m]
		for k, row := range below {
			s.cells[s.place[row]] -= a[k]*p + b[k]*q + c[k]*u + d[k]*v
		}
		return
	}
	for c, by := range x {
		column := values[c][n-c:][:m]
		for k, row := range below {
			s.cells[s.place[row]] -= column[k] * by
		}
	}
}

// solveTransposed replaces the table B with L⁻ᵀB.
func (s *solver) solveTransposed(g *gaussian) {
	for i := len(s.reached) - 1; i >= 0; i-- {
		j := int(s.reached[i])
		values, column := g.values[g.first[j]:g.first[j+1]], g.column(j)
		if s.columns == 1 { // the same without the calls, for the usual draw
			values = values[:len(column)]
			left := s.cells[i]
			for k := 1; k < len(column); k++ {
				left -= values[k] * s.cells[s.place[column[k]]]
			}
			s.cells[i] = left / values[0]
			continue
		}
		row := s.row(i)
		for k, below := range column[1:] {
			addScaled(row, s.row(int(s.place[below])), -values[k+1])
		}
		scale(row, 1/values[0])
	}
}

// crossProduct is the lower triangle of the table's transpose times itself.
func (s *solver) crossProduct() [][]float64 {
	out := newTable(s.columns, s.columns)
	for i := range s.reached {
		row := s.row(i)
		for c, x := range row {
			if x != 0 {
				addScaled(out[c][:c+1], row[:c+1], x)
			}
		}
	}
	return out
}

func scale(x []float64, by float64) {
	for i := range x {
		x[i] *= by
	}
}

// addScaled adds by*x to y.
func addScaled(y, x []float64, by float64) {
	x = x[:len(y)]
	for i := range y {
		y[i] += by * x[i]
	}
}

// addProducts adds weights[i]*x[i] to y for every i, four at a time so that y is
// read and written less often.
func addProducts(y, weights []float64, x [][]float64) {
	i := 0
	for ; i+4 <= len(weights); i += 4 {
		a, b, c, d := weights[i], weights[i+1], weights[i+2], weights[i+3]
		p, q, r, s := x[i][:len(y)], x[i+1][:len(y)], x[i+2][:len(y)], x[i+3][:len(y)]
		for k := range y {
			y[k] += a*p[k] + b*q[k] + c*r[k] + d*s[k]
		}
	}
	for ; i < len(weights); i++ {
		addScaled(y, x[i], weights[i])
	}
}

func dot(x, y []float64) float64 {
	y = y[:len(x)]
	total := 0.0
	for i := range x {
		total += x[i] * y[i]
	}
	return total
}
