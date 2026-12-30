package bayesianbandits

import (
	"cmp"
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
		if ends.err != nil {
			return ends.err
		}
		if end <= g.first[j] || end > len(g.values) || end-g.first[j] > n-j {
			return fmt.Errorf("column %d of the factor ends at %d", j, end)
		}
		g.first[j+1] = end
		column = column[:0]
		for last := j - 1; len(column) < end-g.first[j]; {
			i := rows.integer()
			if rows.err != nil {
				return rows.err
			}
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
// draws take one solve with L each, or if that is fewer, one for each row or for
// each feature of L the rows have between them.
type gaussianLaw struct {
	g    *gaussian
	mean []float64 // of each row, before the link

	// Row r is entries[ends[r-1]:ends[r]], with the features of every row in
	// one order. A feature's index counts from 0 for those of L, whose rows are
	// known, and from -1 down for the rest.
	entries []entry
	ends    []int
	known   []int32
	others  int

	// root times standard normals has the rows' covariance, apart from the
	// scale that unknown noise adds. It is nil until it pays to make it.
	root [][]float64
	// lower is whether root is square, with nothing after the diagonal.
	lower bool
	// twins[r] is the first row that is the same as row r, which a lower root
	// leaves out. Both get the same draws, or rounding would choose between them.
	twins []int

	drawn int // so far without the root
}

type entry struct {
	index int32
	value float64
}

func (g *gaussian) check(rows []Row) *badRow {
	width := g.width // of rows with every feature
	for r, row := range rows {
		if row.Features != nil {
			continue
		}
		if len(row.Values) == 0 {
			return bad(r, "is empty: for a row of zeros, make Features empty but not nil")
		}
		if width < 0 {
			width = len(row.Values)
		}
		if len(row.Values) != width {
			return bad(r, "has %d features, not %d", len(row.Values), width)
		}
	}
	for r, row := range rows {
		for _, feature := range row.Features {
			if feature < 0 || width >= 0 && feature >= width {
				return bad(r, "has feature %d, which the model does not", feature)
			}
		}
	}
	return nil
}

func (g *gaussian) at(rows []Row) law {
	l := &gaussianLaw{g: g, mean: make([]float64, len(rows)), ends: make([]int, len(rows))}
	total := 0
	for _, row := range rows {
		total += len(row.Values)
	}
	l.entries = make([]entry, 0, total)
	type place struct {
		feature    int
		index, met int32 // met counts the features met before
	}
	places := make(map[int]place)
	var before []place // arms tend to have the same feature in the same place
	ordered := true
	for r, row := range rows {
		last := int32(-1)
		for i, x := range row.Values {
			feature := i
			if row.Features != nil {
				feature = row.Features[i]
			}
			if i == len(before) {
				before = append(before, place{feature: -1})
			}
			if x == 0 {
				continue
			}
			if before[i].feature != feature {
				at, known := places[feature]
				if !known {
					at = place{feature, l.meet(feature), int32(len(places))}
					places[feature] = at
				}
				before[i] = at
			}
			ordered = ordered && before[i].met > last
			last = before[i].met
			l.entries = append(l.entries, entry{before[i].index, x})
		}
		l.ends[r] = len(l.entries)
	}
	if !ordered {
		l.order()
	}
	for r := range rows {
		for _, e := range l.row(r) {
			if e.index >= 0 {
				l.mean[r] += e.value * g.mean[l.known[e.index]]
			} else {
				l.mean[r] += e.value * g.rest.mean
			}
		}
	}
	return l
}

// order sorts every row and adds up a feature it has twice, so that rows that
// are the same look the same.
func (l *gaussianLaw) order() {
	kept, start := l.entries[:0], 0
	for r, end := range l.ends {
		row := l.entries[start:end]
		slices.SortFunc(row, func(a, b entry) int {
			return cmp.Or(cmp.Compare(a.index, b.index), cmp.Compare(a.value, b.value))
		})
		for i := 0; i < len(row); {
			e, lost := row[i], 0.0 // to rounding, so that 0.1 + 0.2 - 0.1 - 0.2 is 0
			for i++; i < len(row) && row[i].index == e.index; i++ {
				x, sum := row[i].value, e.value+row[i].value
				if math.Abs(x) > math.Abs(e.value) {
					lost += x - sum + e.value
				} else {
					lost += e.value - sum + x
				}
				e.value = sum
			}
			if e.value += lost; e.value != 0 {
				kept = append(kept, e)
			}
		}
		l.ends[r], start = len(kept), end
	}
	l.entries = kept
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
	s := solvers.Get().(*solver)
	defer solvers.Put(s)
	if l.root == nil {
		s.reach(l.g, l.known)
		if l.rootPays(s, size) {
			l.reduce(s)
		}
	}
	if l.root == nil {
		l.fillFromWeights(s, out, size, chance)
	} else {
		l.fillFromRoot(s, out, size, chance)
	}
	for _, row := range out {
		invert(l.g.link, row)
	}
}

// About how many additions take as long as one normal, and as one gamma variate
// or chi-square.
const normalCost, gammaCost = 16, 60

// rootPays is whether to make the root for size more draws. That takes a solve
// for each row or feature and a fold, which the draws should make up for: these
// and as many again, since more tend to follow. A draw without the root is a
// solve too, and can still be the cheaper one with many rows.
func (l *gaussianLaw) rootPays(s *solver, size int) bool {
	solves := len(l.mean)
	if l.fewFeatures() {
		solves = len(l.known)
	}
	if l.drawn += size; l.drawn < solves {
		return false
	}
	without, with, making := l.work(s)
	return with <= without && 2*l.drawn*without >= making
}

func (l *gaussianLaw) cost(size int) int {
	s := solvers.Get().(*solver)
	defer solvers.Put(s)
	s.reach(l.g, l.known)
	without, with, making := l.work(s)
	noise := 0
	if l.g.a != 0 {
		noise = gammaCost
	}
	return min(size*without, size*with+making) + size*noise
}

// work estimates a draw without and with the root, and making that.
func (l *gaussianLaw) work(s *solver) (without, with, making int) {
	solves, normals, numbers := len(l.mean), len(l.mean), len(l.mean)*len(l.mean)/2
	if l.fewFeatures() {
		solves, normals = len(l.known), len(l.known)+l.others
		numbers = len(l.mean) * normals
	}
	solve, weights := 0, len(s.reached)+l.others
	for _, j := range s.reached {
		solve += l.g.first[j+1] - l.g.first[j]
	}
	without = solve + len(l.entries) + normalCost*weights
	with = numbers*2/3 + normalCost*normals // four numbers at a time
	fold := solves * solves * weights * 3 / 2
	return without, with, solves*solve + fold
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
		// with few degrees of freedom it can round to zero
		square := max(chance.chiSquare(2*l.g.a), math.SmallestNonzeroFloat64)
		out[i] = math.Sqrt2 * math.Sqrt(l.g.b) / math.Sqrt(square)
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

// weightCells is about how many weights fillFromWeights holds at a time: 1 MiB.
const weightCells = 1 << 17

// fillFromWeights draws the weights of the rows' features, which s has reached.
func (l *gaussianLaw) fillFromWeights(s *solver, out [][]float64, size int, chance variates) {
	columns := min(size, 1+weightCells/(1+len(s.reached)+l.others))
	last, rest := make([]float64, columns), newTable(l.others, columns)
	for start := 0; start < size; start += columns {
		n := min(columns, size-start)
		spreads := l.spreads(last[:n], chance)
		s.reset(n)
		for i := range s.reached {
			scaledNormals(s.row(i), spreads, chance)
		}
		s.solveTransposed(l.g)
		for i := range rest {
			rest[i] = rest[i][:n]
			scaledNormals(rest[i], spreads, chance)
			scale(rest[i], l.g.rest.sd)
		}
		for r, row := range out {
			row = row[start : start+n]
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
}

// batch is how many draws fillFromRoot makes at a time, so that their normals
// stay in the processor's cache.
const batch = 128

func (l *gaussianLaw) fillFromRoot(s *solver, out [][]float64, size int, chance variates) {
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
			weights := l.root[r]
			if l.lower {
				if q := l.twins[r]; q < r {
					copy(row, out[q][start:])
					continue
				}
				weights = weights[:r+1]
			}
			for i := range row {
				row[i] = l.mean[r]
			}
			addProducts(row, weights, z)
		}
	}
}

// reduce makes root, a column per feature if the rows have fewer features than
// there are rows, and otherwise a square one. s has reached the features.
func (l *gaussianLaw) reduce(s *solver) {
	rows, known := len(l.mean), len(l.known)
	if l.fewFeatures() {
		s.reset(known)
		for i, row := range l.known {
			s.row(int(s.place[row]))[i] = 1
		}
		s.solve(l.g)
		each := newTable(known, known)
		s.fold(each)
		l.root = newTable(rows, known+l.others)
		for r := range l.root {
			for _, e := range l.row(r) {
				if e.index >= 0 {
					addScaled(l.root[r][:e.index+1], each[e.index][:e.index+1], e.value)
				} else {
					l.root[r][known-1-int(e.index)] = e.value * l.g.rest.sd
				}
			}
		}
		return
	}
	s.reset(rows)
	others := make([][]entry, l.others) // the rows that have each, and its value
	l.twins = make([]int, rows)
	for r := range rows {
		if l.twins[r] = l.twin(r); l.twins[r] < r {
			continue
		}
		for _, e := range l.row(r) {
			if e.index >= 0 {
				s.row(int(s.place[l.known[e.index]]))[r] = e.value
			} else {
				having := &others[-1-e.index]
				*having = append(*having, entry{int32(r), e.value * l.g.rest.sd})
			}
		}
	}
	s.solve(l.g)
	l.root, l.lower = newTable(rows, rows), true
	// first what only one row has, while root is still a diagonal
	for _, having := range others {
		if len(having) == 1 {
			r := having[0].index
			l.root[r][r] = math.Hypot(l.root[r][r], having[0].value)
		}
	}
	for _, having := range others {
		if len(having) < 2 {
			continue
		}
		if len(s.cells) > foldCells {
			s.fold(l.root)
		}
		row := s.extend()
		for _, e := range having {
			row[e.index] = e.value
		}
	}
	s.fold(l.root)
}

// fewFeatures is whether the rows have no more features than there are rows.
func (l *gaussianLaw) fewFeatures() bool {
	return len(l.known)+l.others <= len(l.mean)
}

func (l *gaussianLaw) twin(r int) int {
	for q := range r {
		if l.mean[q] == l.mean[r] && slices.Equal(l.row(q), l.row(r)) {
			return q
		}
	}
	return r
}

// solver is the scratch space for solves with L. They touch only the rows that
// the features asked about depend on, usually few of all.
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
	if s.reached = s.reached[:0]; len(from) == 0 {
		return
	}
	words := len(g.mean)/64 + 1
	if words > len(s.marks) {
		s.marks, s.place = make([]uint64, words), make([]int32, words*64)
	}
	marks := s.marks[:words]
	for _, row := range from {
		marks[row/64] |= 1 << (row % 64)
	}
	last := -2
	for w := range marks {
		for marks[w] != 0 {
			j := w*64 + bits.TrailingZeros64(marks[w])
			marks[w] &= marks[w] - 1
			s.place[j] = int32(len(s.reached))
			s.reached = append(s.reached, int32(j))
			// a column that continues the last one has only rows it marked
			if j != last+1 || !g.continues(j) {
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

// extend adds a zeroed row to the table.
func (s *solver) extend() []float64 {
	n := len(s.cells)
	s.cells = slices.Grow(s.cells, s.columns)[:n+s.columns]
	clear(s.cells[n:])
	return s.cells[n:]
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

// foldCells is about how much of a table fold takes at a time, so that it stays
// in the processor's cache: 256 KiB. reduce doesn't add to a larger one.
const foldCells = 1 << 15

// fold makes root, the lower triangular root of a covariance C, that of
// C + BᵀB for the table B, and uses B up. These are Householder reflections of
// rootᵀ with B below it. Making BᵀB would be simpler, but it squares the numbers,
// and rounding then loses what tells nearly equal arms apart.
func (s *solver) fold(root [][]float64) {
	n := s.columns
	products := make([]float64, n)
	for left := s.cells; len(left) > 0; {
		part := left[:min(len(left), (1+foldCells/n)*n)]
		left = left[len(part):]
		foldPart(root, part, products)
	}
	s.cells = s.cells[:0]
}

func foldPart(root [][]float64, part, products []float64) {
	n := len(products)
	for k := range root {
		along := products[k:]
		clear(along)
		for cells := part; len(cells) > 0; cells = cells[n:] {
			if x := cells[k]; x != 0 {
				addScaled(along, cells[k:n], x)
			}
		}
		if along[0] == 0 {
			continue
		}
		before := root[k][k]
		after := math.Sqrt(before*before + along[0])
		root[k][k] = after
		for i := k + 1; i < n; i++ {
			was := root[i][k]
			root[i][k] = (before*was + along[i-k]) / after
			along[i-k] = (was + root[i][k]) / (before + after)
		}
		for cells := part; len(cells) > 0; cells = cells[n:] {
			if x := cells[k]; x != 0 {
				addScaled(cells[k+1:n], along[1:], -x)
			}
		}
	}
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
