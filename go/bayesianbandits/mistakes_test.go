package bayesianbandits

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// mistakes are plausible errors, each one edit to the source. The tests for its
// file have to fail with it in place, or they have a gap. For a policy those are
// the recorded cases alone, since other languages have nothing else.
var mistakes = []struct{ name, file, right, wrong string }{
	{"tie to the later arm", "policy.go", "!(score > bar)", "!(score >= bar)"},
	{"tie in a slate to the later arm", "policy.go", "score > r.scores[at-1]", "score >= r.scores[at-1]"},
	{"NaN is the best score", "policy.go", "score = math.Inf(-1)", "score = math.Inf(1)"},
	{"slate longer than the arms", "policy.go", "return min(max(topK, 1), len(samples)), nil", "return max(topK, 1), nil"},

	{"deciding draw not counted", "thompson_sampling.go", "addPicks(wins[i], slate, 1)", "addPicks(wins[i], slate, 0)"},
	{"counts over one draw too few", "thompson_sampling.go", "float64(extra + 1)", "float64(extra)"},
	{"bar for the first slot, not the last", "thompson_sampling.go", "bar[i] = top[len(top)-1].score", "bar[i] = top[0].score"},
	{"draws without enough scores skipped", "thompson_sampling.go", "addPicks(wins, rankDraw(draws, i, c.slots), 1)", ""},
	{"last extra draw skipped", "thompson_sampling.go", "left > 0; left -= batch", "left > 1; left -= batch"},
	{"block after the first repeated", "thompson_sampling.go", "row[start:end] {", "row[:end-start] {"},
	{"new best kept with the wrong arm", "thompson_sampling.go", "math.Float64frombits(bits), by", "math.Float64frombits(bits), max(by, arm)"},

	{"lower order statistic", "upper_confidence_bound.go", "if fraction == 0 {", "if fraction >= 0 {"},
	{"quantile over n, not n-1", "upper_confidence_bound.go", "position := float64(q * float64(len(x)-1))", "position := float64(q * float64(len(x)))"},
	{"arm skipped that could just win", "upper_confidence_bound.go", "return within <= limit", "return within < limit"},
	{"arm with NaN skipped", "upper_confidence_bound.go", "if x <= bar {", "if !(x > bar) {"},
	{"caller's draws reordered", "upper_confidence_bound.go", "copy(scratch, row)", "scratch = row"},
	{"wrong number of draws asked for", "upper_confidence_bound.go", "SamplesNeeded() int { return p.samples }", "SamplesNeeded() int { return 1 }"},
	{"NaN moved with the smallest", "upper_confidence_bound.go", "if v < pivot {", "if !(v >= pivot) {"},
	{"NaN above the quantile ignored", "upper_confidence_bound.go", "if !(v > b) {", "if v < b || b != b {"},

	{"greedy arm not explored", "epsilon_greedy.go", "addPicks(table, best, 1-p.epsilon)", "addPicks(table, best, 1-p.epsilon-p.epsilon/float64(arms))"},
	{"certain of the arm it explored", "epsilon_greedy.go", "addPicks(table, best,", "addPicks(table, picks,"},
	{"explores when it should not", "epsilon_greedy.go", "rng.uniform() < p.epsilon", "rng.uniform() > p.epsilon"},
	{"explores one arm of a slate", "epsilon_greedy.go", "picks = rng.choose(arms, slots)", "picks[0] = rng.integer(arms)"},

	{"draw counted twice in a mean", "policy.go", "h += x[7]", "h += x[6]"},
	{"no eta", "exp3a.go", "math.Exp(p.eta * gap)", "math.Exp(0*p.eta + gap)"},
	{"overflowed best arm", "exp3a.go", "if mean != best {", "if true {"},
	{"NaN mean kept", "exp3a.go", "weights[arm] = math.Inf(-1)", "weights[arm] = mean"},
	{"gamma added, not mixed", "exp3a.go", "weights[arm]*(1-p.gamma)/total", "weights[arm]/total"},
	{"underflowed slates in weight order", "exp3a.go", "slate[slot] = positive[i]", "slate[slot] = positive[i*0+slot]"},
	{"underflowed slots all even", "exp3a.go", "if w == 0 {", "if w < 0 {"},
	{"first slot repeated", "exp3a.go", "out[m][arm] += d * both", "out[m][arm] = out[0][arm] + 0*d*both"},
	{"arm races itself", "exp3a.go", "after := ahead[arm], behind[arm+1]", "after := ahead[arm], behind[arm]"},
	{"time steps too long", "exp3a.go", "logStep := 1 /", "logStep := 1.2 /"},
	{"time steps too long for a long slate", "exp3a.go", "max(k, 16)", "16"},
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
	{"arm that is out takes part", "information_directed_sampling.go", "return x > math.Inf(-1) })", "return true })"},
	{"arm that is NaN takes part", "information_directed_sampling.go", "return x > math.Inf(-1) })", "return x != math.Inf(-1) })"},
	{"arm out for one draw", "information_directed_sampling.go", "if slices.ContainsFunc(row, func(x float64) bool { return x > math.Inf(-1) }) {", "if !slices.ContainsFunc(row, func(x float64) bool { return !(x > math.Inf(-1)) }) {"},
	{"arms that are out from the last", "information_directed_sampling.go", "ruledOut[:slots-len(picks)]", "ruledOut[len(ruledOut)-slots+len(picks):]"},
	{"arms that are out without a probability", "information_directed_sampling.go", "table[len(picks)][arm] = 1", "table[len(picks)][arm] = 0"},
	{"probabilities given to the arms before", "information_directed_sampling.go", "table[slot][live[i]] = chance", "table[slot][i] = chance"},
	{"slot left over without a random number", "information_directed_sampling.go", "rng.uniform() // every slot", "// every slot"},
	{"least regret ignored once resolved", "information_directed_sampling.go", "single = least", "single = 0"},

	{"weights not rescaled after a pick", "random.go", "cumulative/total > u", "cumulative > u"},
	{"tiny weights rounded away", "random.go", "cumulative/total > u", "cumulative > u*total"},
	{"arm without weight picked", "random.go", "cumulative/total > u", "cumulative/total >= u"},
	{"arm drawn twice", "random.go", "left[picks[slot]] = 0", "left[picks[slot]] *= 1"},
	{"explores the first arms only", "random.go", "i + r.IntN(n-i)", "i + r.IntN(k-i)"},
	{"explores in runs", "random.go", "return all[:k]", "for i := range k { all[i] = (all[0] + i) % n }; return all[:k]"},
	{"explores an arm twice", "random.go", "all[i], all[j] = all[j], all[i]", "all[i] = all[j]"},
	{"last arm never explored", "random.go", "r.IntN(below)", "r.IntN(max(1, below-1))"},

	{"normals in place of a t", "gaussian.go", "if l.g.a == 0 {", "if true {"},
	{"noise ratio inverted", "gaussian.go", "math.Sqrt(l.g.b) / math.Sqrt(square)", "math.Sqrt(square) / math.Sqrt(l.g.b)"},
	{"noise of no degrees divided by", "gaussian.go", "max(chance.chiSquare(2*l.g.a), math.SmallestNonzeroFloat64)", "chance.chiSquare(2*l.g.a)"},
	{"half the degrees of freedom", "gaussian.go", "chance.chiSquare(2*l.g.a)", "chance.chiSquare(l.g.a)"},
	{"one noise variance for a batch", "gaussian.go", "chance.normals(z)\n\tfor i, s := range spreads {\n\t\tz[i] *= s", "chance.normals(z)\n\tfor i := range spreads {\n\t\tz[i] *= spreads[0]"},
	{"batches overwrite the first", "gaussian.go", "row = row[start : start+n]\n\t\t\tweights", "row = row[:n]\n\t\t\tweights"},
	{"link ignored", "gaussian.go", "invert(l.g.link, row)", "_ = row"},
	{"link ignored for one draw", "gaussian.go", "invert(l.g.link, row)", "if size > 1 {\ninvert(l.g.link, row)\n}"},
	{"logit upside down", "gaussian.go", "math.Exp(-x)", "math.Exp(x)"},
	{"log not limited", "gaussian.go", "math.Exp(min(max(x, -700), 700))", "math.Exp(x)"},
	{"other features' mean ignored", "gaussian.go", "l.mean[r] += e.value * g.rest.mean", "_ = r"},
	{"precision for a deviation", "gaussian.go", "s.Rest.Mean, 1/math.Sqrt(s.Rest.Precision)", "s.Rest.Mean, 1/s.Rest.Precision"},
	{"rows of L in feature order", "gaussian.go", "l.known = append(l.known, l.g.rows[at])", "l.known = append(l.known, int32(at))"},
	{"feature taken for the row before's", "gaussian.go", "if before[i].feature != feature {", "if before[i].feature < 0 {"},
	{"rows missed after a cancelled entry", "gaussian.go", "for _, i := range g.column(j)[1:] {\n\t\t\t\t\tmarks", "for _, i := range g.column(j)[1:min(2, len(g.column(j)))] {\n\t\t\t\t\tmarks"},
	{"rows assumed marked", "gaussian.go", "if j != last+1 || !g.continues(j) {", "if j != last+1 {"},
	{"next list taken for a shared one", "gaussian.go", " && len(g.column(j)) == len(g.column(j-1))-1", ""},
	{"next list taken for a marked one", "gaussian.go", "if j != last+1 || !g.continues(j) {", "if j != last+1 || g.start[j] != g.start[last]+1 {"},
	{"columns apart solved together", "gaussian.go", "j != int(s.reached[i+n-1])+1 || !g.continues(j)", "!g.continues(j)"},
	{"columns with other rows solved together", "gaussian.go", "j != int(s.reached[i+n-1])+1 || !g.continues(j)", "j != int(s.reached[i+n-1])+1"},
	{"first of four columns skipped", "gaussian.go", "for k := range n {\n\t\t\t\taddScaled(rows[n]", "for k := 1; k < n; k++ {\n\t\t\t\taddScaled(rows[n]"},
	{"last of a draw's normals dropped", "gaussian.go", "for ; i < len(weights); i++ {", "for ; i+1 < len(weights); i++ {"},
	{"columns share too much", "gaussian.go", "slices.Equal(column, g.column(j - 1)[1:])", "len(column) == len(g.column(j - 1)[1:])"},
	{"other features all one", "gaussian.go", "known-1-int(e.index)", "known"},
	{"half a covariance", "gaussian.go", "weights = weights[:r+1]", "weights = weights[:r]"},
	{"root not grown", "gaussian.go", "math.Sqrt(before*before + along[0])", "math.Sqrt(along[0])"},
	{"earlier folds forgotten", "gaussian.go", "(before*was + along[i-k]) / after", "along[i-k] / after"},
	{"earlier folds not reflected", "gaussian.go", "(was + root[i][k]) / (before + after)", "root[i][k] / (before + after)"},
	{"arm not subtracted from the later ones", "gaussian.go", "addScaled(cells[k+1:n], along[1:], -x)", "_ = x"},
	{"small columns left out", "gaussian.go", "if along[0] == 0 {", "if along[0] < 1e-12 {"},
	{"folded twice", "gaussian.go", "\ts.cells = s.cells[:0]\n}\n\nfunc foldPart", "}\n\nfunc foldPart"},
	{"only the first part folded", "gaussian.go", "left = left[len(part):]", "left = nil"},
	{"twin arms told apart by rounding", "gaussian.go", "if q := l.twins[r]; q < r {", "if q := l.twins[r]; q < r-5 {"},
	{"no twins", "gaussian.go", "l.twins[r] = l.twin(r); l", "l.twins[r] = r; l"},
	{"twins of the first arm only", "gaussian.go", "for q := range r {\n\t\tif l.mean", "for q := range min(r, 1) {\n\t\tif l.mean"},
	{"twins next to each other only", "gaussian.go", "for q := range r {\n\t\tif l.mean", "for q := max(r-1, 0); q < r; q++ {\n\t\tif l.mean"},
	{"features in any order", "gaussian.go", "if !ordered {", "if false {"},
	{"feature in two parts not noticed", "gaussian.go", "before[i].met > last", "before[i].met >= last"},
	{"feature in two parts counted once", "gaussian.go", "e.value = sum", "_ = sum"},
	{"parts leave a rounding error", "gaussian.go", "e.value += lost; e", "e"},
	{"rounding error of the smaller part", "gaussian.go", "math.Abs(x) > math.Abs(e.value)", "math.Abs(x) < math.Abs(e.value)"},
	{"feature that adds up to nothing kept", "gaussian.go", "e.value += lost; e.value != 0", "e.value += lost; true"},
	{"parts added in any order", "gaussian.go", "cmp.Or(cmp.Compare(a.index, b.index), cmp.Compare(a.value, b.value))", "cmp.Compare(a.index, b.index)"},
	{"a solve per draw when rows are fewer", "gaussian.go", "l.drawn < solves", "l.drawn < 0*solves"},
	{"draws before not counted", "gaussian.go", "l.drawn += size", "l.drawn = size"},
	{"root larger than a solve", "gaussian.go", "with <= without &&", "with > 0 &&"},
	{"factor left out of a solve", "gaussian.go", "solve += l.g.first[j+1] - l.g.first[j]", "solve += 0 * int(j)"},
	{"weights take any memory", "gaussian.go", "min(size, 1+weightCells/(1+len(s.reached)+l.others))", "size"},
	{"every batch of weights has the first draws' place", "gaussian.go", "s.solveTransposed(l.g)\n\t\tfor i := range rest {", "s.solveTransposed(l.g)\n\t\tstart := 0\n\t\tfor i := range rest {"},
	{"a solve per row for one draw", "gaussian.go", "solves, normals, numbers := len(l.mean),", "solves, normals, numbers := min(len(l.known), len(l.mean)),"},
	{"normals left out of a draw from the root", "gaussian.go", "normalCost*normals //", "0*normals //"},
	{"normals left out of a draw without the root", "gaussian.go", "+ normalCost*weights", "+ 0*weights"},
	{"fold left out of the root's cost", "gaussian.go", "solves*solve + fold", "solves*solve + 0*fold"},
	{"other feature of one arm added, not combined", "gaussian.go", "math.Hypot(l.root[r][r], having[0].value)", "l.root[r][r] + having[0].value"},
	{"other features shared by arms ignored", "gaussian.go", "row[e.index] = e.value", "row[e.index] = 0"},
	{"arms with the same mean taken for twins", "gaussian.go", "l.mean[q] == l.mean[r] && slices.Equal(l.row(q), l.row(r))", "l.mean[q] == l.mean[r]"},
	{"scratch row left dirty", "gaussian.go", "clear(s.cells[n:])", ""},
	{"row without features", "gaussian.go", "if len(row.Values) == 0 {", "if false {"},
	{"rows of two lengths", "gaussian.go", "if len(row.Values) != width {", "if g.width >= 0 && len(row.Values) != width {"},
	{"scratch space left dirty", "gaussian.go", "\tclear(s.cells)\n", ""},
	{"marks left behind", "gaussian.go", "marks[w] &= marks[w] - 1", "marks[w] &= marks[w] - 1; if len(s.reached) == 9 { break }"},
	{"L solved without its diagonal", "gaussian.go", "scale(rows[n], 1/values[n][0])", "scale(rows[n], 1)"},

	{"scale for a rate", "grouped.go", "chance.gamma(p[0]) / p[1]", "chance.gamma(p[0]) * p[1]"},
	{"unseen group has the first group's posterior", "grouped.go", "out[i] = m.prior", "out[i] = m.groups[1]"},
	{"every group has the first one's posterior", "grouped.go", "m.groups[key] = values[i*n : (i+1)*n]", "m.groups[key] = values[i*0 : n]"},
	{"every draw in the first place", "grouped.go", "out[i][draw*n:(draw+1)*n]", "out[i][draw*0:n]"},
	{"whole groups rounded together", "grouped.go", "strconv.FormatFloat(x, 'f', 0, 64) != text", "false"},
	{"feature listed twice counted once", "grouped.go", "group += x", "group = x"},
	{"true and false swapped", "grouped.go", "\t\t\ttext = \"1\"\n\t\tcase \"false\":\n\t\t\ttext = \"0\"", "\t\t\ttext = \"0\"\n\t\tcase \"false\":\n\t\t\ttext = \"1\""},
	{"classes turned into text", "grouped.go", "return &dirichletModel{m}, classes, err", "for i := range classes {\nclasses[i] = fmt.Sprint(classes[i])\n}\nreturn &dirichletModel{m}, classes, err"},
	{"later version of the classes' prior", "grouped.go", "if s.Prior.V != 1 || s.Posterior != nil && s.Posterior.V != 1 {\n\t\treturn nil, nil,", "if s.Posterior != nil && s.Posterior.V != 1 {\n\t\treturn nil, nil,"},
	{"later version of the classes' posterior", "grouped.go", "if s.Prior.V != 1 || s.Posterior != nil && s.Posterior.V != 1 {\n\t\treturn nil, nil,", "if s.Prior.V != 1 {\n\t\treturn nil, nil,"},
	{"token of null read as zero", "grouped.go", "any(*label) != nil && string(text)", "false && string(text)"},
	{"token of a list", "grouped.go", "text[0] == '[' ||", "false ||"},
	{"token rounded as a float32", "grouped.go", "x != want && (short", "false && x != want && (short"},
	{"short form of a whole float32", "grouped.go", "(short != want || want == math.Trunc(want))", "short != want"},
	{"float32 that is exact refused", "grouped.go", "x != want && (short", "(short"},
	{"logit of zero", "gaussian.go", "scores[i] = 1 / (1 + math.Exp(-x))", "scores[i] = 1 / (1 + math.Exp(-x)) * (x / x)"},
	{"token rounded", "grouped.go", "x.IsValid() && x.CanFloat() &&", "false &&"},

	{"custom learner drawn as a normal", "learner.go", "if block == nil {\n\t\treturn", "if block == nil {\n\t\tblock = new(struct {\nV int\nSteps bool\n})\nblock.V = 1\n\t}\n\tif false {\n\t\treturn"},
	{"only a class for each draw", "learner.go", "copy(row[r*k:], draws[d*k:(d+1)*k])", "row[r*k] = draws[d*k]"},
	{"pipeline steps not noticed", "learner.go", "steps: block.Steps", ""},
	{"last buffer read past the end", "safetensors.go", "x.chunk[:min(len(x.chunk), x.left*x.width)]", "x.chunk"},
	{"buffer not refilled", "safetensors.go", "if x.err == nil {\n\t\t\t_, x.err", "if x.err == nil && x.from != nil {\n\t\t\tdefer func() { x.from = nil }()\n\t\t\t_, x.err"},
	{"cut-off file read as zeros", "safetensors.go", "|| t.Span[1] > size-start {", "{"},
	{"large whole numbers cut in half", "safetensors.go", "v := int64(binary.LittleEndian.Uint64(b))", "v := int64(int32(binary.LittleEndian.Uint64(b)))"},

	{"small shape without its power", "random.go", "logScale = -r.ExpFloat64() / shape", "logScale = -r.ExpFloat64()"},
	{"shape off by a third", "random.go", "d := shape - 1.0/3", "d := shape"},
	{"squeeze too wide", "random.go", "1-0.0331*z*z*z*z", "1-0.00331*z*z*z*z"},
	{"chi-square of twice the degrees", "random.go", "2 * r.gamma(df/2)", "2 * r.gamma(df)"},
	{"classes not normalised", "random.go", "out[i] /= total", "out[i] /= 1"},
	{"NaN for one number of degrees", "random.go", "return 2 * r.gamma(df/2)", "if df == 120 {\nreturn math.NaN()\n}\nreturn 2 * r.gamma(df/2)"},
	{"small classes underflow", "random.go", "math.Exp(x - largest)", "math.Exp(x)"},

	{"arms given each other's learners", "agent.go", "newLearner(file, arm[1], blocks[i])", "newLearner(file, arms[len(arms)-1-i][1], blocks[len(arms)-1-i])"},
	{"arm drawn from another's serving data", "agent.go", "newLearner(file, arm[1], blocks[i])", "newLearner(file, arm[1], blocks[len(arms)-1-i])"},
	{"arms that share a learner drawn alone", "agent.go", "return []*posterior{a.learner.at(some)}", "var out []*posterior\n\t\tfor i := range some {\n\t\t\tout = append(out, a.learner.at(some[i:i+1]))\n\t\t}\n\t\treturn out"},
	{"agent without a context has 0 for it", "agent.go", "{Values: []float64{1}}", "{Values: []float64{0}}"},
	{"pipeline of the first arm only", "agent.go", "if learner.steps {", "if learner.steps && i == 0 {"},
	{"no reward for the deciding draw", "agent.go", "if p.reward == nil {", "if p.reward == nil || size == p.policy.SamplesNeeded() {"},
	{"no reward for later draws", "agent.go", "if p.reward == nil {", "if p.reward == nil || size != p.policy.SamplesNeeded() {"},
	{"reward's shorter row ignored", "agent.go", "b.samples[arm][i] = slices.Clip(row)", "_ = slices.Clip(row)"},
	{"arm's rewards that run into the next", "agent.go", "slices.Clip(row) // or", "row // or"},
	{"rewards of the first context for all", "agent.go", "draws[arm] = rows[i]", "draws[arm] = rows[0*i]"},
	{"reward given the first context for all", "agent.go", "for i, context := range contexts {\n\t\tfor arm", "for i, context := range contexts {\n\t\tcontext = contexts[0]\n\t\tfor arm"},
	{"reward that changes the arms", "agent.go", "slices.Clone(p.tokens), draws)", "p.tokens, draws)"},
	{"reward's error with the context's place in its group", "agent.go", "reward function, context %d: %w\", first+i", "reward function, context %d: %w\", i"},
	{"later draws' errors with the context's place in its group", "agent.go", "contexts, first, size, &p.more)", "contexts, 0, size, &p.more)"},
	{"first draws' errors with the context's place in its group", "agent.go", "contexts[first:last], first, size, &p.first)", "contexts[first:last], 0, size, &p.first)"},
	{"reward function's error ignored", "agent.go", "if err := p.reward(context, slices.Clone(p.tokens), draws); err != nil {", "if err := p.reward(context, slices.Clone(p.tokens), draws); false {"},
	{"featurizer given the first context for all", "agent.go", "for i, context := range contexts {\n\t\town", "for i, context := range contexts {\n\t\tcontext = contexts[0]\n\t\town"},
	{"featurizer that changes the arms", "agent.go", "a.featurize(context, a.Tokens())", "a.featurize(context, a.tokens)"},
	{"featurizer's error lost", "agent.go", "arm featurizer, context %d: %w", "arm featurizer, context %d: %v"},
	{"rows too many", "agent.go", "if len(own) != len(a.tokens) {", "if len(own) < len(a.tokens) {"},
	{"row missing", "agent.go", "if len(own) != len(a.tokens) {", "if len(own) > len(a.tokens) {"},
	{"rows context by context", "agent.go", "rows[arm*len(contexts)+i] = row", "rows[i*len(a.tokens)+arm] = row"},
	{"deciding draws overwritten", "agent.go", "first, size, &p.more)", "first, size, &p.first)"},
	{"rewards of another length accepted", "agent.go", "if len(row) != size {", "if false {"},
	{"policy that wants no draws", "agent.go", "size := c.policy.SamplesNeeded()\n\tif size < 1 {", "size := c.policy.SamplesNeeded()\n\tif false {"},
	{"every slot given the first pick", "agent.go", "slates[i][slot] = p.tokens[arm]", "slates[i][slot] = p.tokens[slate[0]+0*arm]"},
	{"slate always one arm", "agent.go", "p.policy.Select(samples, p.rng, p.topK)", "p.policy.Select(samples, p.rng, 0*p.topK)"},
	{"slate's probabilities for one arm", "agent.go", "\t\t}, p.topK)", "\t\t}, 0*p.topK)"},
	{"classes and rows the other way round", "learner.go", "copy(row[r*k:], draws[d*k:(d+1)*k])", "for c, x := range draws[d*k : (d+1)*k] {\nrow[c*p.rows+r] = x\n}"},
	{"later blocks of draws over the first", "learner.go", "some := out[first:min(first+block, size)]", "some := out[:min(block, size-first)]"},
	{"probabilities of the first context for all", "agent.go", "append(table, chances...)", "append(table, append(table, chances...)[0])"},
	{"own policy: given a pull in pieces", "agent.go", "if builtIn(c.policy) && (size > 1 || probabilities) {", "if size > 1 || probabilities {"},
	{"own policy: taken for the one it embeds", "policy.go", "\tswitch policy.(type) {", "\tif _, ok := policy.(interface{ check() error }); ok {\n\t\treturn true\n\t}\n\tswitch policy.(type) {"},
	{"own policy: pointer to one here taken for the caller's", "policy.go", ",\n\t\t*ThompsonSampling, *EpsilonGreedy, *UpperConfidenceBound, *EXP3A, *InformationDirectedSampling:", ":"},
	{"new policy not checked", "agent.go", "if err := checkPolicy(c.policy); err != nil {", "if err := error(nil); err != nil {"},
	{"policy of one request given to all", "agent.go", "LipschitzContextualAgent[C, T] {\n\tnext := *a\n\tnext.policy = policy\n\treturn &next", "LipschitzContextualAgent[C, T] {\n\ta.policy = policy\n\treturn a"},
	{"policy of one request given to an agent for all", "agent.go", "Agent[T] {\n\tnext := *a\n\tnext.arms = a.arms.WithPolicy(policy)\n\treturn &next", "Agent[T] {\n\ta.arms = a.arms.WithPolicy(policy)\n\treturn a"},
	{"contexts kept together for many draws", "agent.go", "drawCells/len(c.tokens)/size", "drawCells/len(c.tokens)"},
	{"contexts together at any cost", "agent.go", "apart*most > cost(0, most)*few", "apart > 0"},
	{"contexts apart at any cost", "agent.go", "apart*most > cost(0, most)*few", "false"},
	{"contexts together for the same cost", "agent.go", "apart*most > cost(0, most)*few", "apart*most >= cost(0, most)*few"},
	{"every context at the first one's cost", "agent.go", "cost(context, context+1)", "cost(0*context, 1)"},
	{"contexts for the cost at even steps", "agent.go", "i * (most - 1) / (few - 1)", "i * most / few"},
	{"cost of some contexts for all", "agent.go", "apart*most > cost(0, most)*few", "apart > cost(0, most)"},
	{"cost of 1000 draws for any policy", "agent.go", "fewestDraws, p.extraDraws()", "fewestDraws, 1000+0*p.extraDraws()"},
	{"the first context's draw for all", "agent.go", "own[arm] = rows[first:last]", "own[arm] = rows[:last-first]"},
	{"shared draw replaced", "agent.go", "\t\tif size > 1 {\n\t\t\tif own, err", "\t\tif size > 0 {\n\t\t\tif own, err"},
	{"posterior of the first context for all", "agent.go", "own := at(first, last)", "own := at(0, last-first)"},
	{"rows of the first contexts for every group", "agent.go", "return a.at(contexts[first:last]) }", "return a.at(contexts[:last-first]) }"},
	{"rows taken arm by arm for each context", "agent.go", "rows[arm*len(contexts):][first:last]...", "rows[first*len(a.tokens)+arm:][:last-first]..."},
	{"contexts mixed with arms", "agent.go", "b.samples = append(b.samples, rows[:len(contexts):len(contexts)])", "mixed := make([][]float64, len(contexts))\n\t\tfor i := range mixed {\n\t\t\tmixed[i] = b.rows[i*len(p.tokens)+len(b.samples)]\n\t\t}\n\t\tb.samples = append(b.samples, mixed)"},
	{"arm that runs into the next", "agent.go", "rows[:len(contexts):len(contexts)]", "rows[:len(contexts)]"},
	{"context that runs into the next", "agent.go", "left[:n:n])", "left[:n])"},
	{"agent's own learner given away", "agent.go", "learner := *a.learners[i] // or the caller could change the agent's\n\t\treturn &learner", "return a.learners[i]"},
	{"agent's own shared learner given away", "agent.go", "learner := *a.learner\n\treturn &learner", "return a.learner"},
	{"policy that leaves a context out", "agent.go", "if len(picks) != len(contexts) || p.probabilities &&", "if p.probabilities &&"},
	{"policy that leaves a context's probabilities out", "agent.go", "|| p.probabilities && len(chances) != len(contexts) {", "{"},
	{"rows of an agent not checked", "agent.go", "if bad := a.learner.check(rows); bad != nil {", "if bad := a.learner.check(rows[:0]); bad != nil {"},
	{"rows of the first arm alone checked", "agent.go", "if bad := a.learner.check(rows); bad != nil {", "if bad := a.learner.check(rows[:len(contexts)]); bad != nil {"},
	{"contexts not checked", "agent.go", "return a.at(contexts[first:last]) }, a.check(contexts)", "return a.at(contexts[first:last]) }, a.check(contexts[:1])"},
	{"bad row blamed on another arm", "agent.go", "bad.row%len(contexts), a.tokens[bad.row/len(contexts)]", "bad.row/len(a.tokens), a.tokens[bad.row%len(a.tokens)]"},
	{"group whose draws fail left out", "agent.go", "size, &p.first); err != nil {\n\t\t\t\treturn nil, nil, err", "size, &p.first); err != nil {\n\t\t\t\tbreak"},
	{"group whose choice fails left out", "agent.go", "contexts[first:last], first, own)\n\t\tif err != nil {\n\t\t\treturn nil, nil, err", "contexts[first:last], first, own)\n\t\tif err != nil {\n\t\t\tbreak"},
	{"posteriors of the first group for all", "agent.go", "posteriors, own := at(first, last)", "posteriors, own := at(0, min(group, last))"},
	{"later contexts' slates not checked", "agent.go", "if len(slate) != slots {", "if len(slate) != slots && i == 0 {"},
	{"later places' probabilities not checked", "agent.go", "if p.probabilities && len(chances[i][slot]) != len(p.tokens) {", "if p.probabilities && slot == 0 && len(chances[i][slot]) != len(p.tokens) {"},
	{"later contexts' probabilities not checked", "agent.go", "if p.probabilities && len(chances[i][slot]) != len(p.tokens) {", "if p.probabilities && i == 0 && len(chances[i][slot]) != len(p.tokens) {"},
	{"only the first arm's learner checks the contexts", "agent.go", "if bad := learner.check(contexts); bad != nil {", "if bad := learner.check(contexts); bad != nil && i == 0 {"},
	{"policy's error lost", "agent.go", "}, p.topK)\n\t} else {\n\t\tpicks, err = p.policy.Select", "}, p.topK)\n\t} else {\n\t\tpicks, _ = p.policy.Select"},
	{"draws of the first request's size for all", "agent.go", "b.cells = slices.Grow(b.cells[:0], size*numbers)[:size*numbers]", "if b.cells == nil {\n\t\tb.cells = make([]float64, size*numbers)\n\t}\n\tb.cells = b.cells[:size*numbers]"},
	{"NaN in a later row", "learner.go", "if math.IsNaN(x) || math.IsInf(x, 0) {", "if i == 0 && (math.IsNaN(x) || math.IsInf(x, 0)) {"},
	{"later rows of any length", "learner.go", "if row.Features != nil && len(row.Features) != len(row.Values) {", "if i == 0 && row.Features != nil && len(row.Features) != len(row.Values) {"},
	{"a pull for no contexts", "agent.go", "if len(contexts) == 0 {", "if false {"},
	{"later draws of none", "agent.go", "\t\t\tif size < 1 {\n\t\t\t\treturn nil,", "\t\t\tif false {\n\t\t\t\treturn nil,"},
	{"last group of contexts too long", "agent.go", "last := min(first+group, len(contexts))", "last := first + group"},
	{"groups of contexts overlap", "agent.go", "first += group {", "first += max(1, group-1) {"},
	{"no featurizer", "agent.go", "if featurize == nil {", "if false {"},
	{"next arm's draws start too early", "agent.go", "n := size * q.outputs", "n := size * posteriors[0].outputs"},
	{"empty slate is one arm", "agent.go", "if k == 0 {", "if false {"},
	{"negative slate is one arm", "agent.go", "[C, T]) PullTopK(contexts []C, k int) ([][]T, error) {\n\tslates, _, err := a.pull(contexts, max(k, 0), false)", "[C, T]) PullTopK(contexts []C, k int) ([][]T, error) {\n\tslates, _, err := a.pull(contexts, k, false)"},
	{"reward of one request given to all", "agent.go", "LipschitzContextualAgent[C, T] {\n\tnext := *a\n\tnext.reward = reward\n\treturn &next", "LipschitzContextualAgent[C, T] {\n\ta.reward = reward\n\treturn a"},
	{"random numbers of one test given to all", "agent.go", "LipschitzContextualAgent[C, T] {\n\tnext := *a\n\tnext.rng = rng\n\treturn &next", "LipschitzContextualAgent[C, T] {\n\ta.rng = rng\n\treturn a"},
	{"policy without random numbers", "agent.go", "rng: from(c.rng).Rand}", "rng: c.rng}"},
	{"policy that chooses nothing", "agent.go", "if len(slate) != slots {", "if false {"},
	{"policy without probabilities", "agent.go", "if p.probabilities && len(chances[i]) != slots {", "if false {"},
	{"policy that chooses an arm there is not", "agent.go", "if arm < 0 || arm >= len(p.tokens) {", "if arm < 0 {"},
	{"policy with too few probabilities", "agent.go", "if p.probabilities && len(chances[i][slot]) != len(p.tokens) {", "if false {"},
	{"reward of one request given to an agent for all", "agent.go", "Agent[T] {\n\tnext := *a\n\tnext.arms = a.arms.WithReward(reward)\n\treturn &next", "Agent[T] {\n\ta.arms = a.arms.WithReward(reward)\n\treturn a"},
	{"reward cannot be taken away", "agent.go", "*ContextualAgent[T] {\n\tnext := *a\n\tnext.reward = reward\n", "*ContextualAgent[T] {\n\tnext := *a\n\tif reward != nil {\n\t\tnext.reward = reward\n\t}\n"},
	{"random numbers cannot be taken away", "agent.go", "*ContextualAgent[T] {\n\tnext := *a\n\tnext.rng = rng\n", "*ContextualAgent[T] {\n\tnext := *a\n\tif rng != nil {\n\t\tnext.rng = rng\n\t}\n"},
	{"random numbers lost with a new reward", "agent.go", "next.arms = a.arms.WithReward(reward)", "next.arms = a.arms.WithReward(reward).WithRand(nil)"},
	{"a pull that finds probabilities for nothing", "agent.go", "func (a *ContextualAgent[T]) Pull(contexts []Row) ([]T, error) {\n\tarms, _, err := single(a.pull(contexts, oneArm, false))", "func (a *ContextualAgent[T]) Pull(contexts []Row) ([]T, error) {\n\tarms, _, err := single(a.pull(contexts, oneArm, true))"},
	{"pointers for tokens", "agent.go", "Kind() == reflect.Pointer {", "Kind() == reflect.Chan {"},
	{"tokens given away", "agent.go", "(a *LipschitzContextualAgent[C, T]) Tokens() []T { return slices.Clone(a.tokens) }", "(a *LipschitzContextualAgent[C, T]) Tokens() []T { return a.tokens }"},
	{"tokens given away with a context", "agent.go", "(a *ContextualAgent[T]) Tokens() []T { return slices.Clone(a.tokens) }", "(a *ContextualAgent[T]) Tokens() []T { return a.tokens }"},
	{"token repeated", "agent.go", "if seen[*token] {", "if false {"},
	{"classes given away", "learner.go", "append([]any(nil), l.classes...)", "l.classes"},
	{"learner's random numbers changed for all", "learner.go", "next := *l\n\tnext.rng = rng\n\treturn &next", "l.rng = rng\n\treturn l"},
	{"the same numbers for every pull", "random.go", "rand.New(shared{})", "rand.New(rand.NewPCG(1, 2))"},
	{"failed read taken for a bad column", "gaussian.go", "if ends.err != nil {", "if false {"},
	{"failed read taken for a bad row", "gaussian.go", "if rows.err != nil {", "if false {"},
	{"width of the other rows not kept", "gaussian.go", "width >= 0 && feature >= width", "g.width >= 0 && feature >= width"},

	{"later agent version", "agent.go", "if s.V != 1 ||", "if"},
	{"later version of an agent's serving data", "agent.go", "|| block.V != 1 {", "{"},
	{"last of four columns not subtracted for one row", "gaussian.go", "+ c[k]*u + d[k]*v", "+ c[k]*u + 0*d[k]*v"},
	{"wrong part of a column subtracted for one row", "gaussian.go", "column := values[c][n-c:][:m]", "column := values[c][n-c-1:][:m]"},
	{"scratch of a smaller model", "gaussian.go", "if words > len(s.marks) {", "if len(s.marks) == 0 {"},

	// a policy's cases have one context
	{"contexts: draws of a table counted for the first context", "thompson_sampling.go", "counter.count(draws, wins[i])", "counter.count(draws, wins[0*i])"},
	{"contexts: batch is too large for its memory", "thompson_sampling.go", "drawCells/(arms*contexts)", "drawCells/arms"},
	{"contexts: later contexts of a table not checked", "policy.go", "if len(rows) != contexts {", "if false {"},
	{"contexts: policy given only the first context", "policy.go", "draws[arm] = rows[i]", "draws[arm] = rows[0*i]"},
	{"contexts: later context's error lost", "policy.go", "decide(i, draws); err != nil {", "decide(i, draws); err != nil && i == 0 {"},
	{"contexts: later arms can have more draws", "policy.go", "if len(row) != len(samples[0]) {", "if len(row) < len(samples[0]) {"},
	{"contexts: no room for a draw", "thompson_sampling.go", "max(fewestDraws, drawCells/(arms*contexts))", "drawCells/(arms*contexts)"},
	{"contexts: extra draws for other contexts accepted", "thompson_sampling.go", "|| len(more[0]) != contexts {", "{"},

	{"defaults: another count of extra draws", "thompson_sampling.go", "{propensitySamples: 10_000}", "{propensitySamples: 1000}"},
	{"defaults: another eta", "exp3a.go", "eta: 1,", "eta: 2,"},
	{"defaults: another count of draws", "exp3a.go", "samples: 100}", "samples: 1000}"},
	{"defaults: another epsilon", "epsilon_greedy.go", "epsilon: 0.1,", "epsilon: 0,"},
	{"defaults: another alpha", "upper_confidence_bound.go", "alpha: 0.68,", "alpha: 0.86,"},
	{"defaults: no epsilon taken for the default", "epsilon_greedy.go", "p.epsilon = epsilon", "p.epsilon = max(epsilon, 0.1)"},
	{"defaults: a setting that changes nothing", "exp3a.go", "p.gamma = gamma", "_ = gamma"},
	{"settings: not checked", "policy.go", "if err := p.check(); err != nil {", "if false {\n\t\tvar err error"},
	{"settings: not checked for ThompsonSampling", "thompson_sampling.go", "if err := p.check(); err != nil {", "if false {\n\t\tvar err error"},
	{"settings: not checked when loading", "agent.go", "if err := checkPolicy(policy); err != nil {", "if err := checkPolicy(policy); false {"},
	{"settings: no samples", "policy.go", "if n < 1 {", "if n < 0 {"},

	// these are in shortcuts for sizes that the cases don't have
	{"fast: quantile from an unrounded product, as arm64 would", "upper_confidence_bound.go", "position - float64(low)", "math.FMA(q, float64(len(x)-1), -float64(low))"},
	{"fast: infinite draw halfway", "upper_confidence_bound.go", "fraction >= 0.5", "fraction > 0.5"},
	{"fast: draws past the buffer dropped", "upper_confidence_bound.go", "scratch = make([]float64, n)", "scratch = buf[:]"},
	{"fast: draw skipped in a run of eight", "upper_confidence_bound.go", "atMost(x[i+7], bar)", "atMost(x[i+6], bar)"},
	{"fast: tie to a later arm of many", "thompson_sampling.go", "if x > best[i] {\n\t\t\t\tbest[i], who[i] = x, arm", "if x >= best[i] {\n\t\t\t\tbest[i], who[i] = x, arm"},
	{"fast: last batch too short", "thompson_sampling.go", "size := min(batch, left)", "size := min(batch, max(1, left-1))"},
	{"fast: rows run into each other", "policy.go", "(i+1)*columns : (i+1)*columns]", "(i+1)*columns]"},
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
			switch {
			case strings.HasPrefix(m.name, "fast: "):
				test = "Test(FastPaths|QuantileOf.*|ThompsonSamplingDraws.*|SampleIsWhole)"
			case strings.HasPrefix(m.name, "contexts: "):
				test = "Test(Contexts|ManyContexts|ThompsonSamplingDraws.*|BadInput)"
			case strings.HasPrefix(m.name, "own policy: "):
				test = "TestOwnPolicyHasTheWholePull"
			case strings.HasPrefix(m.name, "defaults: "):
				test = "Test(Cases|Defaults)"
			case strings.HasPrefix(m.name, "settings: "):
				test = "TestBadInput"
			case m.file == "random.go":
				test = "Test(PicksFollowProbabilities|With.*|RandomSlates|RandomVariates)"
			case m.file == "agent.go":
				test = "Test(AgentCases|Callbacks.*|With.*|PullsUse.*|PolicyKeeps.*|MixedOutputs|BadPulls|Settings|Tokens.*|WrongAgents.*|ContextsShare.*|BatchIs.*|Groups.*|ManyContexts|Slices.*|WidthIs.*)"
			case strings.Contains("gaussian.go grouped.go learner.go safetensors.go", m.file):
				test = "Test(DrawCases|With.*|BadPulls|Root.*|EveryDraw.*|OneDraw.*|Fold.*|Extend.*|Independent.*|Spreads|Nearly.*|Twin.*|Weights.*|Noise.*|SampleIsWhole|SampleIn.*|Repeated.*|Scratch.*|BadRows|Labels.*|LongTensors|Damaged.*|CutOff.*|Tokens.*|WrongAgents.*)"
			}
			out, err := exec.Command("go", "test", "-count=1", "-vet=off", "-timeout=60s", "-overlay", overlay, "-run", "^"+test+"$", ".").CombinedOutput()
			if err == nil {
				t.Errorf("%s passed", test)
			} else if strings.Contains(string(out), "test timed out") || !strings.Contains(string(out), "--- FAIL: Test") && !strings.Contains(string(out), "panic:") {
				t.Errorf("did not run:\n%s", out)
			}
		})
	}
}
