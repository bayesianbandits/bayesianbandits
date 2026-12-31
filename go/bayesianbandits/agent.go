package bayesianbandits

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"reflect"
	"slices"
)

// A Reward turns posterior draws into rewards, as Python's
// batch_reward_function does. samples[arm][context][draw] is the expected
// reward, such as the chance of a click, of tokens[arm] in contexts[context].
// The result has a number for each of those, and can be samples itself, changed
// in place. A pull can ask for more draws after the first, and may write them
// over samples: copy what has to last longer, and return a table that no other
// call changes.
//
// A Dirichlet classifier's draw is a probability for each class, that of class c
// in samples[arm][context][draw*n+c] with n classes. To leave one number for
// each draw, write them at the start and return that part.
//
// A draw covers every arm and context, so a reward can depend on the others in
// the same draw. It must not depend on other draws, whose number varies.
//
// A reward of -Inf rules an arm out: ThompsonSampling and UpperConfidenceBound
// choose it only when no other with finite rewards is left, so ask for no more
// arms than that. The other policies explore, so they can still choose it.
type Reward[C any, T comparable] func(samples [][][]float64, tokens []T, contexts []C) ([][][]float64, error)

// An ArmFeaturizer makes the features of every arm in every context, as the
// transform of Python's does: first the rows of tokens[0], one for each
// context, then those of tokens[1], and so on. The rows have to stay as they are
// until the pull is over, so return some that no other call changes.
type ArmFeaturizer[C any, T comparable] func(contexts []C, tokens []T) ([]Row, error)

// An Agent chooses among arms that each have their own learner and no context.
// An agent never changes, so any number of goroutines can share one, except one
// that WithRand made.
type Agent[T comparable] struct {
	arms       *ContextualAgent[T]
	posteriors []*posterior
}

// LoadAgent reads an Agent that Python wrote with save_state(agent, path). The
// arms' action tokens are read as T, such as float64, int or string, or any if
// they are mixed, which makes every number a float64. The file does not say
// which policy Python used, nor its reward functions, so those are given here
// and to WithReward. It refuses arms whose learners have pipeline steps, which
// are not in the file either. Errors say which file they are about.
func LoadAgent[T comparable](path string, policy Policy) (*Agent[T], error) {
	return load(path, func(file *tensorFile, state, serving json.RawMessage) (*Agent[T], error) {
		return newAgent[T](file, state, serving, policy)
	})
}

// noContext is what Python gives the learners of an Agent.
func noContext() []Row { return []Row{{Values: []float64{1}}} }

func newAgent[T comparable](file *tensorFile, state, serving json.RawMessage, policy Policy) (*Agent[T], error) {
	arms, err := newContextualAgent[T](file, state, serving, policy)
	if err != nil {
		return nil, err
	}
	for i, learner := range arms.learners {
		if learner.steps {
			return nil, fmt.Errorf("arm %v has pipeline steps, which are not in the file: use LoadContextualAgent, and pull with the row they make of a 1", arms.tokens[i])
		}
	}
	if err := arms.check(noContext()); err != nil {
		return nil, fmt.Errorf("for an agent whose learners have more than one feature, use LoadContextualAgent: %w", err)
	}
	posteriors := arms.at(noContext())
	for _, p := range posteriors {
		if l, ok := p.law.(*gaussianLaw); ok {
			s := new(solver)
			s.reach(l.g, l.known)
			l.reduce(s) // now, since pulls share it
		}
	}
	return &Agent[T]{arms, posteriors}, nil
}

// Tokens is the arms' action tokens, in the order of a pull's probabilities.
func (a *Agent[T]) Tokens() []T { return a.arms.Tokens() }

// Learner is an arm's learner, or nil if no arm has that token.
func (a *Agent[T]) Learner(token T) *Learner { return a.arms.Learner(token) }

// WithReward is this agent with a reward function, or with none for nil. The
// agent itself stays as it is. The reward function is given one context, a row
// that holds 1.
func (a *Agent[T]) WithReward(reward Reward[Row, T]) *Agent[T] {
	next := *a
	next.arms = a.arms.WithReward(reward)
	return &next
}

// WithRand is this agent with its own source of random numbers, so that a test
// can repeat its pulls, though not those of Python's seed. It and the agents
// made from it are for one goroutine at a time together, unlike others. For nil
// the numbers are Go's own again. What Learner returns does not use it.
func (a *Agent[T]) WithRand(rng *rand.Rand) *Agent[T] {
	next := *a
	next.arms = a.arms.WithRand(rng)
	return &next
}

// Pull chooses an arm. Like the other results of an Agent, it is a list of one.
func (a *Agent[T]) Pull() ([]T, error) {
	arms, _, err := single(a.pull(oneArm, false))
	return arms, err
}

// PullTopK chooses a slate of k different arms, or of all arms if there are
// fewer. The best is first, except that EXP3A and an exploring EpsilonGreedy
// have a random order.
func (a *Agent[T]) PullTopK(k int) ([][]T, error) {
	slates, _, err := a.pull(max(k, 0), false)
	return slates, err
}

// PullWithProbabilities also returns the probability that each arm had,
// probabilities[0][arm], in the order of Tokens. ThompsonSampling's is the
// chance to be picked. The other policies decide from many draws, and theirs is
// the chance given those.
func (a *Agent[T]) PullWithProbabilities() ([]T, [][]float64, error) {
	return single(a.pull(oneArm, true))
}

// PullTopKWithProbabilities also returns the probability that each arm had of
// each place in the slate, probabilities[0][place][arm], as
// PullWithProbabilities does.
func (a *Agent[T]) PullTopKWithProbabilities(k int) ([][]T, [][][]float64, error) {
	return a.pull(max(k, 0), true)
}

func (a *Agent[T]) pull(k int, probabilities bool) ([][]T, [][][]float64, error) {
	return a.arms.choose(noContext(), a.prepare, k, from(a.arms.rng), probabilities)
}

func (a *Agent[T]) prepare() (scorer, error) {
	return func(int, int) []*posterior { return a.posteriors }, nil
}

// A ContextualAgent chooses among arms that each have their own learner, all
// given the same contexts. It can be shared as an Agent can.
type ContextualAgent[T comparable] struct {
	chooser[Row, T]
	learners []*Learner
}

// LoadContextualAgent reads a ContextualAgent that Python wrote with
// save_state(agent, path). See LoadAgent for its tokens and policy. Pipeline
// steps are not in the file: contexts are the rows they make, which have to be
// the same for every arm.
func LoadContextualAgent[T comparable](path string, policy Policy) (*ContextualAgent[T], error) {
	return load(path, func(file *tensorFile, state, serving json.RawMessage) (*ContextualAgent[T], error) {
		return newContextualAgent[T](file, state, serving, policy)
	})
}

func newContextualAgent[T comparable](file *tensorFile, state, serving json.RawMessage, policy Policy) (*ContextualAgent[T], error) {
	s, block, err := readAgent(state, serving)
	if err != nil {
		return nil, err
	}
	if s.Learner != nil {
		return nil, errors.New("the arms share one learner, so this is a LipschitzContextualAgent")
	}
	var arms [][2]json.RawMessage // token and state
	var blocks []json.RawMessage
	if err := errors.Join(json.Unmarshal(s.Arms, &arms), json.Unmarshal(block.Arms, &blocks)); err != nil {
		return nil, fmt.Errorf("arms: %w", err)
	}
	if len(arms) != len(blocks) {
		return nil, fmt.Errorf("%d arms and serving data for %d", len(arms), len(blocks))
	}
	texts, learners := make([]json.RawMessage, len(arms)), make([]*Learner, len(arms))
	for i, arm := range arms {
		texts[i] = arm[0]
		if learners[i], err = newLearner(file, arm[1], blocks[i]); err != nil {
			return nil, fmt.Errorf("arm %s: %w", texts[i], err)
		}
	}
	c, err := newChooser[Row, T](texts, policy)
	if err != nil {
		return nil, err
	}
	return &ContextualAgent[T]{c, learners}, nil
}

// Tokens is the arms' action tokens, in the order of a pull's probabilities.
func (a *ContextualAgent[T]) Tokens() []T { return slices.Clone(a.tokens) }

// Learner is an arm's learner, or nil if no arm has that token.
func (a *ContextualAgent[T]) Learner(token T) *Learner {
	if i := slices.Index(a.tokens, token); i >= 0 {
		learner := *a.learners[i] // or the caller could change the agent's
		return &learner
	}
	return nil
}

func (a *ContextualAgent[T]) check(contexts []Row) error {
	for i, learner := range a.learners {
		if bad := learner.check(contexts); bad != nil {
			return fmt.Errorf("the row of context %d for arm %v %s", bad.row, a.tokens[i], bad.what)
		}
	}
	return nil
}

// at is each arm's posterior.
func (a *ContextualAgent[T]) at(contexts []Row) []*posterior {
	out := make([]*posterior, len(a.learners))
	for i, learner := range a.learners {
		out[i] = learner.at(contexts)
	}
	return out
}

// WithReward is this agent with a reward function, or with none for nil. The
// agent itself stays as it is.
func (a *ContextualAgent[T]) WithReward(reward Reward[Row, T]) *ContextualAgent[T] {
	next := *a
	next.reward = reward
	return &next
}

// WithRand is this agent with its own source of random numbers, so that a test
// can repeat its pulls, though not those of Python's seed. It and the agents
// made from it are for one goroutine at a time together, unlike others. For nil
// the numbers are Go's own again. What Learner returns does not use it.
func (a *ContextualAgent[T]) WithRand(rng *rand.Rand) *ContextualAgent[T] {
	next := *a
	next.rng = rng
	return &next
}

// Pull chooses an arm for each context.
func (a *ContextualAgent[T]) Pull(contexts []Row) ([]T, error) {
	arms, _, err := single(a.pull(contexts, oneArm, false))
	return arms, err
}

// PullTopK chooses a slate of k different arms for each context, or of all arms
// if there are fewer. The best is first, except that EXP3A and an exploring
// EpsilonGreedy have a random order.
func (a *ContextualAgent[T]) PullTopK(contexts []Row, k int) ([][]T, error) {
	slates, _, err := a.pull(contexts, max(k, 0), false)
	return slates, err
}

// PullWithProbabilities also returns the probability that each arm had,
// probabilities[context][arm], with arms in the order of Tokens.
// ThompsonSampling's is the chance to be picked. The other policies decide from
// many draws, and theirs is the chance given those.
func (a *ContextualAgent[T]) PullWithProbabilities(contexts []Row) ([]T, [][]float64, error) {
	return single(a.pull(contexts, oneArm, true))
}

// PullTopKWithProbabilities also returns the probability that each arm had of
// each place in the slate, probabilities[context][place][arm], as
// PullWithProbabilities does.
func (a *ContextualAgent[T]) PullTopKWithProbabilities(contexts []Row, k int) ([][]T, [][][]float64, error) {
	return a.pull(contexts, max(k, 0), true)
}

func (a *ContextualAgent[T]) pull(contexts []Row, k int, probabilities bool) ([][]T, [][][]float64, error) {
	return a.choose(contexts, func() (scorer, error) { return a.prepare(contexts) }, k, from(a.rng), probabilities)
}

func (a *ContextualAgent[T]) prepare(contexts []Row) (scorer, error) {
	return func(first, last int) []*posterior { return a.at(contexts[first:last]) }, a.check(contexts)
}

// A LipschitzContextualAgent chooses among arms that share one learner, which
// tells them apart by the features its ArmFeaturizer makes. A context can be of
// any type C that the featurizer understands. It can be shared as an Agent can.
type LipschitzContextualAgent[C any, T comparable] struct {
	chooser[C, T]
	learner   *Learner
	featurize ArmFeaturizer[C, T]
}

// LoadLipschitzContextualAgent reads a LipschitzContextualAgent that Python
// wrote with save_state(agent, path). See LoadAgent for its tokens and policy.
// Its arm featurizer is not in the file, so that is given here too. Nor are
// pipeline steps, which have to be part of it.
func LoadLipschitzContextualAgent[C any, T comparable](path string, policy Policy, featurize ArmFeaturizer[C, T]) (*LipschitzContextualAgent[C, T], error) {
	return load(path, func(file *tensorFile, state, serving json.RawMessage) (*LipschitzContextualAgent[C, T], error) {
		return newLipschitzContextualAgent(file, state, serving, policy, featurize)
	})
}

func newLipschitzContextualAgent[C any, T comparable](file *tensorFile, state, serving json.RawMessage, policy Policy, featurize ArmFeaturizer[C, T]) (*LipschitzContextualAgent[C, T], error) {
	s, block, err := readAgent(state, serving)
	if err != nil {
		return nil, err
	}
	if s.Learner == nil {
		return nil, errors.New("each arm has its own learner, so this is an Agent or a ContextualAgent")
	}
	if featurize == nil {
		return nil, errors.New("no arm featurizer given")
	}
	var texts []json.RawMessage
	if err := json.Unmarshal(s.Arms, &texts); err != nil {
		return nil, fmt.Errorf("arms: %w", err)
	}
	learner, err := newLearner(file, s.Learner, block.Learner)
	if err != nil {
		return nil, err
	}
	c, err := newChooser[C, T](texts, policy)
	if err != nil {
		return nil, err
	}
	return &LipschitzContextualAgent[C, T]{c, learner, featurize}, nil
}

// Tokens is the arms' action tokens, in the order of a pull's probabilities.
func (a *LipschitzContextualAgent[C, T]) Tokens() []T { return slices.Clone(a.tokens) }

// Learner is the learner the arms share.
func (a *LipschitzContextualAgent[C, T]) Learner() *Learner {
	learner := *a.learner
	return &learner
}

// WithReward is this agent with a reward function, or with none for nil. The
// agent itself stays as it is.
func (a *LipschitzContextualAgent[C, T]) WithReward(reward Reward[C, T]) *LipschitzContextualAgent[C, T] {
	next := *a
	next.reward = reward
	return &next
}

// WithRand is this agent with its own source of random numbers, so that a test
// can repeat its pulls, though not those of Python's seed. It and the agents
// made from it are for one goroutine at a time together, unlike others. For nil
// the numbers are Go's own again. What Learner returns does not use it.
func (a *LipschitzContextualAgent[C, T]) WithRand(rng *rand.Rand) *LipschitzContextualAgent[C, T] {
	next := *a
	next.rng = rng
	return &next
}

// Pull chooses an arm for each context.
func (a *LipschitzContextualAgent[C, T]) Pull(contexts []C) ([]T, error) {
	arms, _, err := single(a.pull(contexts, oneArm, false))
	return arms, err
}

// PullTopK chooses a slate of k different arms for each context, or of all arms
// if there are fewer. The best is first, except that EXP3A and an exploring
// EpsilonGreedy have a random order.
func (a *LipschitzContextualAgent[C, T]) PullTopK(contexts []C, k int) ([][]T, error) {
	slates, _, err := a.pull(contexts, max(k, 0), false)
	return slates, err
}

// PullWithProbabilities also returns the probability that each arm had,
// probabilities[context][arm], with arms in the order of Tokens.
// ThompsonSampling's is the chance to be picked. The other policies decide from
// many draws, and theirs is the chance given those.
func (a *LipschitzContextualAgent[C, T]) PullWithProbabilities(contexts []C) ([]T, [][]float64, error) {
	return single(a.pull(contexts, oneArm, true))
}

// PullTopKWithProbabilities also returns the probability that each arm had of
// each place in the slate, probabilities[context][place][arm], as
// PullWithProbabilities does.
func (a *LipschitzContextualAgent[C, T]) PullTopKWithProbabilities(contexts []C, k int) ([][]T, [][][]float64, error) {
	return a.pull(contexts, max(k, 0), true)
}

func (a *LipschitzContextualAgent[C, T]) pull(contexts []C, k int, probabilities bool) ([][]T, [][][]float64, error) {
	return a.choose(contexts, func() (scorer, error) { return a.prepare(contexts) }, k, from(a.rng), probabilities)
}

// prepare makes the features, once for all contexts since one's can depend on
// the others.
func (a *LipschitzContextualAgent[C, T]) prepare(contexts []C) (scorer, error) {
	rows, err := a.featurize(contexts, a.Tokens())
	if err != nil {
		return nil, fmt.Errorf("arm featurizer: %w", err)
	}
	if len(rows) != len(a.tokens)*len(contexts) {
		return nil, fmt.Errorf("the arm featurizer returned %d rows for %d arms and %d contexts", len(rows), len(a.tokens), len(contexts))
	}
	if bad := a.learner.check(rows); bad != nil {
		return nil, fmt.Errorf("the row of context %d for arm %v %s", bad.row%len(contexts), a.tokens[bad.row/len(contexts)], bad.what)
	}
	return func(first, last int) []*posterior {
		some := rows
		if last-first < len(contexts) {
			some = make([]Row, 0, len(a.tokens)*(last-first))
			for arm := range a.tokens {
				some = append(some, rows[arm*len(contexts):][first:last]...)
			}
		}
		return []*posterior{a.learner.at(some)}
	}, nil
}

// An agentPart is an agent's state or its serving data. Arms that share a
// learner have it beside them.
type agentPart struct {
	V             int
	Arms, Learner json.RawMessage
}

func readAgent(state, serving json.RawMessage) (s, block agentPart, err error) {
	if err := errors.Join(json.Unmarshal(state, &s), json.Unmarshal(serving, &block)); err != nil {
		return s, block, err
	}
	if s.Arms == nil {
		return s, block, errors.New("holds one learner, not an agent, so use LoadLearner")
	}
	if s.V != 1 || block.V != 1 {
		return s, block, fmt.Errorf("agent version %d with serving data version %d, and this release of the Go module reads version 1", s.V, block.V)
	}
	return s, block, nil
}

// A chooser is what the three agents have in common.
type chooser[C any, T comparable] struct {
	tokens []T
	policy Policy
	reward Reward[C, T]
	rng    *rand.Rand
}

// oneArm is the k of a pull that is not for a slate.
const oneArm = -1

// single takes slates of one arm apart.
func single[T any](slates [][]T, chances [][][]float64, err error) ([]T, [][]float64, error) {
	if err != nil {
		return nil, nil, err
	}
	arms, table := make([]T, len(slates)), make([][]float64, len(chances))
	for i, slate := range slates {
		arms[i] = slate[0]
	}
	for i, slots := range chances {
		table[i] = slots[0]
	}
	return arms, table, nil
}

func newChooser[C any, T comparable](texts []json.RawMessage, policy Policy) (chooser[C, T], error) {
	c := chooser[C, T]{tokens: make([]T, len(texts)), policy: policy}
	if reflect.TypeFor[T]().Kind() == reflect.Pointer {
		return c, fmt.Errorf("arm tokens cannot be a %v, since no two pointers are equal", reflect.TypeFor[T]())
	}
	if policy == nil {
		return c, errors.New("no policy given")
	}
	if p, ok := policy.(interface{ check() error }); ok {
		if err := p.check(); err != nil {
			return c, err
		}
	}
	if len(texts) == 0 {
		return c, errors.New("the agent has no arms")
	}
	seen := make(map[T]bool, len(texts))
	for i, text := range texts {
		token := &c.tokens[i]
		if err := readLabel(text, token); err != nil {
			return c, fmt.Errorf("arm token %w", err)
		}
		if seen[*token] {
			return c, fmt.Errorf("arm token %s is repeated", text)
		}
		seen[*token] = true
	}
	return c, nil
}

// A scorer works out the posteriors of the contexts from first to last. In the
// order of arms, and for each its contexts, one posterior covers the next rows
// or all of them.
type scorer func(first, last int) []*posterior

// choose draws from the arms' posteriors and lets the policy choose.
func (c *chooser[C, T]) choose(contexts []C, prepare func() (scorer, error), k int, chance variates, probabilities bool) ([][]T, [][][]float64, error) {
	if k == 0 {
		return nil, nil, errors.New("bayesianbandits: k must be at least 1")
	}
	if len(contexts) == 0 {
		return nil, nil, errors.New("bayesianbandits: no contexts to pull for")
	}
	size := c.policy.SamplesNeeded()
	if size < 1 {
		return nil, nil, fmt.Errorf("bayesianbandits: the policy asked for %d draws", size)
	}
	at, err := prepare()
	if err != nil {
		return nil, nil, fmt.Errorf("bayesianbandits: %w", err)
	}
	p := &pull[C, T]{chooser: c, topK: max(k, 0), probabilities: probabilities, chance: chance, rng: from(c.rng).Rand}
	// Only a reward function can compare contexts. Without one they take turns,
	// except that a single draw is still one for all, as in Python.
	group := len(contexts)
	if c.reward == nil && (size > 1 || probabilities) {
		group = c.group(at, len(contexts), size)
	}
	var samples [][][]float64
	if size == 1 || group == len(contexts) {
		posteriors := at(0, len(contexts))
		if samples, err = p.draw(posteriors, contexts, size, &p.first); err != nil {
			return nil, nil, err
		}
		if group == len(contexts) {
			return p.decide(posteriors, contexts, samples)
		}
	}
	slates, table := make([][]T, 0, len(contexts)), make([][][]float64, 0, len(contexts))
	for first := 0; first < len(contexts); first += group {
		last := min(first+group, len(contexts))
		posteriors, own := at(first, last), make([][][]float64, len(samples))
		for arm, rows := range samples {
			own[arm] = rows[first:last:last]
		}
		if size > 1 {
			if own, err = p.draw(posteriors, contexts[first:last], size, &p.first); err != nil {
				return nil, nil, err
			}
		}
		some, chances, err := p.decide(posteriors, contexts[first:last], own)
		if err != nil {
			return nil, nil, err
		}
		slates, table = append(slates, some...), append(table, chances...)
	}
	return slates, table, nil
}

// group is how many contexts take a turn together. Their draws have to fit in
// drawCells. Together they share the weights of features they have in common,
// and alone there are fewer rows to find a root for, so it is one of the two.
func (c *chooser[C, T]) group(at scorer, contexts, size int) int {
	draws := size
	if size == 1 { // for a policy that asks for more, in batches
		size, draws = fewestDraws, 1000
		if p, ok := c.policy.(interface{ extraDraws() int }); ok {
			draws = p.extraDraws()
		}
	}
	most := min(contexts, max(1, drawCells/len(c.tokens)/size))
	if most == 1 {
		return 1
	}
	cost := func(first, last int) (sum int) {
		for _, q := range at(first, last) {
			sum += q.law.cost(draws)
		}
		return sum
	}
	apart, few := 0, min(most, 4) // more than one, which can be unlike the others
	for i := range few {
		context := i * (most - 1) / (few - 1)
		apart += cost(context, context+1)
	}
	if apart*most > cost(0, most)*few {
		return most
	}
	return 1
}

// A pull is one call of choose.
type pull[C any, T comparable] struct {
	*chooser[C, T]
	topK          int // or 0 for one arm, as a policy is told
	probabilities bool
	chance        variates
	rng           *rand.Rand
	first, more   buffer
}

// A buffer is memory for draws, which later ones take over.
type buffer struct {
	cells   []float64
	rows    [][]float64
	samples [][][]float64
	capped  [][]float64 // what a reward function made of them
	rewards [][][]float64
}

// draw makes size rewards of every arm in some contexts.
func (p *pull[C, T]) draw(posteriors []*posterior, contexts []C, size int, b *buffer) ([][][]float64, error) {
	numbers := 0 // in one draw
	for _, q := range posteriors {
		numbers += q.rows * q.outputs
	}
	b.cells = slices.Grow(b.cells[:0], size*numbers)[:size*numbers]
	b.rows = slices.Grow(b.rows[:0], len(p.tokens)*len(contexts))
	b.samples = slices.Grow(b.samples[:0], len(p.tokens))
	left := b.cells
	for _, q := range posteriors {
		n := size * q.outputs
		for range q.rows {
			b.rows, left = append(b.rows, left[:n:n]), left[n:]
		}
		q.law.fill(b.rows[len(b.rows)-q.rows:], size, p.chance)
	}
	for rows := b.rows; len(rows) > 0; rows = rows[len(contexts):] {
		b.samples = append(b.samples, rows[:len(contexts):len(contexts)])
	}
	if p.reward == nil {
		for i, rows := range b.samples {
			if len(rows[0]) != size {
				return nil, fmt.Errorf("bayesianbandits: arm %v has several classes, so its agent needs WithReward", p.tokens[i])
			}
		}
		return b.samples, nil
	}
	rewards, err := p.reward(b.samples, slices.Clone(p.tokens), contexts) // or it could change the agent's
	if err != nil {
		return nil, fmt.Errorf("bayesianbandits: reward function: %w", err)
	}
	if len(rewards) != len(p.tokens) {
		return nil, fmt.Errorf("bayesianbandits: the reward function returned %d arms, not %d", len(rewards), len(p.tokens))
	}
	// The table is the reward function's, and may be shared. In this one, appending
	// to a row cannot write over another.
	b.capped = slices.Grow(b.capped[:0], len(p.tokens)*len(contexts))
	b.rewards = slices.Grow(b.rewards[:0], len(p.tokens))
	for i, rows := range rewards {
		if len(rows) != len(contexts) {
			return nil, fmt.Errorf("bayesianbandits: the reward function returned %d contexts for arm %v, not %d", len(rows), p.tokens[i], len(contexts))
		}
		for _, row := range rows {
			if len(row) != size {
				return nil, fmt.Errorf("bayesianbandits: the reward function returned %d numbers for arm %v, not one for each of %d draws", len(row), p.tokens[i], size)
			}
			b.capped = append(b.capped, slices.Clip(row))
		}
		b.rewards = append(b.rewards, slices.Clip(b.capped[i*len(contexts):]))
	}
	return b.rewards, nil
}

// decide lets the policy choose in some contexts, and checks what it says.
func (p *pull[C, T]) decide(posteriors []*posterior, contexts []C, samples [][][]float64) ([][]T, [][][]float64, error) {
	var picks [][]int
	var chances [][][]float64
	var err error
	if p.probabilities {
		picks, chances, err = p.policy.SelectWithProbabilities(samples, p.rng, func(size int) ([][][]float64, error) {
			if size < 1 {
				return nil, fmt.Errorf("bayesianbandits: the policy asked for %d draws", size)
			}
			return p.draw(posteriors, contexts, size, &p.more)
		}, p.topK)
	} else {
		picks, err = p.policy.Select(samples, p.rng, p.topK)
	}
	if err != nil {
		return nil, nil, err
	}
	if len(picks) != len(contexts) || p.probabilities && len(chances) != len(contexts) {
		return nil, nil, fmt.Errorf("bayesianbandits: the policy chose in %d contexts, with probabilities in %d, not %d", len(picks), len(chances), len(contexts))
	}
	slots := min(max(p.topK, 1), len(p.tokens))
	slates := make([][]T, len(contexts))
	for i, slate := range picks {
		if len(slate) != slots {
			return nil, nil, fmt.Errorf("bayesianbandits: the policy chose %d arms in a context, not %d", len(slate), slots)
		}
		if p.probabilities && len(chances[i]) != slots {
			return nil, nil, fmt.Errorf("bayesianbandits: the policy gave probabilities for %d places, not %d", len(chances[i]), slots)
		}
		slates[i] = make([]T, slots)
		for slot, arm := range slate {
			if arm < 0 || arm >= len(p.tokens) {
				return nil, nil, fmt.Errorf("bayesianbandits: the policy chose arm %d of %d", arm, len(p.tokens))
			}
			if p.probabilities && len(chances[i][slot]) != len(p.tokens) {
				return nil, nil, fmt.Errorf("bayesianbandits: the policy gave %d probabilities for %d arms", len(chances[i][slot]), len(p.tokens))
			}
			slates[i][slot] = p.tokens[arm]
		}
	}
	return slates, chances, nil
}
