package bayesianbandits

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"reflect"
	"slices"
)

// A Reward turns one decision's posterior draws into rewards, as the reward
// functions of Python's arms and agents do. samples[i] has the draws of the arm
// tokens[i], laid out as Posterior.Sample does: expected rewards, such as the
// chance of a click. The result holds one number for each arm and draw, and can
// be samples itself, changed in place. A pull can ask for more draws after the
// first, and may write them over samples: copy what has to last longer, and
// return a table that no other call changes. To leave one number of several
// classes per draw, write them at the start of the row and return that part.
//
// A draw covers every arm, so an arm's reward can depend on the others in the
// same draw. It must not depend on other draws, whose number varies.
//
// A reward of -Inf rules an arm out: ThompsonSampling and UpperConfidenceBound
// choose it only when no other with finite rewards is left, so ask for no more
// arms than that. The other policies explore, so they can still choose it.
type Reward[T comparable] func(tokens []T, samples [][]float64) [][]float64

// An Agent chooses among arms that each have their own learner and no context.
// An agent never changes, so requests can share one.
type Agent[T comparable] struct {
	arms       *ContextualAgent[T]
	posteriors []*Posterior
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

func newAgent[T comparable](file *tensorFile, state, serving json.RawMessage, policy Policy) (*Agent[T], error) {
	arms, err := newContextualAgent[T](file, state, serving, policy)
	if err != nil {
		return nil, err
	}
	for i, learner := range arms.learners {
		if learner.steps {
			return nil, fmt.Errorf("arm %v has pipeline steps, so only Python can pull from this agent", arms.tokens[i])
		}
	}
	posteriors, err := arms.at(Row{Values: []float64{1}})
	if err != nil {
		return nil, fmt.Errorf("not an agent without contexts: %w", err)
	}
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
// agent itself stays as it is, so a request can have its own.
func (a *Agent[T]) WithReward(reward Reward[T]) *Agent[T] {
	next := *a
	next.arms = a.arms.WithReward(reward)
	return &next
}

// WithRand is this agent with its own source of random numbers, so that a test
// can repeat its pulls. It and the agents made from it are for one goroutine at
// a time together, unlike others. For nil the numbers are Go's own again.
func (a *Agent[T]) WithRand(rng *rand.Rand) *Agent[T] {
	next := *a
	next.arms = a.arms.WithRand(rng)
	return &next
}

// Pull chooses an arm.
func (a *Agent[T]) Pull() (T, error) {
	return one(a.pull(oneArm, false))
}

// PullTopK chooses a slate of k different arms, best first, or of all arms if
// there are fewer.
func (a *Agent[T]) PullTopK(k int) ([]T, error) {
	arms, _, err := a.pull(max(k, 0), false)
	return arms, err
}

// PullWithProbabilities also returns the probability that each arm had, in the
// order of Tokens. ThompsonSampling's is the chance to be picked. The other
// policies decide from many draws, and theirs is the chance given those.
func (a *Agent[T]) PullWithProbabilities() (T, []float64, error) {
	return oneWithProbabilities(a.pull(oneArm, true))
}

// PullTopKWithProbabilities also returns the probability that each arm had of
// each place in the slate, probabilities[place][arm], as PullWithProbabilities
// does.
func (a *Agent[T]) PullTopKWithProbabilities(k int) ([]T, [][]float64, error) {
	return a.pull(max(k, 0), true)
}

func (a *Agent[T]) pull(k int, probabilities bool) ([]T, [][]float64, error) {
	return a.arms.choose(a.posteriors, k, from(a.arms.rng), probabilities)
}

// A ContextualAgent chooses among arms that each have their own learner, all
// given the same context. Like an Agent, it can be shared.
type ContextualAgent[T comparable] struct {
	chooser[T]
	learners []*Learner
}

// LoadContextualAgent reads a ContextualAgent that Python wrote with
// save_state(agent, path). See LoadAgent for its tokens and policy. Pipeline
// steps are not in the file: Pull takes the row they make, which has to be the
// same for every arm.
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
	c, err := newChooser[T](texts, policy)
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
		return a.learners[i]
	}
	return nil
}

// at is each arm's posterior.
func (a *ContextualAgent[T]) at(context Row) ([]*Posterior, error) {
	out := make([]*Posterior, len(a.learners))
	for i, learner := range a.learners {
		var err error
		if out[i], err = learner.at([]Row{context}); err != nil {
			return nil, fmt.Errorf("arm %v: %w", a.tokens[i], err)
		}
	}
	return out, nil
}

// WithReward is this agent with a reward function, or with none for nil. The
// agent itself stays as it is, so a request can have its own.
func (a *ContextualAgent[T]) WithReward(reward Reward[T]) *ContextualAgent[T] {
	next := *a
	next.reward = reward
	return &next
}

// WithRand is this agent with its own source of random numbers, so that a test
// can repeat its pulls. It and the agents made from it are for one goroutine at
// a time together, unlike others. For nil the numbers are Go's own again.
func (a *ContextualAgent[T]) WithRand(rng *rand.Rand) *ContextualAgent[T] {
	next := *a
	next.rng = rng
	return &next
}

// Pull chooses an arm.
func (a *ContextualAgent[T]) Pull(context Row) (T, error) {
	return one(a.pull(context, oneArm, false))
}

// PullTopK chooses a slate of k different arms, best first, or of all arms if
// there are fewer.
func (a *ContextualAgent[T]) PullTopK(context Row, k int) ([]T, error) {
	arms, _, err := a.pull(context, max(k, 0), false)
	return arms, err
}

// PullWithProbabilities also returns the probability that each arm had, in the
// order of Tokens. ThompsonSampling's is the chance to be picked. The other
// policies decide from many draws, and theirs is the chance given those.
func (a *ContextualAgent[T]) PullWithProbabilities(context Row) (T, []float64, error) {
	return oneWithProbabilities(a.pull(context, oneArm, true))
}

// PullTopKWithProbabilities also returns the probability that each arm had of
// each place in the slate, probabilities[place][arm], as PullWithProbabilities
// does.
func (a *ContextualAgent[T]) PullTopKWithProbabilities(context Row, k int) ([]T, [][]float64, error) {
	return a.pull(context, max(k, 0), true)
}

func (a *ContextualAgent[T]) pull(context Row, k int, probabilities bool) ([]T, [][]float64, error) {
	posteriors, err := a.at(context)
	if err != nil {
		return nil, nil, fmt.Errorf("bayesianbandits: %w", err)
	}
	return a.choose(posteriors, k, from(a.rng), probabilities)
}

// A LipschitzContextualAgent chooses among arms that share one learner, which
// tells them apart by their features. Like an Agent, it can be shared.
type LipschitzContextualAgent[T comparable] struct {
	chooser[T]
	learner *Learner
}

// LoadLipschitzContextualAgent reads a LipschitzContextualAgent that Python
// wrote with save_state(agent, path). See LoadAgent for its tokens and policy.
// The arm featurizer and pipeline steps are not in the file: Pull takes the rows
// they make.
func LoadLipschitzContextualAgent[T comparable](path string, policy Policy) (*LipschitzContextualAgent[T], error) {
	return load(path, func(file *tensorFile, state, serving json.RawMessage) (*LipschitzContextualAgent[T], error) {
		return newLipschitzContextualAgent[T](file, state, serving, policy)
	})
}

func newLipschitzContextualAgent[T comparable](file *tensorFile, state, serving json.RawMessage, policy Policy) (*LipschitzContextualAgent[T], error) {
	s, block, err := readAgent(state, serving)
	if err != nil {
		return nil, err
	}
	if s.Learner == nil {
		return nil, errors.New("each arm has its own learner, so this is an Agent or a ContextualAgent")
	}
	var texts []json.RawMessage
	if err := json.Unmarshal(s.Arms, &texts); err != nil {
		return nil, fmt.Errorf("arms: %w", err)
	}
	learner, err := newLearner(file, s.Learner, block.Learner)
	if err != nil {
		return nil, err
	}
	c, err := newChooser[T](texts, policy)
	if err != nil {
		return nil, err
	}
	return &LipschitzContextualAgent[T]{c, learner}, nil
}

// Tokens is the arms' action tokens, in the order of Pull's rows and of its
// probabilities.
func (a *LipschitzContextualAgent[T]) Tokens() []T { return slices.Clone(a.tokens) }

// Learner is the learner the arms share.
func (a *LipschitzContextualAgent[T]) Learner() *Learner { return a.learner }

func (a *LipschitzContextualAgent[T]) at(rows []Row) ([]*Posterior, error) {
	if len(rows) != len(a.tokens) {
		return nil, fmt.Errorf("bayesianbandits: %d rows for %d arms", len(rows), len(a.tokens))
	}
	p, err := a.learner.Posterior(rows)
	return []*Posterior{p}, err
}

// WithReward is this agent with a reward function, or with none for nil. The
// agent itself stays as it is, so a request can have its own.
func (a *LipschitzContextualAgent[T]) WithReward(reward Reward[T]) *LipschitzContextualAgent[T] {
	next := *a
	next.reward = reward
	return &next
}

// WithRand is this agent with its own source of random numbers, so that a test
// can repeat its pulls. It and the agents made from it are for one goroutine at
// a time together, unlike others. For nil the numbers are Go's own again.
func (a *LipschitzContextualAgent[T]) WithRand(rng *rand.Rand) *LipschitzContextualAgent[T] {
	next := *a
	next.rng = rng
	return &next
}

// Pull chooses an arm. rows has one for each arm, in the order of Tokens.
func (a *LipschitzContextualAgent[T]) Pull(rows []Row) (T, error) {
	return one(a.pull(rows, oneArm, false))
}

// PullTopK chooses a slate of k different arms, best first, or of all arms if
// there are fewer.
func (a *LipschitzContextualAgent[T]) PullTopK(rows []Row, k int) ([]T, error) {
	arms, _, err := a.pull(rows, max(k, 0), false)
	return arms, err
}

// PullWithProbabilities also returns the probability that each arm had, in the
// order of Tokens. ThompsonSampling's is the chance to be picked. The other
// policies decide from many draws, and theirs is the chance given those.
func (a *LipschitzContextualAgent[T]) PullWithProbabilities(rows []Row) (T, []float64, error) {
	return oneWithProbabilities(a.pull(rows, oneArm, true))
}

// PullTopKWithProbabilities also returns the probability that each arm had of
// each place in the slate, probabilities[place][arm], as PullWithProbabilities
// does.
func (a *LipschitzContextualAgent[T]) PullTopKWithProbabilities(rows []Row, k int) ([]T, [][]float64, error) {
	return a.pull(rows, max(k, 0), true)
}

func (a *LipschitzContextualAgent[T]) pull(rows []Row, k int, probabilities bool) ([]T, [][]float64, error) {
	posteriors, err := a.at(rows)
	if err != nil {
		return nil, nil, err
	}
	return a.choose(posteriors, k, from(a.rng), probabilities)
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
		return s, block, errors.New("holds one learner, not an agent")
	}
	if s.V != 1 || block.V != 1 {
		return s, block, fmt.Errorf("agent version %d with serving data version %d, and this release reads version 1", s.V, block.V)
	}
	return s, block, nil
}

// A chooser is what the three agents have in common.
type chooser[T comparable] struct {
	tokens []T
	policy Policy
	reward Reward[T]
	rng    *rand.Rand
}

// oneArm is the k of a pull that is not for a slate.
const oneArm = -1

func one[T any](arms []T, _ [][]float64, err error) (T, error) {
	arm, _, err := oneWithProbabilities(arms, [][]float64{nil}, err)
	return arm, err
}

func oneWithProbabilities[T any](arms []T, probabilities [][]float64, err error) (T, []float64, error) {
	if err != nil {
		var none T
		return none, nil, err
	}
	return arms[0], probabilities[0], nil
}

func newChooser[T comparable](texts []json.RawMessage, policy Policy) (chooser[T], error) {
	c := chooser[T]{tokens: make([]T, len(texts)), policy: policy}
	if reflect.TypeFor[T]().Kind() == reflect.Pointer {
		return c, fmt.Errorf("arm tokens cannot be a %v, since no two pointers are equal", reflect.TypeFor[T]())
	}
	if policy == nil {
		return c, errors.New("no policy given")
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

// choose draws from the arms' posteriors, each of which covers the next arms or
// all of them, and lets the policy choose.
func (c *chooser[T]) choose(posteriors []*Posterior, k int, chance variates, probabilities bool) ([]T, [][]float64, error) {
	if k == 0 {
		return nil, nil, errors.New("bayesianbandits: k must be at least 1")
	}
	topK := max(k, 0) // a policy is told 0 for one arm
	numbers := 0      // in one draw
	for _, p := range posteriors {
		numbers += p.rows * p.outputs
	}
	var cells []float64
	draw := func(size int) ([][]float64, error) {
		if size < 1 {
			return nil, fmt.Errorf("bayesianbandits: the policy asked for %d draws", size)
		}
		cells = slices.Grow(cells[:0], size*numbers)[:size*numbers]
		samples, left := make([][]float64, 0, len(c.tokens)), cells
		for _, p := range posteriors {
			rows := split(left, p.rows, size*p.outputs)
			p.law.fill(rows, size, chance)
			samples, left = append(samples, rows...), left[p.rows*size*p.outputs:]
		}
		if c.reward != nil {
			samples = c.reward(slices.Clone(c.tokens), samples) // or it could change the agent's
		}
		if len(samples) != len(c.tokens) {
			return nil, fmt.Errorf("bayesianbandits: rewards for %d arms, not %d", len(samples), len(c.tokens))
		}
		for i, row := range samples {
			if len(row) != size && c.reward == nil {
				return nil, fmt.Errorf("bayesianbandits: arm %v has several classes, so its agent needs WithReward", c.tokens[i])
			}
			if len(row) != size {
				return nil, fmt.Errorf("bayesianbandits: arm %v has %d rewards for %d draws", c.tokens[i], len(row), size)
			}
		}
		return samples, nil
	}
	samples, err := draw(c.policy.SamplesNeeded())
	if err != nil {
		return nil, nil, err
	}
	cells = nil // the policy has these, and more draws share the next
	rng := from(c.rng).Rand
	var picks []int
	var chances [][]float64
	if probabilities {
		picks, chances, err = c.policy.SelectWithProbabilities(samples, topK, rng, draw)
	} else {
		picks, err = c.policy.Select(samples, topK, rng)
	}
	if err != nil {
		return nil, nil, err
	}
	slots := min(max(topK, 1), len(c.tokens))
	if len(picks) != slots || probabilities && len(chances) != slots {
		return nil, nil, fmt.Errorf("bayesianbandits: the policy chose %d arms, with probabilities for %d, not %d", len(picks), len(chances), slots)
	}
	tokens := make([]T, slots)
	for slot, arm := range picks {
		if arm < 0 || arm >= len(c.tokens) {
			return nil, nil, fmt.Errorf("bayesianbandits: the policy chose arm %d of %d", arm, len(c.tokens))
		}
		if probabilities && len(chances[slot]) != len(c.tokens) {
			return nil, nil, fmt.Errorf("bayesianbandits: the policy gave %d probabilities for %d arms", len(chances[slot]), len(c.tokens))
		}
		tokens[slot] = c.tokens[arm]
	}
	return tokens, chances, nil
}
