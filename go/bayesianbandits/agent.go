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
// tokens[i], laid out as Posterior.Sample does. The result holds one number for
// each arm and draw, and can be samples itself, changed in place. A pull can ask
// for more draws after the first, and may write them over samples: copy what has
// to last longer, and return a table that no other call changes. tokens must stay
// as they are.
//
// A draw covers every arm, so an arm's reward can depend on the others. A
// reward of -Inf rules an arm out: ThompsonSampling and UpperConfidenceBound
// choose it only when no other is left. The other policies explore, so they can
// still choose it.
type Reward[T comparable] func(tokens []T, samples [][]float64) [][]float64

// An Agent chooses among arms that each have their own learner and no context.
// An agent never changes, so requests can share one. A *rand.Rand cannot be
// shared.
type Agent[T comparable] struct {
	arms       *ContextualAgent[T]
	posteriors []*Posterior
}

// LoadAgent reads an Agent that Python wrote with save_state(agent, path). The
// arms' action tokens are read as T, such as float64, int64 or string, or any
// if they are mixed, which makes every number a float64. The file does not say
// which policy Python used, nor its reward functions, so those are given here and
// to Pull. It refuses arms whose learners have pipeline steps, which are not in
// the file either.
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
			l.reduce() // now, since pulls share it
		}
	}
	return &Agent[T]{arms, posteriors}, nil
}

// Tokens is the arms' action tokens, in the order of a pull's probabilities.
func (a *Agent[T]) Tokens() []T { return a.arms.Tokens() }

// Learner is an arm's learner, or nil if no arm has that token.
func (a *Agent[T]) Learner(token T) *Learner { return a.arms.Learner(token) }

// Pull chooses one arm when topK is 0, and otherwise a slate of min(topK, arms)
// different arms, best first. Without a reward the draws are the rewards.
func (a *Agent[T]) Pull(reward Reward[T], topK int, rng *rand.Rand) ([]T, error) {
	tokens, _, err := a.arms.pull(a.posteriors, reward, topK, rng, random{rng}, false)
	return tokens, err
}

// PullWithProbabilities also returns the probability each arm had of each slot,
// probabilities[slot][arm].
func (a *Agent[T]) PullWithProbabilities(reward Reward[T], topK int, rng *rand.Rand) ([]T, [][]float64, error) {
	return a.arms.pull(a.posteriors, reward, topK, rng, random{rng}, true)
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
		if out[i], err = learner.Posterior([]Row{context}); err != nil {
			return nil, fmt.Errorf("arm %v: %w", a.tokens[i], err)
		}
	}
	return out, nil
}

// Pull chooses one arm when topK is 0, and otherwise a slate of min(topK, arms)
// different arms, best first. Without a reward the draws are the rewards.
func (a *ContextualAgent[T]) Pull(context Row, reward Reward[T], topK int, rng *rand.Rand) ([]T, error) {
	posteriors, err := a.at(context)
	if err != nil {
		return nil, err
	}
	tokens, _, err := a.pull(posteriors, reward, topK, rng, random{rng}, false)
	return tokens, err
}

// PullWithProbabilities also returns the probability each arm had of each slot,
// probabilities[slot][arm].
func (a *ContextualAgent[T]) PullWithProbabilities(context Row, reward Reward[T], topK int, rng *rand.Rand) ([]T, [][]float64, error) {
	posteriors, err := a.at(context)
	if err != nil {
		return nil, nil, err
	}
	return a.pull(posteriors, reward, topK, rng, random{rng}, true)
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

// Pull chooses one arm when topK is 0, and otherwise a slate of min(topK, arms)
// different arms, best first. rows has a row for each arm, in the order of
// Tokens. Without a reward the draws are the rewards.
func (a *LipschitzContextualAgent[T]) Pull(rows []Row, reward Reward[T], topK int, rng *rand.Rand) ([]T, error) {
	posteriors, err := a.at(rows)
	if err != nil {
		return nil, err
	}
	tokens, _, err := a.pull(posteriors, reward, topK, rng, random{rng}, false)
	return tokens, err
}

// PullWithProbabilities also returns the probability each arm had of each slot,
// probabilities[slot][arm].
func (a *LipschitzContextualAgent[T]) PullWithProbabilities(rows []Row, reward Reward[T], topK int, rng *rand.Rand) ([]T, [][]float64, error) {
	posteriors, err := a.at(rows)
	if err != nil {
		return nil, nil, err
	}
	return a.pull(posteriors, reward, topK, rng, random{rng}, true)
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
}

func newChooser[T comparable](texts []json.RawMessage, policy Policy) (chooser[T], error) {
	c := chooser[T]{make([]T, len(texts)), policy}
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

// pull draws from the arms' posteriors, each of which covers the next arms or
// all of them, and lets the policy choose.
func (c *chooser[T]) pull(posteriors []*Posterior, reward Reward[T], topK int, rng *rand.Rand, chance variates, probabilities bool) ([]T, [][]float64, error) {
	if err := checkTopK(topK); err != nil {
		return nil, nil, err
	}
	numbers := 0 // in one draw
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
		if reward != nil {
			samples = reward(c.tokens, samples)
		}
		if len(samples) != len(c.tokens) {
			return nil, fmt.Errorf("bayesianbandits: rewards for %d arms, not %d", len(samples), len(c.tokens))
		}
		for i, row := range samples {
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
	tokens := make([]T, len(picks))
	for slot, arm := range picks {
		tokens[slot] = c.tokens[arm]
	}
	return tokens, chances, nil
}
