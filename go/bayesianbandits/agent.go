package bayesianbandits

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"reflect"
	"slices"
)

// Reward transforms the learners' draws in place before the policy chooses an
// arm.
//
// Suppose we're trying to maximize profit and our learner estimates the
// probability of a sale. With link="logit" in Python, each draw is a
// probability between 0 and 1. If margin maps each offer to the profit we'd
// make on a sale, we can pass the following function to
// [LipschitzContextualAgent.WithReward].
//
//	func profit(c customer, offers []int, draws [][]float64) error {
//		for i, offer := range offers {
//			for j := range draws[i] {
//				draws[i][j] *= margin[offer]
//			}
//		}
//		return nil
//	}
//
// The agent passes you one context at a time, with the arms in the order
// returned by Tokens. For each arm, draws[i] contains the draws for arms[i].
// Replace these in place with one reward per draw. The policy can then
// compare draws[0][j] with draws[1][j] since they're part of the same draw.
//
// A DirichletClassifier with n classes gives you n probabilities per draw,
// e.g., the probabilities of selling 0, 1 or 2 items. Combine each group of n
// probabilities into a single reward, writing the rewards to the beginning of
// draws[i] and shortening the slice accordingly. See [Learner.Classes] and
// the example below. If you return an error or leave the wrong number of
// rewards, the pull fails.
//
// What if an offer is out of stock? With [ThompsonSampling], setting all its
// draws to math.Inf(-1) puts it last. If you ask for more arms than you have
// in stock, though, you can still pull it. Check the result if you're using
// [EpsilonGreedy] or [EXP3A], since they can sample at random from all the
// arms.
//
// A single pull can call your function several times for the same context
// with different numbers of draws. Apply the same transformation to each draw
// and don't retain the slices after you return. If you share the agent across
// goroutines, they can call your function concurrently.
type Reward[C any, T comparable] func(context C, arms []T, draws [][]float64) error

// ArmFeaturizer returns a [Row] of features for each arm given a single
// context.
//
// Give the shared learner exactly the features it saw in Python, including
// any transformations a LearnerPipeline applied to the output of
// arm_featurizer. Swapping two columns can change which arm you pull without
// raising an error. See the [LipschitzContextualAgent] example for a
// featurizer and [Serving from Go] for how to check your features against
// Python.
//
// Return the features for arms[i] in rows[i]. Since the arms are always in
// [LipschitzContextualAgent.Tokens] order, you can compute the features that
// don't depend on the context just once. The pull fails if you return an
// error or the wrong number of rows.
//
// Don't modify the rows until the pull returns. If you share the agent across
// goroutines, they can call your function concurrently.
//
// [Serving from Go]: https://bayesianbandits.readthedocs.io/en/latest/howto/go.html
type ArmFeaturizer[C any, T comparable] func(context C, arms []T) ([]Row, error)

// Agent chooses an arm without any context.
//
// For example, if we're deciding which of two page layouts to show without
// knowing anything about the visitor, we'd give each layout its own [Learner]
// and call [Agent.Pull] once per visitor.
//
// You can share the agent returned by [LoadAgent] across goroutines unless
// you supply your own random number generator with [Agent.WithRand].
type Agent[T comparable] struct {
	arms       *ContextualAgent[T]
	posteriors []*posterior
}

// LoadAgent loads an [Agent] saved in Python with save_state(agent, path).
//
// T is the type of the action tokens, i.e., the values you gave the arms in
// Python. For example, if you used Arm("grid", ...), T is string.
//
//	agent, err := bayesianbandits.LoadAgent[string]("layouts.safetensors", bayesianbandits.NewThompsonSampling())
//
// You can also use int or float64 for numeric tokens. If you have several
// types of tokens, use any, in which case all numbers are float64s.
//
// Since the file doesn't include the policy or any reward functions, pass the
// same policy and parameters you used in Python and set any reward function
// with [Agent.WithReward].
//
// LoadAgent returns an error if any arm uses a LearnerPipeline with
// transformation steps or its learner can't take a single 1 as input. The
// file doesn't include the pipeline steps. To reproduce them, use
// [LoadContextualAgent], apply the steps to a row containing a single 1 and
// pass the resulting row to [ContextualAgent.Pull].
func LoadAgent[T comparable](path string, policy Policy) (*Agent[T], error) {
	return load(path, agentBuilder[T](policy))
}

// ReadAgent loads an [Agent] from r given the file size in bytes.
//
// For example, if you have the file in a byte slice b, pass
// bytes.NewReader(b) and int64(len(b)). See [LoadAgent] for the other
// arguments.
func ReadAgent[T comparable](r io.ReaderAt, size int64, policy Policy) (*Agent[T], error) {
	return read(r, size, agentBuilder[T](policy))
}

func agentBuilder[T comparable](policy Policy) builder[Agent[T]] {
	return func(file *tensorFile, state, serving json.RawMessage) (*Agent[T], error) {
		return newAgent[T](file, state, serving, policy)
	}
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
			return nil, fmt.Errorf("arm %v has pipeline steps, which are not in the file: make it a ContextualAgent, and pull with the row they make of a 1", arms.tokens[i])
		}
	}
	if err := arms.check(noContext()); err != nil {
		return nil, fmt.Errorf("an agent whose learners have more than one feature has to be a ContextualAgent: %w", err)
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

// Tokens returns a copy of the action tokens in file order. The agent uses
// this order for both the columns of the probability table and the arms it
// passes to [Reward].
func (a *Agent[T]) Tokens() []T { return a.arms.Tokens() }

// Learner returns a copy of the learner for the arm identified by token, or
// nil if there's no such arm.
func (a *Agent[T]) Learner(token T) *Learner { return a.arms.Learner(token) }

// WithPolicy returns a copy of the agent that uses policy to choose arms.
//
// Since the copy shares the learners, it's inexpensive to switch policies for
// a single pull. The pull returns an error if policy is nil or a built-in
// policy's parameters are out of range.
func (a *Agent[T]) WithPolicy(policy Policy) *Agent[T] {
	next := *a
	next.arms = a.arms.WithPolicy(policy)
	return &next
}

// WithReward returns a copy of the agent that applies reward to the draws
// before the policy chooses an arm.
//
// Assign the result back to agent to keep the change. Pass nil to use the
// draws directly. Since there's no context, reward gets a [Row] containing a
// single 1.
//
// A pull with a DirichletClassifier that has more than one class requires a
// [Reward] function.
func (a *Agent[T]) WithReward(reward Reward[Row, T]) *Agent[T] {
	next := *a
	next.arms = a.arms.WithReward(reward)
	return &next
}

// WithRand returns a copy of the agent that uses rng for sampling. For
// example, we can fix the seed to reproduce a sequence of pulls in a test.
//
//	agent = agent.WithRand(rand.New(rand.NewPCG(1, 2)))
//
// The same seed won't reproduce Python's pulls. Since the copy and any agents
// you derive from it share rng, use them from only one goroutine at a time.
// Pass nil to use the default generator in [math/rand/v2].
func (a *Agent[T]) WithRand(rng *rand.Rand) *Agent[T] {
	next := *a
	next.arms = a.arms.WithRand(rng)
	return &next
}

// Pull returns the chosen arm's action token in a slice of length one, just
// as [ContextualAgent.Pull] does for a single context.
func (a *Agent[T]) Pull() ([]T, error) {
	arms, _, err := single(a.pull(oneArm, false))
	return arms, err
}

// PullTopK returns one slate of up to k distinct arms.
//
// slates[0] contains the action tokens, best first unless the policy
// randomizes the order, as [EXP3A] and sometimes [EpsilonGreedy] do. If k
// exceeds the number of arms, you get all of them. PullTopK returns an error
// if k is less than 1.
func (a *Agent[T]) PullTopK(k int) ([][]T, error) {
	slates, _, err := a.pull(max(k, 0), false)
	return slates, err
}

// PullWithProbabilities returns the chosen action token as in [Agent.Pull],
// along with the probability of pulling each arm.
//
// probabilities[0][j] is the probability of pulling Tokens()[j]. For example,
// a layout might get half the traffic even if very few visitors buy anything.
//
// Log the chosen arm, its probability, the outcome and any context to
// estimate how another policy would have performed.
//
// The pull requires a [ProbabilityPolicy]. [ThompsonSampling] estimates the
// probabilities (see [ThompsonSampling.WithPropensitySamples]). The other
// built-in policies report probabilities given the draws, so with
// [UpperConfidenceBound] the chosen arm has probability 1.
func (a *Agent[T]) PullWithProbabilities() ([]T, [][]float64, error) {
	return single(a.pull(oneArm, true))
}

// PullTopKWithProbabilities returns a slate as in [Agent.PullTopK], along
// with the probability of each arm occupying each position.
//
// probabilities[0][p][j] is the probability of pulling Tokens()[j] in
// position p, counting from 0. This averages over all possible choices for
// the earlier positions. Since those choices affect which arms are left,
// multiplying these probabilities won't give you the probability of the
// slate. See [Agent.PullWithProbabilities].
func (a *Agent[T]) PullTopKWithProbabilities(k int) ([][]T, [][][]float64, error) {
	return a.pull(max(k, 0), true)
}

func (a *Agent[T]) pull(k int, probabilities bool) ([][]T, [][][]float64, error) {
	return a.arms.choose(noContext(), a.prepare, k, from(a.arms.rng), probabilities)
}

func (a *Agent[T]) prepare() (scorer, error) {
	return func(int, int) []*posterior { return a.posteriors }, nil
}

// ContextualAgent chooses an arm given a [Row] of features for each context.
//
// Each arm has its own [Learner], but all the learners see the same row. For
// example, we can learn how a visitor's device affects the click-through rate
// of each ad independently.
//
// You can share the agent returned by [LoadContextualAgent] across goroutines
// unless you supply your own random number generator with
// [ContextualAgent.WithRand].
type ContextualAgent[T comparable] struct {
	chooser[Row, T]
	learners []*Learner
}

// LoadContextualAgent loads a [ContextualAgent] saved in Python with
// save_state(agent, path).
//
// Use the type of the action tokens for T and the same policy and parameters
// you used in Python. See [LoadAgent].
//
// If you used an AgentPipeline or a LearnerPipeline, you'll need to apply the
// same transformations before calling [ContextualAgent.Pull], since those
// steps aren't saved. This only works if every arm uses the same
// transformations.
func LoadContextualAgent[T comparable](path string, policy Policy) (*ContextualAgent[T], error) {
	return load(path, contextualBuilder[T](policy))
}

// ReadContextualAgent loads a [ContextualAgent] from r given the file size in
// bytes.
//
// For example, if you have the file in a byte slice b, pass
// bytes.NewReader(b) and int64(len(b)). See [LoadContextualAgent] for the
// other arguments.
func ReadContextualAgent[T comparable](r io.ReaderAt, size int64, policy Policy) (*ContextualAgent[T], error) {
	return read(r, size, contextualBuilder[T](policy))
}

func contextualBuilder[T comparable](policy Policy) builder[ContextualAgent[T]] {
	return func(file *tensorFile, state, serving json.RawMessage) (*ContextualAgent[T], error) {
		return newContextualAgent[T](file, state, serving, policy)
	}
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

// Tokens returns a copy of the action tokens in file order. The agent uses
// this order for both the columns of the probability table and the arms it
// passes to [Reward].
func (a *ContextualAgent[T]) Tokens() []T { return slices.Clone(a.tokens) }

// Learner returns a copy of the learner for the arm identified by token, or
// nil if there's no such arm.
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

// WithPolicy returns a copy of the agent that uses policy to choose arms.
//
// Since the copy shares the learners, it's inexpensive to switch policies for
// a single pull. The pull returns an error if policy is nil or a built-in
// policy's parameters are out of range.
func (a *ContextualAgent[T]) WithPolicy(policy Policy) *ContextualAgent[T] {
	next := *a
	next.policy = policy
	return &next
}

// WithReward returns a copy of the agent that applies reward to the draws
// before the policy chooses an arm.
//
// Assign the result back to agent to keep the change. Pass nil to use the
// draws directly.
//
// A pull with a DirichletClassifier that has more than one class requires a
// [Reward] function.
func (a *ContextualAgent[T]) WithReward(reward Reward[Row, T]) *ContextualAgent[T] {
	next := *a
	next.reward = reward
	return &next
}

// WithRand returns a copy of the agent that uses rng for sampling. For
// example, we can fix the seed to reproduce a sequence of pulls in a test.
//
//	agent = agent.WithRand(rand.New(rand.NewPCG(1, 2)))
//
// The same seed won't reproduce Python's pulls. Since the copy and any agents
// you derive from it share rng, use them from only one goroutine at a time.
// Pass nil to use the default generator in [math/rand/v2].
func (a *ContextualAgent[T]) WithRand(rng *rand.Rand) *ContextualAgent[T] {
	next := *a
	next.rng = rng
	return &next
}

// Pull chooses one arm per context and returns the action tokens in context
// order.
//
// Each row should contain the features you passed to the learners in Python,
// in the same order. Pull returns an error if contexts is empty.
//
// With [ThompsonSampling], identical contexts within a pull share a draw and
// get the same arm. The exceptions are GammaRegressor and
// DirichletClassifier, which draw independently for each row. For independent
// choices with other learners, call Pull once per context.
func (a *ContextualAgent[T]) Pull(contexts []Row) ([]T, error) {
	arms, _, err := single(a.pull(contexts, oneArm, false))
	return arms, err
}

// PullTopK returns a slate of up to k distinct arms per context.
//
// slates[i] contains the action tokens for contexts[i], best first unless the
// policy randomizes the order, as [EXP3A] and sometimes [EpsilonGreedy] do.
// If k exceeds the number of arms, you get all of them. PullTopK returns an
// error if k is less than 1 or contexts is empty.
func (a *ContextualAgent[T]) PullTopK(contexts []Row, k int) ([][]T, error) {
	slates, _, err := a.pull(contexts, max(k, 0), false)
	return slates, err
}

// PullWithProbabilities returns one action token per context as in
// [ContextualAgent.Pull], along with the probability of pulling each arm.
//
// probabilities[i][j] is the probability of pulling Tokens()[j] for
// contexts[i]. For example, an ad can have a high probability of being shown
// even with a low click-through rate.
//
// Log the chosen arm, its probability, the outcome and any context to
// estimate how another policy would have performed.
//
// The pull requires a [ProbabilityPolicy]. [ThompsonSampling] estimates the
// probabilities (see [ThompsonSampling.WithPropensitySamples]). The other
// built-in policies report probabilities given the draws, so with
// [UpperConfidenceBound] the chosen arm has probability 1.
func (a *ContextualAgent[T]) PullWithProbabilities(contexts []Row) ([]T, [][]float64, error) {
	return single(a.pull(contexts, oneArm, true))
}

// PullTopKWithProbabilities returns a slate per context as in
// [ContextualAgent.PullTopK], along with the probability of each arm
// occupying each position.
//
// probabilities[i][p][j] is the probability of pulling Tokens()[j] in
// position p for contexts[i], counting from 0. This averages over all
// possible choices for the earlier positions. Since those choices affect
// which arms are left, multiplying these probabilities won't give you the
// probability of the slate. See [ContextualAgent.PullWithProbabilities].
func (a *ContextualAgent[T]) PullTopKWithProbabilities(contexts []Row, k int) ([][]T, [][][]float64, error) {
	return a.pull(contexts, max(k, 0), true)
}

func (a *ContextualAgent[T]) pull(contexts []Row, k int, probabilities bool) ([][]T, [][][]float64, error) {
	return a.choose(contexts, func() (scorer, error) { return a.prepare(contexts) }, k, from(a.rng), probabilities)
}

func (a *ContextualAgent[T]) prepare(contexts []Row) (scorer, error) {
	return func(first, last int) []*posterior { return a.at(contexts[first:last]) }, a.check(contexts)
}

// LipschitzContextualAgent chooses an arm given a context and a single
// [Learner] shared across arms.
//
// For example, suppose our arms are prices. If we include the price in the
// features we pass to the learner, a sale at one price can tell us something
// about the probability of a sale at another.
//
// C can be any type you use to represent a context, and T is the type of the
// action tokens. You supply an [ArmFeaturizer] to turn a context and the
// tokens into a row of features per arm.
//
// You can share the agent returned by [LoadLipschitzContextualAgent] across
// goroutines unless you supply your own random number generator with
// [LipschitzContextualAgent.WithRand].
type LipschitzContextualAgent[C any, T comparable] struct {
	chooser[C, T]
	learner   *Learner
	featurize ArmFeaturizer[C, T]
}

// LoadLipschitzContextualAgent loads a [LipschitzContextualAgent] saved in
// Python with save_state(agent, path).
//
// Use the same policy and parameters you used in Python (see [LoadAgent]).
// Since the file includes neither arm_featurizer nor the steps of a
// LearnerPipeline, featurize needs to reproduce both. Passing nil for
// featurize returns an error.
func LoadLipschitzContextualAgent[C any, T comparable](path string, policy Policy, featurize ArmFeaturizer[C, T]) (*LipschitzContextualAgent[C, T], error) {
	return load(path, lipschitzBuilder(policy, featurize))
}

// ReadLipschitzContextualAgent loads a [LipschitzContextualAgent] from r
// given the file size in bytes.
//
// For example, if you have the file in a byte slice b, pass
// bytes.NewReader(b) and int64(len(b)). See [LoadLipschitzContextualAgent]
// for the other arguments.
func ReadLipschitzContextualAgent[C any, T comparable](r io.ReaderAt, size int64, policy Policy, featurize ArmFeaturizer[C, T]) (*LipschitzContextualAgent[C, T], error) {
	return read(r, size, lipschitzBuilder(policy, featurize))
}

func lipschitzBuilder[C any, T comparable](policy Policy, featurize ArmFeaturizer[C, T]) builder[LipschitzContextualAgent[C, T]] {
	return func(file *tensorFile, state, serving json.RawMessage) (*LipschitzContextualAgent[C, T], error) {
		return newLipschitzContextualAgent(file, state, serving, policy, featurize)
	}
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

// Tokens returns a copy of the action tokens in file order. The agent uses
// this order for both the columns of the probability table and the arms it
// passes to [ArmFeaturizer] and [Reward].
func (a *LipschitzContextualAgent[C, T]) Tokens() []T { return slices.Clone(a.tokens) }

// Learner returns a copy of the learner shared by all the arms.
func (a *LipschitzContextualAgent[C, T]) Learner() *Learner {
	learner := *a.learner
	return &learner
}

// WithPolicy returns a copy of the agent that uses policy to choose arms.
//
// Since the copy shares the learner, it's inexpensive to switch policies for
// a single pull. The pull returns an error if policy is nil or a built-in
// policy's parameters are out of range.
func (a *LipschitzContextualAgent[C, T]) WithPolicy(policy Policy) *LipschitzContextualAgent[C, T] {
	next := *a
	next.policy = policy
	return &next
}

// WithReward returns a copy of the agent that applies reward to the draws
// before the policy chooses an arm.
//
// Assign the result back to agent to keep the change. Pass nil to use the
// draws directly.
//
// A pull with a DirichletClassifier that has more than one class requires a
// [Reward] function.
func (a *LipschitzContextualAgent[C, T]) WithReward(reward Reward[C, T]) *LipschitzContextualAgent[C, T] {
	next := *a
	next.reward = reward
	return &next
}

// WithRand returns a copy of the agent that uses rng for sampling. For
// example, we can fix the seed to reproduce a sequence of pulls in a test.
//
//	agent = agent.WithRand(rand.New(rand.NewPCG(1, 2)))
//
// The same seed won't reproduce Python's pulls. Since the copy and any agents
// you derive from it share rng, use them from only one goroutine at a time.
// Pass nil to use the default generator in [math/rand/v2].
func (a *LipschitzContextualAgent[C, T]) WithRand(rng *rand.Rand) *LipschitzContextualAgent[C, T] {
	next := *a
	next.rng = rng
	return &next
}

// Pull chooses one arm per context and returns the action tokens in context
// order.
//
// The agent calls your [ArmFeaturizer] once per context to get the features
// for each arm. Pull returns an error if contexts is empty.
//
// With [ThompsonSampling], identical contexts within a pull share a draw and
// get the same arm. The exceptions are GammaRegressor and
// DirichletClassifier, which draw independently for each row. For independent
// choices with other learners, call Pull once per context.
func (a *LipschitzContextualAgent[C, T]) Pull(contexts []C) ([]T, error) {
	arms, _, err := single(a.pull(contexts, oneArm, false))
	return arms, err
}

// PullTopK returns a slate of up to k distinct arms per context.
//
// slates[i] contains the action tokens for contexts[i], best first unless the
// policy randomizes the order, as [EXP3A] and sometimes [EpsilonGreedy] do.
// If k exceeds the number of arms, you get all of them. PullTopK returns an
// error if k is less than 1 or contexts is empty.
func (a *LipschitzContextualAgent[C, T]) PullTopK(contexts []C, k int) ([][]T, error) {
	slates, _, err := a.pull(contexts, max(k, 0), false)
	return slates, err
}

// PullWithProbabilities returns one action token per context as in
// [LipschitzContextualAgent.Pull], along with the probability of pulling each
// arm.
//
// probabilities[i][j] is the probability of pulling Tokens()[j] for
// contexts[i]. In the pricing example this tells us how likely we were to
// quote a price, whereas the learner estimates the probability of a sale at
// that price.
//
// Log the chosen arm, its probability, the outcome and any context to
// estimate how another policy would have performed.
//
// The pull requires a [ProbabilityPolicy]. [ThompsonSampling] estimates the
// probabilities (see [ThompsonSampling.WithPropensitySamples]). The other
// built-in policies report probabilities given the draws, so with
// [UpperConfidenceBound] the chosen arm has probability 1.
func (a *LipschitzContextualAgent[C, T]) PullWithProbabilities(contexts []C) ([]T, [][]float64, error) {
	return single(a.pull(contexts, oneArm, true))
}

// PullTopKWithProbabilities returns a slate per context as in
// [LipschitzContextualAgent.PullTopK], along with the probability of each arm
// occupying each position.
//
// probabilities[i][p][j] is the probability of pulling Tokens()[j] in
// position p for contexts[i], counting from 0. This averages over all
// possible choices for the earlier positions. Since those choices affect
// which arms are left, multiplying these probabilities won't give you the
// probability of the slate. See
// [LipschitzContextualAgent.PullWithProbabilities].
func (a *LipschitzContextualAgent[C, T]) PullTopKWithProbabilities(contexts []C, k int) ([][]T, [][][]float64, error) {
	return a.pull(contexts, max(k, 0), true)
}

func (a *LipschitzContextualAgent[C, T]) pull(contexts []C, k int, probabilities bool) ([][]T, [][][]float64, error) {
	return a.choose(contexts, func() (scorer, error) { return a.prepare(contexts) }, k, from(a.rng), probabilities)
}

func (a *LipschitzContextualAgent[C, T]) prepare(contexts []C) (scorer, error) {
	rows := make([]Row, len(a.tokens)*len(contexts)) // arm by arm, as a scorer has them
	for i, context := range contexts {
		own, err := a.featurize(context, a.Tokens())
		if err != nil {
			return nil, fmt.Errorf("arm featurizer, context %d: %w", i, err)
		}
		if len(own) != len(a.tokens) {
			return nil, fmt.Errorf("the arm featurizer returned %d rows for %d arms in context %d", len(own), len(a.tokens), i)
		}
		for arm, row := range own {
			rows[arm*len(contexts)+i] = row
		}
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
		return s, block, errors.New("holds one learner, not an agent")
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
	if err := checkPolicy(policy); err != nil {
		return c, err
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
	if err := checkPolicy(c.policy); err != nil {
		return nil, nil, fmt.Errorf("bayesianbandits: %w", err)
	}
	if _, ok := c.policy.(ProbabilityPolicy); probabilities && !ok {
		return nil, nil, fmt.Errorf("bayesianbandits: no probabilities, since %T has no SelectWithProbabilities", c.policy)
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
	// The policies here don't compare contexts, so for those they take turns, except
	// that a single draw is one for all, as in Python.
	group := len(contexts)
	if builtIn(c.policy) && (size > 1 || probabilities) {
		group = c.group(at, len(contexts), size)
	}
	var samples [][][]float64
	if size == 1 || group == len(contexts) {
		posteriors := at(0, len(contexts))
		if samples, err = p.draw(posteriors, contexts, 0, size, &p.first); err != nil {
			return nil, nil, err
		}
		if group == len(contexts) {
			return p.decide(posteriors, contexts, 0, samples)
		}
	}
	slates, table := make([][]T, 0, len(contexts)), make([][][]float64, 0, len(contexts))
	for first := 0; first < len(contexts); first += group {
		last := min(first+group, len(contexts))
		posteriors, own := at(first, last), make([][][]float64, len(samples))
		for arm, rows := range samples {
			own[arm] = rows[first:last]
		}
		if size > 1 {
			if own, err = p.draw(posteriors, contexts[first:last], first, size, &p.first); err != nil {
				return nil, nil, err
			}
		}
		some, chances, err := p.decide(posteriors, contexts[first:last], first, own)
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
	if p, ok := c.policy.(interface{ extraDraws() int }); ok { // it asks for more, in batches
		size, draws = fewestDraws, p.extraDraws()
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
}

// draw makes size rewards of every arm in some contexts, which are those of the
// pull from first on.
func (p *pull[C, T]) draw(posteriors []*posterior, contexts []C, first, size int, b *buffer) ([][][]float64, error) {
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
	draws := make([][]float64, len(p.tokens))
	for i, context := range contexts {
		for arm, rows := range b.samples {
			draws[arm] = rows[i]
		}
		if err := p.reward(context, slices.Clone(p.tokens), draws); err != nil {
			return nil, fmt.Errorf("bayesianbandits: reward function, context %d: %w", first+i, err)
		}
		for arm, row := range draws {
			if len(row) != size {
				return nil, fmt.Errorf("bayesianbandits: the reward function left %d numbers for arm %v in context %d, not one for each of %d draws", len(row), p.tokens[arm], first+i, size)
			}
			b.samples[arm][i] = slices.Clip(row) // or appending could write over another
		}
	}
	return b.samples, nil
}

// decide lets the policy choose in some contexts, and checks what it says.
func (p *pull[C, T]) decide(posteriors []*posterior, contexts []C, first int, samples [][][]float64) ([][]T, [][][]float64, error) {
	var picks [][]int
	var chances [][][]float64
	var err error
	if p.probabilities {
		picks, chances, err = p.policy.(ProbabilityPolicy).SelectWithProbabilities(samples, p.rng, func(size int) ([][][]float64, error) {
			if size < 1 {
				return nil, fmt.Errorf("bayesianbandits: the policy asked for %d draws", size)
			}
			return p.draw(posteriors, contexts, first, size, &p.more)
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
