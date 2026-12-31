// Package bayesianbandits lets you use a multi-armed bandit trained in
// Python to choose between actions in Go.
//
// Suppose we're choosing between two ads, "adventure" and "discount", and
// we'd like to maximize clicks. In the README's quickstart, "adventure"
// got 3 clicks in 4 impressions on computers and "discount" didn't get a
// single click. So why would we still show "discount" on computers?
//
// Well, we'd only shown it 3 times on computers! Each ad has its own
// [Learner], which gives us a distribution of plausible click-through
// rates (CTRs) given the visitor's device. With so few impressions, there's
// still quite a bit of uncertainty about the CTR of "discount".
//
// In bandit terminology, the ads are our arms and what we know about the
// visitor when we serve the ad is our context. Let's ask the agent to
// choose an ad (pull an arm) for a visitor on a computer.
//
//	policy := bayesianbandits.NewThompsonSampling()
//	agent, err := bayesianbandits.LoadContextualAgent[string]("ads.safetensors", policy)
//	if err != nil {
//		return err
//	}
//	visitor := bayesianbandits.Row{Values: []float64{1, 0}}
//	ads, err := agent.Pull([]bayesianbandits.Row{visitor}) // ads[0] is the ad's action token
//
// Our [Policy], i.e., the rule we use to choose an arm, is Thompson
// sampling. We draw a CTR from each learner's distribution and serve the
// ad with the higher draw. For this visitor, the draw for "discount"
// still exceeds the draw for "adventure" about 23% of the time.
//
// All of the learning happens in bayesianbandits for Python, where we
// update the agent with the results of each impression and call
// save_state(agent, path) to write ads.safetensors. The quickstart in
// the README includes the complete Python and Go programs.
//
// # Loading an agent
//
// Use the same type of agent you used in Python.
//
//   - [Agent] if you don't have any context.
//   - [ContextualAgent] if you have context and each arm has its own
//     learner, as in our ad example.
//   - [LipschitzContextualAgent] if the arms share a learner. You supply
//     an [ArmFeaturizer] that describes each arm given the context.
//
// The file contains the action tokens (the values identifying the arms)
// and the state of the learners. Supply the same policy and parameters
// you used in Python when you load the agent, e.g., [NewThompsonSampling],
// and implement any [Reward] function in Go.
//
// The features, i.e., the numbers we pass to each learner, are easy to
// get wrong. Our learners expect [1, phone], where phone is 0 for a
// computer and 1 for a phone. If we passed in [phone, 1], we'd get very
// different results for visitors on computers without getting an error.
// [Serving from Go] walks through a complete HTTP server and shows how
// to check your features and selection probabilities against Python.
//
// # Sharing an agent
//
// Since the agents and learners are immutable, you can share them across
// goroutines. When you have a new file, load it and swap the pointer to
// the agent, e.g., with [sync/atomic.Pointer]. Requests already using the
// previous agent can finish with it.
//
// Methods such as [ContextualAgent.WithReward] return a copy that shares
// the learners, so there's very little overhead. If you supply your own
// random number generator with WithRand, only one goroutine at a time
// can use it, including through copies of the agent or learner.
//
// You can keep and modify the slices returned by a pull.
//
// [Serving from Go]: https://bayesianbandits.readthedocs.io/en/latest/howto/go.html
package bayesianbandits
