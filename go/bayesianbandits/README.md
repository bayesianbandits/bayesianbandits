# bayesianbandits for Go

Suppose we're running an A/B test on two ads, `adventure` and `discount`. Halfway through the test we're fairly certain that `adventure` has a higher click-through rate (CTR) on computers and `discount` has a higher CTR on phones. If our goal is to maximize clicks, why keep splitting traffic 50/50 until we pick a winner?

We can formulate this as a *contextual multi-armed bandit* problem, where the ads are the *arms* and the visitor's device is the *context*. As we collect data, the bandit shifts traffic towards the ad with the higher CTR for each device.

To serve the bandit in Go, we load the *agent* and give it a *policy*, i.e., a rule for choosing which arm to pull. Pulling an arm (think of a slot machine) gives us the ad to show a visitor.

```go
agent, err := bayesianbandits.LoadContextualAgent[string]("ads.safetensors", policy)
// ...
ads, err := agent.Pull(visitors) // ["adventure" "discount"], one for each visitor
```

Where does `ads.safetensors` come from? We use [bayesianbandits for Python](https://bayesianbandits.readthedocs.io/en/latest/) to update the agent from our log of impressions (ads shown) and clicks, then save its state to disk. The complete Python script is about 40 lines and is included below. You don't need historical data to get started, and you don't need Python on the Go server.

If you already have a `.safetensors` file, skim the quickstart and [glossary](#words), then see [If somebody gave you a file](#if-somebody-gave-you-a-file).

## Quickstart

You'll need Go 1.22+ and Python 3.11+ on Linux or macOS. Start in an empty directory.

### Setting up the agent in Python

We'll install `bayesianbandits` in a virtual environment (the local `venv` directory) with the `[safetensors]` extra so we can save the agent in a format Go can read.

```bash
python3 -m venv venv
venv/bin/pip install "bayesianbandits[safetensors]>=1.7.0rc1"
```

A `ContextualAgent` gives each arm its own *learner*, so we can learn how the visitor's device affects the CTR of each ad independently. Since our outcomes are binary (click or no click), we'll use `BayesianGLM(link="logit")`, a Bayesian version of logistic regression, to estimate the probability of a click for each ad. We'll use Thompson sampling as our policy.

Save the following as `learn.py`.

```python
import csv
import os
import sys

import numpy as np  # installed along with bayesianbandits
from bayesianbandits import (
    Arm, BayesianGLM, ContextualAgent, ThompsonSampling, load_state, save_state,
)

# We'll give each ad its own learner to estimate its click-through rate.
# Since we observe either a click or no click, we'll use the logit link.
agent = ContextualAgent(
    [
        Arm("adventure", learner=BayesianGLM(link="logit")),
        Arm("discount", learner=BayesianGLM(link="logit")),
    ],
    ThompsonSampling(),
)

# If we've run this script before, pick up where we left off.
if os.path.exists("ads.safetensors"):
    agent.load_state_dict(load_state("ads.safetensors"))

# With no CSVs on the command line, we'll just save the agent as is.
count = 0
for path in sys.argv[1:]:
    with open(path) as file:
        for row in csv.DictReader(file):
            visitor = [1, float(row["phone"])]
            clicked = float(row["clicked"])
            # We only observed the outcome for the ad we served, so we'll
            # update just that arm. Even for a single visitor, update takes
            # a row per visitor and an array of outcomes, e.g., [[1, 1]]
            # and [1] for a visitor on a phone who clicked.
            agent.select_for_update(row["ad"]).update(
                np.array([visitor]), np.array([clicked])
            )
            count += 1

save_state(agent, "ads.safetensors")
print("learned from", count, "results")
```

Notice that we only know one thing about each visitor, but we're passing two numbers to the learner. The 1 in `[1, phone]` gives us an intercept, allowing us to learn a baseline CTR for computers (`phone = 0`) and how it changes on phones (`phone = 1`).

To add a feature, we'd append a number to the row in both `learn.py` and `main.go`, e.g., `[1, phone, from_ad]`. To add a third ad, we'd just add another `Arm` in `learn.py`, since Go reads the action tokens from the file. Either change means starting over with a new `ads.safetensors`, so move the old file aside if you've already run the example.

Since we haven't served any ads yet, we'll run `learn.py` without any arguments to save the initial state of the agent to `ads.safetensors`.

```bash
venv/bin/python learn.py
```

```text
learned from 0 results
```

### Pulling an arm in Go

```bash
go mod init ads
go get github.com/bayesianbandits/bayesianbandits/go/bayesianbandits
```

Let's pull an arm for each of two visitors, one on a computer and one on a phone. Our *action tokens* (the values identifying the arms) are the strings `"adventure"` and `"discount"`, so we'll use `LoadContextualAgent[string]`. We'll call `PullWithProbabilities` so we can see how likely the agent was to choose each ad.

Save the following as `main.go`.

```go
package main

import (
	"fmt"
	"log"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

func main() {
	// Since save_state doesn't save the policy, we'll specify Thompson
	// sampling here as well.
	policy := bayesianbandits.NewThompsonSampling()
	// In learn.py we gave our ContextualAgent two string action tokens,
	// "adventure" and "discount".
	agent, err := bayesianbandits.LoadContextualAgent[string]("ads.safetensors", policy)
	if err != nil {
		log.Fatal(err)
	}

	visitors := []bayesianbandits.Row{ // one [1, phone] row per visitor, as in learn.py
		{Values: []float64{1, 0}},
		{Values: []float64{1, 1}},
	}
	// For visitors[i], ads[i] tells us which ad to serve and chances[i]
	// tells us how likely we were to serve each ad, in agent.Tokens() order.
	ads, chances, err := agent.PullWithProbabilities(visitors)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("chance to be shown, for each of", agent.Tokens())
	fmt.Printf("computer: %.2f, show %s\n", chances[0], ads[0])
	fmt.Printf("phone:    %.2f, show %s\n", chances[1], ads[1])
}
```

```bash
go run .
```

```text
chance to be shown, for each of [adventure discount]
computer: [0.50 0.50], show adventure
phone:    [0.50 0.50], show discount
```

Since we haven't seen any data yet, either ad is equally likely to be chosen for either visitor. You can run this as many times as you like and, while the ads will vary, the probabilities will stay right around 0.5. To learn anything about the CTRs we need to know what happened after we served the ads.

### Updating the agent

Suppose we show ads 12 more times and save one row per impression in `results.csv`. We'll set `clicked` to 1 if the visitor clicked and 0 otherwise.

```text
ad,phone,clicked
adventure,0,1
adventure,0,1
adventure,0,1
adventure,0,0
adventure,1,0
adventure,1,0
discount,0,0
discount,0,0
discount,0,0
discount,1,1
discount,1,1
discount,1,0
```

Since we only observe the outcome for the ad we served, we use `select_for_update` to update just that arm's learner. Let's pull again for the same two visitors.

```bash
venv/bin/python learn.py results.csv
go run .
```

```text
learned from 12 results
chance to be shown, for each of [adventure discount]
computer: [0.77 0.23], show adventure
phone:    [0.34 0.66], show discount
```

We can see that the agent already prefers `adventure` on computers and `discount` on phones. On computers, `adventure` got 3 clicks in 4 impressions, whereas `discount` didn't get a single click in 3 impressions. So why are we still serving `discount` 23% of the time?

Each learner gives us a distribution of plausible CTRs for a given context. Thompson sampling draws a CTR from each distribution and pulls the arm with the higher draw. With only 3 impressions, we're still quite uncertain about the CTR of `discount`, so its draws vary enough to beat `adventure` about 23% of the time. If we continue to serve `discount` on computers and nobody clicks, that probability approaches zero.

These probabilities are estimates, so yours may differ by 0.02 or so. If they're much further off, you may have run `learn.py` on `results.csv` twice. To start over, delete the example's `ads.safetensors` and run `learn.py` once without the CSV and once with it.

### When should we update the agent?

Where do the 0s in `results.csv` come from? We don't get an event when somebody *doesn't* click on an ad, so we have to decide how long we're willing to wait. Let's say we give each visitor 24 hours. If we haven't observed a click (or a signup, or a sale) by then, we count that impression as a *miss*.

We'll log each impression with an ID, the ad and `phone`, and use the same ID to log a click. Once a day, we'll write out a row for each impression at least 24 hours old that we haven't already used to update the agent. Since the CSV doesn't contain the IDs, the job that writes it has to keep track of which impressions it's already passed to `learn.py`.

After each update we can load the new agent in Go and use it for subsequent requests without restarting the server.

[Serving from Go](https://bayesianbandits.readthedocs.io/en/latest/howto/go.html) walks through an [example HTTP server](https://github.com/bayesianbandits/bayesianbandits/tree/master/go/bayesianbandits/examples/server) that does this.

## Words

| Term | In the context of our ad example |
| --- | --- |
| arm | One of the ads we can serve |
| action token | The value identifying an arm, e.g. `"discount"` |
| context | What we know about the visitor when we choose an ad |
| agent | Chooses which ad to serve given the context |
| pull | Asking the agent to choose an arm |
| learner | Estimates an ad's CTR given the context |
| draw | A sample from the learner's distribution of plausible CTRs, e.g. 0.3 |
| reward | The quantity we're trying to maximize. If we care about revenue, we'd multiply each CTR draw by the revenue per click. |
| policy | The rule for choosing an arm given the draws for each arm |
| slate | An ordered selection of distinct ads to show together |

## If somebody gave you a file

Notice that we specified Thompson sampling in both `learn.py` and `main.go`. This is because `save_state(agent, path)` only saves the action tokens and the state of the learners. Ask for the Python script that created the file and any files it reads.

The class of the Python agent determines how you load it in Go and what you pass to `Pull`.

| Python | Go | What to pass to `Pull` |
| --- | --- | --- |
| `Agent` | [`LoadAgent`](https://pkg.go.dev/github.com/bayesianbandits/bayesianbandits/go/bayesianbandits#LoadAgent) | nothing |
| `ContextualAgent` | [`LoadContextualAgent`](https://pkg.go.dev/github.com/bayesianbandits/bayesianbandits/go/bayesianbandits#LoadContextualAgent) | a `Row` for each context, as in the quickstart |
| `LipschitzContextualAgent` | [`LoadLipschitzContextualAgent`](https://pkg.go.dev/github.com/bayesianbandits/bayesianbandits/go/bayesianbandits#LoadLipschitzContextualAgent) | contexts of any type. For the shared learner, pass the loader a function that takes one context and all the tokens and returns one `Row` per arm in token order |

Use the same **policy** and parameters as in Python. For example, `EpsilonGreedy(epsilon=0.2)` becomes `NewEpsilonGreedy().WithEpsilon(0.2)` in Go.

It's surprisingly easy to get the **features** (the numbers we pass to the learner) wrong. Swapping `[1, phone]` for `[phone, 1]` in Go won't raise an error, and if we only test with visitors on phones, we get `[1, 1]` either way!

Look for `arm_featurizer=`, `LearnerPipeline` and `AgentPipeline` in the Python script. Print the rows Python passes to the learner for a few visitors (here, one on a computer and one on a phone) and compare them column by column with `Row.Values` in Go for the same visitors. [Serving from Go](https://bayesianbandits.readthedocs.io/en/latest/howto/go.html) walks through this comparison.

If the script specifies a **reward function** (`reward_function=` or `batch_reward_function=`), write a Go function with the [`Reward`](https://pkg.go.dev/github.com/bayesianbandits/bayesianbandits/go/bayesianbandits#Reward) signature that applies the same transformation to the learner's draws. Set it on the agent with `agent = agent.WithReward(yourFunction)`.

## From Python to Go

If you've used the Python API, `contexts` plays the same role in Go as `X` does in Python. To pull a slate of arms, use the corresponding `TopK` method.

| Python | Go |
| --- | --- |
| `agent.pull(X)` | `agent.Pull(contexts)` |
| `agent.pull(X, top_k=3)` | `agent.PullTopK(contexts, 3)` |
| `agent.pull_with_probabilities(X)` | `agent.PullWithProbabilities(contexts)` |
| `agent.pull_with_probabilities(X, top_k=3)` | `agent.PullTopKWithProbabilities(contexts, 3)` |
| `[arm.action_token for arm in agent.arms]` | `agent.Tokens()`, also the order of the probabilities |
| `agent.policy = policy` | `agent = agent.WithPolicy(policy)` |
| `random_seed=0` | `agent = agent.WithRand(rng)`. The same seed doesn't give Python's choices |
| `agent.arm(token).learner`, `agent.learner` | `agent.Learner(token)`, `agent.Learner()` |
| `save_state(learner, path)`, `learner.sample(X, size)` | `LoadLearner(path)`, `learner.Sample(rows, size)` |
| `agent.update(X, y)`, `agent.decay(...)` | only in Python |

The `With` methods return a modified copy, so remember to assign the result back to `agent`. The loaded agent is immutable and can be shared across goroutines. A copy returned by `WithRand` should only be used by one goroutine at a time.
