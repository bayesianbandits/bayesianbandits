# bayesianbandits for Go

Pull from agents that the Python library trained, in a Go program. Training stays in Python. The module has no dependencies.

```bash
go get github.com/bayesianbandits/bayesianbandits/go/bayesianbandits
```

In Python, save the agent (with `pip install safetensors`):

```python
from bayesianbandits import save_state

save_state(agent, "agent.safetensors")
```

The file has the models and the arms' tokens. The policy, the arm featurizer, the reward function and the steps of a `LearnerPipeline` or `AgentPipeline` stay in your code, so give Go its own. After that the calls are the same:

```python
agent = LipschitzContextualAgent(arms, ThompsonSampling(), features, learner)

articles = agent.pull(readers)
articles, probabilities = agent.pull_with_probabilities(readers)
slates = agent.pull(readers, top_k=3)
```

```go
// check every err, as the server below does
agent, err := bayesianbandits.LoadLipschitzContextualAgent("agent.safetensors", bayesianbandits.ThompsonSampling{}, features)

articles, err := agent.Pull(readers)
articles, probabilities, err := agent.PullWithProbabilities(readers)
slates, err := agent.PullTopK(readers, 3)
```

As in Python, a pull takes a list of contexts and returns a list with an answer for each. The contexts of one pull share a draw of a linear model's weights, so `ThompsonSampling` picks the same arm for two that are the same. Gamma and Dirichlet models draw for each context, in both languages. Agents never change, so any number of goroutines can share one, except one that `WithRand` made for a test.

| Python | Go |
| --- | --- |
| `Agent(arms, policy)` | `LoadAgent[T](path, policy)` |
| `ContextualAgent(arms, policy)` | `LoadContextualAgent[T](path, policy)` |
| `LipschitzContextualAgent(arms, policy, featurizer, learner)` | `LoadLipschitzContextualAgent(path, policy, featurizer)` |
| `ThompsonSampling()`, `EXP3A()`, `InformationDirectedSampling()` | `ThompsonSampling{}`, `EXP3A{}`, `InformationDirectedSampling{}` |
| `EpsilonGreedy()`, `UpperConfidenceBound()` | `EpsilonGreedy{Epsilon: 0.1}`, `UpperConfidenceBound{Alpha: 0.68}` |
| `agent.pull(X)` | `agent.Pull(contexts)`, or `agent.Pull()` for an `Agent` |
| `agent.pull(X, top_k=3)` | `agent.PullTopK(contexts, 3)` |
| `agent.pull_with_probabilities(X)` | `agent.PullWithProbabilities(contexts)` |
| `agent.pull_with_probabilities(X, top_k=3)` | `agent.PullTopKWithProbabilities(contexts, 3)` |
| `batch_reward_function`, `Arm(token, reward_function)` | `agent.WithReward(reward)` |
| `random_seed` | `agent.WithRand(rng)`, for tests. The picks are not those of Python's seed |
| `[arm.action_token for arm in agent.arms]` | `agent.Tokens()`, also the order of the probabilities |
| `agent.arm(token).learner`, `agent.learner` | `agent.Learner(token)`, `agent.Learner()` |
| `learner.sample(X, size)` | `LoadLearner(path)`, then `learner.Sample(rows, size)` |

Each `Load` function has one that starts with `Read`, for a model that is not a file on disk. After a download it is `ReadLearner(bytes.NewReader(b), int64(len(b)))`.

`T` is the type of the arms' tokens. A `ContextualAgent` takes a `Row` of features for each context. A `LipschitzContextualAgent` takes any type of yours, which its featurizer turns into rows. Python's makes the rows of every context at once, and Go's gets one context and returns a row for each arm:

```go
// rows[i] is for articles[i], always in the order of agent.Tokens()
func features(r reader, articles []string) ([]bayesianbandits.Row, error)
```

A `Row` has a number for every feature in its `Values`. With many features that are mostly zero, list the others: `Row{Features: []int{3, 70_000}, Values: []float64{1, 0.5}}`.

A reward function also gets one context, with the draws of every arm. It changes them in place to what each is worth:

```go
// clicks[i][draw] is the chance of a click on articles[i]
func worth(r reader, articles []string, clicks [][]float64) error
```

So unlike a `batch_reward_function`, it can compare arms but not contexts.

## A server

This one picks articles for a reader. The model gives the chance of a click, and the best articles are the ones worth the most money. Python's features have three columns for each article: a constant, the reader's age, and whether they are on a phone.

```go
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"slices"
	"sync/atomic"
	"time"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

// known has each article's first column in Python's features, and its worth.
var known = map[string]struct {
	column  int
	dollars float64
}{
	"elections": {0, 0.8},
	"football":  {3, 1},
	"recipes":   {6, 2.5},
	"travel":    {9, 4},
}

// A reader is one context, and also what a request holds.
type reader struct {
	Age     float64  `json:"age"`
	Phone   bool     `json:"phone"`
	Exclude []string `json:"exclude"`
	Count   int      `json:"count"`
}

type answer struct {
	Articles []string `json:"articles"`
	// Probabilities has the chance each article had of its place, to log.
	Probabilities []float64 `json:"probabilities"`
}

func features(r reader, articles []string) ([]bayesianbandits.Row, error) {
	rows := make([]bayesianbandits.Row, len(articles))
	for i, name := range articles {
		article, ok := known[name]
		if !ok {
			return nil, fmt.Errorf("unknown article %q", name)
		}
		values := make([]float64, 3*len(known))
		values[article.column] = 1
		values[article.column+1] = r.Age / 100
		if r.Phone {
			values[article.column+2] = 1
		}
		rows[i].Values = values
	}
	return rows, nil
}

func worth(r reader, articles []string, clicks [][]float64) error {
	for i, article := range articles {
		excluded := slices.Contains(r.Exclude, article)
		for draw := range clicks[i] {
			clicks[i][draw] *= known[article].dollars
			if excluded {
				clicks[i][draw] = math.Inf(-1)
			}
		}
	}
	return nil
}

type agent = bayesianbandits.LipschitzContextualAgent[reader, string]

// current is the agent in use. Requests share it.
var current atomic.Pointer[agent]

func load(path string) error {
	policy := bayesianbandits.ThompsonSampling{PropensitySamples: 1000}
	next, err := bayesianbandits.LoadLipschitzContextualAgent(path, policy, features)
	if err != nil {
		return err
	}
	next = next.WithReward(worth)
	// a pull fails if the file has other articles or features
	if _, err := next.Pull([]reader{{}}); err != nil {
		return err
	}
	current.Store(next)
	return nil
}

var errRequest = errors.New("bad request")

func choose(a *agent, r reader) (answer, error) {
	articles, left := a.Tokens(), 0
	for _, article := range articles {
		if !slices.Contains(r.Exclude, article) {
			left++
		}
	}
	if r.Count < 1 || r.Count > left {
		return answer{}, fmt.Errorf("%w: count is %d, and there are %d articles", errRequest, r.Count, left)
	}
	slates, chances, err := a.PullTopKWithProbabilities([]reader{r}, r.Count)
	if err != nil {
		return answer{}, err
	}
	out := answer{Articles: slates[0]}
	for place, article := range slates[0] {
		out.Probabilities = append(out.Probabilities, chances[0][place][slices.Index(articles, article)])
	}
	return out, nil
}

func status(err error) int {
	if errors.Is(err, errRequest) {
		return http.StatusBadRequest
	}
	log.Print(err)
	return http.StatusInternalServerError
}

func pick(w http.ResponseWriter, req *http.Request) {
	var r reader
	body := http.MaxBytesReader(w, req.Body, 1<<16)
	if err := json.NewDecoder(body).Decode(&r); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	a, err := choose(current.Load(), r)
	if err != nil {
		http.Error(w, err.Error(), status(err))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(a)
}

func main() {
	const path = "agent.safetensors"
	if err := load(path); err != nil {
		log.Fatal(err)
	}
	go func() {
		for range time.Tick(time.Hour) {
			if err := load(path); err != nil {
				log.Print("still using the old agent: ", err)
			}
		}
	}()
	http.HandleFunc("POST /pick", pick)
	server := http.Server{Addr: ":8080", ReadHeaderTimeout: 5 * time.Second}
	log.Fatal(server.ListenAndServe())
}
```

In Gin only the handler differs:

```go
router := gin.Default()
router.POST("/pick", func(c *gin.Context) {
	var r reader
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, 1<<16)
	if err := c.ShouldBindJSON(&r); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	a, err := choose(current.Load(), r)
	if err != nil {
		c.JSON(status(err), gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, a)
})
```

## What can go wrong without an error

- **Features that differ from Python's.** Column order, scaling, encoding and hashing all have to match. Save a few contexts and the rows Python makes of them, and compare them with your program's in a test. To compare whole pulls, use `ThompsonSampling` with many draws and look at the probabilities. The random numbers differ, so they come close but are not equal.
- **Pipeline steps left out.** Rows have to be what the steps in Python return. A pull with the features before those steps gives an answer all the same.
- **A reward function left behind.** Those of Python's arms and agents are not in the file, so without `WithReward` the arms are compared by the draws themselves. It returns a new agent and leaves the old one as it was, so use the result.
- **Arms your program does not know.** They come from the file, and a map gives 0 for a missing one. Return an error, as `features` does above, or check `Tokens()` when you load the file.
- **Memory that a function of yours uses again.** Requests that share an agent call its featurizer and reward function at the same time. The numbers in the rows have to stay as they are until the pull is over, and one pull makes the rows of all its contexts first.
- **More features in the model than in your rows.** A `Row` that lists its `Features` leaves the others at zero, so a model with more goes unnoticed. One with only `Values`, as above, has to have them all.
- **Rare arms weighted by the logged probability.** `ThompsonSampling` with `n` extra draws, which are its `PropensitySamples`, reports at least `1/(n+1)` for the arm it picks, so arms with a smaller chance count for too little in an offline evaluation.
- **Draws from a model with a link are already rewards.** A logit model gives chances of a click, so don't apply a sigmoid again.
- **`EpsilonGreedy{}` and `UpperConfidenceBound{}`.** A setting left out is Python's default, except that an `Epsilon` of 0 never explores and an `Alpha` of 0 goes by each arm's lowest draw. Set those two.
- **A slate with more places than arms you allow.** An arm with a reward of `-Inf` fills a place that is left over. `EpsilonGreedy` and `EXP3A` explore, so they can also choose it.
- **`InformationDirectedSampling` with a reward of `-Inf`.** It leaves out every draw in which a reward is infinite, so with one arm ruled out none are left and it picks the first arm. Give that arm a finite reward below all others, such as `-1e6`.
- **`current.Load()` twice in one request.** The second can be another agent, with its arms in another order.
