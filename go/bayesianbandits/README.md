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

In Go, load it once and pull for each request:

```go
agent, err := bayesianbandits.LoadLipschitzContextualAgent[string]("agent.safetensors", policy)
article, err := agent.Pull(rows)
```

| Python | Go |
| --- | --- |
| `Agent(arms, policy)` | `LoadAgent[T](path, policy)` |
| `ContextualAgent(arms, policy)` | `LoadContextualAgent[T](path, policy)` |
| `LipschitzContextualAgent(arms, policy, featurizer, learner)` | `LoadLipschitzContextualAgent[T](path, policy)` |
| `ThompsonSampling()` | `NewThompsonSampling(10_000)`, and so on for the other policies |
| `agent.pull(X)` | `agent.Pull()`, `agent.Pull(row)`, or `agent.Pull(rows)` with a row for each arm, in the order of the agents above |
| `agent.pull(X, top_k=3)` | `agent.PullTopK(rows, 3)` |
| `agent.pull_with_probabilities(X)` | `agent.PullWithProbabilities(rows)` |
| `agent.pull_with_probabilities(X, top_k=3)` | `agent.PullTopKWithProbabilities(rows, 3)` |
| `Arm(token, reward_function)` | `agent.WithReward(reward)` |
| `random_seed` | `agent.WithRand(rng)`, for tests |

`T` is the type of the arms' tokens. A pull is for one context. The file has the models and the tokens. The policy, the reward function and the code that makes features are up to your program.

## A server

This one picks articles for a reader. The model gives the chance of a click, and the best articles are the ones worth the most money. Its features are three columns for each article, in the order of `columns`: a constant, the reader's age, and whether they are on a phone.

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

// columns is the order of the articles in Python's features.
var columns = []string{"elections", "football", "recipes", "travel"}

var dollars = map[string]float64{"elections": 0.8, "football": 1, "recipes": 2.5, "travel": 4}

type request struct {
	Age     float64  `json:"age"`
	Phone   bool     `json:"phone"`
	Count   int      `json:"count"`
	Exclude []string `json:"exclude"`
}

type answer struct {
	Articles []string `json:"articles"`
	// Probabilities has the chance each article had of its place, to log.
	Probabilities []float64 `json:"probabilities"`
}

// features is the row Python makes for a reader and an article.
func features(q request, article string) bayesianbandits.Row {
	first := 3 * slices.Index(columns, article)
	phone := 0.0
	if q.Phone {
		phone = 1
	}
	return bayesianbandits.Row{
		Features: []int{first, first + 1, first + 2},
		Values:   []float64{1, q.Age / 100, phone},
	}
}

type agent = bayesianbandits.LipschitzContextualAgent[string]

// current is the agent in use. Requests share it.
var current atomic.Pointer[agent]

func load(path string) error {
	policy, err := bayesianbandits.NewThompsonSampling(1000)
	if err != nil {
		return err
	}
	next, err := bayesianbandits.LoadLipschitzContextualAgent[string](path, policy)
	if err != nil {
		return err
	}
	for _, article := range next.Tokens() {
		if dollars[article] == 0 || !slices.Contains(columns, article) {
			return fmt.Errorf("%s has an article this server does not know: %q", path, article)
		}
	}
	// a row with every feature is refused by a model that has more or fewer
	all := bayesianbandits.Row{Values: make([]float64, 3*len(columns))}
	if _, err := next.Learner().Posterior([]bayesianbandits.Row{all}); err != nil {
		return err
	}
	current.Store(next)
	return nil
}

var errRequest = errors.New("bad request")

func choose(a *agent, q request) (answer, error) {
	articles := a.Tokens()
	rows := make([]bayesianbandits.Row, len(articles)) // in the order of Tokens
	left := 0
	for i, article := range articles {
		rows[i] = features(q, article)
		if !slices.Contains(q.Exclude, article) {
			left++
		}
	}
	if q.Count < 1 || q.Count > left {
		return answer{}, fmt.Errorf("%w: count is %d, and there are %d articles", errRequest, q.Count, left)
	}
	worth := func(articles []string, clicks [][]float64) [][]float64 {
		for i, article := range articles {
			excluded := slices.Contains(q.Exclude, article)
			for draw := range clicks[i] {
				clicks[i][draw] *= dollars[article]
				if excluded {
					clicks[i][draw] = math.Inf(-1)
				}
			}
		}
		return clicks
	}
	picks, chances, err := a.WithReward(worth).PullTopKWithProbabilities(rows, q.Count)
	if err != nil {
		return answer{}, err
	}
	out := answer{Articles: picks}
	for place, article := range picks {
		out.Probabilities = append(out.Probabilities, chances[place][slices.Index(articles, article)])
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

func pick(w http.ResponseWriter, r *http.Request) {
	var q request
	body := http.MaxBytesReader(w, r.Body, 1<<16)
	if err := json.NewDecoder(body).Decode(&q); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	a, err := choose(current.Load(), q)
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
	var q request
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, 1<<16)
	if err := c.ShouldBindJSON(&q); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	a, err := choose(current.Load(), q)
	if err != nil {
		c.JSON(status(err), gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, a)
})
```

## What can go wrong without an error

- **Features that differ from Python's.** Column order, scaling, encoding and hashing all have to match. Save a few rows and their arms' tokens in Python, and compare them with your program's in a test.
- **A reward function left behind.** Those of Python's arms and agents are not in the file, so without `WithReward` the arms are compared by the draws themselves.
- **More features in the model than in your rows.** A `Row` that names its features leaves the others at zero. `load` above checks the number with a row that has them all.
- **Rare arms weighted by the logged probability.** `NewThompsonSampling(n)` reports at least `1/(n+1)` for the arm it picks, so arms with a smaller chance count for too little in an offline evaluation.
- **Rows in another order than `Tokens()`.** That order comes from the file, so it can change with the next one.
- **Draws from a model with a link are already rewards.** A logit model gives chances of a click, so don't apply a sigmoid again.
- **A slate with more places than arms you allow.** An arm with a reward of `-Inf` fills a place that is left over. Policies that explore can also choose it.
- **`current.Load()` twice in one request.** The second can be another agent, with its arms in another order.
