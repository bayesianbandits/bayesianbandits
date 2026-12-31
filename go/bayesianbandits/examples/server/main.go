// Command server recommends two articles to each reader.
//
// Run learn.py once to create agent.safetensors and examples.json. We can
// then use the server's log of impressions and clicks to update the agent
// in Python. Since the server reloads both files every hour, we can start
// using the updated agent without restarting the server.
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"log/slog"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"slices"
	"sync/atomic"
	"time"

	"github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
)

// start types

// articles gives us the features of each article and what we earn per click.
var articles = map[string]struct {
	column  int     // index of the article in learn.py's MINUTES
	minutes float64 // reading time, also from MINUTES
	dollars float64 // revenue per click
}{
	"elections": {0, 3, 0.8},
	"football":  {1, 2, 1},
	"recipes":   {2, 8, 2.5},
	"travel":    {3, 12, 4},
}

// reader is our context, i.e., what we know about the reader when we
// recommend the articles.
type reader struct {
	Phone bool     `json:"phone"`
	Seen  []string `json:"seen,omitempty"` // we'll avoid recommending these again
}

// end types

// start features

// features returns one row per article for a single reader, in the order
// the agent requested them. Each row should have exactly the values the
// learner saw in learn.py.
func features(r reader, names []string) ([]bayesianbandits.Row, error) {
	rows := make([]bayesianbandits.Row, len(names))
	for i, name := range names {
		article, ok := articles[name]
		if !ok {
			// If we skipped this check, every new article would get
			// a 1 in the column for "elections".
			return nil, fmt.Errorf("unknown article %q", name)
		}
		values := make([]float64, len(articles)+1)
		values[article.column] = 1
		if r.Phone {
			// On a computer we leave the last column at 0.
			values[len(articles)] = article.minutes / 10
		}
		rows[i].Values = values
	}
	return rows, nil
}

// end features

// start earnings

// earnings converts each draw of a click-through rate to expected revenue
// per impression and puts articles the reader has already seen last.
//
// For example, if names[i] is "recipes", a draw of 0.2 in clicks[i] is
// worth 0.2 × $2.50 = $0.50 per impression.
func earnings(r reader, names []string, clicks [][]float64) error {
	for i, name := range names {
		seen := slices.Contains(r.Seen, name)
		for j := range clicks[i] {
			clicks[i][j] *= articles[name].dollars
			if seen {
				clicks[i][j] = math.Inf(-1)
			}
		}
	}
	return nil
}

// end earnings

// start load

// agent uses a reader as its context and article names as its action tokens.
type agent = bayesianbandits.LipschitzContextualAgent[reader, string]

// current points to the agent we'll use for the next request. Swapping the
// pointer lets requests already using the previous agent finish with it.
var current atomic.Pointer[agent]

// load replaces the current agent once we've checked our features against
// the examples from learn.py. If either file fails to load or the features
// don't match, we return an error. On startup the server exits, and on
// subsequent attempts it keeps serving the previous agent.
func load() error {
	next, err := bayesianbandits.LoadLipschitzContextualAgent("agent.safetensors", bayesianbandits.NewThompsonSampling(), features)
	if err != nil {
		return err
	}
	if _, err := features(reader{}, next.Tokens()); err != nil {
		return err // we added an article in Python and missed it in Go
	}
	if err := checkFeatures("examples.json"); err != nil {
		return err
	}
	// WithReward returns a copy. Storing next would optimize for clicks
	// and let us recommend an article the reader has already seen.
	current.Store(next.WithReward(earnings))
	return nil
}

// end load

// start check

// example pairs a reader with the features and probabilities we got in Python.
type example struct {
	Reader   reader
	Articles []string
	Rows     [][]float64 // one row of features per article
	Chances  []float64   // probability of choosing each article without earnings
}

// checkFeatures returns an error if Go and Python produce different rows
// for the same readers and articles, allowing for rounding error.
func checkFeatures(path string) error {
	examples, err := readExamples(path)
	if err != nil {
		return err
	}
	for _, e := range examples {
		rows, err := features(e.Reader, e.Articles)
		if err != nil {
			return err
		}
		if !slices.EqualFunc(rows, e.Rows, sameNumbers) {
			return fmt.Errorf("features of %+v are %v, but %v in Python", e.Reader, rows, e.Rows)
		}
	}
	return nil
}

// sameNumbers compares the values column by column, allowing for rounding.
func sameNumbers(row bayesianbandits.Row, python []float64) bool {
	return slices.EqualFunc(row.Values, python, func(a, b float64) bool { return math.Abs(a-b) < 1e-9 })
}

// end check

func readExamples(path string) ([]example, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var examples []example
	if err := json.Unmarshal(data, &examples); err != nil {
		return nil, err
	}
	if len(examples) == 0 {
		return nil, fmt.Errorf("no examples in %s", path)
	}
	return examples, nil
}

// start choose

var errTooFew = errors.New("too few articles left")

// choose returns count articles, best first, and the probability of showing
// each article in the position it occupies.
func choose(a *agent, r reader, count int) (shown []string, chances []float64, err error) {
	names := a.Tokens()
	// Setting the reward to -Inf puts an article last. What if we ask
	// for two articles and the reader has only one left to read?
	left := 0
	for _, name := range names {
		if !slices.Contains(r.Seen, name) {
			left++
		}
	}
	if count > left {
		return nil, nil, fmt.Errorf("%w: %d, need %d", errTooFew, left, count)
	}
	slates, probabilities, err := a.PullTopKWithProbabilities([]reader{r}, count)
	if err != nil {
		return nil, nil, err
	}
	// We passed in just one reader, so slates[0] contains all our
	// recommendations. The columns of probabilities[0] follow the order
	// of names, which can differ from the order in slates[0].
	for place, name := range slates[0] {
		chances = append(chances, probabilities[0][place][slices.Index(names, name)])
	}
	return slates[0], chances, nil
}

// end choose

// start handlers

// pick handles POST /pick and returns two recommendations and a request ID
// for the reader in the request body.
func pick(w http.ResponseWriter, req *http.Request) {
	var r reader
	if !decode(w, req, &r) {
		return
	}
	// Load the pointer once so we pull the arms and look up their
	// probabilities using the same agent, even if we reload mid-request.
	shown, chances, err := choose(current.Load(), r, 2)
	if errors.Is(err, errTooFew) {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	if err != nil {
		slog.Error("pick", "error", err)
		http.Error(w, "could not choose", http.StatusInternalServerError)
		return
	}
	id := fmt.Sprintf("%016x", rand.Uint64())
	slog.Info("shown", "id", id, "reader", r, "articles", shown, "chances", chances)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"id": id, "articles": shown})
}

// click handles POST /click. When a reader clicks, the page sends us the
// article and the ID returned by /pick so we can match the click to the
// impression in learn.py.
func click(w http.ResponseWriter, req *http.Request) {
	var c struct{ ID, Article string }
	if !decode(w, req, &c) {
		return
	}
	slog.Info("clicked", "id", c.ID, "article", c.Article)
	w.WriteHeader(http.StatusNoContent)
}

// end handlers

// decode reads the JSON request body into v, responding with HTTP 400 and
// returning false if it can't decode the request.
func decode(w http.ResponseWriter, req *http.Request, v any) bool {
	err := json.NewDecoder(http.MaxBytesReader(w, req.Body, 1<<16)).Decode(v)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
	}
	return err == nil
}

func main() {
	slog.SetDefault(slog.New(slog.NewJSONHandler(os.Stdout, nil)))
	if err := load(); err != nil {
		log.Fatal(err)
	}
	go func() {
		for range time.Tick(time.Hour) {
			if err := load(); err != nil {
				slog.Error("kept the old agent", "error", err)
			}
		}
	}()
	http.HandleFunc("POST /pick", pick)
	http.HandleFunc("POST /click", click)
	server := http.Server{Addr: ":8080", ReadHeaderTimeout: 5 * time.Second}
	log.Fatal(server.ListenAndServe())
}
