package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func post(handler http.HandlerFunc, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	handler(w, httptest.NewRequest("POST", "/", strings.NewReader(body)))
	return w
}

func TestPick(t *testing.T) {
	if err := load(); err != nil {
		t.Fatal(err)
	}
	for range 100 {
		w := post(pick, `{"phone": true, "seen": ["travel"]}`)
		var got struct {
			ID       string
			Articles []string
		}
		if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil || w.Code != 200 {
			t.Fatal(w.Code, w.Body, err)
		}
		if len(got.Articles) != 2 || got.Articles[0] == got.Articles[1] || slices.Contains(got.Articles, "travel") || got.ID == "" {
			t.Fatal(w.Body)
		}
	}
	for body, want := range map[string]int{
		`{"seen": ["travel", "recipes", "football"]}`: http.StatusConflict,
		`x`: http.StatusBadRequest,
	} {
		if w := post(pick, body); w.Code != want {
			t.Errorf("%s gives %d, want %d", body, w.Code, want)
		}
	}
	if w := post(click, `{"id": "1", "article": "travel"}`); w.Code != http.StatusNoContent {
		t.Error(w.Code, w.Body)
	}
}

func TestChances(t *testing.T) {
	if err := load(); err != nil {
		t.Fatal(err)
	}
	shown, chances, err := choose(current.Load(), reader{Seen: []string{"travel", "recipes"}}, 2)
	if err != nil {
		t.Fatal(err)
	}
	// two articles for two places: the second place goes to whichever lost the first
	if len(shown) != 2 || len(chances) != 2 || chances[0] != chances[1] || chances[0] <= 0 {
		t.Error(shown, chances)
	}
	if _, _, err := choose(current.Load(), reader{Seen: []string{"travel"}}, 4); !errors.Is(err, errTooFew) {
		t.Error(err)
	}
}

func TestCheckFeatures(t *testing.T) {
	good, err := os.ReadFile("examples.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"[]", "x", strings.Replace(string(good), "1.2", "1.3", 1), strings.Replace(string(good), "travel", "weather", 1)} {
		path := filepath.Join(t.TempDir(), "examples.json")
		if err := os.WriteFile(path, []byte(bad), 0o600); err != nil {
			t.Fatal(err)
		}
		if checkFeatures(path) == nil {
			t.Errorf("accepted %.80s", bad)
		}
	}
}
