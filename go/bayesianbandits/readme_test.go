package bayesianbandits_test

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestReadme runs the README's Go program with the file its quickstart ends with, and
// compares what it prints. tests/test_go_docs.py does the Python half.
func TestReadme(t *testing.T) {
	text, err := os.ReadFile("README.md")
	if err != nil {
		t.Fatal(err)
	}
	_, program, found := strings.Cut(string(text), "```go\npackage main\n")
	program, _, _ = strings.Cut(program, "```\n")
	// the last output that it shows, from its first line on
	const first = "chance to be shown"
	start := strings.LastIndex(string(text), first)
	if !found || start < 0 {
		t.Fatal("no quickstart in the README")
	}
	want, _, _ := strings.Cut(string(text)[start:], "```\n")
	model, err := os.ReadFile("testdata/ads.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	here, err := filepath.Abs(".")
	if err != nil {
		t.Fatal(err)
	}
	const module = "github.com/bayesianbandits/bayesianbandits/go/bayesianbandits"
	folder := t.TempDir()
	for name, content := range map[string]string{
		"main.go":         "package main\n" + program,
		"ads.safetensors": string(model),
		"go.mod":          fmt.Sprintf("module ads\n\ngo 1.22\n\nrequire %s v0.0.0\n\nreplace %s => %q\n", module, module, here),
	} {
		if err := os.WriteFile(filepath.Join(folder, name), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	run := exec.Command("go", "run", ".")
	run.Dir = folder
	out, err := run.CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	number := regexp.MustCompile(`0\.\d\d`)
	pick := regexp.MustCompile(`show (adventure|discount)`) // changes with every run
	words := func(s string) string { return pick.ReplaceAllString(number.ReplaceAllString(s, "#"), "show") }
	if words(string(out)) != words(want) {
		t.Fatalf("got\n%s\nwant\n%s", out, want)
	}
	wanted := number.FindAllString(want, -1)
	for i, text := range number.FindAllString(string(out), -1) {
		got, _ := strconv.ParseFloat(text, 64)
		if want, _ := strconv.ParseFloat(wanted[i], 64); math.Abs(got-want) > 0.025 {
			t.Errorf("got %v, want about %v", got, want)
		}
	}
}
