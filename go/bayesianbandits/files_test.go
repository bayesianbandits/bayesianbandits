package bayesianbandits

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// An openFile is a model file taken apart, to damage and put back together.
type openFile struct {
	metadata map[string]string
	tensors  map[string]tensor
	data     []byte
}

func takeApart(t *testing.T, file string) *openFile {
	text, err := os.ReadFile(modelPath(file))
	if err != nil {
		t.Fatal(err)
	}
	f, err := openTensors(bytes.NewReader(text), int64(len(text)))
	if err != nil {
		t.Fatal(err)
	}
	return &openFile{f.metadata, f.tensors, text[8+binary.LittleEndian.Uint64(text):]}
}

func (f *openFile) replace(t *testing.T, part, old, new string) {
	if strings.Count(f.metadata[part], old) != 1 {
		t.Fatalf("%q is not once in %s", old, f.metadata[part])
	}
	f.metadata[part] = strings.Replace(f.metadata[part], old, new, 1)
}

func (f *openFile) setFloat(name string, i int, x float64) {
	binary.LittleEndian.PutUint64(f.data[f.tensors[name].Span[0]+int64(8*i):], math.Float64bits(x))
}

func (f *openFile) setInteger(name string, i int, x int32) {
	binary.LittleEndian.PutUint32(f.data[f.tensors[name].Span[0]+int64(4*i):], uint32(x))
}

func (f *openFile) change(name string, change func(*tensor)) {
	t := f.tensors[name]
	change(&t)
	f.tensors[name] = t
}

func (f *openFile) bytes(t *testing.T) []byte {
	header := map[string]any{"__metadata__": f.metadata}
	for name, tensor := range f.tensors {
		header[name] = tensor
	}
	text, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(text)))
	return append(append(out, text...), f.data...)
}

func TestDamagedFilesAreRefused(t *testing.T) {
	const values, rows, ends = "serving.factor.data", "serving.factor.indices", "serving.factor.indptr"
	for name, c := range map[string]struct {
		file   string
		damage func(t *testing.T, f *openFile)
		says   string
	}{
		"not ours":          {"nig", func(t *testing.T, f *openFile) { f.metadata["format"] = "pt" }, "not written by save_state"},
		"later file":        {"nig", func(t *testing.T, f *openFile) { f.metadata["version"] = "2" }, "file version"},
		"state only":        {"nig", func(t *testing.T, f *openFile) { delete(f.metadata, "serving") }, "save it again"},
		"later data":        {"nig", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"v": 1`, `"v": 2`) }, "version 2"},
		"later family":      {"nig", func(t *testing.T, f *openFile) { f.replace(t, "state", `"gaussian"`, `"beta"`) }, "does not know"},
		"agent":             {"nig", func(t *testing.T, f *openFile) { f.metadata["state"] = `{"v": 1, "arms": []}` }, "holds an agent"},
		"own draws":         {"clipped", func(t *testing.T, f *openFile) {}, "a way of its own"},
		"unknown link":      {"log", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"log"`, `"probit"`) }, "probit"},
		"negative width":    {"nig", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"width": 12`, `"width": -12`) }, "width"},
		"narrow":            {"nig", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"width": 12`, `"width": 6`) }, "out of range"},
		"no other features": {"nig", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"rest": {`, `"rest": null, "was": {`) }, "no distribution"},
		"flat prior":        {"normal-unfitted", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"precision": 2.0`, `"precision": 0.0`) }, "not positive"},
		"negative noise":    {"nig-unfitted", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"a": 3.0`, `"a": -3.0`) }, "not positive"},
		"missing tensor":    {"nig", func(t *testing.T, f *openFile) { delete(f.tensors, rows) }, "missing"},
		"wrong type":        {"nig", func(t *testing.T, f *openFile) { f.change(rows, func(t *tensor) { t.Type = "F64" }) }, "is F64"},
		"wrong shape":       {"nig", func(t *testing.T, f *openFile) { f.change(values, func(t *tensor) { t.Shape[0]++ }) }, "not shape"},
		"enormous shape":    {"nig", func(t *testing.T, f *openFile) { f.change(values, func(t *tensor) { t.Shape[0] = math.MaxInt64 }) }, "not shape"},
		"negative shape":    {"nig", func(t *testing.T, f *openFile) { f.change(values, func(t *tensor) { t.Shape[0] *= -1 }) }, "not shape"},
		"wrong dimensions": {"dirichlet", func(t *testing.T, f *openFile) {
			f.change("state.posterior.alpha", func(t *tensor) { t.Shape = []int64{15} })
		}, "of shape"},
		"backward tensor": {"nig", func(t *testing.T, f *openFile) {
			f.change(values, func(t *tensor) { t.Span[0], t.Span[1] = t.Span[1], t.Span[0] })
		}, "cut off"},
		"NaN":              {"nig", func(t *testing.T, f *openFile) { f.setFloat(values, 1, math.NaN()) }, "NaN"},
		"infinite mean":    {"nig", func(t *testing.T, f *openFile) { f.setFloat("serving.mean", 0, math.Inf(1)) }, "Inf"},
		"zero diagonal":    {"nig", func(t *testing.T, f *openFile) { f.setFloat(values, 0, 0) }, "diagonal"},
		"row repeated":     {"nig", func(t *testing.T, f *openFile) { f.setInteger(rows, 1, 0) }, "has row 0 after 0"},
		"row past the end": {"nig", func(t *testing.T, f *openFile) { f.setInteger(rows, 1, 7) }, "has row 7"},
		"no diagonal":      {"nig", func(t *testing.T, f *openFile) { f.setInteger(rows, 0, 1) }, "has row 1 after -1"},
		"late start":       {"nig", func(t *testing.T, f *openFile) { f.setInteger(ends, 0, 1) }, "fit together"},
		"empty column":     {"nig", func(t *testing.T, f *openFile) { f.setInteger(ends, 1, 0) }, "column 0"},
		"endless column":   {"nig", func(t *testing.T, f *openFile) { f.setInteger(ends, 1, math.MaxInt32) }, "column 0"},
		"repeated feature": {"normal-cancelled", func(t *testing.T, f *openFile) { f.setInteger("serving.features", 0, 1) }, "repeated"},
		"feature short":    {"nig", func(t *testing.T, f *openFile) { f.replace(t, "serving", `"serving.features"`, `"`+rows+`"`) }, "features"},
		"negative feature": {"normal-cancelled", func(t *testing.T, f *openFile) { f.setInteger("serving.features", 0, -1) }, "out of range"},
		"zero shape":       {"gamma", func(t *testing.T, f *openFile) { f.setFloat("state.posterior.alpha", 1, 0) }, "not positive"},
		"later posterior":  {"gamma", func(t *testing.T, f *openFile) { f.replace(t, "state", `"posterior": {"v": 1`, `"posterior": {"v": 2`) }, "version"},
		"later classes":    {"dirichlet", func(t *testing.T, f *openFile) { f.replace(t, "state", `"posterior": {"v": 1`, `"posterior": {"v": 2`) }, "version"},
		"later prior":      {"dirichlet", func(t *testing.T, f *openFile) { f.replace(t, "state", `"prior": {"v": 1`, `"prior": {"v": 2`) }, "version"},
		"later gamma":      {"gamma", func(t *testing.T, f *openFile) { f.replace(t, "state", `"prior": {"v": 1`, `"prior": {"v": 2`) }, "version"},
		"group repeated":   {"gamma", func(t *testing.T, f *openFile) { f.replace(t, "state", `2.5`, `1`) }, "repeated"},
		"group too large":  {"gamma", func(t *testing.T, f *openFile) { f.replace(t, "state", `2.5`, `9007199254740993`) }, "too large"},
		"group of text":    {"gamma", func(t *testing.T, f *openFile) { f.replace(t, "state", `2.5`, `"2.5"`) }, "gamma model: group"},
		"group of true":    {"gamma", func(t *testing.T, f *openFile) { f.replace(t, "state", `2.5`, `true`) }, "repeated"},
		"group missing":    {"gamma", func(t *testing.T, f *openFile) { f.replace(t, "state", `, 2.5`, ``) }, "groups"},
		"class missing":    {"dirichlet", func(t *testing.T, f *openFile) { f.replace(t, "state", `[2, 0, 1]`, `[2, 0]`) }, "classes"},
		"class too large":  {"dirichlet", func(t *testing.T, f *openFile) { f.replace(t, "state", `[2, 0, 1]`, `[2, 0, 9007199254740993]`) }, "rounded"},
		"class of a list":  {"dirichlet", func(t *testing.T, f *openFile) { f.replace(t, "state", `[2, 0, 1]`, `[2, 0, [1]]`) }, "class [1]"},
	} {
		t.Run(name, func(t *testing.T) {
			f := takeApart(t, c.file+".safetensors")
			c.damage(t, f)
			text := f.bytes(t)
			_, err := ReadLearner(bytes.NewReader(text), int64(len(text)))
			if err == nil || !strings.Contains(err.Error(), c.says) {
				t.Errorf("error %v, want one about %q", err, c.says)
			}
		})
	}
	if _, err := LoadLearner(filepath.Join(t.TempDir(), "none")); !os.IsNotExist(err) {
		t.Errorf("no file: error %v", err)
	}
}

func TestLabelsAreRead(t *testing.T) {
	load := func(file, old, new string) *Learner {
		f := takeApart(t, file)
		f.replace(t, "state", old, new)
		text := f.bytes(t)
		learner, err := ReadLearner(bytes.NewReader(text), int64(len(text)))
		if err != nil {
			t.Fatal(err)
		}
		return learner
	}
	want := []any{"a", true, 9007199254740992.}
	if got := load("dirichlet.safetensors", `[2, 0, 1]`, `["a", true, 9007199254740992]`).Classes(); !reflect.DeepEqual(got, want) {
		t.Errorf("classes %v, want %v", got, want)
	}
	groups := load("gamma.safetensors", `0.0, 1.0, 2.5]`, `false, true, 2.5]`).model.(*gammaModel).groups
	if before := load("gamma.safetensors", "0.0, 1.0", "0, 1").model.(*gammaModel).groups; !reflect.DeepEqual(groups, before) {
		t.Errorf("groups %v, want %v", groups, before)
	}
}

func TestLongTensors(t *testing.T) {
	const n = 20_001 // more than two buffers full
	f := &openFile{map[string]string{}, map[string]tensor{}, nil}
	add := func(name, kind string, append func(data []byte, i int) []byte) {
		start := int64(len(f.data))
		for i := range n {
			f.data = append(f.data, i)
		}
		f.tensors[name] = tensor{kind, []int64{n}, [2]int64{start, int64(len(f.data))}}
	}
	order := binary.LittleEndian
	add("floats", "F64", func(b []byte, i int) []byte { return order.AppendUint64(b, math.Float64bits(float64(i)/7)) })
	add("short", "I32", func(b []byte, i int) []byte { return order.AppendUint32(b, uint32(-i)) })
	add("long", "I64", func(b []byte, i int) []byte { return order.AppendUint64(b, uint64(int64(-i)<<33)) })
	text := f.bytes(t)
	file, err := openTensors(bytes.NewReader(text), int64(len(text)))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"floats", "short", "long"} {
		x, err := file.open(reference{name}, 1, name != "floats")
		if err != nil {
			t.Fatal(err)
		}
		for i := range n {
			got, want := 0.0, float64(-i)
			switch name {
			case "floats":
				got, want = x.float(), float64(i)/7
			case "long":
				got, want = float64(x.integer()), want*(1<<33)
			default:
				got = float64(x.integer())
			}
			if got != want || x.err != nil {
				t.Fatalf("%s: number %d is %v, want %v, error %v", name, i, got, want, x.err)
			}
		}
	}
}

func TestCutOffFilesAreRefused(t *testing.T) {
	for _, file := range []string{"nig", "dirichlet"} {
		text, err := os.ReadFile(modelPath(file + ".safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		for n := range text {
			if _, err := ReadLearner(bytes.NewReader(text[:n]), int64(n)); err == nil {
				t.Fatalf("loaded the first %d of %d bytes", n, len(text))
			}
			// the file shrank after its size was read
			if _, err := ReadLearner(bytes.NewReader(text[:n]), int64(len(text))); err == nil && n < len(text)/2 {
				t.Fatalf("loaded the first %d of %d bytes, expecting all", n, len(text))
			}
		}
	}
}

// failing is a file with one byte that the disk cannot read.
type failing struct {
	*bytes.Reader
	bad int64
}

var errDisk = errors.New("the disk failed")

func (f failing) ReadAt(p []byte, off int64) (int, error) {
	if off <= f.bad && f.bad < off+int64(len(p)) {
		return 0, errDisk
	}
	return f.Reader.ReadAt(p, off)
}

func TestDamagedDisksAreReported(t *testing.T) {
	for _, file := range []string{"nig", "normal-fill", "dirichlet"} {
		text, err := os.ReadFile(modelPath(file + ".safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		for n := 0; n < len(text); n += 5 { // less than one number
			_, err := ReadLearner(failing{bytes.NewReader(text), int64(n)}, int64(len(text)))
			if err != nil && !errors.Is(err, errDisk) {
				t.Fatalf("%s fails at %d: %v", file, n, err)
			}
		}
	}
}

// TestReadIsLoad reads every model from memory, and compares what it draws or
// picks, or its error, with that of the file.
func TestReadIsLoad(t *testing.T) {
	files, err := filepath.Glob(modelPath("*.safetensors"))
	if err != nil || len(files) == 0 {
		t.Fatal("no models found", err)
	}
	policy := ThompsonSampling{5}
	seeded := func() *rand.Rand { return rand.New(rand.NewPCG(1, 1)) }
	row := Row{Features: []int{0}, Values: []float64{1}}
	perArm := func(context Row, arms []any) (rows []Row, _ error) {
		for range arms {
			rows = append(rows, context)
		}
		return rows, nil
	}
	works := map[string]int{}
	for _, path := range files {
		text, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		r, size := bytes.NewReader(text), int64(len(text))
		compare := func(kind string, answer func(fromFile bool) (any, error)) {
			want, loadErr := answer(true)
			got, readErr := answer(false)
			if loadErr == nil && readErr == nil {
				works[kind]++
				if !reflect.DeepEqual(got, want) {
					t.Errorf("%s: %s read from memory gives %v, want %v", path, kind, got, want)
				}
			} else if strings.Replace(fmt.Sprint(loadErr), path+": ", "", 1) != fmt.Sprint(readErr) {
				t.Errorf("%s: %s read from memory has error %v, want %v", path, kind, readErr, loadErr)
			}
		}
		compare("Learner", func(fromFile bool) (any, error) {
			learner, err := ReadLearner(r, size)
			if fromFile {
				learner, err = LoadLearner(path)
			}
			if err != nil {
				return nil, err
			}
			draws, err := learner.WithRand(seeded()).Sample([]Row{row}, 3)
			return fmt.Sprint(draws), err
		})
		compare("Agent", func(fromFile bool) (any, error) {
			agent, err := ReadAgent[any](r, size, policy)
			if fromFile {
				agent, err = LoadAgent[any](path, policy)
			}
			if err != nil {
				return nil, err
			}
			_, chances, err := agent.WithRand(seeded()).PullWithProbabilities()
			return fmt.Sprint(chances), err
		})
		compare("ContextualAgent", func(fromFile bool) (any, error) {
			agent, err := ReadContextualAgent[any](r, size, policy)
			if fromFile {
				agent, err = LoadContextualAgent[any](path, policy)
			}
			if err != nil {
				return nil, err
			}
			_, chances, err := agent.WithRand(seeded()).PullWithProbabilities([]Row{row})
			return fmt.Sprint(chances), err
		})
		compare("LipschitzContextualAgent", func(fromFile bool) (any, error) {
			agent, err := ReadLipschitzContextualAgent(r, size, policy, perArm)
			if fromFile {
				agent, err = LoadLipschitzContextualAgent(path, policy, perArm)
			}
			if err != nil {
				return nil, err
			}
			_, chances, err := agent.WithRand(seeded()).PullWithProbabilities([]Row{row})
			return fmt.Sprint(chances), err
		})
	}
	if len(works) != 4 {
		t.Errorf("only these could draw or pull: %v", works)
	}
}

// FuzzRead looks for a file that crashes the reader, the draws or a pull.
func FuzzRead(f *testing.F) {
	files, err := filepath.Glob(modelPath("*.safetensors"))
	if err != nil || len(files) == 0 {
		f.Fatal("no models found", err)
	}
	for _, file := range files {
		text, err := os.ReadFile(file)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(text)
	}
	policy := ThompsonSampling{3}
	f.Fuzz(func(t *testing.T, text []byte) {
		r, size := bytes.NewReader(text), int64(len(text))
		rng := rand.New(rand.NewPCG(1, 1))
		row := Row{[]int{0, 1, 0}, []float64{1, 2, 1}}
		if learner, err := ReadLearner(r, size); err == nil {
			for _, rows := range [][]Row{{row}, {row, row, row, row}, {{nil, []float64{1}}}} {
				learner.WithRand(rng).Sample(rows, 1)
				learner.WithRand(rng).Sample(rows, 5)
			}
			return
		}
		// a pull can fail, but not crash
		if agent, err := ReadAgent[any](r, size, policy); err == nil {
			agent.WithRand(rng).PullTopKWithProbabilities(2)
		}
		if agent, err := ReadContextualAgent[any](r, size, policy); err == nil {
			agent.WithRand(rng).PullTopKWithProbabilities([]Row{row, row}, 2)
		}
		if agent, err := ReadLipschitzContextualAgent(r, size, policy, func(context Row, arms []any) (rows []Row, _ error) {
			for range arms {
				rows = append(rows, context)
			}
			return rows, nil
		}); err == nil {
			agent.WithRand(rng).PullTopKWithProbabilities([]Row{row, row}, 2)
		}
	})
}
