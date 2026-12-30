package bayesianbandits

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
)

// tensorFile is an open safetensors file: the length of a JSON header, the
// header, then every tensor's bytes. Tensors are read only when asked for, so
// those that drawing does not need never reach memory.
type tensorFile struct {
	metadata map[string]string
	tensors  map[string]tensor
	bytes    io.ReaderAt
}

type tensor struct {
	Type  string   `json:"dtype"`
	Shape []int64  `json:"shape"`
	Span  [2]int64 `json:"data_offsets"`
}

// maxHeader is the longest header the safetensors library reads.
const maxHeader = 100_000_000

func openTensors(r io.ReaderAt, size int64) (*tensorFile, error) {
	var length [8]byte
	if size < 8 {
		return nil, errors.New("not a safetensors file")
	}
	if _, err := r.ReadAt(length[:], 0); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint64(length[:])
	if n > maxHeader || int64(n) > size-8 {
		return nil, errors.New("not a safetensors file")
	}
	text := make([]byte, n)
	if _, err := io.ReadFull(io.NewSectionReader(r, 8, int64(n)), text); err != nil {
		return nil, err
	}
	var header map[string]json.RawMessage
	if err := json.Unmarshal(text, &header); err != nil {
		return nil, fmt.Errorf("not a safetensors file: %w", err)
	}
	start := 8 + int64(n)
	f := &tensorFile{tensors: make(map[string]tensor), bytes: io.NewSectionReader(r, start, size-start)}
	for name, text := range header {
		if name == "__metadata__" {
			if err := json.Unmarshal(text, &f.metadata); err != nil {
				return nil, fmt.Errorf("metadata: %w", err)
			}
			continue
		}
		var t tensor
		if err := json.Unmarshal(text, &t); err != nil {
			return nil, fmt.Errorf("tensor %s: %w", name, err)
		}
		if t.Span[0] < 0 || t.Span[0] > t.Span[1] || t.Span[1] > size-start {
			return nil, fmt.Errorf("tensor %s is cut off", name)
		}
		f.tensors[name] = t
	}
	return f, nil
}

// A reference stands for a tensor in the metadata.
type reference struct {
	Name string `json:"$tensor"`
}

// numbers reads one tensor from front to back, through a small buffer.
type numbers struct {
	name  string
	shape []int64
	left  int // numbers not read yet
	width int // bytes in each
	from  *io.SectionReader
	chunk []byte
	ready []byte // the part of chunk not handed out yet
	err   error
}

// open starts on a tensor of 64-bit floats, or with whole, of integers.
func (f *tensorFile) open(ref reference, dimensions int, whole bool) (*numbers, error) {
	t, ok := f.tensors[ref.Name]
	if !ok {
		return nil, fmt.Errorf("tensor %q is missing", ref.Name)
	}
	width := map[string]int{"F64": 8}[t.Type]
	if whole {
		width = map[string]int{"I32": 4, "I64": 8}[t.Type]
	}
	if width == 0 || len(t.Shape) != dimensions {
		return nil, fmt.Errorf("tensor %s is %s of shape %v", ref.Name, t.Type, t.Shape)
	}
	size := t.Span[1] - t.Span[0]
	count := int64(1)
	for _, n := range t.Shape {
		if n < 0 || n > 0 && count > size/n {
			return nil, fmt.Errorf("tensor %s holds %d bytes, not shape %v", ref.Name, size, t.Shape)
		}
		count *= n
	}
	if count*int64(width) != size {
		return nil, fmt.Errorf("tensor %s holds %d bytes, not shape %v", ref.Name, size, t.Shape)
	}
	return &numbers{
		name:  ref.Name,
		shape: t.Shape,
		left:  int(count),
		width: width,
		from:  io.NewSectionReader(f.bytes, t.Span[0], size),
	}, nil
}

// next is the next number's bytes. After a failed read it is zeros, and err
// says why.
func (x *numbers) next() []byte {
	if len(x.ready) == 0 {
		if x.chunk == nil {
			x.chunk = make([]byte, min(x.left*x.width, 1<<16))
		}
		x.ready = x.chunk[:min(len(x.chunk), x.left*x.width)]
		if x.err == nil {
			_, x.err = io.ReadFull(x.from, x.ready)
		}
		if x.err != nil {
			clear(x.ready)
		}
	}
	b := x.ready[:x.width]
	x.ready = x.ready[x.width:]
	x.left--
	return b
}

func (x *numbers) float() float64 {
	return math.Float64frombits(binary.LittleEndian.Uint64(x.next()))
}

func (x *numbers) integer() int {
	b := x.next()
	if x.width == 4 {
		return int(int32(binary.LittleEndian.Uint32(b)))
	}
	v := int64(binary.LittleEndian.Uint64(b))
	if int64(int(v)) != v && x.err == nil { // on a 32-bit machine
		x.err = fmt.Errorf("%d is too large for an int", v)
	}
	return int(v)
}

// floats reads a whole tensor of finite numbers.
func (f *tensorFile) floats(ref reference, dimensions int) ([]float64, []int64, error) {
	x, err := f.open(ref, dimensions, false)
	if err != nil {
		return nil, nil, err
	}
	out := make([]float64, x.left)
	for i := range out {
		out[i] = x.float()
		if math.IsNaN(out[i]) || math.IsInf(out[i], 0) {
			return nil, nil, fmt.Errorf("tensor %s holds %v", x.name, out[i])
		}
	}
	if x.err != nil {
		return nil, nil, fmt.Errorf("tensor %s: %w", x.name, x.err)
	}
	return out, x.shape, nil
}
