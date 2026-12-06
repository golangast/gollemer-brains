package seq2seq

import (
	"fmt"
)

// LayersConfig selects the active layers and fixes the derivation
// constants. It is stored in the layers gob so a loaded model
// knows exactly which layers it was trained with. All fields are
// scalars: the trainer compares configs with != on resume.
type LayersConfig struct {
	Char   bool
	Class  bool
	Frame  bool
	Copy   bool
	Turn   bool
	Memory bool

	// Frame variants (training arms): FrameTopOnly trains the top
	// code with no act/tone slots; FrameSlotsOnly trains the slots
	// with no top code (their heads then read the encoder state
	// alone). Both false = the full hybrid frame.
	FrameTopOnly   bool
	FrameSlotsOnly bool

	// FrameSoft is the soft frame variant: the top code
	// conditions the decoder as the head's softmax-weighted
	// blend of code embeddings — the prefix step and the slot
	// heads' top conditioning both read the distribution, never
	// an argmax row — and the word/slot losses backpropagate
	// through the blend into the head. Requires the top code;
	// with it off, every frame path is the argmax behavior.
	FrameSoft bool

	NumClasses  int // word-class count (class 0 = specials)
	NumAct      int // act slot values (intent derivation classes)
	NumTone     int // tone slot values
	NumTopCodes int // top-code clusters
	CharBuckets int // char-trigram hash buckets
	CharDim     int // char embedding width (= encoder embedding dim)
	EmbedDim    int
	HiddenDim   int
	TopWeight   float32 // aux loss weights: top heaviest,
	ActWeight   float32 // slots lighter
	ToneWeight  float32
}

// DefaultLayersConfig returns the standard layer constants.
func DefaultLayersConfig() LayersConfig {
	return LayersConfig{
		NumClasses:  48,
		NumAct:      7,
		NumTone:     4,
		NumTopCodes: 16,
		CharBuckets: 1024,
		CharDim:     128, // = EmbedDim: char vectors add into token embeddings
		EmbedDim:    128,
		HiddenDim:   256,
		TopWeight:   0.5,
		ActWeight:   0.2,
		ToneWeight:  0.2,
	}
}

// HasTop reports whether this configuration trains the frame's
// top code (full frame or the top-only arm).
func (c LayersConfig) HasTop() bool { return c.Frame && !c.FrameSlotsOnly }

// HasSlots reports whether this configuration trains the frame's
// act/tone slots (full frame or the slots-only arm).
func (c LayersConfig) HasSlots() bool { return c.Frame && !c.FrameTopOnly }

// On returns the layer switch by name ("char", "class", ...).
// The old names "intent", "tone", and "concept" are gone: the
// frame absorbed them.
func (c LayersConfig) On(name string) bool {
	switch name {
	case "char":
		return c.Char
	case "class":
		return c.Class
	case "frame":
		return c.Frame
	case "copy":
		return c.Copy
	case "turn":
		return c.Turn
	case "memory":
		return c.Memory
	}
	return false
}

// Set switches one layer by name; unknown names are an error. The
// frame variants are selected with "frame-top" / "frame-slots";
// the soft frame with "frame-soft".
func (c *LayersConfig) Set(name string, on bool) error {
	switch name {
	case "char":
		c.Char = on
	case "class":
		c.Class = on
	case "frame":
		c.Frame = on
	case "frame-top":
		c.Frame, c.FrameTopOnly = on, on
	case "frame-slots":
		c.Frame, c.FrameSlotsOnly = on, on
	case "frame-soft":
		c.Frame, c.FrameSoft = on, on
	case "copy":
		c.Copy = on
	case "turn":
		c.Turn = on
	case "memory":
		c.Memory = on
	default:
		return fmt.Errorf("unknown layer %q", name)
	}
	return nil
}
