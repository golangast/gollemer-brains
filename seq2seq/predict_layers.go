package seq2seq

// Greedy inference for LayersModel, mirroring the production
// PredictWithTrace walk (same anti-degeneration bans) with the
// layers' inference halves. The frame is predicted first — top
// code from the encoder state, act/tone slots from the state
// plus the top code's seed row — then checked by the
// deterministic repair loop and repaired (bounded re-picks of
// the lowest-confidence offending slot) before the decoder
// renders under it: top code as the one-step prefix, slots in
// the seed, copy mixing per step. On a soft-frame model, the
// prefix and the slot conditioning consume the head's
// distribution as a blend of code rows; the nominal frame
// (argmax + slots) is still what the checks judge, and a repair
// re-pick of the top collapses the distribution to the re-picked
// code.
//
// The switches on LayersPredictOptions are diagnostics on a
// trained model, never ablation verdicts: Disable forces
// trained layers off at inference, NoRepair disables the loop
// (the loop's own ablation), ShuffleTop permutes the predicted
// top code, FrameTopOff/FrameSlotsOff drop one frame half at
// inference. Ablation arms are separate training runs.

import (
	"github.com/golangast/gollemer-brains/tensor"
)

// MaxRepairPicks bounds the repair loop: at most this many slot
// re-picks across the pre-render checks and the round-trip
// check; a frame still inconsistent after the bound is used
// as-is and reported (Residual).
const MaxRepairPicks = 3

// LayersPredictOptions carries the per-call layer state.
type LayersPredictOptions struct {
	Disable       map[string]bool // layers forced off at inference
	NoRepair      bool            // disable the re-correction loop
	ShuffleTop    bool            // permute the predicted top code c -> (c+1) mod K; the shuffled top is held fixed under repair
	FrameTopOff   bool            // diagnostic: drop the top code at inference (slots behave as the slots-only arm)
	FrameSlotsOff bool            // diagnostic: drop the act/tone slots at inference (top-only behavior)
	ForceFrame    *ForcedFrame    // tests/diagnostics: use this frame instead of predicting one
	PrevReplyIDs  []int           // previous reply tokens (turn layer); nil = no previous turn
	MaxLen        int             // 0 = 60 (the house scorers' cap)

	// Soft-frame diagnostics (meaningful only on a model trained
	// with frame-soft — on a hard model both are no-ops, as there
	// is no distribution to reshape).
	ShuffleTopDist bool // rotate the effective top distribution by one code (mass of k moves to k+1); held fixed under repair
	ForceArgmax    bool // collapse the effective distribution to one-hot at its argmax (the commitment ablation)
}

// ForcedFrame pins a frame for a prediction call. Probs may be
// supplied so the repair loop re-picks with realistic confidences;
// nil probs are treated as uniform.
type ForcedFrame struct {
	Top, Act, Tone                int
	TopProbs, ActProbs, ToneProbs []float32
}

// LayersPrediction is one layers-model reply plus its diagnostics.
type LayersPrediction struct {
	Text       string
	TokenIDs   []int
	Top        int       // top code actually fed to the decoder (-1 when none)
	TopDist    []float32 // effective top distribution fed to the decoder (soft-frame models only; nil otherwise)
	Act        int       // act slot actually fed (-1 when none)
	Tone       int       // tone slot actually fed (-1 when none)
	ReplyTop   int       // top code derived from the rendered reply (-1 when none)
	TopicWords []string  // the frame's topic slot: the input's content words, carried by construction
	Repairs    []string  // re-correction log (empty when the loop fired nothing)
	Residual   bool      // frame still inconsistent after the repair bound
}

// layerOn reports whether a layer is both trained into the model
// and not disabled for this call.
func (m *LayersModel) layerOn(name string, opts LayersPredictOptions) bool {
	if opts.Disable != nil && opts.Disable[name] {
		return false
	}
	return m.Config.On(name)
}

// frameParts reports which frame halves are live for this call:
// the top code and the act/tone slots, honoring the model's
// trained variant and the inference diagnostics.
func (m *LayersModel) frameParts(opts LayersPredictOptions) (top, slots bool) {
	if !m.layerOn("frame", opts) {
		return false, false
	}
	top = m.Config.HasTop() && !opts.FrameTopOff
	slots = m.Config.HasSlots() && !opts.FrameSlotsOff
	return top, slots
}

// PredictLayers generates one reply for the given input ids and
// their surface forms (aligned; surfaces drive the char layer,
// the frame's topic slot, and the tone check's lexicon re-read).
func (m *LayersModel) PredictLayers(inputIDs []int, surfaces []string, opts LayersPredictOptions) (LayersPrediction, error) {
	cfg := m.Config
	base := m.Base
	hidden := cfg.HiddenDim
	embDim := cfg.EmbedDim
	maxLen := opts.MaxLen
	if maxLen <= 0 {
		maxLen = 60
	}
	out := LayersPrediction{Top: -1, Act: -1, Tone: -1, ReplyTop: -1}
	if len(inputIDs) == 0 {
		return out, nil
	}

	// ---- Encoder (3D values pass, as in training).
	B, T := 1, len(inputIDs)
	tokRows := make([]float32, T*embDim)
	for t, id := range inputIDs {
		off := id * embDim
		copy(tokRows[t*embDim:(t+1)*embDim], base.Encoder.Embedding.Weight.Data[off:off+embDim])
	}
	comb := m.combineRows(tokRows, [][]int{inputIDs}, [][]string{surfaces}, B, T)
	encEmb := tensor.NewTensor([]int{B, T, embDim}, comb, false)
	h0 := tensor.NewTensor([]int{B, hidden}, make([]float32, hidden), false)
	c0 := tensor.NewTensor([]int{B, hidden}, make([]float32, hidden), false)
	encOut, encCell, err := base.Encoder.LSTM.Forward(encEmb, h0, c0)
	if err != nil {
		return out, err
	}
	encFinal := make([]float32, hidden)
	copy(encFinal, encOut.Data[(T-1)*hidden:T*hidden])

	// ---- Frame: predict, check, repair.
	hasTop, hasSlots := m.frameParts(opts)
	frame := FrameState{Top: -1, Act: -1, Tone: -1}
	topFixed := false
	if hasTop || hasSlots {
		frame = m.predictFrame(encFinal, hasTop, hasSlots, opts)
		if opts.ShuffleTop && frame.Top >= 0 {
			frame.Top = (frame.Top + 1) % cfg.NumTopCodes
			frame.TopConf = frame.topProbs[frame.Top]
			topFixed = true // the sabotage is the measurement; repair works around it, never undoes it
			// On a soft model the decoder reads the distribution,
			// not the nominal code: the sabotage must reach it, so
			// the distribution collapses to the shuffled code.
			frame.commitDist()
			if hasSlots {
				// Slots were predicted under the true top; re-read
				// them under the shuffled one, as the decoder's
				// conditioning will see it.
				m.refillSlots(&frame, encFinal)
			}
		}
		if opts.ForceArgmax {
			// The commitment ablation: the same weights, the
			// distribution collapsed to its argmax before any
			// repair — the hard frame's conditioning, exactly.
			frame.commitDist()
		}
		if opts.ShuffleTopDist && frame.topDist != nil {
			// The decoration diagnostic for the soft code: rotate
			// the whole distribution by one code and hold it
			// fixed under repair, as ShuffleTop holds its code.
			frame.topDist = rotateTopDist(frame.topDist)
			frame.Top = argmaxF(frame.topDist)
			frame.TopConf = frame.topDist[frame.Top]
			topFixed = true
			if hasSlots {
				m.refillSlots(&frame, encFinal)
			}
		}
	}
	out.TopicWords = ContentWordsOf(surfaces)
	var settled *rendered
	if (hasTop || hasSlots) && !opts.NoRepair {
		repairs, residual, last, rerr := m.repairFrame(&frame, encFinal, surfaces, hasTop, hasSlots, topFixed,
			func(fr FrameState) (rendered, error) {
				ids, text, rerr := m.renderReply(encOut, encCell, encFinal, fr, inputIDs, opts, maxLen)
				if rerr != nil {
					return rendered{}, rerr
				}
				return rendered{ids: ids, text: text}, nil
			})
		if rerr != nil {
			return out, rerr
		}
		out.Repairs = repairs
		out.Residual = residual
		settled = last
	}

	// ---- Final render under the settled frame (reusing the
	// repair loop's own render when the frame settled under it:
	// decoding is deterministic, so the two are the same bytes).
	var ids []int
	var text string
	if settled != nil {
		ids, text = settled.ids, settled.text
	} else {
		var rerr error
		ids, text, rerr = m.renderReply(encOut, encCell, encFinal, frame, inputIDs, opts, maxLen)
		if rerr != nil {
			return out, rerr
		}
	}
	out.TokenIDs, out.Text = ids, text
	out.Top, out.Act, out.Tone = frame.Top, frame.Act, frame.Tone
	if frame.topDist != nil {
		out.TopDist = append([]float32{}, frame.topDist...)
	}
	if rt, ok := m.DeriveReplyTop(ids); ok {
		out.ReplyTop = rt
	}
	return out, nil
}
