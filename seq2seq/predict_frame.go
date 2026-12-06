package seq2seq

import (
	"fmt"
	"math"
)

// FrameState is a filled frame plus the head confidences the
// repair loop compares when choosing the offending slot.
type FrameState struct {
	Top, Act, Tone                int // -1 when the part is absent
	TopConf, ActConf, ToneConf    float32
	topProbs, actProbs, toneProbs []float32
	// topDist is the effective top distribution the decoder
	// consumes (soft-frame models only; nil on hard models,
	// where the decoder reads Top's row directly). It starts as
	// the head's distribution; a repair re-pick of the top
	// collapses it to one-hot at the re-picked code — the
	// deterministic checker may commit where the head may not.
	topDist []float32
}

// rendered is one exploratory render inside the repair loop.
type rendered struct {
	ids  []int
	text string
}

// commitDist collapses the frame's effective distribution to
// one-hot at its current Top (no-op on hard models, whose
// topDist is nil). Used where a hard commitment is the point:
// a repair re-pick (the checker's decision), the ShuffleTop
// sabotage reaching the decoder, and the ForceArgmax ablation.
func (fr *FrameState) commitDist() {
	if fr.topDist == nil || fr.Top < 0 {
		return
	}
	d := make([]float32, len(fr.topDist))
	d[fr.Top] = 1
	fr.topDist = d
}

// rotateTopDist rotates a distribution by one code: the mass of
// code k moves to code (k+1) mod K — the distributional analogue
// of the ShuffleTop permutation c -> (c+1) mod K.
func rotateTopDist(p []float32) []float32 {
	out := make([]float32, len(p))
	for k, v := range p {
		out[(k+1)%len(p)] = v
	}
	return out
}

// predictFrame fills a frame from the heads: top code from the
// encoder state, slots from the state plus the top code's seed
// row (the same conditioning as training). ForceFrame overrides.
func (m *LayersModel) predictFrame(encFinal []float32, hasTop, hasSlots bool, opts LayersPredictOptions) FrameState {
	fr := FrameState{Top: -1, Act: -1, Tone: -1}
	if hasTop {
		fr.topProbs = softmaxF(linearRow(m.TopHead, encFinal))
		fr.Top = argmaxF(fr.topProbs)
		fr.TopConf = fr.topProbs[fr.Top]
		if m.Config.FrameSoft {
			// The decoder will consume the distribution itself;
			// the nominal Top above is for checks and reporting.
			fr.topDist = append([]float32{}, fr.topProbs...)
		}
	}
	if hasSlots {
		m.refillSlots(&fr, encFinal)
	}
	if opts.ForceFrame != nil {
		ff := opts.ForceFrame
		if hasTop && ff.Top >= 0 {
			fr.Top = ff.Top
			if ff.TopProbs != nil {
				fr.topProbs = ff.TopProbs
				fr.TopConf = ff.TopProbs[ff.Top]
			}
			if fr.topDist != nil {
				// A forced frame on a soft model: the forced
				// distribution when one was supplied, else the
				// forced code as a commitment.
				if ff.TopProbs != nil {
					fr.topDist = append([]float32{}, ff.TopProbs...)
				} else {
					fr.commitDist()
				}
			}
		}
		if hasSlots {
			if ff.Act >= 0 {
				fr.Act = ff.Act
				if ff.ActProbs != nil {
					fr.actProbs = ff.ActProbs
					fr.ActConf = ff.ActProbs[ff.Act]
				}
			}
			if ff.Tone >= 0 {
				fr.Tone = ff.Tone
				if ff.ToneProbs != nil {
					fr.toneProbs = ff.ToneProbs
					fr.ToneConf = ff.ToneProbs[ff.Tone]
				}
			}
		}
	}
	return fr
}

// refillSlots (re)predicts the act/tone slots under the frame's
// current top code. On a soft model the conditioning row is the
// blended seed row of the frame's current effective
// distribution — the same form the slot heads trained under.
func (m *LayersModel) refillSlots(fr *FrameState, encFinal []float32) {
	hidden := m.Config.HiddenDim
	input := encFinal
	if fr.topDist != nil && m.TopSeedEmb != nil {
		combined := make([]float32, hidden)
		copy(combined, encFinal)
		for k, p := range fr.topDist {
			if p != 0 {
				m.addEmbRowScaled(combined, m.TopSeedEmb, k, p)
			}
		}
		input = combined
	} else if fr.Top >= 0 && m.TopSeedEmb != nil {
		combined := make([]float32, hidden)
		copy(combined, encFinal)
		m.addEmbRow(combined, m.TopSeedEmb, fr.Top)
		input = combined
	}
	fr.actProbs = softmaxF(linearRow(m.ActHead, input))
	fr.Act = argmaxF(fr.actProbs)
	fr.ActConf = fr.actProbs[fr.Act]
	fr.toneProbs = softmaxF(linearRow(m.ToneHead, input))
	fr.Tone = argmaxF(fr.toneProbs)
	fr.ToneConf = fr.toneProbs[fr.Tone]
}

// frameContext carries the repair loop's fixed inputs.
type frameContext struct {
	surfaces  []string
	hasTop    bool
	hasSlots  bool
	topFixed  bool
	lexTone   int // tone re-read from the input surfaces (-1 = check not applicable)
	triedTop  map[int]bool
	triedAct  map[int]bool
	triedTone map[int]bool
}

// repairFrame runs the repair loop: the pre-render checks, then
// render + round-trip, re-picking the lowest-confidence
// offending slot (others held fixed) at most MaxRepairPicks
// times. Returns the repair log, whether the frame is still
// inconsistent at the bound, and the render made under the
// settled frame when one exists (nil when the bound was hit on
// a pre-render check — the caller then renders with the best
// frame it has). The frame is updated in place.
func (m *LayersModel) repairFrame(fr *FrameState, encFinal []float32, surfaces []string, hasTop, hasSlots, topFixed bool, render func(FrameState) (rendered, error)) ([]string, bool, *rendered, error) {
	ctx := &frameContext{
		surfaces:  surfaces,
		hasTop:    hasTop,
		hasSlots:  hasSlots,
		topFixed:  topFixed,
		lexTone:   -1,
		triedTop:  map[int]bool{},
		triedAct:  map[int]bool{},
		triedTone: map[int]bool{},
	}
	if hasSlots {
		ctx.lexTone = m.ToneLex.ToneOf(surfaces)
	}
	if fr.Top >= 0 {
		ctx.triedTop[fr.Top] = true
	}
	if fr.Act >= 0 {
		ctx.triedAct[fr.Act] = true
	}
	if fr.Tone >= 0 {
		ctx.triedTone[fr.Tone] = true
	}
	var log []string
	picks := 0
	var lastRender *rendered
	for {
		// Pre-render checks (a) act-family, (b) tone-vs-lexicon.
		if offender, why, failed := m.preRenderOffender(fr, ctx); failed {
			if picks >= MaxRepairPicks {
				return log, true, nil, nil
			}
			note, ok := m.repick(fr, encFinal, ctx, offender)
			if !ok {
				return log, true, nil, nil
			}
			picks++
			lastRender = nil
			log = append(log, fmt.Sprintf("%s: %s", why, note))
			continue
		}
		if lastRender == nil {
			r, err := render(*fr)
			if err != nil {
				return log, false, nil, err
			}
			lastRender = &r
		}
		// Round-trip check (d): the rendered reply's own frame.
		if offender, why, failed := m.roundTripOffender(fr, *lastRender); failed {
			if ctx.topFixed && offender == "top" {
				return log, true, lastRender, nil // the shuffled top is the measurement; its mismatch is the datum
			}
			if picks >= MaxRepairPicks {
				return log, true, lastRender, nil
			}
			note, ok := m.repick(fr, encFinal, ctx, offender)
			if !ok {
				return log, true, lastRender, nil
			}
			picks++
			lastRender = nil
			log = append(log, fmt.Sprintf("%s: %s", why, note))
			continue
		}
		return log, false, lastRender, nil
	}
}

// preRenderOffender evaluates checks (a) and (b) and names the
// offending slot ("act", "tone", or "top" — (a) can indict either
// side of the pair; the confidence comparison happens in repick).
func (m *LayersModel) preRenderOffender(fr *FrameState, ctx *frameContext) (offender, why string, failed bool) {
	// (b) tone vs the lexicon re-read: the lexicon vetoes only on
	// positive evidence (a non-neutral read); a neutral read
	// abstains and the head's tone stands.
	if ctx.hasSlots && ctx.lexTone > 0 && fr.Tone >= 0 && fr.Tone != ctx.lexTone {
		return "tone", fmt.Sprintf("tone check: slot=%d lexicon=%d", fr.Tone, ctx.lexTone), true
	}
	// (a) the act must belong to the top code's family.
	if ctx.hasTop && ctx.hasSlots && fr.Top >= 0 && fr.Act >= 0 && m.ActFamily != nil {
		if !m.ActFamily[fr.Top][fr.Act] {
			return "act|top", fmt.Sprintf("act-family check: act=%d not in family of top=%d", fr.Act, fr.Top), true
		}
	}
	return "", "", false
}

// roundTripOffender evaluates check (d): the frame re-derived
// from the rendered reply must agree with the intended frame —
// top code by the centroids, tone by the lexicon over the reply's
// words (same positive-evidence rule as (b)).
func (m *LayersModel) roundTripOffender(fr *FrameState, r rendered) (offender, why string, failed bool) {
	if fr.Top >= 0 {
		if rt, ok := m.DeriveReplyTop(r.ids); ok && rt != fr.Top {
			return "top", fmt.Sprintf("round-trip: rendered top=%d intended=%d", rt, fr.Top), true
		}
	}
	if fr.Tone >= 0 {
		words := make([]string, len(r.ids))
		for i, id := range r.ids {
			words[i] = m.Base.OutputVocab.GetWord(id)
		}
		if lt := m.ToneLex.ToneOf(words); lt > 0 && lt != fr.Tone {
			return "tone", fmt.Sprintf("round-trip: rendered tone=%d intended=%d", lt, fr.Tone), true
		}
	}
	return "", "", false
}

// repick replaces the offending slot with the head's best untried
// value that satisfies the checks it can be judged against, the
// other slots held fixed. For the act-family pair it re-picks the
// lower-confidence side. Returns a log note and success.
func (m *LayersModel) repick(fr *FrameState, encFinal []float32, ctx *frameContext, offender string) (string, bool) {
	switch offender {
	case "tone":
		// The only tone that passes check (b) is the lexicon read;
		// for a round-trip tone failure the constraint is the
		// head's next-best tone that still passes (b). The
		// lexicon value is NOT subject to the tried set: a top
		// re-pick refills the slots and can clobber a tone this
		// loop already repaired, and re-applying the read against
		// the new frame is a fresh pick (still bounded by
		// MaxRepairPicks), not a repeat of a failed one.
		if ctx.lexTone > 0 {
			if fr.Tone == ctx.lexTone {
				return "", false
			}
			old := fr.Tone
			fr.Tone = ctx.lexTone
			fr.ToneConf = probOf(fr.toneProbs, fr.Tone)
			ctx.triedTone[fr.Tone] = true
			return fmt.Sprintf("tone %d->%d (lexicon read)", old, fr.Tone), true
		}
		v, ok := pickBest(fr.toneProbs, ctx.triedTone, nil)
		if !ok {
			return "", false
		}
		old := fr.Tone
		fr.Tone = v
		fr.ToneConf = probOf(fr.toneProbs, v)
		ctx.triedTone[v] = true
		return fmt.Sprintf("tone %d->%d (next best)", old, v), true
	case "act|top":
		// Re-pick the lower-confidence side of the pair.
		if fr.ActConf <= fr.TopConf || ctx.topFixed {
			v, ok := pickBest(fr.actProbs, ctx.triedAct, func(a int) bool {
				return m.ActFamily[fr.Top][a]
			})
			if !ok {
				return "", false
			}
			old := fr.Act
			fr.Act = v
			fr.ActConf = probOf(fr.actProbs, v)
			ctx.triedAct[v] = true
			return fmt.Sprintf("act %d->%d (best in family of top=%d)", old, v, fr.Top), true
		}
		v, ok := pickBest(fr.topProbs, ctx.triedTop, func(t int) bool {
			return m.ActFamily[t][fr.Act]
		})
		if !ok {
			return "", false
		}
		old := fr.Top
		fr.Top = v
		fr.TopConf = probOf(fr.topProbs, v)
		ctx.triedTop[v] = true
		fr.commitDist() // the checker's re-pick is a commitment (soft models)
		m.refillSlots(fr, encFinal)
		ctx.triedAct[fr.Act] = true
		ctx.triedTone[fr.Tone] = true
		return fmt.Sprintf("top %d->%d (best whose family holds act)", old, v), true
	case "top":
		if ctx.topFixed {
			return "", false
		}
		v, ok := pickBest(fr.topProbs, ctx.triedTop, nil)
		if !ok {
			return "", false
		}
		old := fr.Top
		fr.Top = v
		fr.TopConf = probOf(fr.topProbs, v)
		ctx.triedTop[v] = true
		fr.commitDist() // the checker's re-pick is a commitment (soft models)
		if ctx.hasSlots {
			m.refillSlots(fr, encFinal)
			ctx.triedAct[fr.Act] = true
			ctx.triedTone[fr.Tone] = true
		}
		return fmt.Sprintf("top %d->%d (next best)", old, v), true
	case "act":
		v, ok := pickBest(fr.actProbs, ctx.triedAct, nil)
		if !ok {
			return "", false
		}
		old := fr.Act
		fr.Act = v
		fr.ActConf = probOf(fr.actProbs, v)
		ctx.triedAct[v] = true
		return fmt.Sprintf("act %d->%d (next best)", old, v), true
	}
	return "", false
}

// pickBest returns the highest-probability value not yet tried
// and (when allowed is non-nil) passing allowed.
func pickBest(probs []float32, tried map[int]bool, allowed func(int) bool) (int, bool) {
	best, bestP := -1, float32(-1)
	for v, p := range probs {
		if tried[v] || (allowed != nil && !allowed(v)) {
			continue
		}
		if p > bestP {
			best, bestP = v, p
		}
	}
	return best, best >= 0
}

func probOf(probs []float32, v int) float32 {
	if v >= 0 && v < len(probs) {
		return probs[v]
	}
	return 0
}

func softmaxF(logits []float32) []float32 {
	out := make([]float32, len(logits))
	mx := float32(-1e30)
	for _, v := range logits {
		if v > mx {
			mx = v
		}
	}
	var sum float32
	for i, v := range logits {
		out[i] = float32(math.Exp(float64(v - mx)))
		sum += out[i]
	}
	if sum > 0 {
		for i := range out {
			out[i] /= sum
		}
	}
	return out
}
