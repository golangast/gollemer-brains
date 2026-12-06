package seq2seq

import (
	"github.com/golangast/gollemer-brains/tensor"
)

// renderReply runs the greedy word loop under a settled frame:
// seed = encoder final + slot rows + turn row; the top code's
// prefix step first; copy mixing per step when the layer is on.
func (m *LayersModel) renderReply(encOut, encCell *tensor.Tensor, encFinal []float32, frame FrameState, inputIDs []int, opts LayersPredictOptions, maxLen int) ([]int, string, error) {
	cfg := m.Config
	base := m.Base
	vocab := base.OutputVocab
	hidden := cfg.HiddenDim
	embDim := cfg.EmbedDim
	T := len(inputIDs)

	seed := make([]float32, hidden)
	copy(seed, encFinal)
	if frame.Act >= 0 && m.ActEmb != nil {
		m.addEmbRow(seed, m.ActEmb, frame.Act)
	}
	if frame.Tone >= 0 && m.ToneEmb != nil {
		m.addEmbRow(seed, m.ToneEmb, frame.Tone)
	}
	if m.layerOn("turn", opts) {
		if opts.PrevReplyIDs != nil {
			if prevTop, ok := m.DeriveReplyTop(opts.PrevReplyIDs); ok {
				m.addEmbRow(seed, m.TurnEmb, prevTop)
			} else {
				for k := 0; k < hidden; k++ {
					seed[k] += m.NoneTurn.Data[k]
				}
			}
		} else {
			for k := 0; k < hidden; k++ {
				seed[k] += m.NoneTurn.Data[k]
			}
		}
	}
	h := tensor.NewTensor([]int{1, hidden}, seed, false)
	c := encCell

	// Top-code prefix step (output discarded, as in training the
	// prefix position's label is ignored). On a soft model the
	// step consumes the blended prefix row of the frame's
	// effective distribution; on a hard model, the code's row.
	if frame.Top >= 0 && m.TopEmb != nil {
		var emb []float32
		if frame.topDist != nil {
			emb = make([]float32, embDim)
			for k, p := range frame.topDist {
				if p != 0 {
					m.addEmbRowScaled(emb, m.TopEmb, k, p)
				}
			}
		} else {
			off := frame.Top * embDim
			emb = append([]float32{}, m.TopEmb.Weight.Data[off:off+embDim]...)
		}
		_, _, nh, nc, err := m.decStep(emb, h, c)
		if err != nil {
			return nil, "", err
		}
		h, c = nh, nc
	}

	// Encoder states for the copy layer.
	var encStates [][]float32
	validLen := 0
	if m.layerOn("copy", opts) {
		encStates = make([][]float32, T)
		for t := 0; t < T; t++ {
			encStates[t] = encOut.Data[t*hidden : (t+1)*hidden]
			if inputIDs[t] != vocab.PaddingTokenID {
				validLen = t + 1
			}
		}
	}

	prevID := -1
	usedBigrams := map[[2]int]bool{}
	fedID := vocab.BosID
	fedSurface := ""
	var tokenIDs []int
	for step := 0; step < maxLen; step++ {
		emb := m.wordStepEmbedding(fedID, fedSurface)
		logits, moeRow, nh, nc, err := m.decStep(emb, h, c)
		if err != nil {
			return nil, "", err
		}
		h, c = nh, nc
		var nextID int
		if m.layerOn("copy", opts) {
			probs, _ := base.Decoder.PtrGen.ptrGenStep(moeRow, encStates, inputIDs, validLen, logits)
			nextID = argmaxBannedProbs(probs, prevID, usedBigrams, tokenIDs)
		} else {
			nextID = argmaxBannedLogits(logits, prevID, usedBigrams, tokenIDs, step)
		}
		if (nextID == vocab.EosID && len(tokenIDs) > 0) || nextID == vocab.PaddingTokenID {
			break
		}
		if nextID == vocab.UnkID {
			if step == 0 {
				// Production skips a first-step <unk> without appending.
				fedID = nextID
				fedSurface = ""
				continue
			}
			break
		}
		tokenIDs = append(tokenIDs, nextID)
		if prevID >= 0 {
			usedBigrams[[2]int{prevID, nextID}] = true
		}
		prevID = nextID
		fedID = nextID
		fedSurface = vocab.GetWord(nextID)
	}
	return tokenIDs, vocab.Decode(tokenIDs), nil
}

// decStep runs one decoder step on a prepared embedding vector:
// LSTM -> MoE -> Output, returning vocab logits and the MoE row
// (the copy layer's decoder state), plus the new LSTM state.
func (m *LayersModel) decStep(emb []float32, h, c *tensor.Tensor) (logits, moeRow []float32, nh, nc *tensor.Tensor, err error) {
	hidden := m.Config.HiddenDim
	embT := tensor.NewTensor([]int{1, len(emb)}, emb, false)
	outT, newC, err := m.Base.Decoder.LSTM.Forward(embT, h, c)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	out3, err := outT.Reshape([]int{1, 1, hidden})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	moeOut, _, err := m.Base.Decoder.MoE.Forward(out3)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	lg, err := m.Base.Decoder.Output.Forward(moeOut)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	moeRow = append([]float32{}, moeOut.Data[:hidden]...)
	return append([]float32{}, lg.Data...), moeRow, outT, newC, nil
}

// wordStepEmbedding builds the decoder's input vector for one fed
// token: token row + class row + char mean (layers on only).
func (m *LayersModel) wordStepEmbedding(id int, surface string) []float32 {
	embDim := m.Config.EmbedDim
	emb := make([]float32, embDim)
	off := id * embDim
	copy(emb, m.Base.Decoder.Embedding.Weight.Data[off:off+embDim])
	if m.Config.Class && m.ClassTable != nil {
		coff := m.classOf(id) * embDim
		for k := 0; k < embDim; k++ {
			emb[k] += m.ClassTable.Weight.Data[coff+k]
		}
	}
	if m.Config.Char && m.CharTable != nil {
		tmp := make([]float32, embDim)
		m.charVectorInto(surface, m.isSpecialID(id), tmp)
		for k := 0; k < embDim; k++ {
			emb[k] += tmp[k]
		}
	}
	return emb
}

// argmaxBannedLogits mirrors PredictWithTrace's greedy bans:
// max-logit token that is not the previous token and does not
// repeat a bigram already produced.
func argmaxBannedLogits(logits []float32, prevID int, used map[[2]int]bool, generated []int, step int) int {
	best, bestV := 0, float32(-1e30)
	for i, v := range logits {
		if i == prevID {
			continue
		}
		if len(generated) > 0 && used[[2]int{generated[len(generated)-1], i}] {
			continue
		}
		if v > bestV {
			bestV, best = v, i
		}
	}
	return best
}

// argmaxBannedProbs applies the same bans in probability space.
func argmaxBannedProbs(probs []float32, prevID int, used map[[2]int]bool, generated []int) int {
	best, bestV := 0, float32(-1)
	for i, v := range probs {
		if i == prevID {
			continue
		}
		if len(generated) > 0 && used[[2]int{generated[len(generated)-1], i}] {
			continue
		}
		if v > bestV {
			bestV, best = v, i
		}
	}
	return best
}

func argmaxF(xs []float32) int {
	best, bestV := 0, float32(-1e30)
	for i, v := range xs {
		if v > bestV {
			bestV, best = v, i
		}
	}
	return best
}
