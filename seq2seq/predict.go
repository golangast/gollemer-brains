package seq2seq

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/golangast/gollemer-brains/tensor"
	"github.com/golangast/gollemer-brains/vocab"
)

// ThoughtStep records what the model did at one decoding step: the token it
// chose, the runners-up it considered, and which MoE experts it consulted
// (with their gate weights). This is the model's honest, observable "thought
// process" — routing decisions, not a verbal chain-of-thought (the model is
// far too small to reason in words).
type ThoughtStep struct {
	Token      string
	TokenID    int
	Experts    []int     // top-k expert indices consulted for this token
	Gates      []float32 // gate weight per consulted expert (sums to 1)
	Candidates []string  // top-3 candidate token texts after anti-repeat masking
}

// ThoughtTrace is the per-reply thought process: one step per generated token
// plus the overall expert usage histogram for the reply.
type ThoughtTrace struct {
	Steps       []ThoughtStep
	ExpertUsage []float32 // fraction of reply tokens routed to each expert
	NumExperts  int
}

// Predict generates a description given an input query.
func (m *Seq2Seq) Predict(query string, maxLen int) (string, error) {
	answer, _, err := m.PredictWithTrace(query, maxLen)
	return answer, err
}

// NormalizeQuery canonicalizes a user query before encoding: lowercased,
// sentence punctuation (.!?,;:) stripped, whitespace collapsed. "Tell me a
// joke." and "tell me a joke" must reach the encoder identically —
// punctuation carries no meaning for intent, and training uses the same
// normalization, so the model never has to relearn every phrasing twice.
func NormalizeQuery(q string) string {
	q = strings.ToLower(q)
	var b strings.Builder
	b.Grow(len(q))
	prevSpace := true
	for _, r := range q {
		switch {
		case r == '.' || r == '!' || r == '?' || r == ',' || r == ';' || r == ':':
			// drop sentence punctuation
		case r == ' ' || r == '\t' || r == '\n' || r == '\r':
			if !prevSpace {
				b.WriteRune(' ')
			}
			prevSpace = true
		default:
			b.WriteRune(r)
			prevSpace = false
		}
	}
	return strings.TrimSpace(b.String())
}

func (m *Seq2Seq) PredictWithTrace(query string, maxLen int) (string, *ThoughtTrace, error) {
	if m != nil && len(m.ExactMap) > 0 {
		if answer, ok := m.ExactMap[strings.ToLower(strings.TrimSpace(query))]; ok {
			return strings.TrimSpace(answer), nil, nil
		}
	}

	if m.Tokenizer == nil {
		return "", nil, fmt.Errorf("seq2seq tokenizer is nil")
	}

	query = NormalizeQuery(query)
	// Encode the input query
	inputTokenIDs, err := m.Tokenizer.Encode(query)
	if err != nil {
		return "", nil, fmt.Errorf("failed to tokenize query: %w", err)
	}

	// Convert token IDs to tensor
	inputTensorData := make([]float32, len(inputTokenIDs))
	for i, id := range inputTokenIDs {
		inputTensorData[i] = float32(id)
	}
	inputTensor := tensor.NewTensor([]int{1, len(inputTokenIDs)}, inputTensorData, true)

	// Encoder forward pass
	encoderOutputs, encoderHidden, encoderCell, err := m.Encoder.ForwardWithOutputs(inputTensor)
	if err != nil {
		return "", nil, fmt.Errorf("prediction encoder forward failed: %w", err)
	}

	decoderHidden := encoderHidden
	decoderCell := encoderCell

	// Start with <SOS> token
	outputTokens := []int{}
	currentInputTokenID := float64(m.OutputVocab.BosID)

	trace := &ThoughtTrace{}
	if m.Decoder.MoE != nil {
		trace.NumExperts = m.Decoder.MoE.NumExperts
		trace.ExpertUsage = make([]float32, m.Decoder.MoE.NumExperts)
	}

	// Beam decoding, for callers that opted in via BeamWidth (the
	// chat's social model): keep the BeamWidth most probable partial
	// replies alive and return the best-scoring finished one, instead
	// of committing to the argmax token at every step. The thought
	// trace then honestly describes the winning beam's token path.
	if m.BeamWidth > 1 {
		return m.predictBeam(decoderHidden, decoderCell, maxLen, trace)
	}

	// Anti-degeneration: tiny models love to loop ("go go go", "the the the").
	// Forbid immediate token repeats and repeated bigrams during greedy
	// decoding — standard practice, costs nothing.
	seenBigrams := map[[2]int]bool{}

	// Copy history (batch=1 here): the decoder's own past LSTM states and
	// the token ids that produced them. Only used when the decoder carries
	// a copy gate.
	useCopy := m.Decoder.Copy != nil
	histStates := [][][]float32{{}}
	histTokens := [][]int{{}}

	// Encoder input token ids (batch=1), for the encoder-side copy gate.
	var encInputIDs [][]int
	if m.Decoder.EncoderCopy != nil {
		encInputIDs = [][]int{inputTokenIDs}
	}

	for t := range maxLen {
		decoderInput := tensor.NewTensor([]int{1, 1}, []float32{float32(currentInputTokenID)}, true)

		prediction, hidden, cell, err := m.Decoder.ForwardCopy(decoderInput, decoderHidden, decoderCell, histStates, histTokens, encoderOutputs, encInputIDs)
		if err != nil {
			return "", nil, fmt.Errorf("prediction decoder forward failed at step %d: %w", t, err)
		}

		if len(outputTokens) > 0 {
			prev := outputTokens[len(outputTokens)-1]
			if prev >= 0 && prev < prediction.Shape[1] {
				prediction.Data[prev] = -1e30 // no "go go"
			}
			for c := 0; c < prediction.Shape[1]; c++ {
				if seenBigrams[[2]int{prev, c}] {
					prediction.Data[c] = -1e30 // no repeated bigram
				}
			}
		}

		// Get the token with the highest probability (greedy decoding),
		// plus the runners-up for the thought trace.
		predictedTokenID := 0
		maxProb := prediction.Data[0]
		for i := 1; i < prediction.Shape[1]; i++ {
			if prediction.Data[i] > maxProb {
				maxProb = prediction.Data[i]
				predictedTokenID = i
			}
		}
		candidates := topKCandidates(prediction.Data, 3, m.OutputVocab)

		// Record the MoE routing for this step (single token => first K entries).
		step := ThoughtStep{
			Token:      m.OutputVocab.GetWord(predictedTokenID),
			TokenID:    predictedTokenID,
			Candidates: candidates,
		}
		if m.Decoder.MoE != nil {
			idx, gates := m.Decoder.MoE.LastRouting()
			k := m.Decoder.MoE.TopK
			if len(idx) >= k {
				step.Experts = append([]int(nil), idx[:k]...)
				step.Gates = append([]float32(nil), gates[:k]...)
				for _, e := range step.Experts {
					if e >= 0 && e < len(trace.ExpertUsage) {
						trace.ExpertUsage[e]++
					}
				}
			}
		}
		trace.Steps = append(trace.Steps, step)

		if len(outputTokens) > 0 {
			seenBigrams[[2]int{outputTokens[len(outputTokens)-1], predictedTokenID}] = true
		}
		outputTokens = append(outputTokens, predictedTokenID)
		if predictedTokenID == m.OutputVocab.EosID {
			break
		}

		// Record this step for the copy mechanism's history.
		if useCopy {
			hs := append([]float32(nil), hidden.Data...)
			histStates[0] = append(histStates[0], hs)
			histTokens[0] = append(histTokens[0], predictedTokenID)
		}

		// Use predicted token as next input
		currentInputTokenID = float64(predictedTokenID)
		decoderHidden = hidden
		decoderCell = cell
	}

	// Normalize the expert usage histogram (each step consults topK experts,
	// so usage sums to topK per step).
	if m.Decoder.MoE != nil {
		if denom := float32(len(trace.Steps) * m.Decoder.MoE.TopK); denom > 0 {
			for i := range trace.ExpertUsage {
				trace.ExpertUsage[i] /= denom
			}
		}
	}

	decodedDescription := m.OutputVocab.Decode(outputTokens)

	return decodedDescription, trace, nil
}

// Beam search decoding (PredictWithTrace when BeamWidth > 1).
//
// The score is cumulative log-probability (log-softmax of the
// banned logits), summed per step, with no length normalization.
// The greedy loop's hard bans apply per beam, relative to that
// beam's own history: its previous token and any bigram it has
// already produced are forbidden. Each live beam expands its
// top-BeamWidth tokens; the pool is trimmed to BeamWidth by score
// each step. A beam that emits EOS is finished and stops
// expanding but stays in the pool, competing by score. The winner
// is the highest-score finished beam, or the highest-score live
// beam if none finished by maxLen. Decoder state (LSTM
// hidden/cell, plus copy-gate history when the decoder carries
// one) is cloned per beam. The search is fully deterministic:
// same model, same input, same reply.

type beamState struct {
	tokens     []int
	hidden     *tensor.Tensor
	cell       *tensor.Tensor
	histStates [][][]float32
	histTokens [][]int
	score      float64
	steps      []ThoughtStep
	finished   bool
}

func cloneTensor(t *tensor.Tensor) *tensor.Tensor {
	if t == nil {
		return nil
	}
	c := *t
	c.Data = append([]float32(nil), t.Data...)
	c.Shape = append([]int(nil), t.Shape...)
	c.Grad = nil
	c.Mask = nil
	c.Creator = nil
	c.Operation = nil
	return &c
}

func cloneHistStates(h [][][]float32) [][][]float32 {
	out := make([][][]float32, len(h))
	for i := range h {
		out[i] = make([][]float32, len(h[i]))
		for j := range h[i] {
			out[i][j] = append([]float32(nil), h[i][j]...)
		}
	}
	return out
}

func cloneHistTokens(h [][]int) [][]int {
	out := make([][]int, len(h))
	for i := range h {
		out[i] = append([]int(nil), h[i]...)
	}
	return out
}

func (m *Seq2Seq) predictBeam(encoderHidden, encoderCell *tensor.Tensor, maxLen int, trace *ThoughtTrace) (string, *ThoughtTrace, error) {
	width := m.BeamWidth
	useCopy := m.Decoder.Copy != nil
	beams := []*beamState{{
		hidden:     cloneTensor(encoderHidden),
		cell:       cloneTensor(encoderCell),
		histStates: [][][]float32{{}},
		histTokens: [][]int{{}},
	}}

	for t := 0; t < maxLen; t++ {
		allFinished := true
		for _, b := range beams {
			if !b.finished {
				allFinished = false
				break
			}
		}
		if allFinished {
			break
		}
		var pool []*beamState
		for _, b := range beams {
			if b.finished {
				pool = append(pool, b)
				continue
			}
			lastTok := m.OutputVocab.BosID
			if len(b.tokens) > 0 {
				lastTok = b.tokens[len(b.tokens)-1]
			}
			decoderInput := tensor.NewTensor([]int{1, 1}, []float32{float32(lastTok)}, true)
			prediction, hidden, cell, err := m.Decoder.ForwardCopy(decoderInput, b.hidden, b.cell, b.histStates, b.histTokens, nil, nil)
			if err != nil {
				return "", nil, fmt.Errorf("beam prediction decoder forward failed at step %d: %w", t, err)
			}
			// MoE routing for this expansion (LastRouting reflects
			// THIS forward call, read before the next beam's).
			var expIdx []int
			var expGates []float32
			if m.Decoder.MoE != nil {
				idx, gates := m.Decoder.MoE.LastRouting()
				k := m.Decoder.MoE.TopK
				if len(idx) >= k {
					expIdx = append([]int(nil), idx[:k]...)
					expGates = append([]float32(nil), gates[:k]...)
				}
			}
			logits := prediction.Data
			vocabSize := prediction.Shape[1]
			// Hard bans, relative to this beam's own history.
			if len(b.tokens) > 0 {
				seen := map[[2]int]bool{}
				for i := 0; i+1 < len(b.tokens); i++ {
					seen[[2]int{b.tokens[i], b.tokens[i+1]}] = true
				}
				prev := b.tokens[len(b.tokens)-1]
				if prev >= 0 && prev < vocabSize {
					logits[prev] = -1e30
				}
				for c := 0; c < vocabSize; c++ {
					if seen[[2]int{prev, c}] {
						logits[c] = -1e30
					}
				}
			}
			candidates := topKCandidates(logits, 3, m.OutputVocab)
			// Log-softmax normalizer.
			maxL := float64(logits[0])
			for _, v := range logits {
				if float64(v) > maxL {
					maxL = float64(v)
				}
			}
			sum := 0.0
			for _, v := range logits {
				sum += math.Exp(float64(v) - maxL)
			}
			logNorm := maxL + math.Log(sum)
			// This beam's top-width next tokens.
			order := make([]int, vocabSize)
			for i := range order {
				order[i] = i
			}
			sort.Slice(order, func(a, bb int) bool { return logits[order[a]] > logits[order[bb]] })
			n := width
			if n > vocabSize {
				n = vocabSize
			}
			for _, tk := range order[:n] {
				child := &beamState{
					tokens:     append(append([]int(nil), b.tokens...), tk),
					hidden:     cloneTensor(hidden),
					cell:       cloneTensor(cell),
					histStates: cloneHistStates(b.histStates),
					histTokens: cloneHistTokens(b.histTokens),
					score:      b.score + (float64(logits[tk]) - logNorm),
					finished:   tk == m.OutputVocab.EosID,
				}
				step := ThoughtStep{
					Token:      m.OutputVocab.GetWord(tk),
					TokenID:    tk,
					Candidates: candidates,
					Experts:    expIdx,
					Gates:      expGates,
				}
				child.steps = append(append([]ThoughtStep(nil), b.steps...), step)
				// Copy-mechanism history, mirroring the greedy loop:
				// record (state, token) for every non-final token.
				if useCopy && !child.finished {
					hs := append([]float32(nil), hidden.Data...)
					child.histStates[0] = append(child.histStates[0], hs)
					child.histTokens[0] = append(child.histTokens[0], tk)
				}
				pool = append(pool, child)
			}
		}
		sort.SliceStable(pool, func(a, bb int) bool { return pool[a].score > pool[bb].score })
		if len(pool) > width {
			pool = pool[:width]
		}
		beams = pool
	}

	// Winner: highest-score finished beam; if none finished, best live.
	var winner *beamState
	for _, b := range beams {
		if b.finished && (winner == nil || b.score > winner.score) {
			winner = b
		}
	}
	if winner == nil {
		for _, b := range beams {
			if winner == nil || b.score > winner.score {
				winner = b
			}
		}
	}
	// The trace is the winning beam's path — the tokens the reply
	// actually consists of, with the routing each one used.
	trace.Steps = winner.steps
	if m.Decoder.MoE != nil {
		for _, st := range winner.steps {
			for _, e := range st.Experts {
				if e >= 0 && e < len(trace.ExpertUsage) {
					trace.ExpertUsage[e]++
				}
			}
		}
		if denom := float32(len(trace.Steps) * m.Decoder.MoE.TopK); denom > 0 {
			for i := range trace.ExpertUsage {
				trace.ExpertUsage[i] /= denom
			}
		}
	}
	return m.OutputVocab.Decode(winner.tokens), trace, nil
}

// topKCandidates returns the text of the k highest-logit tokens.
func topKCandidates(logits []float32, k int, v *vocab.Vocabulary) []string {
	type pair struct {
		id int
		v  float32
	}
	best := make([]pair, 0, k)
	for i, lv := range logits {
		inserted := false
		for j := range best {
			if lv > best[j].v {
				best = append(best, pair{})
				copy(best[j+1:], best[j:])
				best[j] = pair{i, lv}
				inserted = true
				break
			}
		}
		if !inserted && len(best) < k {
			best = append(best, pair{i, lv})
		}
		if len(best) > k {
			best = best[:k]
		}
	}
	out := make([]string, 0, len(best))
	for _, b := range best {
		out = append(out, v.GetWord(b.id))
	}
	return out
}
