package brain

import (
	"strings"

	"github.com/golangast/gollemer-model/bpe"
	"github.com/golangast/gollemer-model/data"
	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tokenizer"
	"github.com/golangast/gollemer-model/vocab"
)

// encodedPair is one training pair with everything the batch
// needs precomputed.
type encodedPair struct {
	input       []int
	inputSurfs  []string
	target      []int
	targetSurfs []string
	// srcInput is the pair's original input text, kept so the
	// mutation augmentation can re-roll a mangled variant of
	// it each epoch (mutate.go). Unused when Augment is 0.
	srcInput string
	// job is the first word of the output (in corpus 13 the
	// job word the model chooses itself), for per-job loss
	// logging. Empty when the output has no words.
	job string
}

// encodeInputSide encodes an input line into the ids and
// surface forms the encoder consumes — the input half of
// encodePair, shared with the mutation re-encode.
func encodeInputSide(input string, v *vocab.Vocabulary, tok *tokenizer.Tokenizer) ([]int, []string) {
	words := TokenizeLower(seq2seq.NormalizeQuery(input))
	ids := EncodeInput(tok, input)
	var surfs []string
	if len(words) == len(ids) {
		surfs = append([]string{}, words...)
	} else {
		surfs = make([]string, len(ids))
		for i, id := range ids {
			surfs[i] = v.GetWord(id)
		}
	}
	return ids, surfs
}

// encoder is the text<->id layer training goes through:
// the word tokenizer, or BPE when bpe is non-nil. The
// seq2seq model only ever sees ids; which tokenizer made
// them is entirely this type's business.
type encoder struct {
	v   *vocab.Vocabulary
	tok *tokenizer.Tokenizer
	bpe *bpe.Tokenizer
}

// inputSide encodes an input line for training.
func (e *encoder) inputSide(input string) ([]int, []string) {
	if e.bpe != nil {
		return bpeEncodeText(e.bpe, e.v, TokenizeLower(seq2seq.NormalizeQuery(input)))
	}
	return encodeInputSide(input, e.v, e.tok)
}

// target encodes a reply for training: [BOS, ids..., EOS],
// like EncodeTarget.
func (e *encoder) target(output string) []int {
	if e.bpe != nil {
		ids, _ := bpeEncodeText(e.bpe, e.v, TokenizeLower(strings.ToLower(output)))
		out := make([]int, 0, len(ids)+2)
		out = append(out, e.v.BosID)
		out = append(out, ids...)
		out = append(out, e.v.EosID)
		return out
	}
	return EncodeTarget(e.tok, e.v, output)
}

// bpeEncodeText splits pre-tokenized words into BPE pieces
// and maps the forms to ids. A form the vocabulary lacks
// (a piece combination training never produced) maps to
// the unknown id, exactly as an unknown word does in word
// mode.
func bpeEncodeText(bt *bpe.Tokenizer, v *vocab.Vocabulary, words []string) ([]int, []string) {
	var ids []int
	var surfs []string
	for _, w := range words {
		for _, form := range bt.EncodeForms(w) {
			ids = append(ids, v.GetTokenID(form))
			surfs = append(surfs, form)
		}
	}
	return ids, surfs
}

// mergesOf returns a BPE tokenizer's merges, or nil for
// the word tokenizer (whose brains save unwrapped).
func mergesOf(bt *bpe.Tokenizer) []bpe.Merge {
	if bt == nil {
		return nil
	}
	return bt.Merges()
}

// encodePair encodes one pair for training. A pair is skipped
// when its target encodes to fewer than 2 tokens (BOS+EOS) or
// more than 60.
func encodePair(p data.Pair, e *encoder) (encodedPair, bool) {
	ids, surfs := e.inputSide(p.Input)
	tg := e.target(p.Output)
	if len(ids) == 0 || len(tg) < 2 || len(tg) > 60 {
		return encodedPair{}, false
	}
	ep := encodedPair{target: tg, srcInput: p.Input}
	if fields := strings.Fields(p.Output); len(fields) > 0 {
		ep.job = strings.ToLower(fields[0])
	}
	ep.inputSurfs = surfs
	ep.input = ids
	ep.targetSurfs = make([]string, len(tg))
	for i, id := range tg {
		ep.targetSurfs[i] = e.v.GetWord(id)
	}
	return ep, true
}

// batchTokenBudget is the default cap on one batch's padded
// input cells (rows x longest input); TrainOptions.
// BatchTokenBudget overrides it. Short command rows batch
// exactly as before (32 rows of <=12 tokens); long rows —
// pointtask conversations run past 100 BPE pieces — batch
// fewer at a time, because activation memory grows with
// rows x length at 1024 wide and a flat 32 OOM-killed the
// pointtask smoke on the VM. On a desktop with RAM to
// spare, a larger budget batches more rows per step and
// feeds the matmul workers (corpus 13 measured 13.5
// rows/batch at 384, ~455% CPU on 12 threads).
const batchTokenBudget = 384

// makeBatches pads a length-sorted slice of encoded pairs
// into batches of at most size rows and budget padded
// input cells.
// batchMeta is per-batch job composition for per-job loss
// logging: rows and non-pad target tokens per job word.
type batchMeta struct {
	jobRows   map[string]int
	jobTokens map[string]int
}

func makeBatches(enc []encodedPair, size, budget, padID int) []seq2seq.LayersBatch {
	batches, _ := makeBatchesWithMeta(enc, size, budget, padID)
	return batches
}

func makeBatchesWithMeta(enc []encodedPair, size, budget, padID int) ([]seq2seq.LayersBatch, []batchMeta) {
	var out []seq2seq.LayersBatch
	var metas []batchMeta
	for i := 0; i < len(enc); {
		end := i
		for end < len(enc) && end-i < size {
			// Sorted ascending: the next row is the longest
			// in the group so far.
			if end > i && (end-i+1)*len(enc[end].input) > budget {
				break
			}
			end++
		}
		grp := enc[i:end]
		maxIn, maxTg := 0, 0
		for _, p := range grp {
			if len(p.input) > maxIn {
				maxIn = len(p.input)
			}
			if len(p.target) > maxTg {
				maxTg = len(p.target)
			}
		}
		b := seq2seq.LayersBatch{PadID: padID}
		meta := batchMeta{jobRows: map[string]int{}, jobTokens: map[string]int{}}
		for _, p := range grp {
			if p.job != "" {
				meta.jobRows[p.job]++
				meta.jobTokens[p.job] += len(p.target) - 1
			}
			in := make([]int, maxIn)
			copy(in, p.input)
			inS := make([]string, maxIn)
			copy(inS, p.inputSurfs)
			for k := len(p.input); k < maxIn; k++ {
				in[k] = padID
				inS[k] = ""
			}
			tg := make([]int, maxTg)
			copy(tg, p.target)
			tgS := make([]string, maxTg)
			copy(tgS, p.targetSurfs)
			for k := len(p.target); k < maxTg; k++ {
				tg[k] = padID
				tgS[k] = ""
			}
			b.InputIDs = append(b.InputIDs, in)
			b.InputSurfaces = append(b.InputSurfaces, inS)
			b.TargetIDs = append(b.TargetIDs, tg)
			b.TargetSurfs = append(b.TargetSurfs, tgS)
			b.TopCodes = append(b.TopCodes, -1)
			b.ActLabels = append(b.ActLabels, 0)
			b.ToneLabels = append(b.ToneLabels, 0)
			b.PrevTop = append(b.PrevTop, -1)
		}
		out = append(out, b)
		metas = append(metas, meta)
		i = end
	}
	return out, metas
}
