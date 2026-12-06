package intent

import (
	"sort"
	"strings"
	"unicode"

	"github.com/golangast/gollemer-brains/bpe"
	"github.com/golangast/gollemer-brains/data"
	"github.com/golangast/gollemer-brains/tokenizer"
)

// Scheme names a feature scheme: which features a line is
// scored on. Train records it in the sidecar and Load
// featurizes exactly as it says; a sidecar with no scheme
// is rejected (see Load).
type Scheme string

const (
	// SchemeWords scores whole words only.
	SchemeWords Scheme = "words"
	// SchemeWordsNgrams adds each word's character n-grams
	// (length 3–5, "~"-prefixed) as features.
	SchemeWordsNgrams Scheme = "words+ngrams"
	// SchemeWordsBPE adds each word's BPE pieces (merges
	// trained on the intent rows' words) as features.
	SchemeWordsBPE Scheme = "words+bpe"
)

// DefaultScheme is the scheme Train uses. Words stay the
// default by measurement: always-on piece counts inflate
// the classifier's confidence — abstentions become
// confident errors — and both piece schemes regressed
// fences the word classifier passes. The piece schemes
// remain available through TrainWith for anyone whose own
// data measures otherwise.
const DefaultScheme = SchemeWords

// bpeMerges caps the merges learned when the BPE scheme
// featurizes: the intent corpora are small, and a few
// hundred merges cover their vocabularies' shared parts.
const bpeMerges = 300

// lineWords splits a line into feature words: the
// tokenizer's split, lowercased, keeping only tokens that
// contain a letter (punctuation carries no meaning here).
func lineWords(line string) []string {
	toks := tokenizer.Tokenize(strings.ToLower(line))
	out := make([]string, 0, len(toks))
	for _, t := range toks {
		for _, r := range t {
			if unicode.IsLetter(r) {
				out = append(out, t)
				break
			}
		}
	}
	return out
}

// piecesOf returns the subword features of one word under a
// scheme. N-gram features carry a "~" prefix, so a gram can
// never be mistaken for a word. BPE features are the
// tokenizer's forms (first piece bare, continuations
// "##"-prefixed), minus single characters — a lone letter
// is not a piece — and minus the word itself, already a
// feature. Under SchemeWords there are no pieces.
func piecesOf(scheme Scheme, tok *bpe.Tokenizer, word string) []string {
	switch scheme {
	case SchemeWordsNgrams:
		runes := []rune(word)
		var out []string
		for n := 3; n <= 5; n++ {
			for i := 0; i+n <= len(runes); i++ {
				out = append(out, "~"+string(runes[i:i+n]))
			}
		}
		return out
	case SchemeWordsBPE:
		if tok == nil {
			return nil
		}
		var out []string
		for _, f := range tok.EncodeForms(word) {
			if len([]rune(strings.TrimPrefix(f, "##"))) < 2 || f == word {
				continue
			}
			out = append(out, f)
		}
		return out
	}
	return nil
}

// featurizer builds the feature space of a training corpus
// and turns lines into sparse feature counts over it. The
// same featurizer serves training and prediction, so a line
// is always scored on exactly the features the weights were
// trained over.
type featurizer struct {
	scheme Scheme
	tok    *bpe.Tokenizer // BPE scheme only
	merges []bpe.Merge    // BPE scheme only: persistable form of tok
	index  map[string]int
}

// newFeaturizer derives the feature space from the intent
// rows: every distinct word, plus every piece of every
// distinct word under the scheme.
func newFeaturizer(rows []data.Pair, scheme Scheme) *featurizer {
	f := &featurizer{scheme: scheme}
	if scheme == SchemeWordsBPE {
		var stream []string
		for _, p := range rows {
			stream = append(stream, lineWords(p.Input)...)
		}
		f.tok = bpe.Train(stream, bpeMerges)
		f.merges = f.tok.Merges()
	}
	set := map[string]bool{}
	for _, p := range rows {
		for _, w := range lineWords(p.Input) {
			if set[w] {
				continue
			}
			set[w] = true
			for _, piece := range piecesOf(scheme, f.tok, w) {
				set[piece] = true
			}
		}
	}
	features := keys(set)
	f.index = indexOf(features)
	return f
}

// sparseVec is a feature-count vector in index form: the
// features a line actually has, with their counts. Training
// and prediction both work on sparse vectors — with pieces,
// the feature space is thousands wide and a line touches
// only dozens of them.
type sparseVec struct {
	idx []int
	val []float64
}

// counts turns a line into its sparse feature vector.
// Unknown words are not evidence for any label, but their
// PIECES may be: pieces are looked up in the same index, so
// an unseen word contributes whatever pieces it shares with
// trained words, and nothing else.
func (f *featurizer) counts(line string) sparseVec {
	m := map[int]float64{}
	for _, w := range lineWords(line) {
		if j, ok := f.index[w]; ok {
			m[j]++
		}
		for _, piece := range piecesOf(f.scheme, f.tok, w) {
			if j, ok := f.index[piece]; ok {
				m[j]++
			}
		}
	}
	out := sparseVec{idx: make([]int, 0, len(m)), val: make([]float64, 0, len(m))}
	for j := range m {
		out.idx = append(out.idx, j)
	}
	sort.Ints(out.idx)
	for _, j := range out.idx {
		out.val = append(out.val, m[j])
	}
	return out
}
