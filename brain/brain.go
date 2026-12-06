// Package brain wraps a trained seq2seq model so it can answer
// lines: it builds the vocabulary, encodes a line, generates a
// reply, and loads a brain from its .gob file. Training is in
// train.go.
//
// Layer 3 of 4 (the brain) — see the repository map in the README.
package brain

import (
	"fmt"
	"hash/fnv"
	"math/rand"
	"os"
	"regexp"
	"strings"

	"github.com/golangast/gollemer-brains/bpe"
	"github.com/golangast/gollemer-brains/data"
	"github.com/golangast/gollemer-brains/intent"
	"github.com/golangast/gollemer-brains/seq2seq"
	"github.com/golangast/gollemer-brains/tokenizer"
	"github.com/golangast/gollemer-brains/vocab"
)

// The two punctuation sets differ on purpose: ?!. form a token
// of their own only at the start of a token, so "what?" is one
// token but "what ?" is two. The tokenizer package splits text
// the same way; the two must agree.
const (
	soloPunct = `{}[],:\"?!.` // a token of its own
	wordPunct = `{}[],:\"`    // also ends a word in progress
)

func isSpace(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r'
}

// TokenizeLower splits text into tokens, lowercased, so the
// model is case-insensitive.
func TokenizeLower(text string) []string {
	var toks []string
	runes := []rune(strings.ToLower(text))
	for i := 0; i < len(runes); {
		r := runes[i]
		switch {
		case isSpace(r):
			i++
		case strings.ContainsRune(soloPunct, r):
			toks = append(toks, string(r))
			i++
		default:
			start := i
			for i < len(runes) && !isSpace(runes[i]) && !strings.ContainsRune(wordPunct, runes[i]) {
				i++
			}
			toks = append(toks, string(runes[start:i]))
		}
	}
	return toks
}

// BuildVocab builds the vocabulary and the tokenizer over it
// from pairs (the training split only — see data.Split).
func BuildVocab(pairs []data.Pair) (*vocab.Vocabulary, *tokenizer.Tokenizer, error) {
	v := vocab.NewVocabulary()
	for _, p := range pairs {
		for _, t := range TokenizeLower(p.Input) {
			v.AddToken(t)
		}
		for _, t := range TokenizeLower(p.Output) {
			v.AddToken(t)
		}
	}
	tok, err := tokenizer.NewTokenizer(v)
	if err != nil {
		return nil, nil, err
	}
	return v, tok, nil
}

// VocabFingerprint hashes the vocabulary. Checkpoint resume
// refuses a checkpoint whose fingerprint differs: a shifted
// vocabulary would silently corrupt the resumed weights.
func VocabFingerprint(v *vocab.Vocabulary) uint64 {
	h := fnv.New64a()
	fmt.Fprintf(h, "size=%d;", v.Size())
	for i := 0; i < v.Size(); i++ {
		fmt.Fprintf(h, "%d=%s;", i, v.GetWord(i))
	}
	return h.Sum64()
}

// EncodeInput tokenizes a line for the encoder. Training and
// inference normalize the same way (seq2seq.NormalizeQuery),
// so punctuation variants of one phrasing share one encoding.
func EncodeInput(tok *tokenizer.Tokenizer, q string) []int {
	ids, err := tok.Encode(seq2seq.NormalizeQuery(q))
	if err != nil {
		return nil
	}
	return ids
}

// EncodeTarget tokenizes a reply for the decoder: [BOS, ids..., EOS].
func EncodeTarget(tok *tokenizer.Tokenizer, v *vocab.Vocabulary, a string) []int {
	ids, err := tok.Encode(strings.ToLower(a))
	if err != nil {
		return nil
	}
	out := make([]int, 0, len(ids)+2)
	out = append(out, v.BosID)
	out = append(out, ids...)
	out = append(out, v.EosID)
	return out
}

// TidyDecode reattaches punctuation to the word before it.
func TidyDecode(s string) string {
	for _, p := range []string{"?", "!", ".", ",", ":", ";", "'"} {
		s = strings.ReplaceAll(s, " "+p, p)
	}
	s = strings.ReplaceAll(s, "  ", " ")
	return strings.TrimSpace(s)
}

// A Brain is a trained model ready to answer lines.
type Brain struct {
	Model *seq2seq.LayersModel

	// Intents, when set, is the classifier trained with the
	// model. It names the meaning of a line — a label the user
	// defined — separately from the reply. Nil when the
	// training data carried no intent fields.
	Intents *intent.Classifier

	// FixTypos turns on the typo normalizer (normalize.go):
	// before a line is encoded, an unknown word with exactly
	// one close neighbour in the vocabulary is replaced by
	// that neighbour. Off by default; cmd/ask turns it on.
	FixTypos bool

	tok         *tokenizer.Tokenizer
	typoTargets []string

	// bpeTok is set for a BPE brain, restored from the brain
	// file's header by LoadBrain; nil for a word brain.
	// Encoding splits words into pieces and renderText glues
	// them back. The typo normalizer does not apply: a BPE
	// brain has no vocabulary wall — an unknown word falls
	// apart into pieces instead of going unknown.
	bpeTok *bpe.Tokenizer
}

// intentsPathFor names a brain file's intent sidecar:
// <model>.intents.json. The classifier travels beside the
// .gob, not inside it, so brains trained before intents
// existed load unchanged — and a brain without intents
// simply has no sidecar.
func intentsPathFor(modelPath string) string {
	return modelPath + ".intents.json"
}

// LoadBrain reads a .gob written by Train. The vocabulary
// travels inside the gob and the tokenizer is rebuilt from
// it — a .gob is all you need to run a brain.
func LoadBrain(path string) (*Brain, error) {
	// A BPE brain travels wrapped (brainfile.go): the header
	// names the tokenizer and carries the merges. unwrap
	// checks the header — a brain decoded with the wrong
	// tokenizer would garble silently.
	modelPath, kind, merges, cleanup, err := unwrapBrainFile(path)
	if err != nil {
		return nil, err
	}
	defer cleanup()
	// Decode needs a tokenizer but does not use it. Pass an
	// empty one, then install the real one, built from the
	// loaded vocabulary.
	placeholder, err := tokenizer.NewTokenizer(vocab.NewVocabulary())
	if err != nil {
		return nil, err
	}
	m, err := seq2seq.LoadLayers(modelPath, placeholder)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.NewTokenizer(m.Base.OutputVocab)
	if err != nil {
		return nil, err
	}
	m.Base.Tokenizer = tok
	br := &Brain{Model: m, tok: tok}
	if kind == "bpe" {
		br.bpeTok = bpe.FromMerges(merges)
	}
	// The sidecar is optional, but a present one must load:
	// a corrupt sidecar is an error, never a silently
	// dropped classifier.
	if _, err := os.Stat(intentsPathFor(path)); err == nil {
		clf, err := intent.Load(intentsPathFor(path))
		if err != nil {
			return nil, err
		}
		br.Intents = clf
	}
	return br, nil
}

// encodeLine turns a raw line into the ids and surfaces the
// prediction path consumes, exactly as training encoded them
// — plus, when FixTypos is on, the typo normalizer's
// corrections (normalize.go).
func (b *Brain) encodeLine(line string) ([]int, []string) {
	v := b.Model.Base.OutputVocab
	if b.bpeTok != nil {
		return bpeEncodeText(b.bpeTok, v, TokenizeLower(seq2seq.NormalizeQuery(line)))
	}
	words := b.fixTokens(TokenizeLower(seq2seq.NormalizeQuery(line)))
	ids := make([]int, len(words))
	for i, w := range words {
		ids[i] = v.GetTokenID(w)
	}
	return ids, append([]string{}, words...)
}

// renderText turns a raw prediction (vocabulary forms joined
// by spaces) into the reply text: for a BPE brain the "##"
// pieces are glued back into words first, then the usual
// punctuation tidying applies.
func (b *Brain) renderText(raw string) string {
	if b.bpeTok != nil {
		raw = bpe.Join(strings.Fields(raw))
	}
	return TidyDecode(raw)
}

// Answer generates the greedy reply for one line.
func (b *Brain) Answer(line string) (string, error) {
	ids, surfs := b.encodeLine(line)
	pred, err := b.Model.PredictLayers(ids, surfs, seq2seq.LayersPredictOptions{MaxLen: 40})
	if err != nil {
		return "", err
	}
	return b.renderText(pred.Text), nil
}

// The decode policy, as measured in the source project:
// sample at temperature 0.8, at most 8 draws, to rescue a
// greedy reply that dropped the line's subject.
const (
	sampleTemp  = 0.8
	sampleDraws = 8
)

var wordReCache = map[string]*regexp.Regexp{}

func wordRe(word string) *regexp.Regexp {
	if re, ok := wordReCache[word]; ok {
		return re
	}
	re := regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(word) + `\b`)
	wordReCache[word] = re
	return re
}

// ReplyCarries reports whether a reply carries its line: the
// reply contains at least one of the line's content words,
// on word boundaries, case-insensitive. An empty reply never
// carries. A line with no content words is carried by
// nothing, so its greedy reply always stands.
func ReplyCarries(line, reply string) bool {
	if strings.TrimSpace(reply) == "" {
		return false
	}
	for _, w := range seq2seq.ContentWordsOf(lineWords(line)) {
		if wordRe(w).MatchString(reply) {
			return true
		}
	}
	return false
}

// lineWords splits a line the way the checker reads its
// inputs: lowercased fields with edge punctuation trimmed.
func lineWords(line string) []string {
	fields := strings.Fields(strings.ToLower(line))
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		if f = strings.Trim(f, ".,!?;:\"'()[]"); f != "" {
			out = append(out, f)
		}
	}
	return out
}

// AnswerChecked generates a reply with checked sampling: the
// greedy reply stands when it carries the line; otherwise up
// to sampleDraws replies are drawn at sampleTemp and the
// first carrying one wins. Sampling only rescues a reply
// that dropped the subject — it never replaces a greedy
// reply that was already on-topic.
func (b *Brain) AnswerChecked(line string, rng *rand.Rand) (string, error) {
	greedy, err := b.Answer(line)
	if err != nil {
		return "", err
	}
	if ReplyCarries(line, greedy) {
		return greedy, nil
	}
	ids, surfs := b.encodeLine(line)
	for i := 0; i < sampleDraws; i++ {
		pred, err := b.Model.PredictLayersSampled(ids, surfs, seq2seq.LayersPredictOptions{MaxLen: 40}, sampleTemp, rng)
		if err != nil {
			return greedy, nil
		}
		if s := b.renderText(pred.Text); ReplyCarries(line, s) {
			return s, nil
		}
	}
	return greedy, nil
}
