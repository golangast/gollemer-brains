// Package intent ties a sentence to a meaning the user
// defines: an intent label like "lights_off", carried on a
// training row's "intent" field (see the data package). A
// program switches on the predicted label and runs whatever
// command it binds to that meaning; the labels and the
// commands are the user's.
//
// Two mechanisms carry the classifier past the exact
// sentences it trained on:
//
//   - Pieces. A line's features are its words and the words'
//     subword pieces (character n-grams, or BPE pieces; the
//     scheme is recorded in the sidecar). A word never seen
//     still registers through pieces it shares with words
//     that were: "creat" is mostly "create".
//   - Kinds. A row may carry a "kind", the broad family of
//     its meaning. A second classifier learns the kinds from
//     the same features, so a meaning with no label can
//     still inherit the right neighbourhood: PredictKind
//     says what kind of thing a line is when Predict
//     abstains.
//
// The classifier is deliberately small: multinomial logistic
// regression (softmax) over feature counts, trained by
// seeded SGD, so the same rows always produce the same
// classifier. Standard library only.
//
// Abstention is a feature, not a failure: below the
// confidence threshold Predict returns no label. A program
// acting on predictions will be handed sentences the
// classifier barely understands, and a wrong command is
// worse than none. With pieces, "shares no words with
// training" no longer means "no evidence" — the threshold
// is the guard.
//
// Layer 3 of 4 (the brain) — see the repository map in the README.
package intent

import (
	"fmt"
	"math"
	"sort"

	"github.com/golangast/gollemer-brains/bpe"
)

// DefaultThreshold is the confidence below which Predict
// abstains: the best label's probability must reach it.
const DefaultThreshold = 0.5

// A Classifier is a trained intent classifier: a label
// softmax, and — when the training rows carried "kind"
// fields — a kind softmax beside it. The exported fields
// are its persisted form (see Save/Load): everything Predict
// and PredictKind need travels in one JSON sidecar file.
type Classifier struct {
	Labels    []string    `json:"labels"`    // sorted label names
	Words     []string    `json:"words"`     // feature order: sorted feature strings (words, plus pieces per Scheme)
	Weights   [][]float64 `json:"weights"`   // [label][feature]
	Bias      []float64   `json:"bias"`      // [label]
	Threshold float64     `json:"threshold"` // abstain below this confidence
	Rows      int         `json:"rows"`      // intent rows it was trained on

	Scheme string      `json:"scheme"`           // feature scheme (see Scheme); absent in pre-scheme sidecars
	Merges []bpe.Merge `json:"merges,omitempty"` // BPE merges, when Scheme is words+bpe

	Kinds       map[string]string `json:"kinds,omitempty"`       // label -> kind, for labels whose rows carried one
	KindLabels  []string          `json:"kindLabels,omitempty"`  // sorted kind names
	KindWeights [][]float64       `json:"kindWeights,omitempty"` // [kind][feature]
	KindBias    []float64         `json:"kindBias,omitempty"`    // [kind]

	SubKinds       map[string]string `json:"subkinds,omitempty"`       // label -> sub-kind, for labels whose rows carried one
	SubKindParents map[string]string `json:"subkindParents,omitempty"` // sub-kind -> kind: each sub-kind sits under exactly one kind

	featIdx map[string]int // feature index, rebuilt by Train and Load; not persisted
	bpeTok  *bpe.Tokenizer // rebuilt by Train and Load under the BPE scheme; not persisted
}

func softmax(logits []float64) []float64 {
	max := math.Inf(-1)
	for _, v := range logits {
		if v > max {
			max = v
		}
	}
	out := make([]float64, len(logits))
	sum := 0.0
	for i, v := range logits {
		out[i] = math.Exp(v - max)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

// best returns the winning label of a softmax model over a
// line, with the abstention rule shared by labels and
// kinds: no feature evidence at all, or a best probability
// below the threshold, returns no label. The confidence is
// still reported (the best label's probability, or 0 when
// there was no evidence).
func best(labels []string, weights [][]float64, bias []float64, x sparseVec, threshold float64) (string, float64) {
	evidence := 0.0
	for _, v := range x.val {
		evidence += v
	}
	if evidence == 0 {
		return "", 0
	}
	logits := make([]float64, len(labels))
	for l := range labels {
		s := bias[l]
		for k, j := range x.idx {
			s += weights[l][j] * x.val[k]
		}
		logits[l] = s
	}
	probs := softmax(logits)
	b := 0
	for i := range probs {
		if probs[i] > probs[b] {
			b = i
		}
	}
	if probs[b] < threshold {
		return "", probs[b]
	}
	return labels[b], probs[b]
}

// Predict returns the most likely meaning of a line and the
// classifier's confidence in it. Below the threshold — or
// when the line shares no features with anything the
// classifier was trained on — the label is empty: the
// classifier abstains, and the caller should do nothing.
// The confidence is still reported (it is the best label's
// probability, or 0 when there was no evidence at all).
func (c *Classifier) Predict(line string) (string, float64) {
	return best(c.Labels, c.Weights, c.Bias, c.fcCounts(line), c.Threshold)
}

// LabelScore is one label's probability for a line, as
// RankedLabels reports it.
type LabelScore struct {
	Label string
	Prob  float64
}

// RankedLabels returns every label's probability for a
// line, best first — the full read Predict takes only the
// winner of. Callers that reason about the runner-up — a
// near-tie between two meanings — use this instead of
// guessing from the winner's confidence alone. The order
// is total and deterministic: probability descending, exact
// ties broken by label name (Labels are stored sorted, so
// the tie-break is stable across processes). A line with
// no feature evidence returns nil — the same no-evidence
// rule best applies — rather than a ranking of priors.
func (c *Classifier) RankedLabels(line string) []LabelScore {
	x := c.fcCounts(line)
	evidence := 0.0
	for _, v := range x.val {
		evidence += v
	}
	if evidence == 0 {
		return nil
	}
	logits := make([]float64, len(c.Labels))
	for l := range c.Labels {
		s := c.Bias[l]
		for k, j := range x.idx {
			s += c.Weights[l][j] * x.val[k]
		}
		logits[l] = s
	}
	probs := softmax(logits)
	out := make([]LabelScore, len(c.Labels))
	for i, label := range c.Labels {
		out[i] = LabelScore{Label: label, Prob: probs[i]}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Prob != out[j].Prob {
			return out[i].Prob > out[j].Prob
		}
		return out[i].Label < out[j].Label
	})
	return out
}

// fcCounts is the classifier's featurizer applied to a line.
func (c *Classifier) fcCounts(line string) sparseVec {
	if c.featIdx == nil { // a Classifier built by hand, not Train/Load
		c.featIdx = indexOf(c.Words)
		if Scheme(c.Scheme) == SchemeWordsBPE && c.bpeTok == nil {
			c.bpeTok = bpe.FromMerges(c.Merges)
		}
	}
	f := &featurizer{scheme: Scheme(c.Scheme), tok: c.bpeTok, index: c.featIdx}
	return f.counts(line)
}

// HasKinds reports whether the classifier learned kinds
// (its training rows carried "kind" fields).
func (c *Classifier) HasKinds() bool {
	return len(c.KindLabels) > 0
}

// KindOf returns the kind a label belongs to, or "" when
// the label carries none (or is unknown).
func (c *Classifier) KindOf(label string) string {
	return c.Kinds[label]
}

// LabelKinds returns a copy of the label -> kind map the
// classifier was trained with (empty when it has no kinds).
func (c *Classifier) LabelKinds() map[string]string {
	out := make(map[string]string, len(c.Kinds))
	for k, v := range c.Kinds {
		out[k] = v
	}
	return out
}

// SubKindOf returns the sub-kind a label belongs to —
// the middle level of the kind tree — or "" when the
// label carries none (or is unknown).
func (c *Classifier) SubKindOf(label string) string {
	return c.SubKinds[label]
}

// LabelSubKinds returns a copy of the label -> sub-kind
// map the classifier was trained with (empty when its
// rows carried no sub-kinds).
func (c *Classifier) LabelSubKinds() map[string]string {
	out := make(map[string]string, len(c.SubKinds))
	for k, v := range c.SubKinds {
		out[k] = v
	}
	return out
}

// SubKindParent returns the kind a sub-kind sits under,
// or "" when the sub-kind is unknown.
func (c *Classifier) SubKindParent(sub string) string {
	return c.SubKindParents[sub]
}

// PredictKind returns the most likely KIND of a line — the
// neighbourhood its meaning lives in — with the same
// abstention rule as Predict. It is the answer available
// for a meaning too new to have a label: "" when the
// classifier has no kinds, has no evidence, or is not
// confident enough.
func (c *Classifier) PredictKind(line string) (string, float64) {
	if !c.HasKinds() {
		return "", 0
	}
	return best(c.KindLabels, c.KindWeights, c.KindBias, c.fcCounts(line), c.Threshold)
}

// Describe renders one line's prediction the way cmd/ask
// prints it: "lights_off (0.87)", or the abstention. When
// the classifier has kinds, the kind prediction is appended
// — "lights_off (0.87) · kind: find (0.91)" — and shown
// even when the label abstains: the neighbourhood is what
// an unseen meaning can still offer. Without kinds, the
// form is unchanged.
func (c *Classifier) Describe(line string) string {
	label, conf := c.Predict(line)
	s := "(none confident enough)"
	if label != "" {
		s = fmt.Sprintf("%s (%.2f)", label, conf)
	}
	if c.HasKinds() {
		kind, kconf := c.PredictKind(line)
		ks := "(none confident enough)"
		if kind != "" {
			ks = fmt.Sprintf("%s (%.2f)", kind, kconf)
		}
		s += " · kind: " + ks
	}
	return s
}
