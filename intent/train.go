package intent

import (
	"fmt"
	"math/rand"

	"github.com/golangast/gollemer-brains/data"
)

// trainSeed fixes the SGD shuffle stream: the same rows
// always train to the same classifier.
const trainSeed = 20261121

const (
	trainEpochs = 400
	trainLR     = 0.5
	trainL2     = 1e-4
)

// Options selects non-default training behaviour. The zero
// value trains exactly as Train does.
type Options struct {
	// Scheme is the feature scheme; "" means DefaultScheme.
	Scheme Scheme
}

// Rows returns the pairs that carry an intent — the
// classifier's training rows, with or without an output.
func Rows(pairs []data.Pair) []data.Pair {
	var out []data.Pair
	for _, p := range pairs {
		if p.Intent != "" {
			out = append(out, p)
		}
	}
	return out
}

// CountByLabel counts intent rows per label.
func CountByLabel(pairs []data.Pair) map[string]int {
	counts := map[string]int{}
	for _, p := range pairs {
		if p.Intent != "" {
			counts[p.Intent]++
		}
	}
	return counts
}

// KindMap derives the label -> kind map of a set of pairs
// and validates it: a label whose rows carry two different
// kinds is a data error (one meaning cannot live in two
// neighbourhoods), reported with the label and both kinds
// named. Labels whose rows carry no kind are absent from
// the map — kinds are optional, per label.
func KindMap(pairs []data.Pair) (map[string]string, error) {
	m := map[string]string{}
	for _, p := range Rows(pairs) {
		if p.Kind == "" {
			continue
		}
		if prev, ok := m[p.Intent]; ok && prev != p.Kind {
			return nil, fmt.Errorf("intent: label %q carries two kinds, %q and %q — a meaning belongs to one kind; fix the data", p.Intent, prev, p.Kind)
		}
		m[p.Intent] = p.Kind
	}
	return m, nil
}

// SubKindMap derives the label -> sub-kind and
// sub-kind -> kind maps of a set of pairs and validates
// them, with KindMap's discipline: a label carrying two
// sub-kinds is a data error, a sub-kind sitting under
// two kinds is a data error, and a sub-kind on a label
// that carries no kind is a data error — a sub-kind is
// a family WITHIN a kind, never a level of its own.
// Labels whose rows carry no sub-kind are absent.
func SubKindMap(pairs []data.Pair, kindMap map[string]string) (subs, parents map[string]string, err error) {
	subs = map[string]string{}
	parents = map[string]string{}
	for _, p := range Rows(pairs) {
		if p.SubKind == "" {
			continue
		}
		if prev, ok := subs[p.Intent]; ok && prev != p.SubKind {
			return nil, nil, fmt.Errorf("intent: label %q carries two sub-kinds, %q and %q — a meaning belongs to one sub-kind; fix the data", p.Intent, prev, p.SubKind)
		}
		subs[p.Intent] = p.SubKind
		kind := kindMap[p.Intent]
		if kind == "" {
			return nil, nil, fmt.Errorf("intent: label %q carries sub-kind %q but no kind — a sub-kind sits under a kind; fix the data", p.Intent, p.SubKind)
		}
		if prev, ok := parents[p.SubKind]; ok && prev != kind {
			return nil, nil, fmt.Errorf("intent: sub-kind %q sits under two kinds, %q and %q — a sub-kind belongs to one kind; fix the data", p.SubKind, prev, kind)
		}
		parents[p.SubKind] = kind
	}
	return subs, parents, nil
}

// Train fits a classifier on every pair that carries an
// intent, with the default options. It errors when there
// are no intent rows or only one label (a classifier needs
// a choice to learn).
func Train(pairs []data.Pair, threshold float64) (*Classifier, error) {
	return TrainWith(pairs, threshold, Options{})
}

// TrainWith is Train with options (see Options). When the
// rows carry kinds, a kind classifier is trained alongside
// the label classifier on the same features; a label with
// two kinds is an error (see KindMap).
func TrainWith(pairs []data.Pair, threshold float64, opts Options) (*Classifier, error) {
	scheme := opts.Scheme
	if scheme == "" {
		scheme = DefaultScheme
	}
	switch scheme {
	case SchemeWords, SchemeWordsNgrams, SchemeWordsBPE:
	default:
		return nil, fmt.Errorf("intent: unknown feature scheme %q", scheme)
	}
	rows := Rows(pairs)
	if len(rows) == 0 {
		return nil, fmt.Errorf("intent: no rows carry an \"intent\" field")
	}
	counts := CountByLabel(rows)
	if len(counts) < 2 {
		return nil, fmt.Errorf("intent: only one label (%v) — a classifier needs at least two meanings to choose between", keys(counts))
	}
	kindMap, err := KindMap(rows)
	if err != nil {
		return nil, err
	}
	subMap, subParents, err := SubKindMap(rows, kindMap)
	if err != nil {
		return nil, err
	}

	feat := newFeaturizer(rows, scheme)
	c := &Classifier{Threshold: threshold, Rows: len(rows), Scheme: string(scheme)}
	c.Labels = keys(counts)
	c.Words = keys(feat.index)
	c.featIdx = feat.index
	c.bpeTok = feat.tok
	c.Merges = feat.merges
	labelIdx := indexOf(c.Labels)

	xs := make([]sparseVec, len(rows))
	ys := make([]int, len(rows))
	for i, p := range rows {
		xs[i] = feat.counts(p.Input)
		ys[i] = labelIdx[p.Intent]
	}
	c.Weights, c.Bias = fit(xs, ys, nil, len(c.Labels), len(c.Words))

	// The kind classifier: every row whose label carries a
	// kind contributes (line -> kind). With fewer than two
	// kinds there is no neighbourhood to learn, and the
	// classifier simply has none.
	//
	// Kind training is class-balanced: each row's gradient
	// is weighted so every kind contributes the same total,
	// however many rows it has. The kind classifier's job is
	// the weak-evidence case — a meaning too new for a
	// label — and there an unbalanced prior is exactly the
	// wrong answer: it would call everything by the
	// commonest kind's name. The label classifier keeps the
	// natural frequencies; there the prior is evidence too.
	kindSet := map[string]bool{}
	for _, k := range kindMap {
		kindSet[k] = true
	}
	if len(subMap) > 0 {
		c.SubKinds = subMap
		c.SubKindParents = subParents
	}
	if len(kindSet) >= 2 {
		c.Kinds = kindMap
		c.KindLabels = keys(kindSet)
		kindIdx := indexOf(c.KindLabels)
		kindRows := map[string]int{}
		for _, p := range rows {
			if kind, ok := kindMap[p.Intent]; ok {
				kindRows[kind]++
			}
		}
		var kxs []sparseVec
		var kys []int
		var kKinds []string
		for i, p := range rows {
			kind, ok := kindMap[p.Intent]
			if !ok {
				continue
			}
			kxs = append(kxs, xs[i])
			kys = append(kys, kindIdx[kind])
			kKinds = append(kKinds, kind)
		}
		// The balancing weight: total / (kinds * rows of this
		// kind), so each kind's weights sum to the same
		// total/kinds share.
		kws := make([]float64, len(kxs))
		for i, kind := range kKinds {
			kws[i] = float64(len(kxs)) / (float64(len(kindSet)) * float64(kindRows[kind]))
		}
		c.KindWeights, c.KindBias = fit(kxs, kys, kws, len(c.KindLabels), len(c.Words))
	}
	return c, nil
}

// fit trains a softmax model by seeded SGD on the
// cross-entropy — same epochs, rate, and L2 as a dense
// trainer — over sparse vectors: an update touches only
// the features a row has, and the L2 decay of untouched
// weights is applied lazily, per label, through a decay
// factor (a label's stored weights are its true weights
// divided by the factor; a label whose delta is exactly
// zero is skipped, as the dense loop skipped it). The
// result matches the dense trainer's up to float rounding,
// at a cost proportional to what a line contains rather
// than to the whole feature space — which is what makes
// piece features affordable.
//
// ws holds per-example gradient weights (nil: all ones).
// The kind model trains with balancing weights (see
// TrainWith); the label model passes nil.
func fit(xs []sparseVec, ys []int, ws []float64, nLabels, nFeat int) ([][]float64, []float64) {
	weights := make([][]float64, nLabels)
	for i := range weights {
		weights[i] = make([]float64, nFeat)
	}
	bias := make([]float64, nLabels)
	decay := make([]float64, nLabels)
	for i := range decay {
		decay[i] = 1
	}
	const stepDecay = 1 - trainLR*trainL2

	rng := rand.New(rand.NewSource(trainSeed))
	logits := make([]float64, nLabels)
	for epoch := 0; epoch < trainEpochs; epoch++ {
		order := rng.Perm(len(xs))
		for _, idx := range order {
			x, y := xs[idx], ys[idx]
			for l := 0; l < nLabels; l++ {
				s := bias[l]
				for k, j := range x.idx {
					s += weights[l][j] * decay[l] * x.val[k]
				}
				logits[l] = s
			}
			probs := softmax(logits)
			w := 1.0
			if ws != nil {
				w = ws[idx]
			}
			for l := 0; l < nLabels; l++ {
				delta := probs[l]
				if l == y {
					delta--
				}
				delta *= w
				if delta == 0 {
					continue
				}
				decay[l] *= stepDecay
				inv := 1.0 / decay[l]
				for k, j := range x.idx {
					weights[l][j] -= trainLR * delta * x.val[k] * inv
				}
				bias[l] -= trainLR * delta
			}
		}
	}
	// Materialize the true weights: undo the lazy decay.
	for l := range weights {
		for j := range weights[l] {
			weights[l][j] *= decay[l]
		}
	}
	return weights, bias
}
