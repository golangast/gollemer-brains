package intent

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/golangast/gollemer-brains/bpe"
)

// Save writes the classifier as JSON — the sidecar that
// travels with a brain file (<model>.intents.json).
func (c *Classifier) Save(path string) error {
	raw, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

// Load reads a classifier written by Save. A file whose
// shapes do not agree with itself is an error, never a
// silently half-working classifier. A file with no feature
// scheme record was written before schemes existed: its
// weights were trained over whole words only, and scoring
// it with today's featurizer would quietly change what its
// predictions mean — so it is rejected, with the remedy
// named.
func Load(path string) (*Classifier, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c Classifier
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("intent: bad sidecar %s: %w", path, err)
	}
	if c.Scheme == "" {
		return nil, fmt.Errorf("intent: sidecar %s records no feature scheme — it was written by an older version, and its predictions would not mean what they did; retrain the brain to upgrade its intent classifier", path)
	}
	switch Scheme(c.Scheme) {
	case SchemeWords, SchemeWordsNgrams:
	case SchemeWordsBPE:
		if len(c.Merges) == 0 {
			return nil, fmt.Errorf("intent: sidecar %s uses scheme %q but records no BPE merges", path, c.Scheme)
		}
	default:
		return nil, fmt.Errorf("intent: sidecar %s records unknown feature scheme %q", path, c.Scheme)
	}
	if len(c.Labels) == 0 || len(c.Weights) != len(c.Labels) || len(c.Bias) != len(c.Labels) {
		return nil, fmt.Errorf("intent: sidecar %s has inconsistent shapes (labels=%d weights=%d bias=%d)", path, len(c.Labels), len(c.Weights), len(c.Bias))
	}
	for i, row := range c.Weights {
		if len(row) != len(c.Words) {
			return nil, fmt.Errorf("intent: sidecar %s weight row %d has %d features, want %d", path, i, len(row), len(c.Words))
		}
	}
	if c.HasKinds() {
		if len(c.KindWeights) != len(c.KindLabels) || len(c.KindBias) != len(c.KindLabels) {
			return nil, fmt.Errorf("intent: sidecar %s has inconsistent kind shapes (kinds=%d weights=%d bias=%d)", path, len(c.KindLabels), len(c.KindWeights), len(c.KindBias))
		}
		for i, row := range c.KindWeights {
			if len(row) != len(c.Words) {
				return nil, fmt.Errorf("intent: sidecar %s kind weight row %d has %d features, want %d", path, i, len(row), len(c.Words))
			}
		}
		for label := range c.Kinds {
			if !hasLabel(c.Labels, label) {
				return nil, fmt.Errorf("intent: sidecar %s maps unknown label %q to a kind", path, label)
			}
		}
	}
	for label, sub := range c.SubKinds {
		if !hasLabel(c.Labels, label) {
			return nil, fmt.Errorf("intent: sidecar %s maps unknown label %q to a sub-kind", path, label)
		}
		parent, ok := c.SubKindParents[sub]
		if !ok {
			return nil, fmt.Errorf("intent: sidecar %s records no parent kind for sub-kind %q", path, sub)
		}
		if kind := c.Kinds[label]; kind != "" && kind != parent {
			return nil, fmt.Errorf("intent: sidecar %s puts label %q in kind %q but its sub-kind %q under kind %q", path, label, kind, sub, parent)
		}
	}
	if c.Threshold == 0 {
		c.Threshold = DefaultThreshold
	}
	c.featIdx = indexOf(c.Words)
	if Scheme(c.Scheme) == SchemeWordsBPE {
		c.bpeTok = bpe.FromMerges(c.Merges)
	}
	return &c, nil
}
