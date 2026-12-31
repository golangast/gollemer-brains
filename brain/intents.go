package brain

import (
	"fmt"
	"log"
	"os"
	"sort"
	"strings"

	"github.com/golangast/gollemer-brains/intent"
	"github.com/golangast/gollemer-model/data"
)

// trainIntents fits the intent classifier on every row that
// carries an intent (label-only rows included — they exist
// for exactly this) and writes it as the brain's sidecar,
// <out>.intents.json, where LoadBrain picks it up. When the
// data carries no intents, any sidecar an earlier run left
// at this path is removed: a stale classifier must never be
// mistaken for this brain's.
func trainIntents(pairs []data.Pair, outPath string) error {
	// Pre-corpus-13 merged rows carry a declared job tag
	// (jobtag.go); corpus 13 inputs are already plain. The
	// classifier sidecar trains on plain lines either way,
	// so strip one leading tag before fitting -- the
	// identity on corpus 13 and untagged corpora.
	stripped := make([]data.Pair, len(pairs))
	for i, p := range pairs {
		p.Input = StripJobTag(p.Input)
		stripped[i] = p
	}
	pairs = stripped
	sidecar := intentsPathFor(outPath)
	counts := intent.CountByLabel(pairs)
	if len(counts) == 0 {
		if err := os.Remove(sidecar); err != nil && !os.IsNotExist(err) {
			log.Printf("[train] warning: could not remove stale intent sidecar %s: %v", sidecar, err)
		}
		return nil
	}
	clf, err := intent.Train(pairs, intent.DefaultThreshold)
	if err != nil {
		return err
	}
	if err := clf.Save(sidecar); err != nil {
		return fmt.Errorf("saving intent classifier: %w", err)
	}
	labels := make([]string, 0, len(counts))
	total := 0
	for l, n := range counts {
		labels = append(labels, l)
		total += n
	}
	sort.Strings(labels)
	log.Printf("[train] intents: %d labels from %d rows -> %s", len(labels), total, sidecar)
	for _, l := range labels {
		log.Printf("[train] intent %-16s %d rows", l, counts[l])
	}
	if clf.HasKinds() {
		byKind := map[string][]string{}
		for label, kind := range clf.LabelKinds() {
			byKind[kind] = append(byKind[kind], label)
		}
		kinds := make([]string, 0, len(byKind))
		for k := range byKind {
			sort.Strings(byKind[k])
			kinds = append(kinds, k)
		}
		sort.Strings(kinds)
		log.Printf("[train] kinds: %d kinds over %d labels", len(kinds), len(clf.LabelKinds()))
		for _, k := range kinds {
			log.Printf("[train] kind %-16s %s", k, strings.Join(byKind[k], ", "))
		}
	}
	return nil
}
