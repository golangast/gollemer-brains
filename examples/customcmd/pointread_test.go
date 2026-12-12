package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/golangast/gollemer-brains/brain"
	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/intent"
	"github.com/golangast/gollemer-brains/interpret"
	"github.com/golangast/gollemer-model/data"
)

// The pointread harness: the measurement half of the
// trained-point prototype (examples/pointread). It is a
// test only so it can sit inside this package and drive
// the real pipeline the way main_test.go does; it runs
// only when POINTREAD_MODE asks it to:
//
//	POINTREAD_MODE=emit   go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=score  go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=anchor go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=anchor2-emit  go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=anchor2-score go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=improve-emit  go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=improve-score go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=copy-score    go test ./examples/customcmd/ -run TestPointRead -v
//
// improve is round 3: stepwise training levers (augment
// off, tone-balanced data, confidence-bucketed streams,
// optional slot constraint), tuned on round 2's fresh
// holdout as dev and judged finally on a new frozen
// fresh holdout. Env knobs: POINTREAD_TRAIN=round2|balanced,
// POINTREAD_STREAM=label|bucket, POINTREAD_CUTS=low,high,
// POINTREAD_OUT / POINTREAD_MODEL / POINTREAD_RESULTS
// filenames under examples/pointread, POINTREAD_SETS as a
// comma list (dev,holdout62,fresh42,fresh-new2), and
// POINTREAD_CONSTRAIN=1 for slot-constrained parsing.

// anchor2 is the follow-up experiment: train the read on
// anchor-shaped conversations (anchor-conversations.json:
// one late challenger vs a genuine shift, points declared
// by scenario intent) and judge it against the ANCHORED
// ledger — the shipped rule — not the unanchored tally.
// anchor2-emit writes pointpairs-anchor.jsonl (the
// original 160 train conversations plus the new
// anchor/shift/gray corpus); anchor2-score loads
// pointbrain-anchor.gob and scores trained vs anchored
// ledger on the new fresh holdout (primary), the original
// holdout, and the anchor round's fresh holdout, with
// per-shape subsets on the new fresh set. Results land in
// anchor2-results.json.
//
// anchor scores the session ledger with and without its
// topic anchor (topicAnchor in ledger.go) over the train
// and holdout conversations and the fresh holdout
// (fresh-holdout.json, generated before the anchor was
// wired in — the holdout the anchor's constant was fitted
// on cannot prove it). Every conversation is driven
// through the real pipeline twice, once per anchor value,
// so both tallies see identical reads.
//
// emit drives every generated conversation (train and
// holdout) through the pipeline and writes the noted-read
// streams it actually produced: pointpairs.jsonl (train
// split only — the pointbrain's training file) and
// streams.jsonl (all conversations, for inspection).
// score loads examples/pointread/pointbrain.gob, runs the
// holdout streams through it, and scores the trained read
// against the shipped ledger's standing point on the same
// streams, both against the declared points.
//
// The demo it builds is main()'s wiring with two changes:
// the registry is a scratch copy under ledger-verify (a
// scripted session must never teach into the tree's own
// commands.json), and the sampling dice carry a fixed
// seed so a run can be repeated.

type pointConv struct {
	ID       string   `json:"id"`
	Scenario string   `json:"scenario"`
	Shape    string   `json:"shape"`
	Lines    []string `json:"lines"`
	Point    struct {
		Topic string `json:"topic"`
		Want  string `json:"want"`
		Tone  string `json:"tone"`
	} `json:"point"`
}

type pointResult struct {
	ID       string    `json:"id"`
	Scenario string    `json:"scenario"`
	Stream   []string  `json:"stream"`
	Declared [3]string `json:"declared"` // topic, want, tone
	Ledger   [3]string `json:"ledger"`
	Trained  [3]string `json:"trained,omitempty"`
	RawOut   string    `json:"raw_out,omitempty"`
}

func pointreadRoot() string { return filepath.Join("..", "pointread") }

// buildPointreadDemo wires a demo exactly as main() does,
// over a scratch registry, with fixed-seed dice.
func buildPointreadDemo(t *testing.T) *demo {
	t.Helper()
	root := filepath.Join("..", "..") // repo root, from examples/customcmd
	scratch, err := os.MkdirTemp(filepath.Join("..", "..", "..", "ledger-verify"), "pointread-scratch-")
	if err != nil {
		// Fall back to a scratch dir beside the package if
		// the workspace path does not resolve.
		scratch, err = os.MkdirTemp("", "pointread-scratch-")
		if err != nil {
			t.Fatalf("scratch dir: %v", err)
		}
	}
	t.Cleanup(func() { os.RemoveAll(scratch) })

	regBytes, err := os.ReadFile(filepath.Join("..", "commands.json"))
	if err != nil {
		t.Fatalf("read registry: %v", err)
	}
	regPath := filepath.Join(scratch, "commands.json")
	if err := os.WriteFile(regPath, regBytes, 0o644); err != nil {
		t.Fatalf("write scratch registry: %v", err)
	}
	reg, err := cmdmatch.LoadRegistry(regPath)
	if err != nil {
		t.Fatalf("load scratch registry: %v", err)
	}

	extractor, err := brain.LoadBrain(filepath.Join(root, "custombrain.gob"))
	if err != nil {
		t.Fatalf("load extractor brain: %v", err)
	}

	d := &demo{
		registryPath: regPath,
		reg:          reg,
		matcher:      cmdmatch.NewMatcher(reg),
		regStamp:     stampOf(regPath),
		out:          &bytes.Buffer{},
		arbitrate:    true,
	}
	rng := rand.New(rand.NewSource(1))

	pairs, err := data.LoadPairs(filepath.Join(root, "examples", "pairs.jsonl"))
	if err != nil {
		t.Fatalf("load pairs: %v", err)
	}
	clf, err := intent.Train(pairs, intent.DefaultThreshold)
	if err != nil {
		t.Fatalf("train classifier: %v", err)
	}
	d.clf = clf
	d.chatGists = modalGists(pairs)

	if fr, err := loadReplyFrames(filepath.Join(root, "examples", "replyframes.jsonl")); err == nil {
		d.frames = fr
	}
	if pol, err := loadPolicy(filepath.Join(root, "examples", "policy.json")); err == nil {
		d.policy = pol
	}
	if onto, err := interpret.LoadOntology(filepath.Join(root, "examples", "ontology.json")); err == nil {
		if v := onto.Validate(d.reg, d.clf); len(v) == 0 {
			d.checker = interpret.NewChecker(onto)
		}
	}
	if cb, err := brain.LoadBrain(filepath.Join(root, "brain.gob")); err == nil {
		cb.FixTypos = true
		d.chatAnswer = func(line string) (string, error) {
			checked, err := cb.AnswerChecked(line, rng)
			if err == nil && strings.TrimSpace(checked) != "" {
				return checked, nil
			}
			return cb.Answer(line)
		}
	}
	if fb, err := brain.LoadBrain(filepath.Join(root, "filebrain.gob")); err == nil && fb.Intents != nil {
		d.filePredict = fb.Intents.Predict
		d.fileExtract = func(line string) (string, error) {
			checked, err := fb.AnswerChecked(line, rng)
			if err == nil {
				if _, ok := cleanFileName(checked); ok {
					return checked, nil
				}
			}
			return fb.Answer(line)
		}
	}
	d.extract = func(line string) (string, error) {
		checked, err := extractor.AnswerChecked(line, rng)
		if err == nil && cleanValues(checked) {
			return checked, nil
		}
		return extractor.Answer(line)
	}
	// Every prompt the pipeline asks mid-line (teach
	// offers, near-tie picks) gets the blank answer: skip.
	d.nextLine = func(string) (string, bool) { return "", true }
	return d
}

// runConversation handles one conversation's lines on a
// freshly reset session and returns the noted-read stream
// (labels only — confidences stay out of the stream; see
// examples/pointread/README.md) and the ledger's standing
// point for it.
func runConversation(d *demo, lines []string) (stream []string, ledger [3]string) {
	return runConversationAnchor(d, lines, 0)
}

// runConversationAnchor is runConversation with the
// ledger's topic anchor set before the first line:
// anchor 1.0 is the unanchored tally, topicAnchor the
// shipped one, 0 the ledger's own default.
func runConversationAnchor(d *demo, lines []string, anchor float64) (stream []string, ledger [3]string) {
	d.ledger = &sessionLedger{
		weights: map[string]float64{},
		buckets: map[string]string{},
		anchor:  anchor,
	}
	d.objects = nil
	d.lastPresent = nil
	d.pendingRun = nil
	for _, line := range lines {
		if !d.handle(line) {
			break
		}
	}
	l := d.ledgerFor()
	for _, r := range l.notedReads() {
		if r.label != "" {
			stream = append(stream, r.label)
		}
	}
	top := func(bucket string) string {
		if s := l.standing(bucket, 1); len(s) > 0 {
			return s[0]
		}
		return "none"
	}
	return stream, [3]string{top(bucketTopic), top(bucketWant), top(bucketTone)}
}

func pointString(p [3]string) string {
	return fmt.Sprintf("topic %s want %s tone %s", p[0], p[1], p[2])
}

// parsePoint reads a trained point string back into its
// three slots; a slot whose marker never appears parses
// as "" (which matches nothing, not even "none").
func parsePoint(raw string) [3]string {
	var out [3]string
	fields := strings.Fields(raw)
	for i, f := range fields {
		if i+1 >= len(fields) {
			break
		}
		switch f {
		case "topic":
			out[0] = fields[i+1]
		case "want":
			out[1] = fields[i+1]
		case "tone":
			out[2] = fields[i+1]
		}
	}
	return out
}

func TestPointRead(t *testing.T) {
	mode := os.Getenv("POINTREAD_MODE")
	if mode != "emit" && mode != "score" && mode != "anchor" &&
		mode != "anchor2-emit" && mode != "anchor2-score" &&
		mode != "improve-emit" && mode != "improve-score" &&
		mode != "copy-score" && mode != "expand-score" &&
		mode != "bigger-score" && mode != "huge-score" {
		t.Skip("pointread harness: set POINTREAD_MODE=emit|score|anchor|anchor2-emit|anchor2-score|improve-emit|improve-score|copy-score|expand-score|bigger-score|huge-score to run")
	}
	raw, err := os.ReadFile(filepath.Join(pointreadRoot(), "conversations.json"))
	if err != nil {
		t.Fatalf("read conversations: %v", err)
	}
	var corpus struct {
		Train   []pointConv `json:"train"`
		Holdout []pointConv `json:"holdout"`
	}
	if err := json.Unmarshal(raw, &corpus); err != nil {
		t.Fatalf("parse conversations: %v", err)
	}

	start := time.Now()
	d := buildPointreadDemo(t)
	t.Logf("demo wired in %s", time.Since(start).Round(time.Second))

	if mode == "anchor" {
		scoreAnchor(t, d, corpus.Train, corpus.Holdout)
		return
	}
	if mode == "anchor2-emit" || mode == "anchor2-score" {
		runAnchor2(t, d, mode, corpus.Train, corpus.Holdout)
		return
	}
	if mode == "improve-emit" || mode == "improve-score" {
		runImprove(t, d, mode, corpus.Train, corpus.Holdout)
		return
	}
	if mode == "copy-score" {
		runCopy(t, d, corpus.Holdout)
		return
	}
	if mode == "expand-score" {
		runExpand(t, d, corpus.Holdout,
			"pointbrain-expand.gob", "pointbrain-copy2.gob",
			"expand-results.json", "expand", "copy2")
		return
	}
	if mode == "bigger-score" {
		// Round 6: the bigger model (256/512, gentler
		// recipe) against the expanded-round model as
		// control, same frozen sets as expand-score.
		// POINTREAD_BIGGER_MODEL / _RESULTS override the
		// filenames (the fixed-engine rerun scores through
		// the same mode under its own names).
		modelFile := os.Getenv("POINTREAD_BIGGER_MODEL")
		if modelFile == "" {
			modelFile = "pointbrain-bigger.gob"
		}
		resultsFile := os.Getenv("POINTREAD_BIGGER_RESULTS")
		if resultsFile == "" {
			resultsFile = "bigger-results.json"
		}
		runExpand(t, d, corpus.Holdout,
			modelFile, "pointbrain-expand.gob",
			resultsFile, "bigger", "expand")
		return
	}
	if mode == "huge-score" {
		// Round 7: the huge model (512/1024, gentler
		// recipe still) against the bigger model
		// (256/512) as control, same frozen sets as
		// expand-score. The control is optional: where
		// pointbrain-bigger.gob does not exist (it is
		// gitignored; John's desktop trained huge without
		// it), huge scores against the anchored ledger
		// only. POINTREAD_HUGE_MODEL / _RESULTS override
		// the filenames.
		modelFile := os.Getenv("POINTREAD_HUGE_MODEL")
		if modelFile == "" {
			modelFile = "pointbrain-huge.gob"
		}
		resultsFile := os.Getenv("POINTREAD_HUGE_RESULTS")
		if resultsFile == "" {
			resultsFile = "huge-results.json"
		}
		runExpand(t, d, corpus.Holdout,
			modelFile, "pointbrain-bigger.gob",
			resultsFile, "huge", "bigger")
		return
	}

	run := func(convs []pointConv) []pointResult {
		var results []pointResult
		for _, c := range convs {
			stream, ledger := runConversation(d, c.Lines)
			results = append(results, pointResult{
				ID: c.ID, Scenario: c.Scenario, Stream: stream,
				Declared: [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone},
				Ledger:   ledger,
			})
		}
		return results
	}

	if mode == "emit" {
		var buf bytes.Buffer
		for _, r := range run(corpus.Train) {
			row, _ := json.Marshal(map[string]string{
				"input":  strings.Join(r.Stream, " "),
				"output": pointString(r.Declared),
			})
			buf.Write(row)
			buf.WriteByte('\n')
		}
		if err := os.WriteFile(filepath.Join(pointreadRoot(), "pointpairs.jsonl"), buf.Bytes(), 0o644); err != nil {
			t.Fatalf("write pointpairs: %v", err)
		}
		hold := run(corpus.Holdout)
		var sbuf bytes.Buffer
		for _, r := range hold {
			row, _ := json.Marshal(r)
			sbuf.Write(row)
			sbuf.WriteByte('\n')
		}
		if err := os.WriteFile(filepath.Join(pointreadRoot(), "streams-holdout.jsonl"), sbuf.Bytes(), 0o644); err != nil {
			t.Fatalf("write streams: %v", err)
		}
		t.Logf("emit: %d train pairs, %d holdout streams", len(corpus.Train), len(corpus.Holdout))
		return
	}

	// score mode
	pb, err := brain.LoadBrain(filepath.Join(pointreadRoot(), "pointbrain.gob"))
	if err != nil {
		t.Fatalf("load pointbrain: %v", err)
	}
	results := run(corpus.Holdout)
	slotNames := [3]string{"topic", "want", "tone"}
	var ledgerHits, trainedHits [3]int
	var ledgerAll, trainedAll int
	for i := range results {
		r := &results[i]
		r.RawOut = mustAnswer(t, pb, strings.Join(r.Stream, " "))
		r.Trained = parsePoint(r.RawOut)
		la, ta := true, true
		for s := 0; s < 3; s++ {
			if r.Ledger[s] == r.Declared[s] {
				ledgerHits[s]++
			} else {
				la = false
			}
			if r.Trained[s] == r.Declared[s] {
				trainedHits[s]++
			} else {
				ta = false
			}
		}
		if la {
			ledgerAll++
		}
		if ta {
			trainedAll++
		}
	}
	n := len(results)
	t.Logf("holdout: %d conversations", n)
	for s := 0; s < 3; s++ {
		t.Logf("%-6s ledger %d/%d   trained %d/%d", slotNames[s], ledgerHits[s], n, trainedHits[s], n)
	}
	t.Logf("all-three  ledger %d/%d   trained %d/%d", ledgerAll, n, trainedAll, n)

	out, _ := json.MarshalIndent(results, "", " ")
	if err := os.WriteFile(filepath.Join(pointreadRoot(), "holdout-results.json"), out, 0o644); err != nil {
		t.Fatalf("write results: %v", err)
	}
}

// anchorRow is one conversation's anchored-vs-unanchored
// record, written to anchor-results.json for inspection.
type anchorRow struct {
	Set        string    `json:"set"`
	ID         string    `json:"id"`
	Scenario   string    `json:"scenario"`
	Stream     []string  `json:"stream"`
	Declared   [3]string `json:"declared"`
	Unanchored [3]string `json:"unanchored"`
	Anchored   [3]string `json:"anchored"`
}

// scoreAnchor drives every conversation through the real
// pipeline twice — anchor 1.0 (the unanchored tally) and
// topicAnchor (the shipped ledger) — and scores both
// against the declared points: the pointread train and
// holdout sets, and the fresh holdout generated before
// the anchor existed. The fresh arcs are also tallied
// separately: they are the anchor's motivating shape,
// and the headline fresh number should not silently
// include them.
func scoreAnchor(t *testing.T, d *demo, train, holdout []pointConv) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(pointreadRoot(), "fresh-holdout.json"))
	if err != nil {
		t.Fatalf("read fresh holdout: %v", err)
	}
	var freshCorpus struct {
		Fresh []pointConv `json:"fresh"`
	}
	if err := json.Unmarshal(raw, &freshCorpus); err != nil {
		t.Fatalf("parse fresh holdout: %v", err)
	}

	sets := []struct {
		name  string
		convs []pointConv
	}{
		{"train", train},
		{"holdout", holdout},
		{"fresh", freshCorpus.Fresh},
	}
	slotNames := [3]string{"topic", "want", "tone"}
	var rows []anchorRow
	for _, set := range sets {
		var unHits, anHits [3]int
		var unAll, anAll int
		for _, c := range set.convs {
			declared := [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone}
			stream, un := runConversationAnchor(d, c.Lines, 1.0)
			_, an := runConversationAnchor(d, c.Lines, topicAnchor)
			rows = append(rows, anchorRow{
				Set: set.name, ID: c.ID, Scenario: c.Scenario,
				Stream: stream, Declared: declared,
				Unanchored: un, Anchored: an,
			})
			ua, aa := true, true
			for s := 0; s < 3; s++ {
				if un[s] == declared[s] {
					unHits[s]++
				} else {
					ua = false
				}
				if an[s] == declared[s] {
					anHits[s]++
				} else {
					aa = false
				}
			}
			if ua {
				unAll++
			}
			if aa {
				anAll++
			}
		}
		n := len(set.convs)
		t.Logf("%s: %d conversations", set.name, n)
		for s := 0; s < 3; s++ {
			t.Logf("  %-6s unanchored %d/%d   anchored %d/%d", slotNames[s], unHits[s], n, anHits[s], n)
		}
		t.Logf("  all-three  unanchored %d/%d   anchored %d/%d", unAll, n, anAll, n)
	}
	// The fresh arcs on their own, and the fresh set
	// without them.
	for _, sub := range []struct {
		name string
		keep func(anchorRow) bool
	}{
		{"fresh arcs only", func(r anchorRow) bool { return r.Set == "fresh" && r.Scenario == "fresh-arc" }},
		{"fresh without arcs", func(r anchorRow) bool { return r.Set == "fresh" && r.Scenario != "fresh-arc" }},
	} {
		var unHits, anHits [3]int
		var unAll, anAll, n int
		for _, r := range rows {
			if !sub.keep(r) {
				continue
			}
			n++
			ua, aa := true, true
			for s := 0; s < 3; s++ {
				if r.Unanchored[s] == r.Declared[s] {
					unHits[s]++
				} else {
					ua = false
				}
				if r.Anchored[s] == r.Declared[s] {
					anHits[s]++
				} else {
					aa = false
				}
			}
			if ua {
				unAll++
			}
			if aa {
				anAll++
			}
		}
		t.Logf("%s: %d conversations", sub.name, n)
		for s := 0; s < 3; s++ {
			t.Logf("  %-6s unanchored %d/%d   anchored %d/%d", slotNames[s], unHits[s], n, anHits[s], n)
		}
		t.Logf("  all-three  unanchored %d/%d   anchored %d/%d", unAll, n, anAll, n)
	}
	// Every conversation where the anchor changed the
	// topic answer, named — gains and losses alike.
	for _, r := range rows {
		if r.Unanchored[0] != r.Anchored[0] {
			t.Logf("topic changed %s/%s: declared %s, unanchored %s, anchored %s (stream %v)",
				r.Set, r.ID, r.Declared[0], r.Unanchored[0], r.Anchored[0], r.Stream)
		}
	}
	out, _ := json.MarshalIndent(rows, "", " ")
	if err := os.WriteFile(filepath.Join(pointreadRoot(), "anchor-results.json"), out, 0o644); err != nil {
		t.Fatalf("write anchor results: %v", err)
	}
}

// anchor2Row is one conversation's trained-vs-anchored
// record, written to anchor2-results.json.
type anchor2Row struct {
	Set      string    `json:"set"`
	ID       string    `json:"id"`
	Scenario string    `json:"scenario"`
	Shape    string    `json:"shape"`
	Stream   []string  `json:"stream"`
	Declared [3]string `json:"declared"`
	Ledger   [3]string `json:"ledger"` // the ANCHORED ledger
	Trained  [3]string `json:"trained"`
	RawOut   string    `json:"raw_out"`
}

func loadAnchorCorpus(t *testing.T) (trainNew, fresh []pointConv) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(pointreadRoot(), "anchor-conversations.json"))
	if err != nil {
		t.Fatalf("read anchor conversations: %v", err)
	}
	var corpus struct {
		TrainNew []pointConv `json:"train_new"`
		Fresh    []pointConv `json:"fresh"`
	}
	if err := json.Unmarshal(raw, &corpus); err != nil {
		t.Fatalf("parse anchor conversations: %v", err)
	}
	return corpus.TrainNew, corpus.Fresh
}

func loadFresh42(t *testing.T) []pointConv {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(pointreadRoot(), "fresh-holdout.json"))
	if err != nil {
		t.Fatalf("read fresh holdout: %v", err)
	}
	var corpus struct {
		Fresh []pointConv `json:"fresh"`
	}
	if err := json.Unmarshal(raw, &corpus); err != nil {
		t.Fatalf("parse fresh holdout: %v", err)
	}
	return corpus.Fresh
}

// runAnchor2 drives the anchor-trained experiment:
// anchor2-emit writes the training pairs (original train
// + new anchor/shift/gray corpus, streams from the real
// pipeline, declared points as targets); anchor2-score
// judges pointbrain-anchor.gob against the anchored
// ledger on the new fresh holdout (primary), the original
// holdout, and the anchor round's fresh holdout.
func runAnchor2(t *testing.T, d *demo, mode string, train, holdout []pointConv) {
	t.Helper()
	trainNew, freshNew := loadAnchorCorpus(t)

	if mode == "anchor2-emit" {
		all := append(append([]pointConv{}, train...), trainNew...)
		var buf bytes.Buffer
		for _, c := range all {
			stream, _ := runConversation(d, c.Lines)
			row, _ := json.Marshal(map[string]string{
				"input":  strings.Join(stream, " "),
				"output": pointString([3]string{c.Point.Topic, c.Point.Want, c.Point.Tone}),
			})
			buf.Write(row)
			buf.WriteByte('\n')
		}
		if err := os.WriteFile(filepath.Join(pointreadRoot(), "pointpairs-anchor.jsonl"), buf.Bytes(), 0o644); err != nil {
			t.Fatalf("write pointpairs-anchor: %v", err)
		}
		t.Logf("anchor2-emit: %d train pairs (%d original + %d new)", len(all), len(train), len(trainNew))
		return
	}

	pb, err := brain.LoadBrain(filepath.Join(pointreadRoot(), "pointbrain-anchor.gob"))
	if err != nil {
		t.Fatalf("load pointbrain-anchor: %v", err)
	}
	sets := []struct {
		name  string
		convs []pointConv
	}{
		{"fresh-new", freshNew},
		{"holdout62", holdout},
		{"fresh42", loadFresh42(t)},
	}
	slotNames := [3]string{"topic", "want", "tone"}
	var rows []anchor2Row
	score := func(name string, subset []anchor2Row) {
		var lHits, tHits [3]int
		var lAll, tAll int
		for _, r := range subset {
			la, ta := true, true
			for s := 0; s < 3; s++ {
				if r.Ledger[s] == r.Declared[s] {
					lHits[s]++
				} else {
					la = false
				}
				if r.Trained[s] == r.Declared[s] {
					tHits[s]++
				} else {
					ta = false
				}
			}
			if la {
				lAll++
			}
			if ta {
				tAll++
			}
		}
		n := len(subset)
		t.Logf("%s: %d conversations", name, n)
		for s := 0; s < 3; s++ {
			t.Logf("  %-6s anchored %d/%d   trained %d/%d", slotNames[s], lHits[s], n, tHits[s], n)
		}
		t.Logf("  all-three  anchored %d/%d   trained %d/%d", lAll, n, tAll, n)
	}
	for _, set := range sets {
		var subset []anchor2Row
		for _, c := range set.convs {
			stream, ledger := runConversationAnchor(d, c.Lines, topicAnchor)
			raw := mustAnswer(t, pb, strings.Join(stream, " "))
			row := anchor2Row{
				Set: set.name, ID: c.ID, Scenario: c.Scenario, Shape: c.Shape,
				Stream:   stream,
				Declared: [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone},
				Ledger:   ledger,
				Trained:  parsePoint(raw),
				RawOut:   raw,
			}
			subset = append(subset, row)
			rows = append(rows, row)
			if c.ID == "holdout-johns-arc" || c.ID == "holdout-demo2-shift" {
				t.Logf("%s stream %v declared %v anchored %v trained-raw %q",
					c.ID, stream, row.Declared, ledger, raw)
			}
		}
		score(set.name, subset)
	}
	// Per-shape subsets on the new fresh holdout: does the
	// trained read hold the opener on anchor cases, move
	// on shift cases, and what does it do in the gray zone?
	for _, shape := range []string{"anchor", "shift", "gray", "plain"} {
		var subset []anchor2Row
		for _, r := range rows {
			if r.Set == "fresh-new" && r.Shape == shape {
				subset = append(subset, r)
			}
		}
		if len(subset) > 0 {
			score("fresh-new/"+shape, subset)
		}
	}
	// Every trained miss on the primary set, named.
	for _, r := range rows {
		if r.Set == "fresh-new" && r.Trained != r.Declared {
			t.Logf("trained miss %s (%s): stream %v declared %v anchored %v trained %v raw %q",
				r.ID, r.Shape, r.Stream, r.Declared, r.Ledger, r.Trained, r.RawOut)
		}
	}
	out, _ := json.MarshalIndent(rows, "", " ")
	if err := os.WriteFile(filepath.Join(pointreadRoot(), "anchor2-results.json"), out, 0o644); err != nil {
		t.Fatalf("write anchor2 results: %v", err)
	}
}

func mustAnswer(t *testing.T, b *brain.Brain, input string) string {
	t.Helper()
	ans, err := b.Answer(input)
	if err != nil {
		t.Fatalf("pointbrain answer: %v", err)
	}
	return ans
}

// ---------- round 3: training-improvement levers ----------

type improveRow struct {
	Set         string    `json:"set"`
	ID          string    `json:"id"`
	Scenario    string    `json:"scenario"`
	Shape       string    `json:"shape"`
	Stream      []string  `json:"stream"`
	Confidences []float64 `json:"confidences"`
	Declared    [3]string `json:"declared"`
	Ledger      [3]string `json:"ledger"`
	Trained     [3]string `json:"trained"`
	RawOut      string    `json:"raw_out"`
}

func loadImproveCorpus(t *testing.T) (trainAdd []pointConv, omit map[string]bool, freshNew2 []pointConv) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(pointreadRoot(), "improve-conversations.json"))
	if err != nil {
		t.Fatalf("read improve conversations: %v", err)
	}
	var corpus struct {
		TrainAdd []pointConv `json:"train_add"`
		OmitIDs  []string    `json:"omit_none_ids"`
	}
	if err := json.Unmarshal(raw, &corpus); err != nil {
		t.Fatalf("parse improve conversations: %v", err)
	}
	omit = map[string]bool{}
	for _, id := range corpus.OmitIDs {
		omit[id] = true
	}
	raw, err = os.ReadFile(filepath.Join(pointreadRoot(), "improve-fresh-holdout.json"))
	if err != nil {
		t.Fatalf("read improve fresh holdout: %v", err)
	}
	var freshCorpus struct {
		Fresh []pointConv `json:"fresh"`
	}
	if err := json.Unmarshal(raw, &freshCorpus); err != nil {
		t.Fatalf("parse improve fresh holdout: %v", err)
	}
	return corpus.TrainAdd, omit, freshCorpus.Fresh
}

// runConversationReads is runConversationAnchor with the
// full noted reads (label + confidence + kind) returned,
// for confidence-bucketed streams.
func runConversationReads(d *demo, lines []string) (reads []intentRead, ledger [3]string) {
	d.ledger = &sessionLedger{
		weights: map[string]float64{},
		buckets: map[string]string{},
		anchor:  topicAnchor,
	}
	d.objects = nil
	d.lastPresent = nil
	d.pendingRun = nil
	for _, line := range lines {
		if !d.handle(line) {
			break
		}
	}
	l := d.ledgerFor()
	for _, r := range l.notedReads() {
		if r.label != "" {
			reads = append(reads, r)
		}
	}
	top := func(bucket string) string {
		if s := l.standing(bucket, 1); len(s) > 0 {
			return s[0]
		}
		return "none"
	}
	return reads, [3]string{top(bucketTopic), top(bucketWant), top(bucketTone)}
}

func bucketToken(r intentRead, cuts [2]float64) string {
	switch {
	case r.conf < cuts[0]:
		return r.label + "@low"
	case r.conf < cuts[1]:
		return r.label + "@med"
	default:
		return r.label + "@high"
	}
}

func streamTokens(reads []intentRead, stream string, cuts [2]float64) []string {
	out := make([]string, 0, len(reads))
	for _, r := range reads {
		if stream == "bucket" {
			out = append(out, bucketToken(r, cuts))
		} else {
			out = append(out, r.label)
		}
	}
	return out
}

func parseCuts(t *testing.T) ([2]float64, bool) {
	t.Helper()
	raw := os.Getenv("POINTREAD_CUTS")
	if raw == "" {
		return [2]float64{}, false
	}
	parts := strings.Split(raw, ",")
	if len(parts) != 2 {
		t.Fatalf("POINTREAD_CUTS %q: want low,high", raw)
	}
	var cuts [2]float64
	for i, p := range parts {
		v, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil {
			t.Fatalf("POINTREAD_CUTS %q: %v", raw, err)
		}
		cuts[i] = v
	}
	return cuts, true
}

// constrainPoint is lever D: each slot is restricted to
// labels valid for that slot in the declared schema.
// Invalid want/tone fall back to none; an invalid topic
// falls back to the most frequent topic-bucket label in
// the stream (ties: latest occurrence), then to the
// first stream label, then none. It never consults the
// ledger's answer.
func constrainPoint(p [3]string, reads []intentRead, valid [3]map[string]bool) [3]string {
	out := p
	if !valid[0][out[0]] {
		counts := map[string]int{}
		last := map[string]int{}
		for i, r := range reads {
			if bucket, ok := ledgerBucketFor(r); ok && bucket == bucketTopic {
				counts[r.label]++
				last[r.label] = i
			}
		}
		best, bestCount, bestLast := "", -1, -1
		for label, n := range counts {
			if n > bestCount || (n == bestCount && last[label] > bestLast) {
				best, bestCount, bestLast = label, n, last[label]
			}
		}
		if best == "" && len(reads) > 0 {
			best = reads[0].label
		}
		if best == "" {
			best = "none"
		}
		out[0] = best
	}
	if !valid[1][out[1]] {
		out[1] = "none"
	}
	if !valid[2][out[2]] {
		out[2] = "none"
	}
	return out
}

func runImprove(t *testing.T, d *demo, mode string, train, holdout []pointConv) {
	t.Helper()
	trainNew, freshNew := loadAnchorCorpus(t)
	trainAdd, omit, freshNew2 := loadImproveCorpus(t)
	stream := os.Getenv("POINTREAD_STREAM")
	if stream == "" {
		stream = "label"
	}
	if stream != "label" && stream != "bucket" {
		t.Fatalf("POINTREAD_STREAM %q: want label|bucket", stream)
	}
	cuts, cutsSet := parseCuts(t)

	round2Train := append(append([]pointConv{}, train...), trainNew...)
	var balancedTrain []pointConv
	for _, c := range train {
		if !omit[c.ID] {
			balancedTrain = append(balancedTrain, c)
		}
	}
	balancedTrain = append(balancedTrain, trainNew...)
	balancedTrain = append(balancedTrain, trainAdd...)

	if mode == "improve-emit" {
		which := os.Getenv("POINTREAD_TRAIN")
		if which == "" {
			which = "round2"
		}
		var convs []pointConv
		switch which {
		case "round2":
			convs = round2Train
		case "balanced":
			convs = balancedTrain
		default:
			t.Fatalf("POINTREAD_TRAIN %q: want round2|balanced", which)
		}
		type emitted struct {
			conv  pointConv
			reads []intentRead
		}
		var all []emitted
		var confs []float64
		for _, c := range convs {
			reads, _ := runConversationReads(d, c.Lines)
			all = append(all, emitted{c, reads})
			for _, r := range reads {
				confs = append(confs, r.conf)
			}
		}
		if stream == "bucket" && !cutsSet {
			sort.Float64s(confs)
			cuts = [2]float64{
				confs[len(confs)/3],
				confs[2*len(confs)/3],
			}
			t.Logf("bucket cuts from training tertiles: low<%.4f med<%.4f high>=%.4f (n=%d, min=%.4f max=%.4f)",
				cuts[0], cuts[1], cuts[1], len(confs), confs[0], confs[len(confs)-1])
		}
		outName := os.Getenv("POINTREAD_OUT")
		if outName == "" {
			outName = "pointpairs-improve.jsonl"
		}
		var buf bytes.Buffer
		for _, e := range all {
			row, _ := json.Marshal(map[string]string{
				"input": strings.Join(streamTokens(e.reads, stream, cuts), " "),
				"output": pointString([3]string{
					e.conv.Point.Topic, e.conv.Point.Want, e.conv.Point.Tone}),
			})
			buf.Write(row)
			buf.WriteByte('\n')
		}
		if err := os.WriteFile(filepath.Join(pointreadRoot(), outName), buf.Bytes(), 0o644); err != nil {
			t.Fatalf("write improve pairs: %v", err)
		}
		t.Logf("improve-emit: train=%s stream=%s pairs=%d out=%s cuts=%v",
			which, stream, len(all), outName, cuts)
		return
	}

	// improve-score
	if stream == "bucket" && !cutsSet {
		t.Fatalf("bucket scoring needs POINTREAD_CUTS from the emit run")
	}
	modelName := os.Getenv("POINTREAD_MODEL")
	if modelName == "" {
		modelName = "pointbrain-anchor.gob"
	}
	pb, err := brain.LoadBrain(filepath.Join(pointreadRoot(), modelName))
	if err != nil {
		t.Fatalf("load %s: %v", modelName, err)
	}
	setNames := os.Getenv("POINTREAD_SETS")
	if setNames == "" {
		setNames = "dev"
	}
	allSets := map[string][]pointConv{
		"dev":        freshNew,
		"holdout62":  holdout,
		"fresh42":    loadFresh42(t),
		"fresh-new2": freshNew2,
	}
	// Valid slot labels from the declared schema across
	// all training corpora (never from a judged set).
	valid := [3]map[string]bool{{}, {}, {}}
	for _, convs := range [][]pointConv{round2Train, trainAdd} {
		for _, c := range convs {
			valid[0][c.Point.Topic] = true
			valid[1][c.Point.Want] = true
			valid[2][c.Point.Tone] = true
		}
	}
	valid[1]["none"] = true
	valid[2]["none"] = true
	constrain := os.Getenv("POINTREAD_CONSTRAIN") == "1"

	slotNames := [3]string{"topic", "want", "tone"}
	var rows []improveRow
	score := func(name string, subset []improveRow) {
		var lHits, tHits [3]int
		var lAll, tAll, invalid int
		for _, r := range subset {
			la, ta := true, true
			for s := 0; s < 3; s++ {
				if r.Ledger[s] == r.Declared[s] {
					lHits[s]++
				} else {
					la = false
				}
				if r.Trained[s] == r.Declared[s] {
					tHits[s]++
				} else {
					ta = false
				}
				if !valid[s][r.Trained[s]] {
					invalid++
				}
			}
			if la {
				lAll++
			}
			if ta {
				tAll++
			}
		}
		n := len(subset)
		t.Logf("%s: %d conversations", name, n)
		for s := 0; s < 3; s++ {
			t.Logf("  %-6s anchored %d/%d   trained %d/%d", slotNames[s], lHits[s], n, tHits[s], n)
		}
		t.Logf("  all-three  anchored %d/%d   trained %d/%d   invalid-slots %d",
			lAll, n, tAll, n, invalid)
	}
	for _, name := range strings.Split(setNames, ",") {
		name = strings.TrimSpace(name)
		convs, ok := allSets[name]
		if !ok {
			t.Fatalf("POINTREAD_SETS: unknown set %q", name)
		}
		var subset []improveRow
		for _, c := range convs {
			reads, ledger := runConversationReads(d, c.Lines)
			tokens := streamTokens(reads, stream, cuts)
			raw := mustAnswer(t, pb, strings.Join(tokens, " "))
			trained := parsePoint(raw)
			if constrain {
				trained = constrainPoint(trained, reads, valid)
			}
			confs := make([]float64, len(reads))
			for i, r := range reads {
				confs[i] = r.conf
			}
			row := improveRow{
				Set: name, ID: c.ID, Scenario: c.Scenario, Shape: c.Shape,
				Stream: tokens, Confidences: confs,
				Declared: [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone},
				Ledger:   ledger,
				Trained:  trained,
				RawOut:   raw,
			}
			subset = append(subset, row)
			rows = append(rows, row)
			if c.ID == "holdout-johns-arc" || c.ID == "holdout-demo2-shift" {
				t.Logf("%s stream %v declared %v anchored %v trained %v raw %q",
					c.ID, tokens, row.Declared, ledger, trained, raw)
			}
		}
		score(name, subset)
		for _, shape := range []string{"anchor", "shift", "gray", "plain"} {
			var sub []improveRow
			for _, r := range subset {
				if r.Shape == shape {
					sub = append(sub, r)
				}
			}
			if len(sub) > 0 {
				score(name+"/"+shape, sub)
			}
		}
		for _, r := range subset {
			if r.Trained != r.Declared {
				t.Logf("trained miss %s/%s (%s): stream %v declared %v anchored %v trained %v raw %q",
					name, r.ID, r.Shape, r.Stream, r.Declared, r.Ledger, r.Trained, r.RawOut)
			}
		}
	}
	resultsName := os.Getenv("POINTREAD_RESULTS")
	if resultsName == "" {
		resultsName = "improve-results.json"
	}
	out, _ := json.MarshalIndent(rows, "", " ")
	if err := os.WriteFile(filepath.Join(pointreadRoot(), resultsName), out, 0o644); err != nil {
		t.Fatalf("write improve results: %v", err)
	}
	t.Logf("improve-score: model=%s stream=%s cuts=%v constrain=%v sets=%s results=%s",
		modelName, stream, cuts, constrain, setNames, resultsName)
}

// ---------- round 4: copy + novel-label training ----------
//
// The improvement round's wall: a label absent from training
// encodes to the UNK id, the pointer-generator's copy mass
// lands on that id, and renderReply breaks on UNK — the raw
// output truncates to "topic". The engine's own answer is the
// indexed-UNK discipline (seq2seq PredictPtrGenVerbatimIndexed):
// each distinct unknown becomes unk1..unk8 by first appearance,
// the model learns "copy the k-th unknown", and decoding
// substitutes the surface word back. That decoder exists on the
// base Seq2Seq only, not on the LayersModel brains answer
// through, so this harness applies the same encoding/restore
// around the brain — the read's input/output encoding, like
// round 3's bucket tokens. Training pairs carry the placeholders
// as ordinary tokens (gen_copy_conversations.py), so emitting
// unk<k> is a practiced act, not a decode-time trick.

type copyRow struct {
	Set      string    `json:"set"`
	ID       string    `json:"id"`
	Scenario string    `json:"scenario"`
	Shape    string    `json:"shape"`
	Stream   []string  `json:"stream"`
	Declared [3]string `json:"declared"`
	Ledger   [3]string `json:"ledger"`
	Copy     [3]string `json:"copy"`
	CopyRaw  string    `json:"copy_raw"`
	Control  [3]string `json:"control"`
	CtrlRaw  string    `json:"control_raw"`
}

// indexedEncode renders a stream for the copy model: labels in
// the model's vocabulary stay, each distinct label outside it
// becomes unk1..unk8 by first appearance. Returns the encoded
// stream and the placeholder->surface restore map.
func indexedEncode(b *brain.Brain, stream, kinds []string) ([]string, map[string]string) {
	vocab := b.Model.Base.OutputVocab.WordToToken
	restore := map[string]string{}
	seen := map[string]string{}
	out := make([]string, 0, len(stream))
	for i, lab := range stream {
		if _, ok := vocab[lab]; ok {
			out = append(out, lab)
			continue
		}
		if ph, ok := seen[lab]; ok {
			out = append(out, ph)
			continue
		}
		if len(seen) >= 8 {
			out = append(out, lab) // beyond the indexed discipline: plain UNK
			continue
		}
		ph := fmt.Sprintf("unk%d", len(seen)+1)
		if kinds != nil && i < len(kinds) && kinds[i] != "" {
			ph += "_" + kinds[i]
		}
		seen[lab] = ph
		restore[ph] = lab
		out = append(out, ph)
	}
	return out, restore
}

// indexedRestore substitutes surface labels back into a parsed
// point; a placeholder the stream never carried stays as-is
// (it matches nothing, which is the honest score).
func indexedRestore(p [3]string, restore map[string]string) [3]string {
	out := p
	for i, s := range out {
		if surf, ok := restore[s]; ok {
			out[i] = surf
		}
	}
	return out
}

func runCopy(t *testing.T, d *demo, holdout []pointConv) {
	t.Helper()
	_, dev := loadAnchorCorpus(t)
	_, _, freshNew2 := loadImproveCorpus(t)

	loadConvs := func(name string) []pointConv {
		raw, err := os.ReadFile(filepath.Join(pointreadRoot(), name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		var corpus struct {
			Fresh []pointConv `json:"fresh"`
		}
		if err := json.Unmarshal(raw, &corpus); err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		return corpus.Fresh
	}
	suffix := os.Getenv("POINTREAD_COPY_SUFFIX")
	primary := loadConvs("copy" + suffix + "-fresh-holdout.json")

	type synthConv struct {
		ID       string            `json:"id"`
		Scenario string            `json:"scenario"`
		Shape    string            `json:"shape"`
		Stream   []string          `json:"stream"`
		Kinds    map[string]string `json:"kinds"`
		Point    struct {
			Topic string `json:"topic"`
			Want  string `json:"want"`
			Tone  string `json:"tone"`
		} `json:"point"`
	}
	rawSynth, err := os.ReadFile(filepath.Join(pointreadRoot(), "copy"+suffix+"-synth-holdout.json"))
	if err != nil {
		t.Fatalf("read synth holdout: %v", err)
	}
	var synthCorpus struct {
		Fresh []synthConv `json:"fresh"`
	}
	if err := json.Unmarshal(rawSynth, &synthCorpus); err != nil {
		t.Fatalf("parse synth holdout: %v", err)
	}

	copyModel, err := brain.LoadBrain(filepath.Join(pointreadRoot(), "pointbrain-copy"+suffix+".gob"))
	if err != nil {
		t.Fatalf("load pointbrain-copy: %v", err)
	}
	// Same tolerance as runExpand: the control gob is
	// gitignored and may not exist on this machine.
	var control *brain.Brain
	if _, err := os.Stat(filepath.Join(pointreadRoot(), "pointbrain-improve-a.gob")); os.IsNotExist(err) {
		t.Logf("control model pointbrain-improve-a.gob not present — skipping control comparison, scoring copy against the anchored ledger only")
	} else {
		control, err = brain.LoadBrain(filepath.Join(pointreadRoot(), "pointbrain-improve-a.gob"))
		if err != nil {
			t.Fatalf("load pointbrain-improve-a: %v", err)
		}
	}

	answerBoth := func(stream, kinds []string) (copyPt [3]string, copyRaw string, ctrlPt [3]string, ctrlRaw string) {
		enc, restore := indexedEncode(copyModel, stream, kinds)
		copyRaw = mustAnswer(t, copyModel, strings.Join(enc, " "))
		copyPt = indexedRestore(parsePoint(copyRaw), restore)
		if control != nil {
			ctrlRaw = mustAnswer(t, control, strings.Join(stream, " "))
			ctrlPt = parsePoint(ctrlRaw)
		}
		return
	}

	var rows []copyRow
	realSets := []struct {
		name  string
		convs []pointConv
	}{
		{"copy-fresh", primary},
		{"fresh-new2", freshNew2},
		{"dev", dev},
		{"holdout62", holdout},
	}
	for _, set := range realSets {
		for _, c := range set.convs {
			reads, ledger := runConversationReads(d, c.Lines)
			stream := make([]string, len(reads))
			kinds := make([]string, len(reads))
			for i, r := range reads {
				stream[i] = r.label
				kinds[i] = r.kind
			}
			cp, craw, ct, ctraw := answerBoth(stream, kinds)
			row := copyRow{
				Set: set.name, ID: c.ID, Scenario: c.Scenario, Shape: c.Shape,
				Stream:   stream,
				Declared: [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone},
				Ledger:   ledger,
				Copy:     cp, CopyRaw: craw,
				Control: ct, CtrlRaw: ctraw,
			}
			rows = append(rows, row)
			if c.ID == "holdout-johns-arc" || c.ID == "holdout-demo2-shift" {
				t.Logf("%s stream %v declared %v anchored %v copy %v raw %q control-raw %q",
					c.ID, stream, row.Declared, ledger, cp, craw, ctraw)
			}
		}
	}
	// Synthetic streams: the ledger is simulated directly on the
	// declared kinds at full confidence — the clean copy-skill
	// measurement, no reader in the loop.
	for _, c := range synthCorpus.Fresh {
		l := &sessionLedger{
			weights: map[string]float64{},
			buckets: map[string]string{},
			anchor:  topicAnchor,
		}
		for _, lab := range c.Stream {
			l.note(intentRead{label: lab, conf: 1.0, kind: c.Kinds[lab]})
		}
		top := func(bucket string) string {
			if s := l.standing(bucket, 1); len(s) > 0 {
				return s[0]
			}
			return "none"
		}
		ledger := [3]string{top(bucketTopic), top(bucketWant), top(bucketTone)}
		skinds := make([]string, len(c.Stream))
		for i, lab := range c.Stream {
			skinds[i] = c.Kinds[lab]
		}
		cp, craw, ct, ctraw := answerBoth(c.Stream, skinds)
		rows = append(rows, copyRow{
			Set: "copy-synth", ID: c.ID, Scenario: c.Scenario, Shape: c.Shape,
			Stream:   c.Stream,
			Declared: [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone},
			Ledger:   ledger,
			Copy:     cp, CopyRaw: craw,
			Control: ct, CtrlRaw: ctraw,
		})
	}

	slotNames := [3]string{"topic", "want", "tone"}
	score := func(name string, subset []copyRow) {
		var lHits, cHits, kHits [3]int
		var lAll, cAll, kAll int
		for _, r := range subset {
			la, ca, ka := true, true, true
			for s := 0; s < 3; s++ {
				if r.Ledger[s] == r.Declared[s] {
					lHits[s]++
				} else {
					la = false
				}
				if r.Copy[s] == r.Declared[s] {
					cHits[s]++
				} else {
					ca = false
				}
				if r.Control[s] == r.Declared[s] {
					kHits[s]++
				} else {
					ka = false
				}
			}
			if la {
				lAll++
			}
			if ca {
				cAll++
			}
			if ka {
				kAll++
			}
		}
		n := len(subset)
		t.Logf("%s: %d conversations", name, n)
		for s := 0; s < 3; s++ {
			if control != nil {
				t.Logf("  %-6s anchored %d/%d   copy %d/%d   control %d/%d",
					slotNames[s], lHits[s], n, cHits[s], n, kHits[s], n)
			} else {
				t.Logf("  %-6s anchored %d/%d   copy %d/%d",
					slotNames[s], lHits[s], n, cHits[s], n)
			}
		}
		if control != nil {
			t.Logf("  all-three  anchored %d/%d   copy %d/%d   control %d/%d",
				lAll, n, cAll, n, kAll, n)
		} else {
			t.Logf("  all-three  anchored %d/%d   copy %d/%d",
				lAll, n, cAll, n)
		}
	}
	for _, name := range []string{"copy-fresh", "copy-synth", "fresh-new2", "dev", "holdout62"} {
		var subset []copyRow
		for _, r := range rows {
			if r.Set == name {
				subset = append(subset, r)
			}
		}
		score(name, subset)
		if name == "copy-fresh" || name == "copy-synth" {
			for _, shape := range []string{"anchor", "shift", "gray", "plain"} {
				var sub []copyRow
				for _, r := range subset {
					if r.Shape == shape {
						sub = append(sub, r)
					}
				}
				if len(sub) > 0 {
					score(name+"/"+shape, sub)
				}
			}
		}
	}
	for _, r := range rows {
		if r.Set == "copy-fresh" && r.Copy != r.Declared {
			t.Logf("copy miss %s (%s): stream %v declared %v anchored %v copy %v raw %q control %v",
				r.ID, r.Shape, r.Stream, r.Declared, r.Ledger, r.Copy, r.CopyRaw, r.Control)
		}
	}
	out, _ := json.MarshalIndent(rows, "", " ")
	if err := os.WriteFile(filepath.Join(pointreadRoot(), "copy"+suffix+"-results.json"), out, 0o644); err != nil {
		t.Fatalf("write copy results: %v", err)
	}
}

// ---------- round 5: expanded corpus, noise, harder shapes ----------
//
// expand-score judges pointbrain-expand.gob (10,800 synthetic
// streams: harder shapes, long conversations, ~55% corrupted
// with measured reader noise; kind-carrying placeholders)
// against the anchored ledger and the copy2 model (control).
// Primary: expand-fresh-holdout.json (42 real conversations,
// declared topics absent from all pointread training).
// Synthetic: expand-synth-holdout.json (150 all-novel streams,
// half noisy). Regression: fresh-new2, dev, holdout62, and
// both copy-round primaries. copyRow is reused: Copy is the
// expand model, Control is copy2.

func runExpand(t *testing.T, d *demo, holdout []pointConv,
	newFile, ctrlFile, resultsFile, newName, ctrlName string) {
	t.Helper()
	_, dev := loadAnchorCorpus(t)
	_, _, freshNew2 := loadImproveCorpus(t)

	loadConvs := func(name string) []pointConv {
		raw, err := os.ReadFile(filepath.Join(pointreadRoot(), name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		var corpus struct {
			Fresh []pointConv `json:"fresh"`
		}
		if err := json.Unmarshal(raw, &corpus); err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		return corpus.Fresh
	}
	primary := loadConvs("expand-fresh-holdout.json")
	copy1Fresh := loadConvs("copy-fresh-holdout.json")
	copy2Fresh := loadConvs("copy2-fresh-holdout.json")

	type synthConv struct {
		ID       string            `json:"id"`
		Scenario string            `json:"scenario"`
		Shape    string            `json:"shape"`
		Stream   []string          `json:"stream"`
		Kinds    map[string]string `json:"kinds"`
		Point    struct {
			Topic string `json:"topic"`
			Want  string `json:"want"`
			Tone  string `json:"tone"`
		} `json:"point"`
	}
	rawSynth, err := os.ReadFile(filepath.Join(pointreadRoot(), "expand-synth-holdout.json"))
	if err != nil {
		t.Fatalf("read expand synth holdout: %v", err)
	}
	var synthCorpus struct {
		Fresh []synthConv `json:"fresh"`
	}
	if err := json.Unmarshal(rawSynth, &synthCorpus); err != nil {
		t.Fatalf("parse expand synth holdout: %v", err)
	}

	expandModel, err := brain.LoadBrain(filepath.Join(pointreadRoot(), newFile))
	if err != nil {
		if os.IsNotExist(err) {
			t.Fatalf("model to score %s not present under %s — train it first: %v",
				newFile, pointreadRoot(), err)
		}
		t.Fatalf("load %s: %v", newFile, err)
	}
	// The control gob is gitignored and may exist only on
	// the machine that trained it (e.g. pointbrain-bigger
	// .gob lives on the VM, not on John's desktop). A
	// missing control skips the control comparison; the
	// new model still scores against the anchored ledger
	// on every frozen set. A present-but-unloadable
	// control stays fatal.
	var control *brain.Brain
	if _, err := os.Stat(filepath.Join(pointreadRoot(), ctrlFile)); os.IsNotExist(err) {
		t.Logf("control model %s not present — skipping %s comparison, scoring %s against the anchored ledger only",
			ctrlFile, ctrlName, newName)
	} else {
		control, err = brain.LoadBrain(filepath.Join(pointreadRoot(), ctrlFile))
		if err != nil {
			t.Fatalf("load %s: %v", ctrlFile, err)
		}
	}

	answerBoth := func(stream, kinds []string) (newPt [3]string, newRaw string, ctrlPt [3]string, ctrlRaw string) {
		enc, restore := indexedEncode(expandModel, stream, kinds)
		newRaw = mustAnswer(t, expandModel, strings.Join(enc, " "))
		newPt = indexedRestore(parsePoint(newRaw), restore)
		if control != nil {
			enc2, restore2 := indexedEncode(control, stream, kinds)
			ctrlRaw = mustAnswer(t, control, strings.Join(enc2, " "))
			ctrlPt = indexedRestore(parsePoint(ctrlRaw), restore2)
		}
		return
	}

	var rows []copyRow
	realSets := []struct {
		name  string
		convs []pointConv
	}{
		{"expand-fresh", primary},
		{"fresh-new2", freshNew2},
		{"dev", dev},
		{"holdout62", holdout},
		{"copy1-fresh", copy1Fresh},
		{"copy2-fresh", copy2Fresh},
	}
	for _, set := range realSets {
		for _, c := range set.convs {
			reads, ledger := runConversationReads(d, c.Lines)
			stream := make([]string, len(reads))
			kinds := make([]string, len(reads))
			for i, r := range reads {
				stream[i] = r.label
				kinds[i] = r.kind
			}
			np, nraw, ct, ctraw := answerBoth(stream, kinds)
			row := copyRow{
				Set: set.name, ID: c.ID, Scenario: c.Scenario, Shape: c.Shape,
				Stream:   stream,
				Declared: [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone},
				Ledger:   ledger,
				Copy:     np, CopyRaw: nraw,
				Control: ct, CtrlRaw: ctraw,
			}
			rows = append(rows, row)
			if c.ID == "holdout-johns-arc" || c.ID == "holdout-demo2-shift" {
				t.Logf("%s stream %v declared %v anchored %v %s %v raw %q %s-raw %q",
					c.ID, stream, row.Declared, ledger, newName, np, nraw, ctrlName, ctraw)
			}
		}
	}
	for _, c := range synthCorpus.Fresh {
		l := &sessionLedger{
			weights: map[string]float64{},
			buckets: map[string]string{},
			anchor:  topicAnchor,
		}
		for _, lab := range c.Stream {
			l.note(intentRead{label: lab, conf: 1.0, kind: c.Kinds[lab]})
		}
		top := func(bucket string) string {
			if s := l.standing(bucket, 1); len(s) > 0 {
				return s[0]
			}
			return "none"
		}
		ledger := [3]string{top(bucketTopic), top(bucketWant), top(bucketTone)}
		skinds := make([]string, len(c.Stream))
		for i, lab := range c.Stream {
			skinds[i] = c.Kinds[lab]
		}
		np, nraw, ct, ctraw := answerBoth(c.Stream, skinds)
		rows = append(rows, copyRow{
			Set: "expand-synth", ID: c.ID, Scenario: c.Scenario, Shape: c.Shape,
			Stream:   c.Stream,
			Declared: [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone},
			Ledger:   ledger,
			Copy:     np, CopyRaw: nraw,
			Control: ct, CtrlRaw: ctraw,
		})
	}

	slotNames := [3]string{"topic", "want", "tone"}
	score := func(name string, subset []copyRow) {
		var lHits, cHits, kHits [3]int
		var lAll, cAll, kAll int
		for _, r := range subset {
			la, ca, ka := true, true, true
			for s := 0; s < 3; s++ {
				if r.Ledger[s] == r.Declared[s] {
					lHits[s]++
				} else {
					la = false
				}
				if r.Copy[s] == r.Declared[s] {
					cHits[s]++
				} else {
					ca = false
				}
				if r.Control[s] == r.Declared[s] {
					kHits[s]++
				} else {
					ka = false
				}
			}
			if la {
				lAll++
			}
			if ca {
				cAll++
			}
			if ka {
				kAll++
			}
		}
		n := len(subset)
		t.Logf("%s: %d conversations", name, n)
		for s := 0; s < 3; s++ {
			if control != nil {
				t.Logf("  %-6s anchored %d/%d   %s %d/%d   %s %d/%d",
					slotNames[s], lHits[s], n, newName, cHits[s], n, ctrlName, kHits[s], n)
			} else {
				t.Logf("  %-6s anchored %d/%d   %s %d/%d",
					slotNames[s], lHits[s], n, newName, cHits[s], n)
			}
		}
		if control != nil {
			t.Logf("  all-three  anchored %d/%d   %s %d/%d   %s %d/%d",
				lAll, n, newName, cAll, n, ctrlName, kAll, n)
		} else {
			t.Logf("  all-three  anchored %d/%d   %s %d/%d",
				lAll, n, newName, cAll, n)
		}
	}
	shapes := []string{"anchor", "shift", "gray", "plain", "compete",
		"digression", "wantchange", "correction", "tonearc", "long"}
	for _, name := range []string{"expand-fresh", "expand-synth", "fresh-new2",
		"dev", "holdout62", "copy1-fresh", "copy2-fresh"} {
		var subset []copyRow
		for _, r := range rows {
			if r.Set == name {
				subset = append(subset, r)
			}
		}
		score(name, subset)
		if name == "expand-fresh" || name == "expand-synth" {
			for _, shape := range shapes {
				var sub []copyRow
				for _, r := range subset {
					if r.Shape == shape {
						sub = append(sub, r)
					}
				}
				if len(sub) > 0 {
					score(name+"/"+shape, sub)
				}
			}
		}
		if name == "expand-synth" {
			for _, scen := range []string{"expand-synth", "expand-synth-noisy"} {
				var sub []copyRow
				for _, r := range subset {
					if r.Scenario == scen {
						sub = append(sub, r)
					}
				}
				score(name+"/"+scen, sub)
			}
		}
	}
	for _, r := range rows {
		if r.Set == "expand-fresh" && r.Copy != r.Declared {
			t.Logf("%s miss %s (%s): stream %v declared %v anchored %v %s %v raw %q %s %v",
				newName, r.ID, r.Shape, r.Stream, r.Declared, r.Ledger, newName, r.Copy, r.CopyRaw, ctrlName, r.Control)
		}
	}
	out, _ := json.MarshalIndent(rows, "", " ")
	if err := os.WriteFile(filepath.Join(pointreadRoot(), resultsFile), out, 0o644); err != nil {
		t.Fatalf("write %s: %v", resultsFile, err)
	}
}
