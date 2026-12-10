package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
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
//	POINTREAD_MODE=emit  go test ./examples/customcmd/ -run TestPointRead -v
//	POINTREAD_MODE=score go test ./examples/customcmd/ -run TestPointRead -v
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
	d.ledger = nil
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
	if mode != "emit" && mode != "score" {
		t.Skip("pointread harness: set POINTREAD_MODE=emit|score to run")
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

func mustAnswer(t *testing.T, b *brain.Brain, input string) string {
	t.Helper()
	ans, err := b.Answer(input)
	if err != nil {
		t.Fatalf("pointbrain answer: %v", err)
	}
	return ans
}
