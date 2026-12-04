package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The response ladder's tests (round 14, stage 2): the
// frames table's own rules (modal selection, slot fit,
// bad data refused), and the rungs in the route — a
// composed read answered at the kind tier, a kind guess
// with no label answered by its kind frame, and a
// direct talk read answered by its label's frame. In
// every case the unwired ladder (no frames) must leave
// round 13's behaviour exactly as it was.

func framesFile(t *testing.T, rows string) *replyFrames {
	t.Helper()
	path := filepath.Join(t.TempDir(), "frames.jsonl")
	if err := os.WriteFile(path, []byte(rows), 0o644); err != nil {
		t.Fatalf("write frames: %v", err)
	}
	fr, err := loadReplyFrames(path)
	if err != nil {
		t.Fatalf("loadReplyFrames: %v", err)
	}
	return fr
}

func TestLoadReplyFramesModalAndBadRow(t *testing.T) {
	fr := framesFile(t, `{"kind":"find","frame":"the find frame"}
{"label":"pet_talk","frame":"the canonical pet frame"}
{"label":"pet_talk","frame":"the canonical pet frame"}
{"label":"pet_talk","frame":"a variant pet frame"}
`)
	if got, ok := fr.kindFrame("find"); !ok || got != "the find frame" {
		t.Errorf("kindFrame(find) = %q, %v; want the declared frame", got, ok)
	}
	if got, ok := fr.labelFrame("pet_talk", "a line with nothing in it"); !ok || got != "the canonical pet frame" {
		t.Errorf("labelFrame(pet_talk) = %q, %v; want the modal (twice-declared) frame", got, ok)
	}
	path := filepath.Join(t.TempDir(), "bad.jsonl")
	if err := os.WriteFile(path, []byte("{\"kind\":\"find\",\"label\":\"x\",\"frame\":\"both named\"}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadReplyFrames(path); err == nil {
		t.Error("a row naming both kind and label loaded without error; want refusal")
	}
}

func TestLabelFrameSlotFit(t *testing.T) {
	fr := framesFile(t, `{"label":"pet_talk","frame":"{topic} stories are the best kind of news"}
{"label":"pet_talk","frame":"{topic} stories are the best kind of news"}
{"label":"pet_talk","frame":"pets are family, that is the whole story"}
`)
	if got, ok := fr.labelFrame("pet_talk", "my pet did the funniest thing"); !ok || got != "pet stories are the best kind of news" {
		t.Errorf("slotted modal with the anchor present = %q, %v; want it filled with the line's own word", got, ok)
	}
	if got, ok := fr.labelFrame("pet_talk", "the cat is asleep on the laundry again"); !ok || got != "pets are family, that is the whole story" {
		t.Errorf("slotted modal with no anchor in the line = %q, %v; want the slotless frame", got, ok)
	}
}

// TestLadderComposedReadKeepsGist: with the ladder
// wired, a composed (fallback) read still answers with
// the concept's gist — the demotion to the kind tier
// was measured in this round and not shipped (six
// coherent speaking answers lost to a generic frame;
// see brains.go). The kind tier is for lines with NO
// label read, tested below.
func TestLadderComposedReadKeepsGist(t *testing.T) {
	d, out := brainsDemo(t, nil)
	d.clf = wireClf()
	d.factorTbl = nil
	d.chatGists = map[string]string{"explain_widget": "a widget is a small useful thing."}
	d.frames = framesFile(t, `{"kind":"find","frame":"the find kind frame speaks"}
`)
	d.handle("what is a widget")
	got := out.String()
	if !strings.Contains(got, "chat brain: a widget is a small useful thing.") {
		t.Errorf("composed read lost its gist with the ladder wired:\n%s", got)
	}
	if strings.Contains(got, "the find kind frame speaks") {
		t.Errorf("composed read was demoted to the kind tier:\n%s", got)
	}
}

// TestLadderKindGuessFind: a line no read could take —
// label abstained, fallback composed nothing — whose
// kind guess is find: round 13 claimed it silently;
// the ladder answers with the find kind frame. The
// unwired ladder keeps the silence.
func TestLadderKindGuessFind(t *testing.T) {
	// wireClf's shape for "what is this thing": the
	// label read ties and abstains, the kind read is
	// confidently find, and the fallback composes
	// nothing (no widget in the line) — the exact line
	// round 13 claimed silently.
	d, out := brainsDemo(t, nil)
	d.clf = wireClf()
	d.factorTbl = nil
	d.frames = framesFile(t, `{"kind":"find","frame":"the find kind frame speaks"}
`)
	d.handle("what is this thing")
	if got := out.String(); !strings.Contains(got, "chat brain: the find kind frame speaks") {
		t.Errorf("find kind guess did not take the kind tier:\n%s", got)
	}

	d2, out2 := brainsDemo(t, nil)
	d2.clf = wireClf()
	d2.factorTbl = nil
	d2.handle("what is this thing")
	if got := out2.String(); strings.Contains(got, "chat brain:") {
		t.Errorf("unwired ladder spoke on a find abstention; want round 13's silence:\n%s", got)
	}
}

// TestLadderTalkFrame: a direct talk read on a
// statement line — the gist rung never reaches it (not
// a question) — answers with the label's declared
// frame instead of free generation.
func TestLadderTalkFrame(t *testing.T) {
	d, out := brainsDemo(t, nil)
	d.frames = framesFile(t, `{"label":"greeting","frame":"Hello! Good to see you."}
{"label":"greeting","frame":"Hello! Good to see you."}
{"label":"greeting","frame":"Hi there."}
`)
	d.handle("hello there friend")
	got := out.String()
	if !strings.Contains(got, "chat brain: Hello! Good to see you.") {
		t.Errorf("talk read did not take its reply frame:\n%s", got)
	}
	if strings.Contains(got, "stub chat reply") {
		t.Errorf("talk read fell to generation over its frame:\n%s", got)
	}
}
