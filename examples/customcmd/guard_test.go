package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/data"
	"github.com/golangast/gollemer-brains/intent"
)

// The talk guard (guard.go), pinned: a question-shaped
// line the intent classifier reads as talk must not be
// claimed by the script matcher on a weak match — one
// typed word plus a typo repair's guess — and must not
// fall into the teach offer either. A question-shaped
// COMMAND (a want read, not a talk read) still presents.

func guardClf(t *testing.T) *intent.Classifier {
	t.Helper()
	row := func(in, label, kind string) data.Pair {
		return data.Pair{Input: in, Intent: label, Kind: kind}
	}
	pairs := []data.Pair{
		row("do you like tea", "ask_preference", "talk"),
		row("do you like rain", "ask_preference", "talk"),
		row("what do you like", "ask_preference", "talk"),
		row("do you enjoy long walks", "ask_preference", "talk"),
		row("hello there friend", "greeting", "talk"),
		row("hello good morning friend", "greeting", "talk"),
		row("hello there, how is your day friend", "greeting", "talk"),
		row("what is a widget", "explain_widget", "find"),
		row("what does a widget do", "explain_widget", "find"),
		row("explain the widget to me", "explain_widget", "find"),
		row("copy the files from jim to jake", "copy_file", "make"),
		row("can you copy the photos", "copy_file", "make"),
		row("copy my notes to the drive", "copy_file", "make"),
	}
	clf, err := intent.Train(pairs, intent.DefaultThreshold)
	if err != nil {
		t.Fatalf("intent.Train: %v", err)
	}
	return clf
}

// guardDemo wires a demo over a registry holding the
// reconstructed taught command from the round-8 evidence
// (name run, create.sh, "create a file named jim.go add
// text to the first line", slot file) plus a plain copy
// command. The extractor stub answers "grove" — the
// invented value of the original failure — so any
// presentation of it is visible in the output.
func guardDemo(t *testing.T) (*demo, *bytes.Buffer) {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "commands.json")
	reg := &cmdmatch.Registry{Scripts: []cmdmatch.Declaration{
		{
			Name:        "run",
			Command:     "./create.sh",
			Description: "create a file named jim.go add text to the first line",
			Slots:       []string{"file"},
			Examples:    []string{"create a file named jim.go add text to the first line"},
		},
		{
			Name:        "copy",
			Command:     "./copy.sh",
			Description: "copies files from one folder to another",
			Slots:       []string{"from", "to"},
			Examples:    []string{"copy the photos from jim to jake"},
		},
	}}
	if err := reg.Save(path); err != nil {
		t.Fatalf("Save registry: %v", err)
	}
	d, out := queueDemo(t, path, reg, nil)
	d.clf = guardClf(t)
	d.extract = func(line string) (string, error) { return "grove", nil }
	d.chatAnswer = func(line string) (string, error) { return "a stub chat answer", nil }
	return d, out
}

func TestTalkGuardVetoesWeakClaimOnTalkLine(t *testing.T) {
	d, out := guardDemo(t)
	// The setup's premise: without the guard the matcher
	// claims this line for run (typed "go" + the repair
	// "like" -> "line").
	if decl, score, ok := d.matcher.Match("do you like go"); !ok || decl.Name != "run" {
		t.Fatalf("premise broken: Match = %v %.2f %v, want run claimed", decl.Name, score, ok)
	}
	d.handle("do you like go")
	got := out.String()
	if strings.Contains(got, "understood:") {
		t.Errorf("talk line was presented as a script:\n%s", got)
	}
	if strings.Contains(got, "grove") {
		t.Errorf("the extractor's invented value surfaced:\n%s", got)
	}
	if !strings.Contains(got, "chat brain: a stub chat answer") {
		t.Errorf("talk line should reach the chat brain:\n%s", got)
	}
}

func TestTalkGuardKeepsTeachOfferOffTalkLines(t *testing.T) {
	d, out := guardDemo(t)
	d.handle("what do you like")
	got := out.String()
	if strings.Contains(got, "want to teach me?") {
		t.Errorf("a talk-read question earned the teach offer:\n%s", got)
	}
	if !strings.Contains(got, "chat brain:") {
		t.Errorf("talk line should reach the chat brain:\n%s", got)
	}
}

func TestTalkGuardLeavesQuestionShapedCommandsAlone(t *testing.T) {
	d, out := guardDemo(t)
	d.handle("can you copy the photos from jim to jake")
	got := out.String()
	if !strings.Contains(got, "understood: copy") {
		t.Errorf("a question-shaped command should still present:\n%s", got)
	}
}
