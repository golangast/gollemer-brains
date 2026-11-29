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

// The arbitration (arbitrate.go), pinned: a matcher claim
// the trained classifier was trained to judge may be
// replaced (the read names a different bound command) or
// withheld (the read is talk, or a want no script serves)
// — and nothing else about the claim path changes. A
// claim on a command with no intent binding is immune to
// want reads: the classifier has no label for it, so its
// disagreement there is not knowledge.

func arbClf(t *testing.T) *intent.Classifier {
	t.Helper()
	row := func(in, label, kind string) data.Pair {
		return data.Pair{Input: in, Intent: label, Kind: kind}
	}
	pairs := []data.Pair{
		row("move the database from the old folder to the new folder", "migrate_database", "make"),
		row("shift the database to the other folder", "migrate_database", "make"),
		row("move my database from jim to jake", "migrate_database", "make"),
		row("transfer the database to the new folder", "migrate_database", "make"),
		row("clean out my downloads", "clean_downloads", "remove"),
		row("tidy the downloads folder", "clean_downloads", "remove"),
		row("clear the junk in downloads", "clean_downloads", "remove"),
		row("clean the downloads and bin the old files", "clean_downloads", "remove"),
		row("copy the database to the other folder", "copy_file", "make"),
		row("make a copy of the database", "copy_file", "make"),
		row("copy the logs to the archive folder", "copy_file", "make"),
		row("copy my files to the drive", "copy_file", "make"),
		row("i downloaded a great song last night", "media_talk", "talk"),
		row("i watched a great film yesterday", "media_talk", "talk"),
		row("i downloaded a new album this morning", "media_talk", "talk"),
		row("i streamed a show last night", "media_talk", "talk"),
		row("create a file named bob.go", "create_file", "make"),
		row("make a new file called notes.txt", "create_file", "make"),
		row("create a file for the program", "create_file", "make"),
		row("hello there friend", "greeting", "talk"),
		row("hello good morning friend", "greeting", "talk"),
	}
	clf, err := intent.Train(pairs, intent.DefaultThreshold)
	if err != nil {
		t.Fatalf("intent.Train: %v", err)
	}
	return clf
}

// arbDemo wires a demo over the two bound seam commands
// (their shipped descriptions, so the word match behaves
// as it does live) plus the unbound taught-style command
// from the round-8 evidence.
func arbDemo(t *testing.T) (*demo, *bytes.Buffer) {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "commands.json")
	reg := &cmdmatch.Registry{Scripts: []cmdmatch.Declaration{
		{
			Name:        "migrate-database",
			Command:     "./scripts/migrate-db.sh",
			Description: "migrates a database from one folder to another",
			Slots:       []string{"from", "to"},
			Examples:    []string{"migrate the database from jim to jake"},
			Intent:      "migrate_database",
		},
		{
			Name:        "clean-downloads",
			Command:     "./scripts/clean-downloads.sh",
			Description: "cleans out the downloads folder and moves old files to the trash",
			Examples:    []string{"clean out my downloads", "empty my downloads folder"},
			Intent:      "clean_downloads",
		},
		{
			Name:        "run",
			Command:     "./create.sh",
			Description: "create a file named jim.go add text to the first line",
			Slots:       []string{"file"},
			Examples:    []string{"create a file named jim.go add text to the first line"},
		},
	}}
	if err := reg.Save(path); err != nil {
		t.Fatalf("Save registry: %v", err)
	}
	d, out := queueDemo(t, path, reg, nil)
	d.clf = arbClf(t)
	d.arbitrate = true
	return d, out
}

func TestArbitrationReplacesSeamClaim(t *testing.T) {
	d, out := arbDemo(t)
	d.handle("move the database from the old folder to the new one")
	if !strings.Contains(out.String(), "understood: migrate-database") {
		t.Fatalf("the trained read should replace the claim with migrate-database; got:\n%s", out.String())
	}
}

func TestArbitrationWithholdsForUnboundWant(t *testing.T) {
	d, out := arbDemo(t)
	d.handle("make a copy of the database in the other folder")
	if strings.Contains(out.String(), "understood:") {
		t.Fatalf("a copy want must not present any command; got:\n%s", out.String())
	}
}

func TestArbitrationWithholdsForTalk(t *testing.T) {
	d, out := arbDemo(t)
	d.handle("i downloaded a great movie last night")
	if strings.Contains(out.String(), "understood:") {
		t.Fatalf("a talk line must not present any command; got:\n%s", out.String())
	}
}

func TestArbitrationAgreementStands(t *testing.T) {
	d, out := arbDemo(t)
	d.handle("clean out my downloads")
	if !strings.Contains(out.String(), "understood: clean-downloads") {
		t.Fatalf("an agreed claim should stand; got:\n%s", out.String())
	}
}

func TestArbitrationUnboundClaimImmuneToWantRead(t *testing.T) {
	d, out := arbDemo(t)
	d.handle("create a file named jim.go")
	if !strings.Contains(out.String(), "understood: run") {
		t.Fatalf("an unbound command's claim must survive a want read; got:\n%s", out.String())
	}
}

func TestArbitrationOffRestoresMatcherFirst(t *testing.T) {
	d, out := arbDemo(t)
	d.arbitrate = false
	d.handle("move the database from the old folder to the new one")
	if !strings.Contains(out.String(), "understood: clean-downloads") {
		t.Fatalf("with arbitration off the word match decides, as before; got:\n%s", out.String())
	}
}

func TestIntentBindings(t *testing.T) {
	d, _ := arbDemo(t)
	byLabel, byCommand := d.intentBindings()
	if byLabel["migrate_database"] != "migrate-database" || byLabel["clean_downloads"] != "clean-downloads" {
		t.Fatalf("byLabel wrong: %v", byLabel)
	}
	if byCommand["migrate-database"] != "migrate_database" {
		t.Fatalf("byCommand wrong: %v", byCommand)
	}
	if _, ok := byCommand["run"]; ok {
		t.Fatalf("an unbound command must not appear in the bindings")
	}
}
