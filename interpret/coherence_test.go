package interpret

import (
	"strings"
	"testing"
)

// The coherence proof lines, at the reading level: the
// same engineered lines as the frozen proof set in the
// round-15 verification record. Before the checker, each
// incoherent read stood whole; attached, each is shed
// visibly and the controls stand untouched.

func TestCoherenceKindPathClashShedsTheLabel(t *testing.T) {
	reg, clf := shippedSources(t)
	in := New(reg, clf)
	// The corpus's own wart: the label head files the
	// line under clean_downloads (remove) while the
	// kind head reads make — opposite kinds.
	r := in.Interpret("move the song from downloads to music")
	if r.Label != "clean_downloads" || r.Incoherent != "" {
		t.Fatalf("premise: unattached read = label %q incoherent %q", r.Label, r.Incoherent)
	}
	in.AttachOntology(BuildOntology(reg, clf))
	r = in.Interpret("move the song from downloads to music")
	if r.Label != "" {
		t.Errorf("the clashing label must be set aside, got %q", r.Label)
	}
	if !strings.Contains(r.Incoherent, "kind-path clash") || !strings.Contains(r.Incoherent, "clean_downloads") {
		t.Errorf("the incoherence must be named on the reading, got %q", r.Incoherent)
	}
	if r.KindGuess != "make" {
		t.Errorf("the kind guess must stand for the tiers below, got %q", r.KindGuess)
	}
	// The matcher's claim is not the checker's
	// jurisdiction: it stands, as the fences pin it.
	if r.Command != "clean-downloads" {
		t.Errorf("the matcher claim must stand, got %q", r.Command)
	}
}

func TestCoherenceUnmetRelationShedsTheCommand(t *testing.T) {
	reg, clf := shippedSources(t)
	in := New(reg, clf)
	in.AttachOntology(BuildOntology(reg, clf))
	r := in.Interpret("migrate the database from report.txt to the archive folder")
	if r.Command != "" {
		t.Errorf("a command reading carrying an unmet relation must be withheld, got %q", r.Command)
	}
	if r.WithheldCommand != "migrate-database" {
		t.Errorf("the shed command must be named, got %q", r.WithheldCommand)
	}
	if !strings.Contains(r.Incoherent, "unmet relation") || !strings.Contains(r.Incoherent, "moves_from") {
		t.Errorf("the incoherence must name the relation, got %q", r.Incoherent)
	}
}

func TestCoherenceCoherentReadsStand(t *testing.T) {
	reg, clf := shippedSources(t)
	in := New(reg, clf)
	in.AttachOntology(BuildOntology(reg, clf))
	for line, wantCmd := range map[string]string{
		"migrate the database from the old folder to the new folder": "migrate-database",
		"rename the photos from img_2041 to birthday":                "rename-photos",
	} {
		r := in.Interpret(line)
		if r.Incoherent != "" {
			t.Errorf("%q: a coherent read was flagged: %s", line, r.Incoherent)
		}
		if r.Command != wantCmd {
			t.Errorf("%q: command = %q, want %q", line, r.Command, wantCmd)
		}
	}
	r := in.Interpret("what is a variable in programming")
	if r.Label != "explain_variable" || r.Incoherent != "" {
		t.Errorf("a coherent label read must stand whole, got label %q incoherent %q", r.Label, r.Incoherent)
	}
}
