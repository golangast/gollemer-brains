package interpret

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/data"
	"github.com/golangast/gollemer-brains/intent"
)

// shippedSources loads the repo's own corpus and
// registry — the ontology's home domain — the way
// interpret.Open does.
func shippedSources(t *testing.T) (*cmdmatch.Registry, *intent.Classifier) {
	t.Helper()
	reg, err := cmdmatch.LoadRegistry("../examples/commands.json")
	if err != nil {
		t.Fatal(err)
	}
	pairs, err := data.LoadPairs("../examples/pairs.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	clf, err := intent.Train(pairs, intent.DefaultThreshold)
	if err != nil {
		t.Fatal(err)
	}
	return reg, clf
}

// The assembled declaration must agree with the sources
// it describes: every corpus label resolves, every
// binding resolves, every endpoint exists. Zero
// violations on the shipped domain is the stage-1
// record — the scattered knowledge was already
// consistent, and now it is declared in one place.
func TestOntologyBuildValidatesClean(t *testing.T) {
	reg, clf := shippedSources(t)
	o := BuildOntology(reg, clf)
	if v := o.Validate(reg, clf); len(v) > 0 {
		t.Fatalf("the assembled ontology must validate clean against its sources, got:\n%s", strings.Join(v, "\n"))
	}
	// The shipped file is that assembly: it loads and
	// validates clean too.
	ship, err := LoadOntology("../examples/ontology.json")
	if err != nil {
		t.Fatal(err)
	}
	if v := ship.Validate(reg, clf); len(v) > 0 {
		t.Fatalf("the shipped ontology.json must validate clean, got:\n%s", strings.Join(v, "\n"))
	}
	if got, want := ship.KindOf("explain_goroutine"), "find"; got != want {
		t.Errorf("KindOf(explain_goroutine) = %q, want %q", got, want)
	}
	if got, want := ship.BoundConcept("migrate-database"), "migrate_database"; got != want {
		t.Errorf("BoundConcept(migrate-database) = %q, want %q", got, want)
	}
	if got, want := ship.BoundCommand("backup_photos"), "backup-photos"; got != want {
		t.Errorf("BoundCommand(backup_photos) = %q, want %q", got, want)
	}
}

// The declaration round-trips: build, save, load — the
// same declaration, still clean.
func TestOntologyRoundTrip(t *testing.T) {
	reg, clf := shippedSources(t)
	o := BuildOntology(reg, clf)
	path := filepath.Join(t.TempDir(), "ontology.json")
	if err := o.Save(path); err != nil {
		t.Fatal(err)
	}
	back, err := LoadOntology(path)
	if err != nil {
		t.Fatal(err)
	}
	if v := back.Validate(reg, clf); len(v) > 0 {
		t.Fatalf("the round-tripped ontology must validate clean, got:\n%s", strings.Join(v, "\n"))
	}
	n := 0
	for _, k := range back.Kinds {
		n += len(k.Concepts)
	}
	if n != len(clf.Labels) {
		t.Errorf("round-tripped ontology carries %d concepts, the corpus has %d labels", n, len(clf.Labels))
	}
}

// The validator REPORTS violations by name — it never
// silently drops one. Each tamper below must surface
// as a named violation.
func TestOntologyValidatorReports(t *testing.T) {
	reg, clf := shippedSources(t)

	cases := []struct {
		name   string
		tamper func(o *Ontology)
		want   string
	}{
		{
			name: "a binding to a phantom concept",
			tamper: func(o *Ontology) {
				o.Bindings = append(o.Bindings, BindingDecl{Command: "backup-photos", Concept: "no_such_concept"})
			},
			want: "no_such_concept",
		},
		{
			name: "a corpus label filed under the wrong kind",
			tamper: func(o *Ontology) {
				for ki, k := range o.Kinds {
					for ci, c := range k.Concepts {
						if c.Label == "explain_goroutine" {
							o.Kinds[ki].Concepts[ci].Label = "explain_goroutine_moved"
						}
					}
				}
			},
			want: "explain_goroutine",
		},
		{
			name: "a relation endpoint that does not exist",
			tamper: func(o *Ontology) {
				for i, cd := range o.Commands {
					if cd.Name == "migrate-database" {
						o.Commands[i].Relations = append(o.Commands[i].Relations, cmdmatch.Relation{Name: "requires", Target: "no-such-command"})
					}
				}
			},
			want: "no-such-command",
		},
		{
			name: "a relation outside the vocabulary",
			tamper: func(o *Ontology) {
				for i, cd := range o.Commands {
					if cd.Name == "backup-photos" {
						o.Commands[i].Relations = append(o.Commands[i].Relations, cmdmatch.Relation{Name: "levitates", Slot: "from"})
					}
				}
			},
			want: "levitates",
		},
		{
			name: "a stated intent missing from the bindings",
			tamper: func(o *Ontology) {
				kept := o.Bindings[:0]
				for _, b := range o.Bindings {
					if b.Command != "sync-notes" {
						kept = append(kept, b)
					}
				}
				o.Bindings = kept
			},
			want: "sync-notes",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			o := BuildOntology(reg, clf)
			tc.tamper(o)
			v := o.Validate(reg, clf)
			if len(v) == 0 {
				t.Fatalf("expected violations naming %q, got none", tc.want)
			}
			joined := strings.Join(v, "\n")
			if !strings.Contains(joined, tc.want) {
				t.Fatalf("violations must name %q, got:\n%s", tc.want, joined)
			}
		})
	}
}

// The ontology file in the repo is data a test can
// read without the sources loaded: loading alone must
// not fail.
func TestOntologyLoadsStandalone(t *testing.T) {
	if _, err := os.Stat("../examples/ontology.json"); err != nil {
		t.Fatal("examples/ontology.json must ship with the repo:", err)
	}
	if _, err := LoadOntology("../examples/ontology.json"); err != nil {
		t.Fatal(err)
	}
}
