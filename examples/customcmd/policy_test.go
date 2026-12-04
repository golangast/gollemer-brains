package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The shipped policy file declares the behaviour the
// system already had: loading it must yield exactly the
// built-in default's values.
func TestShippedPolicyMatchesDefault(t *testing.T) {
	ship, err := loadPolicy(filepath.Join("..", "policy.json"))
	if err != nil {
		t.Fatal(err)
	}
	def := defaultPolicy()
	if strings.Join(ship.Readers, ",") != strings.Join(def.Readers, ",") {
		t.Errorf("shipped readers = %v, default %v", ship.Readers, def.Readers)
	}
	if ship.TalkGuard != def.TalkGuard {
		t.Errorf("shipped talk guard = %+v, default %+v", ship.TalkGuard, def.TalkGuard)
	}
	if ship.Arbitration != def.Arbitration {
		t.Errorf("shipped arbitration = %+v, default %+v", ship.Arbitration, def.Arbitration)
	}
}

// An absent policy file is the built-in default, no
// error; a malformed one is an error that names the
// problem.
func TestLoadPolicyAbsentAndMalformed(t *testing.T) {
	p, err := loadPolicy(filepath.Join(t.TempDir(), "no-such-policy.json"))
	if err != nil {
		t.Fatalf("an absent policy must load as the default, got error %v", err)
	}
	if p.TalkGuard.MinTypedWords != 2 || !p.Arbitration.Enabled {
		t.Errorf("absent policy = %+v, want the built-in default", p)
	}

	bad := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(bad, []byte(`{"readers": ["matcher", "oracle"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadPolicy(bad); err == nil || !strings.Contains(err.Error(), "oracle") {
		t.Errorf("an unknown reader must be a named error, got %v", err)
	}
	if err := os.WriteFile(bad, []byte(`{"talk_guard": {"min_typed_words": 0}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadPolicy(bad); err == nil || !strings.Contains(err.Error(), "min_typed_words") {
		t.Errorf("a typed-words bar below one must be a named error, got %v", err)
	}
}

// The policy is data the mechanisms actually read: the
// guard's own case (the weak claim on "do you like go",
// vetoed under the shipped policy) stands when the
// declared policy disables the guard — and stands when
// the declared bar drops to the one typed word the
// claim rests on.
func TestPolicyDrivesTheGuard(t *testing.T) {
	d, out := guardDemo(t)
	pol := defaultPolicy()
	pol.TalkGuard.Enabled = false
	d.policy = pol
	d.handle("do you like go")
	if !strings.Contains(out.String(), "understood:") {
		t.Errorf("with the guard declared off, the claim must stand:\n%s", out.String())
	}

	d2, out2 := guardDemo(t)
	pol2 := defaultPolicy()
	pol2.TalkGuard.MinTypedWords = 1
	d2.policy = pol2
	d2.handle("do you like go")
	if !strings.Contains(out2.String(), "understood:") {
		t.Errorf("with the declared bar at one typed word, the claim must stand:\n%s", out2.String())
	}
}
