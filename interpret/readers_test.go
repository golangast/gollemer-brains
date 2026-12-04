package interpret

import (
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/cmdmatch"
)

// The interpreter's chain states its precedence in one
// place: matcher, relational composition, session
// layer, label head, kind head, factorized fallback.
func TestDefaultChainNames(t *testing.T) {
	reg, clf := shippedSources(t)
	in := New(reg, clf)
	want := []string{"matcher", "relational", "session", "label", "kind", "fallback"}
	got := in.Readers()
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("full chain = %v, want %v", got, want)
	}

	corpusOnly := New(nil, clf)
	if got := corpusOnly.Readers(); strings.Join(got, ",") != "label,kind,fallback" {
		t.Errorf("corpus-only chain = %v, want [label kind fallback]", got)
	}
	declOnly := New(reg, nil)
	if got := declOnly.Readers(); strings.Join(got, ",") != "matcher,relational,session" {
		t.Errorf("declarations-only chain = %v, want [matcher relational session]", got)
	}
}

// A host-composed chain — the same readers, minus the
// relational composition and the session layer — reads
// a line's command and meaning exactly as the
// interpreter's default chain does, on lines whose
// reads those two readers do not touch. This is the
// composition customcmd's routing uses (stage 2): the
// engines are shared; only the composition is the
// host's.
func TestComposedChainReadsAlike(t *testing.T) {
	reg, clf := shippedSources(t)
	in := New(reg, clf)
	chain := NewChain(
		MatcherReader(cmdmatch.NewMatcher(reg)),
		LabelReader(clf),
		KindReader(clf),
		FallbackReader(clf, DeriveFactors(clf)),
	)
	s := NewSession()
	for _, line := range []string{
		"copy the photos from jim to jake",
		"what is a goroutine",
		"please migrate the database from the old folder to the new one",
		"hello there",
	} {
		want := in.Interpret(line)
		got := chain.Read(line, s)
		if got.Command != want.Command || got.Label != want.Label || got.Kind != want.Kind ||
			got.KindGuess != want.KindGuess || got.Fallback != want.Fallback || got.Withheld != want.Withheld {
			t.Errorf("line %q: composed chain = cmd %q label %q kind %q guess %q fb %v withheld %q; interpreter = cmd %q label %q kind %q guess %q fb %v withheld %q",
				line, got.Command, got.Label, got.Kind, got.KindGuess, got.Fallback, got.Withheld,
				want.Command, want.Label, want.Kind, want.KindGuess, want.Fallback, want.Withheld)
		}
	}
}

// RankedMatches exposes the matcher's near misses
// through the surface.
func TestRankedMatches(t *testing.T) {
	reg, clf := shippedSources(t)
	in := New(reg, clf)
	if ranked := in.RankedMatches("copy the photos from jim to jake"); len(ranked) == 0 {
		t.Error("RankedMatches must return the matcher's candidates for a matchable line")
	}
	if ranked := New(nil, clf).RankedMatches("anything"); ranked != nil {
		t.Errorf("a corpus-only interpreter has no ranked matches, got %v", ranked)
	}
}
