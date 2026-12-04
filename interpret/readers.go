package interpret

import (
	"fmt"
	"strings"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/intent"
)

// The Reader contract (round 15, stage 2): every engine
// that produces an answer about a line is a Reader —
// line and session context in, its part of one Reading
// out. A Chain runs readers in precedence order over a
// shared Reading: the matcher first (a declaration is
// the owner's own words for their own thing), the
// relational composition behind it, the session layer
// over a matched command, then the intent read — the
// label head, the kind head, and the factorized
// fallback that composes a second chance out of the
// two. The Interpreter IS a chain (its default chain,
// below); a host may compose its own chain from the
// same readers when its surface is narrower — the
// engines are shared either way, only the composition
// is the host's.

// Session is the per-conversation context readers
// consult and leave facts in: today, the object table
// — the values earlier lines seated, with the types
// they carry, that a later line can refer back to.
type Session struct {
	objects *ObjectTable
}

// NewSession starts an empty session context.
func NewSession() *Session {
	return &Session{objects: NewObjectTable()}
}

// Objects returns the session's object table.
func (s *Session) Objects() *ObjectTable { return s.objects }

// A Reader is one reading engine. Read contributes the
// engine's part to r — the Reading the chain is
// building for line — consulting the session as its
// job requires. A reader that has nothing to say about
// a line leaves r exactly as it found it.
type Reader interface {
	Name() string
	Read(line string, s *Session, r *Reading)
}

// A Chain is an ordered set of readers run over one
// Reading: precedence is the order of the chain, stated
// in one place instead of scattered through a host's
// conditionals.
type Chain struct {
	readers []Reader
}

// NewChain composes readers into a chain, in the order
// given.
func NewChain(readers ...Reader) *Chain {
	return &Chain{readers: readers}
}

// Names returns the chain's reader names, in precedence
// order.
func (c *Chain) Names() []string {
	out := make([]string, 0, len(c.readers))
	for _, r := range c.readers {
		out = append(out, r.Name())
	}
	return out
}

// Read runs the chain over one line and returns the
// Reading the readers built together.
func (c *Chain) Read(line string, s *Session) Reading {
	r := Reading{Line: line}
	if s == nil {
		s = NewSession()
	}
	for _, rd := range c.readers {
		rd.Read(line, s, &r)
	}
	return r
}

// --- the matcher reader ---

type matcherReader struct{ m *cmdmatch.Matcher }

// MatcherReader is the declarations matcher as a
// Reader: a matched line fills the Reading's command,
// score, and span-bound slots, with the match's
// provenance in the trace; an abstention leaves the
// near-miss in the trace and the command empty.
func MatcherReader(m *cmdmatch.Matcher) Reader { return matcherReader{m} }

func (rd matcherReader) Name() string { return "matcher" }

func (rd matcherReader) Read(line string, s *Session, r *Reading) {
	if decl, score, ok := rd.m.Match(line); ok {
		r.Command = decl.Name
		r.CommandScore = score
		r.Slots = SpanBind(decl, line)
		r.Trace = append(r.Trace, traceMatchText(rd.m, line, decl, score))
		return
	}
	if ranked := rd.m.Rank(line); len(ranked) > 0 {
		r.Trace = append(r.Trace, fmt.Sprintf("matcher: no script (best %s %.2f, below the bars)", ranked[0].Script.Name, ranked[0].Score))
	}
}

// traceMatchText renders the matcher provenance of a
// matched command: the words that reached the winning
// profile, and how each one reached it.
func traceMatchText(m *cmdmatch.Matcher, line string, decl cmdmatch.Declaration, score float64) string {
	var parts []string
	for _, hit := range m.Explain(line, decl.Name) {
		if hit.Via == "" {
			continue
		}
		word := hit.Word
		if hit.ScoredAs != hit.Word {
			word = fmt.Sprintf("%s (scored as %s, typo repair)", hit.Word, hit.ScoredAs)
		}
		switch hit.Via {
		case "cousin":
			parts = append(parts, fmt.Sprintf("%s: cousin of %s", word, hit.Source))
		default:
			parts = append(parts, fmt.Sprintf("%s: %s", word, hit.Via))
		}
	}
	return fmt.Sprintf("matcher: %s (%.2f) — %s", decl.Name, score, strings.Join(parts, "; "))
}

// --- the relational reader ---

type relationalReader struct{ reg *cmdmatch.Registry }

// RelationalReader is the relational composition as a
// Reader: when the matcher abstained, the line's
// relation cues and object words may still compose
// exactly one stated-relations declaration.
func RelationalReader(reg *cmdmatch.Registry) Reader { return relationalReader{reg} }

func (rd relationalReader) Name() string { return "relational" }

func (rd relationalReader) Read(line string, s *Session, r *Reading) {
	if r.Command != "" {
		return
	}
	decl, trace, ok := composeRelational(rd.reg, line)
	if !ok {
		return
	}
	r.Command = decl.Name
	r.Relational = true
	r.Slots = SpanBind(decl, line)
	r.Trace = append(r.Trace, trace)
}

// --- the session reader ---

type sessionReader struct {
	reg     *cmdmatch.Registry
	objects *ObjectTable
}

// SessionReader is the session layer as a Reader: over
// a matched command it fills the reading's relation
// facts — seated values' resolved types, the hops that
// fit their stated ranges, the violations that did not
// — notes the seats into the session's object table,
// and applies the relation disjointness withhold.
func SessionReader(reg *cmdmatch.Registry, objects *ObjectTable) Reader {
	return sessionReader{reg: reg, objects: objects}
}

func (rd sessionReader) Name() string { return "session" }

func (rd sessionReader) Read(line string, s *Session, r *Reading) {
	if r.Command == "" {
		return
	}
	decl, ok := rd.reg.Find(r.Command)
	if !ok {
		return
	}
	objects := rd.objects
	if s != nil && s.objects != nil {
		objects = s.objects
	}
	readRelations(objects, decl, r)
	checkRelationConflict(decl, r)
}

// readRelations fills a matched reading's relation
// facts: the seated values' resolved types, the
// relation hops that fit their stated ranges (trace),
// and the violations that did not (Violations, and the
// trace too — a violation is provenance like any other
// decision). Only STATED relations are validated: a
// declaration that never named its relations gets the
// reading it always got.
func readRelations(objects *ObjectTable, decl cmdmatch.Declaration, r *Reading) {
	// The object layer reads the line against the
	// session's memory BEFORE this line's own seats are
	// noted: a reference is to something an EARLIER line
	// introduced.
	r.References = objects.referencesIn(r.Line)
	lookup := objects.LookupType
	if len(r.Slots) > 0 {
		r.SlotTypes = make(map[string]string, len(r.Slots))
		for slot, value := range r.Slots {
			if t := ValueType(decl, slot, value, lookup); t != "" {
				r.SlotTypes[slot] = t
			}
		}
	}
	if len(decl.Relations) > 0 {
		hops, violations := ValidateRelations(decl, r.Slots, lookup)
		r.Trace = append(r.Trace, hops...)
		for _, v := range violations {
			r.Violations = append(r.Violations, v)
			r.Trace = append(r.Trace, v)
		}
	}
	// Note the seats: the values become session objects,
	// typed as resolved. A conflict with a remembered
	// type is a violation — reported, and the value
	// stays seated (objects.go).
	for _, slot := range decl.Slots {
		value, seated := r.Slots[slot]
		if !seated {
			continue
		}
		if _, conflict := objects.Note(value, r.SlotTypes[slot], slot, decl.Name); conflict != "" {
			r.Violations = append(r.Violations, conflict)
			r.Trace = append(r.Trace, conflict)
		}
	}
	for _, ref := range r.References {
		if ref.Via != "named again" {
			r.Trace = append(r.Trace, fmt.Sprintf("object: %q is the %s from earlier (%s)", ref.Value, ref.Type, ref.Via))
		}
	}
}

// checkRelationConflict applies relation disjointness
// to a command reading: a line that both moves a value
// and cancels that same value is torn, and the read is
// withheld — set aside into Withheld, the command
// cleared — exactly as a torn kind read is withheld.
// The trace keeps the whole story.
func checkRelationConflict(decl cmdmatch.Declaration, r *Reading) {
	if r.Command == "" {
		return
	}
	tear, ok := RelationConflict(r.Line, decl, r.Slots)
	if !ok {
		return
	}
	r.WithheldCommand = decl.Name
	r.Trace = append(r.Trace, fmt.Sprintf("relation disjointness: withheld %s — %s; the read is set aside, not blended", decl.Name, tear))
	r.Command = ""
	r.CommandScore = 0
	r.Relational = false
	r.Slots = nil
	r.SlotTypes = nil
}

// --- the label reader ---

type labelReader struct{ clf *intent.Classifier }

// LabelReader is the classifier's label head as a
// Reader, with the disjointness validation: a confident
// read torn against a disjoint-kind rival within the
// near-tie gap is withheld — set aside into Withheld —
// and the line continues as an abstention.
func LabelReader(clf *intent.Classifier) Reader { return labelReader{clf} }

func (rd labelReader) Name() string { return "label" }

func (rd labelReader) Read(line string, s *Session, r *Reading) {
	clf := rd.clf
	r.Label, r.LabelConf = clf.Predict(line)
	if r.Label == "" {
		if ranked := clf.RankedLabels(line); len(ranked) > 0 {
			r.Trace = append(r.Trace, fmt.Sprintf("intent: abstained (best %s %.2f, below %.2f)", ranked[0].Label, ranked[0].Prob, clf.Threshold))
		} else {
			r.Trace = append(r.Trace, "intent: abstained (no feature evidence)")
		}
		return
	}
	r.Kind = clf.KindOf(r.Label)
	r.Trace = append(r.Trace, fmt.Sprintf("intent: %s (%.2f), kind %s", r.Label, r.LabelConf, r.Kind))
	ranked := clf.RankedLabels(line)
	if len(ranked) > 0 && ranked[0].Label == r.Label {
		if rival, ok := DisjointWithhold(clf.KindOf, ranked); ok {
			r.Withheld = r.Label
			r.WithheldRival = rival
			r.WithheldRivalConf = ranked[1].Prob
			r.Trace = append(r.Trace, fmt.Sprintf("disjointness: withheld %s (%s, %.2f) — rival %s (%s, %.2f) is within %.2f and the kinds are opposites; the read is set aside, not blended",
				r.Label, r.Kind, r.LabelConf, rival, clf.KindOf(rival), ranked[1].Prob, DisjointGap))
			r.Label = ""
			r.Kind = ""
		}
	}
}

// --- the kind reader ---

type kindReader struct{ clf *intent.Classifier }

// KindReader is the classifier's kind head as a
// Reader: the neighbourhood the line lives in,
// available even when no label is.
func KindReader(clf *intent.Classifier) Reader { return kindReader{clf} }

func (rd kindReader) Name() string { return "kind" }

func (rd kindReader) Read(line string, s *Session, r *Reading) {
	r.KindGuess, r.KindConf = rd.clf.PredictKind(line)
	if r.KindGuess != "" {
		r.Trace = append(r.Trace, fmt.Sprintf("intent: kind guess %s (%.2f)", r.KindGuess, r.KindConf))
	}
}

// --- the fallback reader ---

type fallbackReader struct {
	clf     *intent.Classifier
	factors *FactorTable
}

// FallbackReader is the factorized fallback as a
// Reader: on an abstention (or a withheld read), it
// composes one second chance from the kind guess and
// the line's object words, and no more.
func FallbackReader(clf *intent.Classifier, factors *FactorTable) Reader {
	return fallbackReader{clf: clf, factors: factors}
}

func (rd fallbackReader) Name() string { return "fallback" }

func (rd fallbackReader) Read(line string, s *Session, r *Reading) {
	if r.Label != "" || rd.factors == nil {
		return
	}
	label, ok, trace := rd.factors.FallbackRead(rd.clf, line, r.KindGuess)
	if ok {
		r.Label = label
		r.Kind = rd.clf.KindOf(label)
		r.Fallback = true
		r.Trace = append(r.Trace, trace)
		return
	}
	if trace != "" {
		r.Trace = append(r.Trace, trace)
	}
	r.Trace = append(r.Trace, "fallback: no unique composition — the abstention stands")
}
