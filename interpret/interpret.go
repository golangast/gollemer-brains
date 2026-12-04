// Package interpret is the library surface of
// gollemer-brains: the interpreter a program imports to
// read its OWN user's lines against meanings that user
// declared.
//
// Hand it two files — a declarations file (the
// commands.json shape: each meaning named once, with a
// plain description of what it does; see FORMATS.md) and
// a training-pairs file (pairs.jsonl: example lines
// carrying the meaning and kind they belong to) — and
// Open gives back an Interpreter. Interpret reads one
// line and returns what the line means in those terms:
// the declared command it matches (with its argument
// values lifted verbatim from the line), or the learned
// meaning (label) and its kind, or an abstention. The
// surface is three calls:
//
//	in, err := interpret.Open("commands.json", "pairs.jsonl")
//	reading := in.Interpret("copy the photos from jim to jake")
//	// reading.Command == "copy", reading.Slots["from"] == "jim"
//
// Explain returns the per-word provenance of a line
// against one declaration — which words reached it, and
// how (a defining word, an example word, a cousin link,
// a typo repair) — and every Reading carries a Trace of
// the decisions that produced it, in plain lines. That
// is the debugging path: when a line misreads, the trace
// names the link or rule responsible, and the fix is a
// declaration or a training row, not code.
//
// The honest limit, stated plainly: this is a
// BOUNDED-domain interpreter. It interprets a user's
// lines well exactly to the extent that user has
// declared the meanings in them — the descriptions they
// wrote, the example lines they supplied. It does not
// read arbitrary text and understand it. A line outside
// the declared domain abstains, by design: a wrong
// answer is worse than none.
//
// The precedence Interpret applies is the one the
// repo's own programs use: the matcher (declared
// commands) reads first, because a declaration is the
// owner's own words for their own thing; the intent
// classifier's read is computed alongside and reported
// either way, so a caller can see both. Inside the
// intent read, a confident label stands unless the
// disjointness check withholds it (a winner torn
// against an opposite-kind rival within a hair); an
// abstention gets one composed second chance from the
// factorized fallback (factor.go), and no more.
//
// Everything here is deterministic: the same files and
// the same line produce the same Reading in every
// process. Standard library only, like the rest of the
// repo.
package interpret

import (
	"fmt"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/data"
	"github.com/golangast/gollemer-brains/intent"
)

// Interpreter is a loaded pair of meaning sources — a
// declarations registry and an intent classifier — read
// as one. Either source may be absent (a declarations-
// only interpreter matches commands and abstains on
// meanings; a corpus-only one reads meanings and matches
// no commands), but not both.
type Interpreter struct {
	reg     *cmdmatch.Registry
	matcher *cmdmatch.Matcher
	clf     *intent.Classifier
	factors *FactorTable
	session *Session
	chain   *Chain
	checker *Checker
}

// Open loads an interpreter from files: a declarations
// file (commands.json shape) and/or a training-pairs
// file (pairs.jsonl shape). Either path may be "" to
// omit that source; both empty is an error. The intent
// classifier is trained in memory from the pairs, at the
// classifier's standing threshold — the same wiring
// examples/customcmd starts with. A pairs file whose
// rows carry no intents trains no classifier and is not
// an error: the interpreter simply has no meaning read.
func Open(declarationsPath, pairsPath string) (*Interpreter, error) {
	if declarationsPath == "" && pairsPath == "" {
		return nil, fmt.Errorf("interpret: no sources — give a declarations file, a pairs file, or both")
	}
	var reg *cmdmatch.Registry
	if declarationsPath != "" {
		r, err := cmdmatch.LoadRegistry(declarationsPath)
		if err != nil {
			return nil, err
		}
		reg = r
	}
	var clf *intent.Classifier
	if pairsPath != "" {
		pairs, err := data.LoadPairs(pairsPath)
		if err != nil {
			return nil, err
		}
		if len(intent.Rows(pairs)) > 0 {
			c, err := intent.Train(pairs, intent.DefaultThreshold)
			if err != nil {
				return nil, err
			}
			clf = c
		}
	}
	return New(reg, clf), nil
}

// New builds an interpreter from already-loaded sources
// — a registry and/or a trained classifier (one loaded
// from a brain's sidecar, say, via intent.Load, or
// brain.LoadBrain's Intents). Either may be nil, but
// not both; New panics on two nils, a programming error
// Open cannot produce.
func New(reg *cmdmatch.Registry, clf *intent.Classifier) *Interpreter {
	if reg == nil && clf == nil {
		panic("interpret: New needs a registry, a classifier, or both")
	}
	in := &Interpreter{reg: reg, clf: clf, session: NewSession()}
	if reg != nil {
		in.matcher = cmdmatch.NewMatcher(reg)
	}
	if clf != nil {
		in.factors = DeriveFactors(clf)
	}
	in.chain = in.defaultChain()
	return in
}

// defaultChain is the interpreter's own composition of
// the readers (readers.go): the matcher, the relational
// composition behind it, the session layer over a
// matched command, then the intent read — label head,
// kind head, factorized fallback. It is the precedence
// Interpret applies, stated in one place.
func (in *Interpreter) defaultChain() *Chain {
	var readers []Reader
	if in.reg != nil {
		readers = append(readers,
			MatcherReader(in.matcher),
			RelationalReader(in.reg),
			SessionReader(in.reg, in.session.objects),
		)
	}
	if in.clf != nil {
		readers = append(readers,
			LabelReader(in.clf),
			KindReader(in.clf),
			FallbackReader(in.clf, in.factors),
		)
	}
	return NewChain(readers...)
}

// Readers returns the names of the readers in the
// interpreter's chain, in precedence order — the
// engines a Reading came through, named.
func (in *Interpreter) Readers() []string {
	return in.chain.Names()
}

// RankedMatches returns the matcher's ranked candidates
// for a line — the near misses behind an abstention,
// for hosts (the near-tie question, want evidence) that
// route on more than the winning read. Nil when the
// interpreter has no declarations.
func (in *Interpreter) RankedMatches(line string) []cmdmatch.Scored {
	if in.matcher == nil {
		return nil
	}
	return in.matcher.Rank(line)
}

// Reading is one line's interpretation: everything the
// interpreter could honestly say about it, each part
// empty when its source abstained.
//
// Command is the declared command the line matches (a
// declaration's Name), with CommandScore its match
// score and Slots the argument values lifted verbatim
// from the line for that command's declared slots
// (span-copy: a value is a substring of the line, word
// for word, never a generated guess; a slot the line
// did not seat is simply absent). A caller binds the
// command name to its own code — the interpreter
// supplies the meaning, never the action.
//
// Label is the intent classifier's read: the meaning
// the line belongs to, LabelConf its confidence, Kind
// that meaning's kind. Fallback marks a label composed
// by the factorized fallback after the primary read
// abstained. Withheld names a confident label the
// disjointness check set aside (WithheldRival is the
// opposite-kind rival it was torn against); a withheld
// read continues as an abstention, so Label may still
// be filled — by the fallback — or stay empty.
//
// KindGuess is the kind classifier's own read of the
// line, independent of the label: the neighbourhood the
// line lives in, available even when no label is.
//
// Trace is the provenance: one plain line per decision
// that produced this Reading, in the order the
// decisions were taken (matcher, intent read,
// disjointness, fallback). It is the inspect surface —
// the same lines examples/customcmd prints under its
// -inspect flag.
type Reading struct {
	Line string

	Command      string
	CommandScore float64
	Slots        map[string]string

	// SlotTypes is the resolved type of each seated
	// value (declared on the slot, remembered by the
	// session's object table, read off the value's
	// shape, or the slot family's default — strongest
	// evidence first; see relations.go).
	SlotTypes map[string]string
	// Violations names the checks a seated value
	// FAILED — a relation range it does not fit, a type
	// the session already knows it by another name.
	// A violation is a report, never a removal: the
	// value stays seated in Slots either way.
	Violations []string
	// References is the object layer's read-back: the
	// objects this line refers to that the session
	// already knows — named again, or as "the same
	// folder" — each with the type the session knows
	// it by (objects.go).
	References []ObjectRef

	Label     string
	LabelConf float64
	Kind      string
	Fallback  bool
	// Relational marks a Command adopted by the
	// relational composition (relational.go) after the
	// matcher abstained — the relation factor's read,
	// not the matcher's.
	Relational bool
	// WithheldCommand names a command read the relation
	// disjointness check set aside: the line both moved
	// a value and cancelled that same value, so the
	// read was torn and Command was cleared. (Withheld,
	// above, is the same discipline on the label read.)
	WithheldCommand string

	Withheld      string
	WithheldRival string
	// WithheldRivalConf is the rival's probability in
	// the torn read — the hair the winner was picked
	// by, carried for hosts that re-state the
	// disjointness provenance in their own words.
	WithheldRivalConf float64

	KindGuess string
	KindConf  float64

	// Incoherent names why the consistency checker
	// (coherence.go) set part of this read aside, when
	// one is attached: a kind-path clash, an unmet
	// relation, a session type mismatch. Empty on every
	// coherent read and on every read no checker saw.
	Incoherent string

	Trace []string
}

// Interpret reads one line and returns its Reading. It
// never fails: a line nothing can read returns a
// Reading with every field empty but Line and Trace —
// the abstention is the answer, and the Trace says why.
//
// The read is the interpreter's reader chain
// (readers.go) run over the line in its session: each
// engine contributes its part of the one Reading, in
// the chain's precedence.
func (in *Interpreter) Interpret(line string) Reading {
	r := in.chain.Read(line, in.session)
	if in.checker != nil {
		in.checker.Degrade(&r)
	}
	return r
}

// AttachOntology attaches the consistency checker
// (coherence.go) built on an ontology: from then on,
// Interpret returns readings the checker has seen —
// an incoherent read comes back with its incoherent
// part set aside and the reason named on it. Passing
// nil detaches. Nothing about the read itself changes;
// the check is a verdict ON the read, applied last.
func (in *Interpreter) AttachOntology(o *Ontology) {
	if o == nil {
		in.checker = nil
		return
	}
	in.checker = NewChecker(o)
}

// Objects returns the interpreter's session object
// table: every value its lines have seated, with the
// type it carries — the object layer's memory, exposed
// so a host program can show or use what the session
// knows.
func (in *Interpreter) Objects() *ObjectTable {
	return in.session.objects
}

// Explain returns the per-word provenance of a line
// against one named declaration: which of the line's
// words that declaration's profile knows, and how it
// knows them (see cmdmatch.WordHit). An unknown name —
// or an interpreter with no declarations — explains
// nothing (nil). This is the adopter's debugging path
// for a command that matched when it should not have,
// or did not when it should.
func (in *Interpreter) Explain(line, commandName string) []cmdmatch.WordHit {
	if in.matcher == nil {
		return nil
	}
	return in.matcher.Explain(line, commandName)
}

// Commands returns the declarations the interpreter can
// match, in registry order (nil when it has none).
func (in *Interpreter) Commands() []cmdmatch.Declaration {
	if in.reg == nil {
		return nil
	}
	return in.reg.Scripts
}

// Labels returns the meaning labels the interpreter's
// classifier can read, sorted (nil when it has none).
func (in *Interpreter) Labels() []string {
	if in.clf == nil {
		return nil
	}
	return in.clf.Labels
}

// KindOf returns the kind a label belongs to in the
// interpreter's tree, or "" when the label carries none
// (or is unknown, or there is no classifier).
func (in *Interpreter) KindOf(label string) string {
	if in.clf == nil {
		return ""
	}
	return in.clf.KindOf(label)
}
