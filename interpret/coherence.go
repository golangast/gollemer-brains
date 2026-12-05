package interpret

import (
	"fmt"
	"strings"
)

// Consistency checking. The readers each speak for
// their own evidence; until the checker, nothing held a
// finished reading against the declared shape of the
// domain — the ontology (ontology.go) — so a reading
// could be internally incoherent and still be acted on,
// its incoherence visible only in fields nobody
// consulted. Three incoherence classes, all decidable
// from the ontology and the reading alone:
//
//   - KIND-PATH CLASH: the label head files the line
//     under a concept whose declared kind is the
//     OPPOSITE of the kind the kind head reads
//     (KindsDisjoint: make×remove, play×remove,
//     schedule×remove). Two heads of one read assert
//     opposite polarities; at most one can be right,
//     and the read names no winner.
//   - UNMET RELATION: a command reading still carrying
//     relation violations — a seated value whose type
//     fails its relation's declared range. The
//     violations were computed and recorded, then
//     ignored by every consumer.
//   - SESSION TYPE MISMATCH: the same, where the
//     violation is the session layer's: a value seated
//     under a type that contradicts the type the
//     session already knows it by. Same field, same
//     treatment; the reason names which.
//
// Degradation sheds to the next tier, visibly, never a
// silent patch: an incoherent label read is set aside
// (the kind guess stands, so the line can still take
// the kind tier, the teach offer, or silence — the
// host's ordinary abstention paths); an incoherent
// command reading is withheld the way a torn relation
// withholds it (WithheldCommand names what stood). The
// reason is carried on the reading itself
// (Reading.Incoherent) and in its trace, so any host
// can show it.
//
// Jurisdiction: the checker judges the trained read's
// internal coherence and a command reading's standing
// against its own declarations. A matcher claim's
// tension with the kind head is NOT judged here — that
// tension belongs to the arbitration and the talk
// guard, whose resolutions are the declared policy's
// (policy.json), and the frozen fences pin them.
//
// A Checker is built from an ontology; a host attaches
// it (Interpreter.AttachOntology, or its own call on a
// chain's reading) and readings come back checked.
// Unattached, nothing changes: the check is opt-in
// machinery over the same readings.

// Checker validates readings against an ontology.
type Checker struct {
	onto *Ontology
}

// NewChecker builds a checker over an ontology. The
// ontology is the authority for a concept's filed
// kind; a reading whose label the ontology does not
// know falls back to the kind the reading itself
// carries.
func NewChecker(o *Ontology) *Checker { return &Checker{onto: o} }

// labelKind is the kind a reading's label is filed
// under: the ontology's declaration when it knows the
// label, else the kind the reading itself carries.
func (c *Checker) labelKind(r *Reading) string {
	if c != nil && c.onto != nil {
		if kind := c.onto.KindOf(r.Label); kind != "" {
			return kind
		}
	}
	return r.Kind
}

// Check reports a reading's incoherence: the reasons
// it is incoherent, or none. Pure inspection — Degrade
// is the applying form.
func (c *Checker) Check(r *Reading) []string {
	var reasons []string
	if r.Label != "" && r.KindGuess != "" {
		if kind := c.labelKind(r); KindsDisjoint(kind, r.KindGuess) {
			reasons = append(reasons, fmt.Sprintf("kind-path clash: the concept %s is filed under %s, but the kind head reads %s — opposite kinds in one read", r.Label, kind, r.KindGuess))
		}
	}
	if r.Command != "" && len(r.Violations) > 0 {
		for _, v := range r.Violations {
			if strings.HasPrefix(v, "object type mismatch") {
				reasons = append(reasons, "session type mismatch on the "+r.Command+" reading: "+v)
			} else {
				reasons = append(reasons, "unmet relation on the "+r.Command+" reading: "+v)
			}
		}
	}
	return reasons
}

// Degrade applies the checker's visible degradation to
// a reading in place and returns the reasons, or none
// when the reading is coherent. An incoherent label
// read is set aside (its kind guess stands); an
// incoherent command reading is withheld whole. The
// reasons land on Reading.Incoherent and in the trace.
func (c *Checker) Degrade(r *Reading) []string {
	reasons := c.Check(r)
	if len(reasons) == 0 {
		return nil
	}
	for _, reason := range reasons {
		r.Trace = append(r.Trace, "coherence: "+reason+" — the incoherent part of the read is set aside, not acted on")
	}
	r.Incoherent = strings.Join(reasons, "; ")
	if r.Label != "" && r.KindGuess != "" {
		if kind := c.labelKind(r); KindsDisjoint(kind, r.KindGuess) {
			r.Label, r.LabelConf, r.Kind = "", 0, ""
		}
	}
	if r.Command != "" && len(r.Violations) > 0 {
		// The same shed shape as a torn relation's
		// (readers.go): the command named in
		// WithheldCommand, its seats released.
		r.WithheldCommand = r.Command
		r.Command, r.CommandScore = "", 0
		r.Relational = false
		r.Slots, r.SlotTypes = nil, nil
	}
	return reasons
}
