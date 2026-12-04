package main

import (
	"fmt"

	"github.com/golangast/gollemer-brains/cmdmatch"
)

// The arbitration (round 10). The matcher reads first in
// this program, and for most lines its word match is the
// whole story. But a claim can rest on two or three words
// from a description that happen to live in the line while
// the line's MEANING is another command's — or no
// command's at all: "move the database from the old folder
// to the new one" was claimed by the cleanup script on
// mov+old+folder, and "empty the trash" by the same script
// on empty+trash, while the trained classifier — taught
// the seam families with contrast rows, rivals included —
// read both lines correctly and had no vote. Round 9
// priced the trained decider as a REPLACEMENT decider and
// it failed on recall; this is the narrower authority the
// measurement left standing: the trained read may
// CONTRADICT a claim it was trained to judge, and only
// then.
//
// The rules, all general — no line lists, no per-command
// cases, nothing keyed on the words of any one failure:
//
//   - The read is the classifier's primary read at or
//     above its standing bar, with readIntent's own
//     discipline (a read the disjointness check would
//     withhold does not arbitrate; a fallback-composed
//     read does not arbitrate — composition is a rescue
//     for abstentions, not a trained judgement).
//   - A TALK read withholds any claim. Talk is the
//     classifier's home turf, and the round-8 guard
//     already established that a talk read outranks a
//     word match on question-shaped lines; this extends
//     the same authority to statements, which is where
//     the past-tense talk claims lived ("i downloaded a
//     great movie last night").
//   - Any other contradiction — replace or withhold —
//     requires the CLAIMED command to carry a declared
//     intent binding (Declaration.Intent): the classifier
//     can only contradict a claim from a family it was
//     trained on. A command with no binding — every
//     taught command, and shipped commands no label
//     serves — keeps its claims against want reads,
//     because the classifier has no label for it and its
//     disagreement there is not knowledge (round 9's
//     one-sentence measurement: a taught command lives
//     only in the matcher, and a trained engine given
//     the teach sentence reads the want as another
//     family entirely).
//   - When the read names a DIFFERENT bound command,
//     the claim is replaced by that command: its own
//     seating, preview and gates apply unchanged, and
//     the score it presents with is the matcher's own
//     ranked score for it — its word support, honestly
//     labelled, not the classifier's confidence in the
//     matcher's units.
//   - When the read names an unbound want, the claim is
//     withheld and the line takes the ordinary unclaimed
//     path, where the trained read routes it (chat,
//     file understanding, or the teach offer).
//   - Agreement, a sub-bar read, or no classifier: the
//     claim stands, and — like the talk guard — the
//     arbitration leaves the line's output and inspect
//     traces exactly as they were. One trace line is
//     emitted only when the outcome changes, naming the
//     claim, the trained read, and what was done.
//
// The scope is the single-line claim in handle(); plan
// segments resolve through their own two-phase matcher
// (routine.go) and are not arbitrated this round.

// arbOutcome is an arbitration verdict on a standing
// matcher claim.
type arbOutcome int

const (
	arbStand arbOutcome = iota
	arbReplace
	arbWithhold
)

// intentBindings derives the label<->command maps from
// the registry's declared intent fields. Derived on each
// consultation — a registry is a handful of entries, and
// deriving keeps the maps true across a session's
// teaching (a taught entry states no intent and simply
// never appears).
func (d *demo) intentBindings() (byLabel, byCommand map[string]string) {
	byLabel = map[string]string{}
	byCommand = map[string]string{}
	if d.reg == nil {
		return byLabel, byCommand
	}
	for _, s := range d.reg.Scripts {
		if s.Intent == "" {
			continue
		}
		byLabel[s.Intent] = s.Name
		byCommand[s.Name] = s.Intent
	}
	return byLabel, byCommand
}

// arbitrateRead is the classifier's primary read under
// the arbitration's discipline: Predict's standing bar,
// and a read the disjointness check would withhold is
// set aside — a torn read is not a judgement. Quiet: no
// traces, exactly like guardTalkRead.
func (d *demo) arbitrateRead(line string) (label string, conf float64) {
	if d.clf == nil {
		return "", 0
	}
	label, conf = d.clf.Predict(line)
	if label == "" {
		return "", 0
	}
	ranked := d.clf.RankedLabels(line)
	if len(ranked) > 0 && ranked[0].Label == label {
		if _, withheld := disjointWithhold(d.clf.KindOf, ranked); withheld {
			return "", 0
		}
	}
	return label, conf
}

// arbitrateClaim decides a standing matcher claim's fate
// against the trained read. On arbReplace it returns the
// replacement declaration and the score it presents
// with; on arbWithhold the caller sets the claim aside
// and takes the unclaimed path. The trace string is the
// one inspect line the outcome earns — claim, trained
// read, outcome — and is empty when the claim stands.
func (d *demo) arbitrateClaim(line string, decl cmdmatch.Declaration) (cmdmatch.Declaration, float64, arbOutcome, string) {
	// The arbitration's switches are the policy's
	// (policy.go): the -arbitrate flag and the declared
	// arbitration.enabled both gate the whole mechanism,
	// and each rule below is in force only when the
	// policy declares it. The shipped policy declares
	// them all — the behaviour this code always had.
	pol := d.policyOrDefault()
	if !d.arbitrate || !pol.Arbitration.Enabled || d.clf == nil {
		return decl, 0, arbStand, ""
	}
	label, conf := d.arbitrateRead(line)
	if label == "" {
		return decl, 0, arbStand, ""
	}
	byLabel, byCommand := d.intentBindings()
	boundLabel, claimedBound := byCommand[decl.Name]
	if label == boundLabel {
		return decl, 0, arbStand, "" // the read speaks for the claim
	}
	if pol.Arbitration.TalkWithholds && d.clf.KindOf(label) == "talk" {
		trace := fmt.Sprintf("arbitration: withheld the claim on %s — the trained read is %s (%.2f), talk, not a want any script serves; the line goes to the brains as if unclaimed", decl.Name, label, conf)
		return decl, 0, arbWithhold, trace
	}
	if !claimedBound {
		return decl, 0, arbStand, ""
	}
	if pol.Arbitration.ReplaceBound {
		if name, ok := byLabel[label]; ok {
			if repl, found := d.reg.Find(name); found {
				score := 0.0
				for _, s := range d.matcher.Rank(line) {
					if s.Script.Name == name {
						score = s.Score
						break
					}
				}
				trace := fmt.Sprintf("arbitration: replaced the claim on %s — the trained read is %s (%.2f), the meaning %s serves; %s presents on its own words (%.2f)", decl.Name, label, conf, name, name, score)
				return repl, score, arbReplace, trace
			}
		}
	}
	if !pol.Arbitration.WithholdUnbound {
		return decl, 0, arbStand, ""
	}
	trace := fmt.Sprintf("arbitration: withheld the claim on %s — the trained read is %s (%.2f), a want no script here serves; the line goes to the brains as if unclaimed", decl.Name, label, conf)
	return decl, 0, arbWithhold, trace
}
