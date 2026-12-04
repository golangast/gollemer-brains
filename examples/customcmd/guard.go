package main

import (
	"fmt"
	"strings"

	"github.com/golangast/gollemer-brains/cmdmatch"
)

// The talk guard (round 8). The matcher reads first in
// this program — a declaration is the owner's own words
// for their own thing — but a claim is only as strong as
// the words it rests on, and the matcher's own bars count
// a typo repair as a matched word. So a line of talk can
// be claimed on ONE word the user actually typed plus one
// word the repair guessed: "do you like go" against a
// taught command whose description carries "jim.go" and
// "first line" matched at 1.13 on "go" (typed) and "like"
// repaired to "line" (guessed) — and the chat brain, which
// read the line as talk and had an answer for it, never
// saw it. The same thin mass made the teach offer fire on
// "what do you like": the closest script's mass was one
// repaired word, and mass alone reads as want evidence.
//
// The guard is the matcher's two-words philosophy applied
// to the claim as a whole, on the lines where another
// brain has a prior claim: when a line is QUESTION-shaped
// and the intent classifier reads it as TALK, a script
// claim stands only if it rests on at least two words the
// user actually typed (exact or cousin hits — a cousin is
// a typed word that means a profile word; a repair is a
// guess at a word never typed, and does not count). A
// claim that fails is set aside, and the line takes the
// ordinary unclaimed path — the brains read it, and the
// teach offer's own talk check (below) keeps the offer
// from firing on it there. Legitimate question-shaped
// COMMANDS are untouched: they read as their want kind
// (make, remove, …), never as talk, so the guard never
// engages on them — it keys on the talk read, not on the
// question shape alone.
//
// The classifier signal is the one available at claim
// time, computed with readIntent's own discipline (a
// confident label stands unless the disjointness check
// withholds it; otherwise the kind guess speaks) but
// QUIETLY: no inspect traces are emitted here, so a claim
// that survives the guard leaves the line's output —
// traces included — exactly as it was before the guard
// existed. When the guard does veto, one trace line says
// so, and the abstain path that follows traces itself as
// usual.

// guardTalkRead computes the classifier's talk signal for
// the guard: the standing label ("" when none stands) and
// whether the read takes the line for talk.
func (d *demo) guardTalkRead(line string) (label string, talk bool) {
	if d.clf == nil {
		return "", false
	}
	label, _ = d.clf.Predict(line)
	if label != "" {
		ranked := d.clf.RankedLabels(line)
		if len(ranked) > 0 && ranked[0].Label == label {
			if _, withheld := disjointWithhold(d.clf.KindOf, ranked); withheld {
				label = ""
			}
		}
	}
	if label != "" {
		return label, d.clf.KindOf(label) == "talk"
	}
	kg, _ := d.clf.PredictKind(line)
	return "", kg == "talk"
}

// readIsTalk reports whether a finished intent read (the
// abstain path's own, fallback included) takes the line
// for talk: a standing label of kind talk, or — with no
// label standing — a talk kind guess.
func readIsTalk(read intentRead) bool {
	if read.label != "" {
		return read.kind == "talk"
	}
	return read.kindGuess == "talk"
}

// talkGuardVeto decides whether the matcher's claim on
// this line is set aside by the talk guard, and if so,
// why — the why names the typed words the claim rested on
// and the guesses it needed, for the inspect trace.
func (d *demo) talkGuardVeto(line string, decl cmdmatch.Declaration) (bool, string) {
	if !d.policyOrDefault().TalkGuard.Enabled || d.clf == nil || d.matcher == nil || !looksLikeQuestion(line) {
		return false, ""
	}
	if _, talk := d.guardTalkRead(line); !talk {
		return false, ""
	}
	typed := 0
	var typedWords, guessed []string
	for _, h := range d.matcher.Explain(line, decl.Name) {
		if h.Via == "" {
			continue
		}
		if h.ScoredAs == h.Word {
			typed++
			typedWords = append(typedWords, h.Word)
		} else {
			guessed = append(guessed, fmt.Sprintf("%s (scored as %s, typo repair)", h.Word, h.ScoredAs))
		}
	}
	if typed >= d.policyOrDefault().TalkGuard.MinTypedWords {
		return false, ""
	}
	why := fmt.Sprintf("the line reads as talk, and the claim rests on %d typed word(s)", typed)
	if len(typedWords) > 0 {
		why += " [" + strings.Join(typedWords, ", ") + "]"
	}
	if len(guessed) > 0 {
		why += "; the rest was guessed: " + strings.Join(guessed, ", ")
	}
	return true, why
}
