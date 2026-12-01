package main

import (
	"strings"
	"unicode"
)

// Graceful degradation for replies (round 12), after The
// Coding Gopher's "Graceful Service Degradation Patterns":
// a fallback is a static default, valid only while its
// precondition holds, and degradation must be VISIBLE —
// never a stale answer served as if it were live.
//
// In this program the taught gist is the static default.
// The gist route (brains.go) already enforces the
// precondition on the way IN: a confident read on a
// question-shaped line is answered with that read's own
// gist. The hole is the way AROUND: free generation can
// produce gist-shaped text belonging to a DIFFERENT
// meaning than the line's read — or to some meaning while
// the read abstained — and serve it as an answer. Round
// 11 named the cost: talk lines answered with a find
// gist, a build-server ack, a trim-text ack, a list-files
// ack, none of them the line's meaning. The reply below
// is a fallback whose precondition never held.
//
// The check is gist PROVENANCE, one general rule over the
// same modal-gist table the gist route uses: after the
// chat route produces a reply, compare it against every
// label's taught gist by content-token overlap.
//
//   - The reply matches the read's OWN gist: it is the
//     fallback, served correctly. It stands.
//   - The reply matches a DIFFERENT meaning's gist (or
//     any gist, when the read abstained): a stale
//     fallback. It is shed — it fails VISIBLY instead of
//     speaking, as silence on a talk line or the teach
//     offer on a want line, the two visible failures the
//     program already has. No new chrome.
//   - The reply matches no gist: genuine generation. It
//     stands, garble and all — the speaking wall is a
//     different problem, and this check does not pretend
//     to grade prose.
//
// The bars were calibrated on the round-11 failure
// shapes and the round-12 degradation set's baseline
// replies, and frozen before the set was scored on the
// mechanism (record: round12-verify/NOTES.md): the known
// mimicries carry at least half their gist's content
// tokens, the known-good generations at most a quarter.
// The check's known blind spot, named at calibration: a
// reply that PARAPHRASES a meaning instead of reciting
// its gist ("trim a text down" for a gist that says
// "summary request") shares too few tokens to catch.
// Provenance judges what was served, not what was meant.

// gistContainmentBar and gistCoverageBar are the frozen
// overlap bars: a reply matches a gist when at least
// half the gist's content tokens are spoken AND at
// least a quarter of the reply's content tokens come
// from that gist. Containment is the primary signal (a
// woven reply keeps the gist's words while adding the
// line's); coverage keeps a long reply that merely
// mentions a short gist's words from counting as
// serving it.
const (
	gistContainmentBar = 0.50
	gistCoverageBar    = 0.25
)

// gistStopwords are the function words the overlap
// ignores: they are in every gist and every reply, so
// they carry no provenance. (The calibration used this
// same list.)
var gistStopwords = map[string]bool{
	"a": true, "an": true, "the": true, "is": true, "are": true,
	"was": true, "were": true, "it": true, "its": true, "this": true,
	"that": true, "these": true, "those": true, "i": true, "you": true,
	"he": true, "she": true, "we": true, "they": true, "me": true,
	"him": true, "her": true, "us": true, "them": true, "my": true,
	"your": true, "his": true, "our": true, "their": true, "to": true,
	"of": true, "in": true, "on": true, "at": true, "for": true,
	"with": true, "and": true, "or": true, "but": true, "so": true,
	"as": true, "by": true, "from": true, "be": true, "been": true,
	"am": true, "do": true, "does": true, "did": true, "have": true,
	"has": true, "had": true, "can": true, "could": true, "will": true,
	"would": true, "shall": true, "should": true, "may": true,
	"might": true, "not": true, "no": true, "yes": true, "if": true,
	"then": true, "than": true, "too": true, "very": true, "just": true,
}

// gistTokens reduces a text to its content-token set:
// lowercase word tokens (letters, digits, apostrophes)
// with the stopwords dropped.
func gistTokens(s string) map[string]bool {
	out := map[string]bool{}
	for _, w := range strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '\''
	}) {
		if w != "" && !gistStopwords[w] {
			out[w] = true
		}
	}
	return out
}

// gistOverlap reports the reply's overlap with one
// gist: containment (the share of the gist's content
// tokens the reply speaks) and whether the pair crosses
// both frozen bars.
func gistOverlap(reply map[string]bool, gist string) (float64, bool) {
	gt := gistTokens(gist)
	if len(gt) == 0 || len(reply) == 0 {
		return 0, false
	}
	inter := 0
	for w := range gt {
		if reply[w] {
			inter++
		}
	}
	containment := float64(inter) / float64(len(gt))
	coverage := float64(inter) / float64(len(reply))
	return containment, containment >= gistContainmentBar && coverage >= gistCoverageBar
}

// gistShed applies the provenance check to a chat reply:
// it reports the label whose gist the reply serves, when
// that gist is not the read's own — the stale-fallback
// case. ok is false when the reply stands: it matched
// the read's own gist (the fallback served correctly) or
// no gist at all (genuine generation).
func (d *demo) gistShed(read intentRead, ans string) (label string, ok bool) {
	if len(d.chatGists) == 0 {
		return "", false
	}
	rt := gistTokens(ans)
	if len(rt) == 0 {
		return "", false
	}
	// The read's own gist first: a reply that serves it
	// is the fallback working, whatever else it resembles.
	if read.label != "" {
		if gist, has := d.chatGists[read.label]; has {
			if _, match := gistOverlap(rt, gist); match {
				return "", false
			}
		}
	}
	best, bestCont := "", 0.0
	for label, gist := range d.chatGists {
		if label == read.label {
			continue
		}
		if cont, match := gistOverlap(rt, gist); match && cont > bestCont {
			best, bestCont = label, cont
		}
	}
	if best == "" {
		return "", false
	}
	return best, true
}
