package main

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-model/data"
)

// All the brains: the matcher is the first call on a line,
// but it is no longer the only mind in the room. When the
// matcher abstains — the line names no script — the other
// brains read it, each doing the job it was trained for:
//
//   - the INTENT classifier (trained in memory at startup
//     from examples/pairs.jsonl) says what the line MEANS:
//     a label, its kind, and a confidence. Its read steers
//     everything below and is shown to the user — routing
//     is visible, never a hidden choice the user must make.
//   - the CHAT brain (brain.gob, the seq2seq trained on
//     pairs.jsonl) ANSWERS conversation: greetings, small
//     talk, feelings, and the questions it knows (the
//     explain_* meanings). Its replies can still garble —
//     the speaking wall stands — but the route is its job.
//   - the FILE brain (filebrain.gob, trained on
//     filecommands.jsonl) READS file wants: create, delete,
//     list. It prints what it understood — and that is all.
//     customcmd never acts on files; acting is the filecmd
//     example's job, in its sandbox.
//   - the generic EXTRACTOR (custombrain.gob) stays what
//     it was: the slot reader for matched scripts.
//
// The user never chooses a brain. They type a line — a
// want, a question, a greeting, a plan — and the routing
// below picks the reader behind the scenes. Brain names
// appear only on the labels of the answers themselves.
//
// Every brain is optional at runtime: a missing or
// unwired brain simply removes its route, and with none
// wired the REPL behaves exactly as it did before they
// arrived — which is also how the older tests, wiring
// none, keep passing.

// fileActionLabels are the meanings the file brain owns:
// the file route fires for these and no others.
var fileActionLabels = map[string]bool{
	"create_file": true,
	"delete_file": true,
	"list_files":  true,
}

// wantKinds are the kinds whose confident label means
// "a want no script here can do" — the teach offer's
// territory. A confident label of one of these kinds is
// itself want evidence, beside looksLikeWant's signals.
var wantKinds = map[string]bool{
	"make":        true,
	"remove":      true,
	"schedule":    true,
	"play":        true,
	"communicate": true,
	"travel":      true,
}

// intentRead is one line's read by the intent classifier:
// the label it chose ("" when it abstained) with its
// confidence and kind, plus the kind classifier's own
// guess for lines the label read left behind.
type intentRead struct {
	label     string
	conf      float64
	kind      string // KindOf(label); "" when the label abstained
	kindGuess string
	kindConf  float64
	// fallback marks a label composed by the factorized
	// fallback (factor.go) after the primary read
	// abstained. It routes and gists exactly like a
	// primary read; the mark is internal (no annotation
	// is ever printed) and exists for tests and tuning.
	fallback bool
	// withheld records a confident primary read the
	// disjointness check set aside (disjoint.go): the
	// label it was, and the disjoint-kind rival it was
	// torn against. Both empty when nothing was
	// withheld. The mark is internal, like fallback's.
	withheld       string
	withheldRival  string
	withheldRivalK string // the rival's kind (for the inspect trace)
}

// readIntent asks the in-memory classifier about a line.
// ok is false when no classifier is wired. The read
// itself comes through the routing surface (router.go):
// the chain's label head reads, the disjointness check
// withholds a torn read, the kind head guesses, and —
// when the label read abstains — the factorized
// fallback gets its one chance to compose a read from
// the kind guess and the line's object words. The read
// it returns is consumed at exactly the point the old
// hand-wired read was, so the precedence around it —
// matcher first, looksLikeWant before any kind-guess
// routing in the no-label branch — is untouched. The
// inspect traces are the surface's own trace lines for
// the intent-side decisions, re-emitted here: the same
// lines, because they are now literally the same code.
func (d *demo) readIntent(line string) (intentRead, bool) {
	if d.clf == nil {
		return intentRead{}, false
	}
	reading, ok := d.routerReading(line)
	if !ok {
		return intentRead{}, false
	}
	r := intentRead{
		label:     reading.Label,
		conf:      reading.LabelConf,
		kind:      reading.Kind,
		kindGuess: reading.KindGuess,
		kindConf:  reading.KindConf,
		fallback:  reading.Fallback,
		withheld:  reading.Withheld,
	}
	if reading.Withheld != "" {
		r.withheldRival = reading.WithheldRival
		r.withheldRivalK = d.clf.KindOf(reading.WithheldRival)
	}
	for _, t := range reading.Trace {
		if strings.HasPrefix(t, "intent:") || strings.HasPrefix(t, "disjointness:") || strings.HasPrefix(t, "fallback:") || strings.HasPrefix(t, "coherence:") {
			d.tracef("%s", t)
		}
	}
	return r, true
}

// routeAbstain is consulted when the matcher abstains: it
// gives the line to the brain whose job it is, and
// reports whether one took it. The precedence (declared
// in the build notes before it was measured):
//
//  1. a file-action label goes to the file brain;
//  2. a confident conversational label (kind talk or
//     find — small talk, feelings, questions) goes to the
//     chat brain;
//  3. a confident want-kind label is NOT routed here —
//     it is a want, and the caller offers teaching;
//  4. with no label, the file brain's own classifier
//     reads the line (its labels are exactly the file
//     actions plus a chat class): a confident file
//     action goes to the file route;
//  5. with no label, a line that LOOKS like a want
//     (looksLikeWant) is the caller's teach territory,
//     not the chat brain's — the kind classifier guesses
//     "talk" for most unseen lines, talk being its
//     diffuse neighbourhood, and routing by that guess
//     alone would send every unknown want to chat and
//     starve the teach loop;
//  6. a remaining line whose kind guess is FIND is
//     claimed at the ladder's KIND TIER (round 14): the
//     find kind's declared frame answers. Before the
//     ladder it was claimed SILENTLY — a find-shaped
//     line the label read abstained on, the factorized
//     fallback could not compose, and no gist answers
//     has nothing behind it but free generation, and
//     generation on a missed concept read is where the
//     garble lived, up to a wrong concept's text stated
//     confidently. The kind frame keeps the honesty
//     (it claims no concept) without the cliff edge:
//     it says what would answer the line instead of
//     nothing. With no frames wired the silent claim
//     stands, exactly as round 13 left it. A remaining
//     line whose kind guess is TALK takes the talk
//     kind's frame the same way, and only then — no
//     frames wired — goes to the chat brain's
//     generation: conversation is generation's home
//     turf, and the measured record has talk
//     abstentions producing partial, on-topic replies
//     ("explain variables to me" opens with the
//     variable gist's own first sentences) that
//     silence would only lose.
//
// A route whose brain is not wired does not fire: the
// line falls through to the caller's ordinary path.
func (d *demo) routeAbstain(line string, ranked []cmdmatch.Scored, read intentRead, haveRead bool) bool {
	if !haveRead {
		return false
	}
	if fileActionLabels[read.label] {
		if d.filePredict == nil {
			return false
		}
		d.tracef("route: file brain (label %s)", read.label)
		d.fileRoute(line, read)
		return true
	}
	if read.label != "" {
		if read.kind == "talk" || read.kind == "find" {
			if d.chatAnswer == nil {
				return false
			}
			d.tracef("route: chat brain (label %s, kind %s)", read.label, read.kind)
			return d.chatRoute(line, ranked, read)
		}
		return false // a want-kind label: the caller's teach path
	}
	if d.filePredict != nil {
		if lp, _ := d.filePredict(line); fileActionLabels[lp] {
			d.fileRoute(line, read)
			return true
		}
	}
	if d.looksLikeWant(line, ranked) && !(looksLikeQuestion(line) && readIsTalk(read)) {
		// The talk guard (guard.go) carves one line out of
		// this step: a question-shaped line the intent
		// read takes for talk is conversation even when a
		// script is its neighbour — its want evidence is
		// the neighbour's mass, which one repaired word
		// can supply. It falls through to the kind routing
		// below instead of the teach territory.
		return false
	}
	if read.kindGuess == "find" {
		// The ladder's kind tier (ladder.go): a kind the
		// classifier still names confidently earns its
		// declared frame — the rung round 14 put where
		// the silent claim stood. With no frames wired,
		// the round-13 behaviour stands exactly:
		// silent abstention (precedence 6 above) — the
		// line is claimed, nothing is printed.
		if frame, ok := d.frames.kindFrame("find"); ok {
			d.kindTierAnswer(read, frame)
			return true
		}
		d.tracef("route: silence — a find-shaped line no read could take (silent abstention)")
		return true
	}
	if read.kindGuess == "talk" {
		// The kind tier again: a talk guess takes the
		// talk kind's declared frame before generation
		// is asked to improvise on an abstention. With
		// no frames wired, generation answers as it
		// always has.
		if frame, ok := d.frames.kindFrame("talk"); ok {
			d.kindTierAnswer(read, frame)
			return true
		}
		if d.chatAnswer == nil {
			return false
		}
		d.tracef("route: chat brain (kind guess talk, no label)")
		return d.chatRoute(line, ranked, read)
	}
	return false
}

// modalGists computes, per intent label, the concept's
// taught gist: the most frequent output among the
// label's pairs (ties keep the earliest in file order).
// The speaking data was built convergent -- a handful of
// canonical gists reused across many phrasings -- so the
// mode is the concept's canonical answer, not an average.
func modalGists(pairs []data.Pair) map[string]string {
	counts := map[string]map[string]int{}
	for _, p := range pairs {
		if p.Intent == "" || strings.TrimSpace(p.Output) == "" {
			continue
		}
		if counts[p.Intent] == nil {
			counts[p.Intent] = map[string]int{}
		}
		counts[p.Intent][p.Output]++
	}
	gists := make(map[string]string, len(counts))
	for _, p := range pairs {
		if p.Intent == "" {
			continue
		}
		if _, counted := counts[p.Intent]; !counted {
			continue
		}
		if _, done := gists[p.Intent]; done {
			continue
		}
		best, bestN := "", 0
		seen := map[string]bool{}
		for _, q := range pairs {
			if q.Intent != p.Intent || seen[q.Output] {
				continue
			}
			seen[q.Output] = true
			if counts[p.Intent][q.Output] > bestN {
				best, bestN = q.Output, counts[p.Intent][q.Output]
			}
		}
		gists[p.Intent] = best
	}
	return gists
}

// questionOpeners are the line-initial forms that mark a
// line as a question even without a "?": the probe lines
// and most typed questions arrive unpunctuated.
var questionOpeners = []string{
	"what", "why", "how", "when", "which", "who",
	"can you", "could you", "tell me", "explain",
	"is", "are", "does", "do",
}

// looksLikeQuestion reports whether a line has a
// question's shape: a trailing "?" or a question opener.
func looksLikeQuestion(line string) bool {
	s := strings.ToLower(strings.TrimSpace(line))
	if strings.HasSuffix(s, "?") {
		return true
	}
	for _, o := range questionOpeners {
		if s == o || strings.HasPrefix(s, o+" ") {
			return true
		}
	}
	return false
}

// answerChat produces the chat brain's answer to a line
// the read routed here. The classifier reads concept
// lines far better than the chat brain answers them, so
// a confident label (a non-empty label IS at/above the
// classifier's standing threshold) on a question-shaped
// line is answered with the concept's taught gist --
// the modal output of the label's own training rows --
// instead of free generation. (Prepending the label as
// a marker to the decoder input was measured first and
// lifted nothing; see the build notes.)
//
// The response ladder (ladder.go) adds its rungs
// around the gist rung: below it, a direct TALK read
// whose label declares reply frames answers with the
// modal frame that fits; and a line with NO label but
// a confident kind guess answers at the kind tier in
// routeAbstain. A frame answer reports framed=true:
// it is declared data, and the provenance shed in
// chatRoute does not judge it. Every other line -- no
// label, no gist, no frame, not a question -- takes
// the plain generation path, unchanged.
//
// One rung the stage-2 spec named is deliberately NOT
// built: demoting a composed read to the kind tier.
// The spec wrote it against stage 1's composition —
// a third, weaker read behind the fallback, which
// five attempts never landed. The only composed read
// in the shipped stack is the round-7 fallback's, and
// it is a FULL read by the standing record: it gists
// exactly like a primary read (TestFallbackGistRoute),
// and demoting it was measured in this build's first
// ladder pass — six speaking lines that round 13
// answered with the correct concept gist (channels,
// variables, pointers, function) took the generic find
// frame instead. Six coherent lines lost is the
// stage-2 bar's own definition of failure, so the
// fallback read keeps its gist; the record is in
// round14-verify/NOTES.md.
func (d *demo) answerChat(line string, read intentRead) (ans string, framed bool, err error) {
	if read.label != "" && looksLikeQuestion(line) {
		if gist, ok := d.chatGists[read.label]; ok && strings.TrimSpace(gist) != "" {
			d.tracef("chat: the taught gist for %s answers (no generation)", read.label)
			return gist, false, nil
		}
	}
	if read.label != "" && read.kind == "talk" && d.frames != nil {
		if frame, ok := d.frames.labelFrame(read.label, line); ok {
			d.tracef("ladder: reply frame for %s answers (no generation)", read.label)
			return frame, true, nil
		}
	}
	d.tracef("chat: free generation")
	ans, err = d.chatAnswer(line)
	return ans, false, err
}

// chatRoute hands a conversational line to the chat
// brain and prints its answer, labelled. The intent read
// that sent it there steers the routing but is not
// printed (John's rule, 2026-11-26: no annotations —
// just the answer).
//
// Before anything is printed, the reply passes the
// gist-provenance check (degrade.go): a reply that
// serves a gist other than the read's own is a stale
// fallback, and it is shed instead of spoken — the
// degradation is visible, as silence on a talk line or,
// on a want-shaped line, the teach offer (chatRoute
// reports the line unhandled and the caller offers
// teaching, exactly as if the chat route had never
// taken it). The return value is routeAbstain's: true
// when the line is settled here, false when the caller
// should continue to the teach offer.
func (d *demo) chatRoute(line string, ranked []cmdmatch.Scored, read intentRead) bool {
	// The session ledger (ledger.go) notes every line
	// this route takes — the accumulation is the whole
	// of its job, and it touches nothing the route
	// prints: the note only tallies, and the inspect
	// line rides the trace, which is silent unless
	// -inspect is on. The note goes through the shared
	// door (feedLedger): should this route shed the
	// line to the teach offer below, the offer's own
	// feed finds the line already noted and adds
	// nothing — one line, one note.
	d.feedLedger(read)
	ans, framed, err := d.answerChat(line, read)
	if err != nil || strings.TrimSpace(ans) == "" {
		fmt.Fprintf(d.out, "%s (it could not answer that)\n", d.paint(ansiLabel, "chat brain:"))
		return true
	}
	if framed {
		// A ladder frame: declared data for this tier,
		// not generated speech — the provenance shed
		// below exists to catch generation serving a
		// stale meaning's gist, and a kind's own frame
		// is nobody's gist. It is spoken as declared.
		fmt.Fprintf(d.out, "%s %s\n", d.paint(ansiLabel, "chat brain:"), ans)
		return true
	}
	if label, shed := d.gistShed(read, ans); shed {
		reads := read.label
		if reads == "" {
			reads = "nothing (the read abstained)"
		}
		// The visible failure is chosen the way the
		// teach offer itself chooses: a line the read
		// takes for talk is a talk line, and talk gets
		// silence — neighbour mass alone does not make
		// it a want (that is the talk guard's lesson).
		// A want-shaped line the read does not take for
		// talk goes back to the caller, whose teach
		// offer is the visible failure for wants.
		if !readIsTalk(read) && d.looksLikeWant(line, ranked) {
			d.tracef("degraded: reply matched the %s gist; the line reads %s — the stale fallback is shed, and the want takes the teach path", label, reads)
			return false
		}
		d.tracef("degraded: reply matched the %s gist; the line reads %s — the stale fallback is shed; silence", label, reads)
		return true
	}
	fmt.Fprintf(d.out, "%s %s\n", d.paint(ansiLabel, "chat brain:"), ans)
	return true
}

// fileRoute hands a file want to the file brain and
// prints what it understood: its label for the line and,
// for create/delete, the filename its extractor heard.
// UNDERSTANDING ONLY — the block says so on its face:
// nothing is created, deleted, or listed here.
func (d *demo) fileRoute(line string, read intentRead) {
	label := read.label
	conf := read.conf
	kind := read.kind
	if lp, lc := d.filePredict(line); lp != "" {
		label = lp // the file brain's own read leads its block
		conf = lc
		if lp != read.label {
			kind = ""
			if d.clf != nil {
				kind = d.clf.KindOf(lp)
			}
		}
	}
	// The session ledger notes the file brain's own
	// read — the label and confidence that lead the
	// block below — as this line's winning read
	// (ledger.go). Whichever door brought the line here
	// (the intent read's file label, or the file
	// brain's own classifier on a label-less line), the
	// read that determined the printed answer is this
	// one, so it is the one the ledger tallies.
	d.feedLedger(intentRead{label: label, conf: conf, kind: kind})
	what := label
	if label == "create_file" || label == "delete_file" {
		if raw, err := d.fileExtract(line); err == nil {
			if name, ok := cleanFileName(raw); ok {
				what = fmt.Sprintf("%s — file %s", label, name)
			} else {
				what = fmt.Sprintf("%s — no clean filename heard", label)
			}
		}
	}
	fmt.Fprintf(d.out, "%s reads this as %s\n", d.paint(ansiLabel, "file brain:"), what)
	fmt.Fprintln(d.out, "  understanding only — nothing was created, deleted, or listed.")
}

// cleanFileName judges the file brain's raw answer the
// way filecmd's host does: exactly one token, a plain
// filename with an extension — no path separators, no
// "..". The model proposes; the host disposes. (The same
// guard, kept beside its second user; filecmd's copy is
// the original.)
func cleanFileName(raw string) (string, bool) {
	fields := strings.Fields(strings.TrimSpace(raw))
	if len(fields) != 1 {
		return "", false
	}
	name := fields[0]
	if strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") {
		return "", false
	}
	if !fileNameRe.MatchString(name) {
		return "", false
	}
	return name, true
}

var fileNameRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_-]*\.[A-Za-z0-9]+$`)

// teachOffer decides, on the ordinary abstain path,
// whether the line earns the teach offer. The offer
// fires on today's signals (looksLikeWant) or on a
// confident want-kind label — and never for a line a
// brain route already took, which is how small talk
// stays out of it. The offer stands alone: no read is
// printed before it (John's rule, 2026-11-26).
func (d *demo) teachOffer(line string, ranked []cmdmatch.Scored, read intentRead, haveRead bool) bool {
	// The talk guard's second half (guard.go): a
	// question-shaped line the intent read takes for talk
	// never earns the teach offer, whatever its closest
	// script's mass says — the offer is for wants, and
	// this line was conversation no brain answered.
	if haveRead && looksLikeQuestion(line) && readIsTalk(read) {
		d.tracef("talk guard: no teach offer — the line reads as talk")
		return false
	}
	if !d.looksLikeWant(line, ranked) && !(haveRead && read.label != "" && wantKinds[read.kind]) {
		return false
	}
	d.tracef("route: teach offer — an unmatched want no brain took")
	// The session ledger notes the read that produced
	// the offer (ledger.go): the want the classifier
	// saw is the line's winning read, even though no
	// brain could serve it — a conversation's point is
	// made of its unmet wants too. The note goes
	// through the shared door: a line the chat route
	// shed to this offer was already noted there, and
	// is not noted twice.
	d.feedLedger(read)
	d.teachFlow(line)
	return true
}
