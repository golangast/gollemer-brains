package main

import (
	"fmt"
	"sort"
	"strings"

	"github.com/golangast/gollemer-brains/cmdmatch"
)

// The session ledger: the conversation's memory of its
// own point.
//
// The brains read one line at a time and forget it: a
// line about Go, a line about a server, a line about how
// coding feels — each gets its own read, and no read ever
// meets the others. But the point of a conversation is
// never in one line; it is the accumulation. The ledger
// is that accumulation, kept as plain bookkeeping beside
// the brains — the same pattern as the session's object
// table (objects.go) and the command registry: declared
// data and deterministic code, no training, nothing
// learned from the lines themselves beyond the reads the
// classifier already made of them.
//
// What it keeps: ONE note per handled line, taken
// from the route that actually handled the line — the
// winning read or claim, never the candidates that
// lost. Every route that settles a line feeds it, at
// the point the route is chosen:
//
//   - the chat route feeds the line's intent read
//     (chatRoute in brains.go), abstentions included;
//   - a matcher claim feeds the CLAIM (claimRead
//     below): the declaration's bound intent where it
//     declares one, at the claim's own score — fed in
//     handle() where the settled claim is presented,
//     and at the near-tie pick in tie.go, whose chosen
//     claim is the line's winner the same way;
//   - a plan feeds each matched step's claim, the
//     line's decay taken once for the whole line
//     (handlePlan in plan.go): a plan line genuinely
//     carries several wants, one per step — that is
//     not double-counting candidates, it is the line's
//     own contents;
//   - the teach offer feeds the read that produced
//     the offer (teachOffer in brains.go) — the want
//     the classifier saw, which is why the line is
//     being offered teaching at all;
//   - the file route feeds the FILE BRAIN's own read
//     (fileRoute in brains.go): the label its
//     classifier chose and the confidence it chose it
//     with, the read that leads its printed block.
//
// The guard that keeps it to one note is demo's
// ledgerFed flag, reset by handle() for each line:
// the first feed point a line reaches is its note,
// and later points on the same line — a chat reply
// shed to the teach offer, a claim re-presented by
// the teach flow it just taught — find the flag set
// and add nothing. Lines no route reads feed nothing:
// corrections (a re-presentation of an EARLIER line,
// not a read of this one), declarations, the kind
// tier (a kind guess with no label — there is no
// concept to tally), and the bare commands.
//
// A note adds its read — a label and its confidence —
// to that label's standing weight. Before each
// addition every weight decays a little (ledgerDecay
// per line), so recent lines count more than old ones
// and a topic change can take over without the old
// topic being erased all at once. An abstention adds
// nothing but still lets a line's worth of decay
// pass: silence is time passing too. The one
// asymmetry: the session's first topic note counts
// extra (topicAnchor below) — a conversation opens
// on its subject, and the opening read is the
// subject's anchor against one late sub-question.
//
// Labels land in three buckets — topic (what the
// conversation is about), want (what he is trying to
// get), tone (how he feels) — derived from the read's
// KIND, which is declared data (the corpus's kind for
// the label, the same kind the ontology files it
// under):
//
//   - a want kind (wantKinds in brains.go: make,
//     remove, schedule, play, communicate, travel) is a
//     WANT — the bucket the teach offer already treats
//     as "trying to get something done". A registry
//     claim with no bound intent files here too, under
//     the claim kind (claimKind below): a claim is a
//     want the matcher could name, and the command's
//     own name is its label;
//   - kind find is TOPIC — its labels are the concepts
//     themselves (explain_*, ask_*, read_code …), the
//     things questions are about;
//   - kind show is a WANT: the ontology's whole show
//     kind is the file neighbourhood (list_files,
//     ask_files_here) — requests to be shown something
//     are wants to see it;
//   - kind talk is split by the one small declared
//     table below, because the ontology files every
//     talk label under the one kind with no sub-kind:
//     it cannot say which talk is a feeling and which
//     is a subject. The table is DATA, stated here in
//     the open like the registry's declarations — a
//     label it does not name (greetings, thanks'
//     neighbours, the meta talk) feeds no bucket.
//
// The ledger changes NO answer. It only accumulates,
// and it speaks only when spoken to: the bare line
// `topic` in the prompt loop prints its standing
// answer (see topicFlow). Using the standing topic to
// answer short lines is a later round's question, not
// this one's.

// ledgerDecay is the per-line fade: each chat line, a
// standing weight keeps this much of itself. 0.9 puts a
// confident read's half-life at about seven lines —
// recent enough to follow a topic change, slow enough
// that one stray read cannot crown itself the topic.
const ledgerDecay = 0.9

// ledgerFloor is the weight below which a label no
// longer counts as standing: a full-confidence read
// fades under it after about fifteen lines. Entries
// under the floor are pruned as they fade, so the
// ledger stays the size of the live conversation.
const ledgerFloor = 0.2

// topicAnchor is the extra weight the FIRST topic
// note of a session carries: its confidence counts
// this many times over, once, and then decays like
// any other weight. A conversation usually opens on
// its subject, and one late sub-question — a single
// explain read near the end — should not be able to
// crown itself the topic over the subject the
// conversation opened on. A real topic change still
// can: a pile of new-topic reads out-weighs one
// anchored read easily, which is the shift the decay
// exists to follow.
//
// The number, honestly sourced: a label-only
// simulation over the pointread corpus (2026-12-10)
// found every topic miss of the unanchored tally was
// that one-late-read shape, and an anchor anywhere in
// 1.3–1.75 repaired the holdout without hurting the
// train split (2.0 broke both). 1.4 is the middle of
// that range — and the range was fitted on that
// holdout, so the holdout cannot prove the anchor
// earns its place; a fresh holdout, generated before
// this constant was wired in, is the measurement
// that can (examples/pointread/gen_fresh_holdout.py).
const topicAnchor = 1.4

// The talk split, declared: within kind talk, the
// labels whose content is the speaker's feeling or
// stance (tone), and the labels that name a subject of
// small talk (topic). Stated as data because the
// ontology's kind tree cannot express it — every talk
// label sits under the one kind, sub-kind empty.
var (
	talkToneLabels = map[string]bool{
		"feelings":   true, // how he feels, said outright
		"apology":    true, // a stance, not a subject
		"compliment": true, // a feeling aimed at the brain
		"thanks":     true, // gratitude is a feeling too
	}
	talkTopicLabels = map[string]bool{
		"work_talk":    true,
		"hobby_talk":   true,
		"food_talk":    true,
		"pet_talk":     true,
		"media_talk":   true,
		"weather_talk": true,
	}
)

// The bucket names, as printed and as keys.
const (
	bucketTopic = "topic"
	bucketWant  = "want"
	bucketTone  = "tone"
)

// claimKind is the kind a registry claim carries into
// the ledger when no trained intent binds its command
// (claimRead below). It is the ledger's own declared
// word for "a want the matcher named": not a corpus
// kind — no classifier ever returns it — and it files
// under want like the corpus's want kinds, because a
// claim is a want by construction: the line asked for
// the command the claim presents.
const claimKind = "claim"

// ledgerBucketFor files one read into its bucket, from
// the read's declared kind (and, within talk, the
// declared table above). ok is false when the read
// feeds no bucket: an abstention, or a kind the point
// is not made of (the unlisted talk labels).
func ledgerBucketFor(read intentRead) (bucket string, ok bool) {
	if read.label == "" {
		return "", false
	}
	switch {
	case wantKinds[read.kind] || read.kind == claimKind:
		return bucketWant, true
	case read.kind == "find":
		return bucketTopic, true
	case read.kind == "show":
		return bucketWant, true
	case read.kind == "talk":
		if talkToneLabels[read.label] {
			return bucketTone, true
		}
		if talkTopicLabels[read.label] {
			return bucketTopic, true
		}
	}
	return "", false
}

// sessionLedger is one session's standing tally: each
// label that has fed a bucket, the bucket it fed, and
// its decayed weight. A label files under exactly one
// bucket (its kind never changes), so the bucket is
// remembered beside the weight.
type sessionLedger struct {
	weights map[string]float64 // label -> standing weight
	buckets map[string]string  // label -> the bucket it feeds
	lines   int                // handled lines noted, abstains included
	history []intentRead       // every read noted, in order (pointread prototype)

	// anchored records whether the session's first
	// topic note has taken its anchor weight. Once per
	// session, never re-armed: a topic that faded and
	// was asked about again is a new pile, not a new
	// opening.
	anchored bool
	// anchor overrides topicAnchor when set (the
	// pointread harness scores the anchored ledger
	// against the unanchored one — anchor 1.0 — over
	// the same conversations). Zero means topicAnchor.
	anchor float64
}

// ledgerFor returns the demo's session ledger, created
// on first use (tests wire demos by hand, like the
// object table's lazy birth in objects.go).
func (d *demo) ledgerFor() *sessionLedger {
	if d.ledger == nil {
		d.ledger = &sessionLedger{
			weights: map[string]float64{},
			buckets: map[string]string{},
		}
	}
	return d.ledger
}

// note folds one handled line's read into the ledger:
// every standing weight decays by one line, entries
// faded under the pruning weight are dropped, and the
// read — if it files into a bucket — adds its
// confidence to its label. It prints nothing and
// changes nothing outside the ledger.
func (l *sessionLedger) note(read intentRead) {
	l.noteAll([]intentRead{read})
}

// noteAll is note for a line that carries several
// winning reads at once — a plan, whose every matched
// step is a want the line itself stated. The line's
// decay is taken ONCE, however many reads it carries:
// decay prices the passage of a line, not of a read.
// Each read then files exactly as a single note's
// would.
//
// The topic anchor (topicAnchor) is spent here, on
// the first topic-bucket read the session ever notes:
// its confidence counts topicAnchor times over, this
// once. Want and tone notes never spend it — a
// conversation that opens with a want or a feeling
// has not named its subject yet — and neither do
// abstentions or unfiled talk. Later notes of the
// anchored label weigh normally, as does every other
// topic read; in a multi-read line the first topic
// read in the batch is the one that anchors.
func (l *sessionLedger) noteAll(reads []intentRead) {
	l.lines++
	for label, w := range l.weights {
		w *= ledgerDecay
		if w < ledgerFloor/10 {
			delete(l.weights, label)
			delete(l.buckets, label)
			continue
		}
		l.weights[label] = w
	}
	for _, read := range reads {
		l.history = append(l.history, read)
		bucket, ok := ledgerBucketFor(read)
		if !ok {
			continue
		}
		weight := read.conf
		if bucket == bucketTopic && !l.anchored {
			l.anchored = true
			anchor := l.anchor
			if anchor == 0 {
				anchor = topicAnchor
			}
			weight *= anchor
		}
		l.buckets[read.label] = bucket
		l.weights[read.label] += weight
	}
}

// notedReads returns every read this ledger has noted,
// in the order the lines were handled — abstentions
// included, as the empty label. It exists for the
// pointread prototype (examples/pointread), which asks
// whether a model trained on this stream can name the
// conversation's point better than the tally above.
// The ledger itself never reads it back.
func (l *sessionLedger) notedReads() []intentRead {
	out := make([]intentRead, len(l.history))
	copy(out, l.history)
	return out
}

// claimRead files a registry claim as the read the
// ledger notes for its line. The claim's declared data
// is what it has: a command that declares an intent
// binding (Declaration.Intent — the trained meaning it
// serves) files under that label, with the label's own
// declared kind and the claim's score for confidence.
// A command with no binding — every taught command,
// and shipped ones no label serves — files under its
// own name with the claim kind: the registry entry is
// the only declared data there is, and the claim is a
// want by construction. The score is the matcher's,
// in the matcher's units (it can pass 1.0): the tally
// only ever compares weights with each other, and a
// claim the matcher scored double a read's confidence
// standing double in the tally is the honest shape of
// how sure the route was.
func (d *demo) claimRead(decl cmdmatch.Declaration, score float64) intentRead {
	if decl.Intent != "" {
		kind := ""
		if d.clf != nil {
			kind = d.clf.KindOf(decl.Intent)
		}
		return intentRead{label: decl.Intent, conf: score, kind: kind}
	}
	return intentRead{label: decl.Name, conf: score, kind: claimKind}
}

// feedLedger is the one door every route's note comes
// through: the line's first feed is its note, and the
// demo's ledgerFed flag — reset by handle() as each
// line begins — turns every later feed on the same
// line away. That is what keeps a line to one note
// however many routes touched it: the chat route's
// shed reply falling through to the teach offer, the
// teach flow re-presenting the claim it just taught,
// a plan reprinted after its gap was taught. The
// inspect trace rides the note, in the same words at
// every door: what stands, after this line.
func (d *demo) feedLedger(read intentRead) {
	if d.ledgerFed {
		return
	}
	d.ledgerFed = true
	d.ledgerFor().note(read)
	d.tracef("%s", d.standingLine())
}

// feedLedgerAll is feedLedger for the one line shape
// that carries several winning reads — a plan: every
// matched step's claim, noted together under the
// line's single decay (noteAll). The guard is the
// same: a plan reprinted after teaching its gap does
// not note the line twice.
func (d *demo) feedLedgerAll(reads []intentRead) {
	if d.ledgerFed || len(reads) == 0 {
		return
	}
	d.ledgerFed = true
	d.ledgerFor().noteAll(reads)
	d.tracef("%s", d.standingLine())
}

// standing is one bucket's labels at or over the
// floor, strongest first; ties break by label name so
// the order is the same in every process. At most n
// are returned.
func (l *sessionLedger) standing(bucket string, n int) []string {
	var labels []string
	for label, w := range l.weights {
		if l.buckets[label] == bucket && w >= ledgerFloor {
			labels = append(labels, label)
		}
	}
	sort.Slice(labels, func(i, j int) bool {
		if l.weights[labels[i]] != l.weights[labels[j]] {
			return l.weights[labels[i]] > l.weights[labels[j]]
		}
		return labels[i] < labels[j]
	})
	if len(labels) > n {
		labels = labels[:n]
	}
	return labels
}

// empty reports whether nothing stands in any bucket —
// the ledger has seen too little, or only abstentions
// and unfiled talk, to name a point.
func (l *sessionLedger) empty() bool {
	return len(l.standing(bucketTopic, 1)) == 0 &&
		len(l.standing(bucketWant, 1)) == 0 &&
		len(l.standing(bucketTone, 1)) == 0
}

// shortName names a label the way a person would: the
// object words of its factorized name (the factor
// table's declared factorization — explain_http_server
// carries the objects "http server"), or, with no
// factorization to hand, the label itself with its
// explain_/ask_ prefix and underscores smoothed away.
// The taught gists carry no short names of their own,
// so the factor table is the declared source for one.
//
// One exception, learned the hard way: the subject-talk
// labels (weather_talk, work_talk …) factorize onto the
// single object "talk", which names nothing — the
// subject lives in the label itself, before the _talk.
// Those skip the factor table and humanize the label.
func (d *demo) shortName(label string) string {
	if !strings.HasSuffix(label, "_talk") {
		if t := d.factors(); t != nil {
			if f, ok := t.ByLabel[label]; ok && len(f.Objects) > 0 {
				return strings.Join(f.Objects, " ")
			}
		}
	}
	name := label
	name = strings.TrimPrefix(name, "explain_")
	name = strings.TrimPrefix(name, "ask_")
	name = strings.TrimSuffix(name, "_talk")
	return strings.ReplaceAll(name, "_", " ")
}

// standingLine is the ledger's whole answer in one
// line — the inspect trace's form of it, naming what
// stands after the line just handled.
func (d *demo) standingLine() string {
	l := d.ledgerFor()
	if l.empty() {
		return "ledger: nothing standing yet"
	}
	var parts []string
	if top := l.standing(bucketTopic, 3); len(top) > 0 {
		parts = append(parts, "about "+d.shortNames(top))
	}
	if w := l.standing(bucketWant, 1); len(w) > 0 {
		parts = append(parts, "want "+d.shortName(w[0]))
	}
	if t := l.standing(bucketTone, 1); len(t) > 0 {
		parts = append(parts, "tone "+d.shortName(t[0]))
	}
	return "ledger: " + strings.Join(parts, "; ")
}

// shortNames renders a label list as short names
// joined for printing.
func (d *demo) shortNames(labels []string) string {
	names := make([]string, len(labels))
	for i, label := range labels {
		names[i] = d.shortName(label)
	}
	return strings.Join(names, ", ")
}

// topicFlow answers the bare line `topic`: the
// ledger's standing read of the conversation's point,
// in plain words — the top topic concepts (up to
// three), the current want when one stands, the
// current tone when one stands. A ledger with nothing
// standing says so plainly. This is the ledger's only
// voice; it is reached only by the bare word, exactly
// as `run` reaches the execution gate and `list`
// reaches the registry.
func (d *demo) topicFlow() {
	l := d.ledgerFor()
	if l.empty() {
		fmt.Fprintf(d.out, "%s nothing yet — we've barely started.\n", d.paint(ansiLabel, "the point so far:"))
		return
	}
	fmt.Fprintf(d.out, "%s\n", d.paint(ansiLabel, "the point so far:"))
	if top := l.standing(bucketTopic, 3); len(top) > 0 {
		fmt.Fprintf(d.out, "  about: %s\n", d.shortNames(top))
	}
	if w := l.standing(bucketWant, 1); len(w) > 0 {
		fmt.Fprintf(d.out, "  want: %s\n", d.shortName(w[0]))
	}
	if t := l.standing(bucketTone, 1); len(t) > 0 {
		fmt.Fprintf(d.out, "  tone: %s\n", d.shortName(t[0]))
	}
}
