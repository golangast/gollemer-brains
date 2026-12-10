package main

import (
	"fmt"
	"sort"
	"strings"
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
// What it keeps, per CHAT-routed line only (chatRoute in
// brains.go is the one funnel those lines pass through;
// lines the matcher claims, file wants, and teach
// territory never feed it): the line's read — a label
// and its confidence — added to that label's standing
// weight. Before each addition every weight decays a
// little (ledgerDecay per line), so recent lines count
// more than old ones and a topic change can take over
// without the old topic being erased all at once. An
// abstention adds nothing but still lets a line's worth
// of decay pass: silence is time passing too.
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
//     as "trying to get something done";
//   - kind find is TOPIC — its labels are the concepts
//     themselves (explain_*, ask_*, read_code …), the
//     things questions are about;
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

// ledgerBucketFor files one read into its bucket, from
// the read's declared kind (and, within talk, the
// declared table above). ok is false when the read
// feeds no bucket: an abstention, or a kind the point
// is not made of (show — the file neighbourhood — and
// the unlisted talk labels).
func ledgerBucketFor(read intentRead) (bucket string, ok bool) {
	if read.label == "" {
		return "", false
	}
	switch {
	case wantKinds[read.kind]:
		return bucketWant, true
	case read.kind == "find":
		return bucketTopic, true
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
	lines   int                // chat lines noted, abstains included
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

// note folds one chat-routed line's read into the
// ledger: every standing weight decays by one line,
// entries faded under the pruning weight are dropped,
// and the read — if it files into a bucket — adds its
// confidence to its label. It prints nothing and
// changes nothing outside the ledger.
func (l *sessionLedger) note(read intentRead) {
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
	bucket, ok := ledgerBucketFor(read)
	if !ok {
		return
	}
	l.buckets[read.label] = bucket
	l.weights[read.label] += read.conf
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
