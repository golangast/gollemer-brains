package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/golangast/gollemer-brains/interpret"
)

// The response ladder (round 14, stage 2). Below a
// confident concept read, round 13 fell off a cliff: a
// line the label read missed got silence or free
// generation, and generation is the weakest layer in
// the program (the hundred test's social family: 14/34,
// garble and gist-mimicry). The ladder replaces the
// cliff with steps, and every step's words are DECLARED
// DATA (examples/replyframes.jsonl), never strings
// improvised in code:
//
//   - a direct concept read answers with the concept's
//     taught gist (brains.go, unchanged) — and so does
//     the factorized fallback's composed read: it is a
//     full read by the standing record, and this build
//     measured the cost of demoting it to the kind tier
//     (six coherent speaking answers replaced by a
//     generic frame) and did not ship the demotion —
//     see brains.go's answerChat comment and the round
//     record;
//   - a confident TALK read (kind talk, direct) whose
//     label declares reply frames answers with the
//     label's modal frame instead of free generation —
//     the garble families (media_talk, pet_talk,
//     feelings, weather_talk and their talk neighbours)
//     are statement-shaped, so the gist rung (question
//     lines only) never reached them;
//   - with no label at all, a kind the classifier still
//     names confidently (PredictKind's guess) answers
//     at the kind tier too — where round 13's
//     find-shaped abstention was claimed silently, the
//     kind frame now speaks, and a talk guess takes the
//     talk frame before generation;
//   - below that, the existing visible failures stand:
//     silence, or the teach offer on a want.
//
// A frame answer is the system's own declared words
// for that tier, so the gist-provenance shed (degrade.go)
// does not judge it: provenance exists to catch
// GENERATED speech serving a stale meaning's gist, and
// a kind frame is nobody's gist. Every ladder answer is
// visible in -inspect ("ladder: answered at kind tier",
// "ladder: reply frame for …").
//
// Frames are optional at runtime, like every brain: a
// missing frames file removes the rungs, and the routes
// behave exactly as they did in round 13.

// frameRow is one declared row of the frames file: a
// kind-tier frame (Kind set) or a label's reply frame
// (Label set). A label may declare several frames; the
// one declared most often is its modal frame (the same
// frequency rule modalGists applies to pairs).
type frameRow struct {
	Kind  string `json:"kind,omitempty"`
	Label string `json:"label,omitempty"`
	Frame string `json:"frame"`
}

// replyFrames is the loaded frames table: per kind and
// per label, the declared frames in file order, with
// their declaration counts for modal selection.
type replyFrames struct {
	kindOrder  map[string][]string
	kindCount  map[string]map[string]int
	labelOrder map[string][]string
	labelCount map[string]map[string]int
}

// loadReplyFrames reads the declared frames file. A row
// must name exactly one of kind/label and carry a
// frame; anything else is a data error and the whole
// file is refused (a half-loaded ladder would answer
// at the wrong tier silently — the LoadPairs+Train
// gate's lesson, applied to data).
func loadReplyFrames(path string) (*replyFrames, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	fr := &replyFrames{
		kindOrder:  map[string][]string{},
		kindCount:  map[string]map[string]int{},
		labelOrder: map[string][]string{},
		labelCount: map[string]map[string]int{},
	}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		s := strings.TrimSpace(sc.Text())
		if s == "" {
			continue
		}
		var row frameRow
		if err := json.Unmarshal([]byte(s), &row); err != nil {
			return nil, err
		}
		if strings.TrimSpace(row.Frame) == "" || (row.Kind == "") == (row.Label == "") {
			return nil, errBadFrameRow
		}
		if row.Kind != "" {
			if fr.kindCount[row.Kind] == nil {
				fr.kindCount[row.Kind] = map[string]int{}
			}
			if fr.kindCount[row.Kind][row.Frame] == 0 {
				fr.kindOrder[row.Kind] = append(fr.kindOrder[row.Kind], row.Frame)
			}
			fr.kindCount[row.Kind][row.Frame]++
		} else {
			if fr.labelCount[row.Label] == nil {
				fr.labelCount[row.Label] = map[string]int{}
			}
			if fr.labelCount[row.Label][row.Frame] == 0 {
				fr.labelOrder[row.Label] = append(fr.labelOrder[row.Label], row.Frame)
			}
			fr.labelCount[row.Label][row.Frame]++
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return fr, nil
}

var errBadFrameRow = &frameError{"a frames row must name exactly one of kind/label and carry a frame"}

type frameError struct{ s string }

func (e *frameError) Error() string { return e.s }

// modalFrame picks a scope's modal frame: the text
// declared most often, earliest declaration breaking
// ties — modalGists' rule, over frames.
func modalFrame(order []string, count map[string]int) (string, bool) {
	best, bestN := "", 0
	for _, f := range order {
		if count[f] > bestN {
			best, bestN = f, count[f]
		}
	}
	return best, best != ""
}

// kindFrame returns the kind tier's answer for a kind:
// its modal declared frame. No slot filling at this
// tier — the frame is generic by design.
func (fr *replyFrames) kindFrame(kind string) (string, bool) {
	if fr == nil {
		return "", false
	}
	return modalFrame(fr.kindOrder[kind], fr.kindCount[kind])
}

// labelFrame returns the modal reply frame for a talk
// label that FITS the line: frames are tried in modal
// order (count, then declaration), and a frame carrying
// the {topic} slot fits only when the line itself
// supplies the topic (see frameTopic); a slotless frame
// always fits. No fitting frame — the caller falls back
// to generation, exactly as before the ladder.
func (fr *replyFrames) labelFrame(label, line string) (string, bool) {
	if fr == nil {
		return "", false
	}
	order := fr.labelOrder[label]
	if len(order) == 0 {
		return "", false
	}
	counts := fr.labelCount[label]
	sorted := make([]string, len(order))
	copy(sorted, order)
	// Modal order: declaration count desc, file order
	// breaking ties (a stable insertion by count).
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && counts[sorted[j]] > counts[sorted[j-1]]; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	topic := ""
	topicDone := false
	for _, f := range sorted {
		if !strings.Contains(f, "{topic}") {
			return f, true
		}
		if !topicDone {
			topic, topicDone = frameTopic(line, label), true
		}
		if topic != "" {
			return strings.Replace(f, "{topic}", topic, 1), true
		}
	}
	return "", false
}

// kindTierAnswer prints a kind frame as the chat
// route's answer to a line no label read took: the
// ladder's lowest spoken rung. The trace names the
// tier, per the spec — every rung is visible in
// -inspect.
func (d *demo) kindTierAnswer(read intentRead, frame string) {
	d.tracef("ladder: answered at kind tier — no label read stands, the kind guess is %s, and the %s kind frame answers", read.kindGuess, read.kindGuess)
	fmt.Fprintf(d.out, "%s %s\n", d.paint(ansiLabel, "chat brain:"), frame)
}

// frameTopic finds the line's own word for the label's
// topic: the label's name parts are its anatomy
// (pet_talk → pet; ask_preference → preference), and a
// part the line itself carries — verbatim or in its
// ordinary plural — is the topic, in the line's own
// surface form. Parts that name the read's mechanics
// rather than a topic (talk, ask, tell, explain) never
// anchor. No anchor in the line — no topic, and a
// slotted frame does not fit.
var frameAnchorStop = map[string]bool{
	"talk": true, "ask": true, "tell": true, "explain": true,
}

func frameTopic(line, label string) string {
	words := interpret.LineObjectWords(line)
	for _, part := range strings.Split(label, "_") {
		if frameAnchorStop[part] {
			continue
		}
		if words[part] {
			return part
		}
		if words[part+"s"] {
			return part + "s"
		}
	}
	return ""
}
