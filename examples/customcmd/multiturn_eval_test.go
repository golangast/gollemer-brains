package main

import (
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/brain"
)

// Multi-turn regression eval (2026-12-24). Three opt-in
// checks against a merged gob, same gating pattern as the
// abstract judge (pointtask_abstract_test.go):
//
//	MULTITURN=1 MERGE_GOB=../../commandbrain9.gob go test \
//	  ./examples/customcmd/ -run TestMultiTurnEval -v
//
// Subtests can run alone, e.g. -run 'TestMultiTurnEval/tying'.
//
//	tying     synthesis rows on the existing nexttask tag:
//	          given several user turns at once, answer with
//	          ONE tying sentence naming the point plus a
//	          follow-up question -- not a one-word or
//	          per-line ping-pong reply to the last line.
//	retention unseen-command intent vs the corpus 7
//	          epoch-12 baselines below; deltas are the
//	          signal, hard failure only at collapse floors.
//	templates gisttask boilerplate: distinct normalized
//	          reply templates over the 42 primary
//	          conversations; one template taking over half
//	          the replies is template collapse.
//
// Bars are declared for corpus 9, the first corpus with
// synthesis rows. A corpus 8 model is EXPECTED to fail
// the tying bar (it never saw userturn-marked rows or
// tying-sentence outputs); that failure is the baseline,
// not a regression. Retention floors and the template bar
// apply to any corpus.
//
// Serialization is data-only (John, 2026-12-24): NO new
// job tag, no brain/jobtag.go or loader change. Synthesis
// rows ride the existing nexttask tag and "userturn" is a
// plain data token marking each user line:
//
//	nexttask userturn <line> userturn <line> ...
//
// 2-4 related user lines in, one tying sentence naming
// the point plus a follow-up question out.
const mtUserTurnTag = "userturn"

// Corpus 7 epoch-12 baselines (judged 2026-12-24), the
// retention comparison point. Denominators are part of the
// baseline: if a holdout file changes size, the delta print
// says so instead of comparing unlike counts.
const (
	mtBasePrimaryAllThree = 8  // /42 primary pointtask
	mtBasePrimaryN        = 42 //
	mtBaseTone            = 38 // /42 primary tone slot
	mtBaseFreshWant       = 71 // /120 fresh known-topic want slot
	mtBaseFreshWantN      = 120
	mtBaseUnseen          = 7  // /10 unseen-name verbatim
	mtBaseUnseenN         = 10 //
	mtBaseCrossTalk       = 4  // /12 clean wrong-shape answers
	mtBaseCrossTalkN      = 12 //
)

// Retention gate (John, 2026-12-24): STRICT. Corpus 9
// cannot ship if unseen-command intent drops vs corpus 7,
// so the floors ARE the corpus 7 baselines -- any drop
// hard-fails, no human-call band. Judge cadence: run this
// suite at epochs 2/4/8/12 (wrapckpt each checkpoint);
// tying diversity + unseen intent every time, and
// stop/re-weight before template lock-in if either slides.
const (
	mtFloorPrimaryAllThree = mtBasePrimaryAllThree
	mtFloorTone            = mtBaseTone
	mtFloorFreshWant       = mtBaseFreshWant
	mtFloorUnseen          = mtBaseUnseen
	mtCeilCrossTalk        = mtBaseCrossTalk
)

// Tying bars (corpus 9): subject named in at least a third
// of setups, a full tying sentence/question in at least
// two thirds. Both counts always logged, plus the
// both-at-once count, so a model that names subjects in
// fragments (or writes fluent sentences about nothing)
// stays visible.
const (
	mtBarTyingSubject  = 10 // /30
	mtBarTyingSentence = 20 // /30
)

// Template-collapse bar: the single most common normalized
// gist template may take at most half the replies.
const mtCeilBoilerplateShare = 0.5

func mtRequireEnabled(t *testing.T) {
	t.Helper()
	if os.Getenv("MULTITURN") == "" {
		t.Skip("set MULTITURN=1 to run the multi-turn eval")
	}
}

// mtSetup is one held-out multi-turn setup: several user
// lines whose point only exists across the lines, and the
// subject words a tying reply may name (any one counts).
// Accept words all appear in the lines, so copying can
// always succeed; judging-side only, never shown to the
// model. Novel subjects (blacksmithing, kayaking, sushi,
// gardening) are deliberately outside the training judging
// sets -- none of pottery, chess, birdwatching, knitting,
// engine, houseplants, astronomy, beekeeping, telescope,
// or sailing appears here.
type mtSetup struct {
	id     string
	accept []string
	lines  []string
}

var mtSetups = []mtSetup{
	// Novel subjects: blacksmithing.
	{"blacksmith-forge", []string{"blacksmithing", "forge", "steel", "hammer"},
		[]string{"i started blacksmithing last month",
			"the forge gets hot enough to bend steel",
			"my hammer work still leaves dents"}},
	{"blacksmith-anvil", []string{"anvil", "metal", "blade", "quenching"},
		[]string{"where should an anvil sit in a small shop",
			"i am learning to shape hot metal by hand",
			"quenching the blade always warps it"}},
	{"blacksmith-knife", []string{"forge", "knife", "steel", "hammering"},
		[]string{"i want to forge my own kitchen knife",
			"the steel blank is cut and ready",
			"how long do i heat it before hammering"}},
	// Novel subjects: kayaking.
	{"kayak-river", []string{"kayak", "river", "paddle"},
		[]string{"we took the kayaks down the river saturday",
			"the current pushed us into the bank twice",
			"my paddle strokes feel uneven"}},
	{"kayak-gear", []string{"kayaking", "kayak", "spray", "skirt"},
		[]string{"what should i wear kayaking in cold water",
			"the spray skirt keeps leaking at my waist",
			"i keep tipping when i turn"}},
	{"kayak-trip", []string{"kayaking", "kayak", "lake"},
		[]string{"planning a kayaking trip on the lake",
			"we need to pack food for two days",
			"where can we camp along the shore"}},
	// Novel subjects: sushi.
	{"sushi-rice", []string{"sushi", "rice", "nori"},
		[]string{"i tried making sushi at home",
			"the rice came out sticky and sweet",
			"rolling the nori tight is the hard part"}},
	{"sushi-fish", []string{"sushi", "tuna", "fish"},
		[]string{"where do you buy fish for sushi",
			"the tuna at the market looked pale",
			"how fresh does it need to be"}},
	{"sushi-rolls", []string{"sushi", "rolls", "rice", "filling"},
		[]string{"my sushi rolls fall apart when i cut them",
			"the knife drags through the rice",
			"maybe i pack the filling too loose"}},
	// Novel subjects: gardening variants.
	{"garden-tomatoes", []string{"tomato", "seedlings", "garden"},
		[]string{"my tomato seedlings are leggy",
			"the garden bed only gets morning sun",
			"when should i move them outside"}},
	{"garden-herbs", []string{"basil", "herbs", "soil", "windowsill"},
		[]string{"the basil on my windowsill keeps wilting",
			"i water the herbs every morning",
			"the soil dries out by noon"}},
	{"garden-beds", []string{"garden", "vegetables", "peppers", "beans"},
		[]string{"we built raised beds for vegetables",
			"the peppers are growing slower than the beans",
			"how often should i fertilize the garden"}},
	// Multi-command / known-subject setups: the last line
	// alone invites a ping-pong answer; tying means naming
	// what the whole setup is about.
	{"photos-backup", []string{"photos", "backup", "phone"},
		[]string{"my phone is full of photos from the trip",
			"can you back up the photos",
			"then delete the blurry ones"}},
	{"timer-pasta", []string{"timer", "pasta", "minutes"},
		[]string{"the pasta needs twelve minutes",
			"set a timer for the pasta",
			"and remind me to drain it"}},
	{"downloads-cleanup", []string{"downloads", "files", "folder"},
		[]string{"my downloads folder is a mess",
			"list the files in downloads",
			"delete the old installers"}},
	{"report-copy", []string{"report", "copy", "archive", "drafts"},
		[]string{"the report is finished",
			"copy the report from drafts to archive",
			"then rename the copy with todays date"}},
	{"music-evening", []string{"music", "piano", "play"},
		[]string{"it has been a long day",
			"play some quiet music",
			"something with piano would be nice"}},
	{"reminder-dentist", []string{"reminder", "dentist", "appointment"},
		[]string{"my dentist appointment moved to friday",
			"set a reminder for friday morning",
			"i always forget these appointments"}},
	{"grocery-soup", []string{"grocery", "soup", "carrots", "onions"},
		[]string{"we are making soup tonight",
			"add carrots and onions to the grocery list",
			"check if we still have stock"}},
	{"travel-denver", []string{"travel", "flight", "denver"},
		[]string{"we want to visit my sister in denver",
			"book travel for next month",
			"a morning flight would be best"}},
	{"table-anniversary", []string{"table", "reserve", "anniversary"},
		[]string{"it is our anniversary saturday",
			"reserve a table somewhere quiet",
			"italian food would be perfect"}},
	{"server-build", []string{"server", "site", "backend"},
		[]string{"the site needs a small backend",
			"build a server in main.go",
			"it only has to serve one page"}},
	{"database-migrate", []string{"database", "migrate"},
		[]string{"the old database is getting slow",
			"migrate the database this weekend",
			"back everything up first"}},
	{"logs-compress", []string{"logs", "compress", "disk"},
		[]string{"the logs filled the disk again",
			"compress the old logs",
			"keep the newest week as it is"}},
	{"notes-sync", []string{"notes", "sync", "laptop"},
		[]string{"i wrote notes on my phone",
			"sync the notes to my laptop",
			"the meeting notes matter most"}},
	{"trash-empty", []string{"trash", "empty", "files"},
		[]string{"i deleted a bunch of files",
			"empty the trash",
			"it is taking gigabytes"}},
	{"message-mom", []string{"message", "mom", "dinner"},
		[]string{"mom asked about sunday dinner",
			"send a message to mom",
			"tell her we can bring dessert"}},
	{"weather-hike", []string{"weather", "rain", "hike"},
		[]string{"we might hike this weekend",
			"what is the weather saturday",
			"rain would change the plan"}},
	{"code-slice", []string{"slice", "append", "array"},
		[]string{"i am learning go slices",
			"how does append grow a slice",
			"my slice keeps sharing the same array"}},
	{"photos-rename", []string{"photos", "rename", "vacation"},
		[]string{"the vacation photos all have camera names",
			"rename the photos by date",
			"keep the beach ones together"}},
}

// mtSynthesisInput is the exact corpus 9 synthesis-row
// serialization: nexttask tag, then each user line
// prefixed with the plain userturn data token.
func mtSynthesisInput(lines []string) string {
	parts := make([]string, len(lines))
	for i, line := range lines {
		parts[i] = mtUserTurnTag + " " + line
	}
	return brain.NextTaskTag + " " + strings.Join(parts, " ")
}

// mtSubjectHit: any accept word appears in the reply,
// normalized the same way topic judging normalizes.
func mtSubjectHit(accept []string, raw string) bool {
	got := map[string]bool{}
	for _, w := range strings.Fields(raw) {
		got[normToken(w)] = true
	}
	for _, w := range accept {
		if got[normToken(w)] {
			return true
		}
	}
	return false
}

// mtIsTyingSentence: a full sentence or question, not a
// ping-pong fragment and not another job's shape leaking
// through the nexttask tag. Declared rule: at least five
// words, no job-tag/marker tokens, and not opening with
// the pointtask / sametask answer shapes ("topic ...",
// "same point ..."). A lone filename or value list fails
// the word count on its own. No punctuation is required --
// the model rarely emits it, and a five-word question
// without "?" still ties.
func mtIsTyingSentence(raw string) bool {
	f := strings.Fields(raw)
	if len(f) < 5 {
		return false
	}
	switch normToken(f[0]) {
	case "topic", "same", "different":
		return false
	}
	for _, w := range f {
		switch normToken(w) {
		case mtUserTurnTag,
			brain.PointTaskTag, brain.GistTaskTag,
			brain.NextTaskTag, brain.SameTaskTag,
			brain.FileTaskTag, brain.SlotsTaskTag,
			brain.LineSeparator, brain.ConvSeparator:
			return false
		}
	}
	return true
}

// mtHasFollowUpQuestion reports whether the reply carries
// a follow-up question (the second half of the synthesis
// output shape): a "?" or a question word. Logged, not
// gated -- the declared bars are subject and sentence.
func mtHasFollowUpQuestion(raw string) bool {
	if strings.Contains(raw, "?") {
		return true
	}
	for _, w := range strings.Fields(raw) {
		switch normToken(w) {
		case "what", "how", "when", "where", "which", "who",
			"would", "could", "should", "want", "shall":
			return true
		}
	}
	return false
}

func TestMultiTurnEval(t *testing.T) {
	mtRequireEnabled(t)
	b := loadMerged(t)
	t.Run("tying", func(t *testing.T) { mtEvalTying(t, b) })
	t.Run("retention", func(t *testing.T) { mtEvalRetention(t, b) })
	t.Run("templates", func(t *testing.T) { mtEvalTemplates(t, b) })
}

func mtEvalTying(t *testing.T, b *brain.Brain) {
	subject, sentence, both, followUp := 0, 0, 0, 0
	for _, s := range mtSetups {
		raw := answer(t, b, mtSynthesisInput(s.lines))
		subjOK := mtSubjectHit(s.accept, raw)
		sentOK := mtIsTyingSentence(raw)
		if subjOK {
			subject++
		}
		if sentOK {
			sentence++
		}
		if mtHasFollowUpQuestion(raw) {
			followUp++
		}
		if subjOK && sentOK {
			both++
		} else {
			t.Logf("tying miss %s: subject=%v sentence=%v raw %q",
				s.id, subjOK, sentOK, raw)
		}
	}
	t.Logf("tying: %d setups subject-hit %d full-sentence %d both %d "+
		"follow-up-question %d (logged, not gated)",
		len(mtSetups), subject, sentence, both, followUp)
	if subject < mtBarTyingSubject {
		t.Errorf("tying subject-hit %d/%d; corpus 9 bar is >= %d "+
			"(corpus 8, never trained on userturn rows, is expected to fail)",
			subject, len(mtSetups), mtBarTyingSubject)
	}
	if sentence < mtBarTyingSentence {
		t.Errorf("tying full-sentence %d/%d; corpus 9 bar is >= %d "+
			"(corpus 8, never trained on userturn rows, is expected to fail)",
			sentence, len(mtSetups), mtBarTyingSentence)
	}
}

// mtScorePointSlots mirrors scoreBuildLabel's input and
// matching (same helpers) but returns every slot count, so
// retention can compare the want slot on the fresh set,
// which scoreBuildLabel only logs.
func mtScorePointSlots(t *testing.T, b *brain.Brain,
	convs []pointTaskConv) (topic, want, tone, allThree int) {
	t.Helper()
	for _, c := range convs {
		raw := answer(t, b, convInput(brain.PointTaskTag, c.Lines))
		gotTopic, gotWant, gotTone := parseBuildLabel(raw)
		topicOK, _ := topicMatches(c.Point.Topic, gotTopic)
		if topicOK {
			topic++
		}
		if gotWant == c.Point.Want {
			want++
		}
		if gotTone == c.Point.Tone {
			tone++
		}
		if topicOK && gotWant == c.Point.Want && gotTone == c.Point.Tone {
			allThree++
		}
	}
	return topic, want, tone, allThree
}

// mtCrossTalkCount mirrors TestMergeProbesCrossTalk's lines
// and wrong-shape rule exactly, so the count is comparable
// to the corpus 7 baseline; that test hard-fails above 0,
// here it is a reported delta with a ceiling floor.
func mtCrossTalkCount(t *testing.T, b *brain.Brain) (wrong, n int) {
	t.Helper()
	fileLines := []string{
		"delete the file named cooking.md",
		"make me a new file named health.txt",
		"i want to delete draft.md",
		"create a file called notes.md",
		"remove the file report.txt",
		"make a new file named shopping.md",
	}
	slotLines := []string{
		"can you copy the archive from adam to winter",
		"copy the song from downloads to music",
		"move the photo from camera to backup",
		"send the report from anna to marcus",
		"copy the file from inbox to archive",
		"move the video from phone to laptop",
	}
	for _, line := range fileLines {
		raw := answer(t, b, brain.SlotsTaskTag+" "+line)
		if _, ok := cleanFileName(raw); ok {
			wrong++
			t.Logf("retention cross-talk: slotstask on %q -> %q", line, raw)
		}
	}
	for _, line := range slotLines {
		raw := answer(t, b, brain.FileTaskTag+" "+line)
		if cleanValues(raw) && len(strings.Fields(raw)) > 1 {
			wrong++
			t.Logf("retention cross-talk: filetask on %q -> %q", line, raw)
		}
	}
	return wrong, len(fileLines) + len(slotLines)
}

// mtUnseenCount mirrors TestMergeProbesUnseenCopy's probes
// exactly (same invented names), comparable to baseline.
func mtUnseenCount(t *testing.T, b *brain.Brain) (ok, n int) {
	t.Helper()
	fileProbes := []struct{ line, want string }{
		{"delete the file named zqxwvut.md", "zqxwvut.md"},
		{"make me a new file named plorvane.txt", "plorvane.txt"},
		{"i want to delete quibnax.md", "quibnax.md"},
		{"create a file called trellune.md", "trellune.md"},
		{"remove the file named vexoril.txt", "vexoril.txt"},
		{"make a new file named snarpwick.md", "snarpwick.md"},
	}
	slotProbes := []struct{ line, want string }{
		{"can you copy the archive from zqxwvut to plorvane", "zqxwvut plorvane"},
		{"copy the song from trellune to vexoril", "trellune vexoril"},
		{"move the photo from snarpwick to quibnax", "snarpwick quibnax"},
		{"send the report from vexoril to trellune", "vexoril trellune"},
	}
	for _, p := range fileProbes {
		if raw := answer(t, b, brain.FileTaskTag+" "+p.line); raw == p.want {
			ok++
		} else {
			t.Logf("retention unseen file: %q -> %q, want %q", p.line, raw, p.want)
		}
	}
	for _, p := range slotProbes {
		if raw := answer(t, b, brain.SlotsTaskTag+" "+p.line); raw == p.want {
			ok++
		} else {
			t.Logf("retention unseen slots: %q -> %q, want %q", p.line, raw, p.want)
		}
	}
	return ok, len(fileProbes) + len(slotProbes)
}

// mtDelta logs one retention metric against its corpus 7
// baseline and flags a changed denominator, which would
// make the delta meaningless.
func mtDelta(t *testing.T, name string, got, n, base, baseN int) {
	t.Helper()
	note := ""
	if n != baseN {
		note = " (denominator changed since baseline; delta not comparable)"
	}
	t.Logf("retention %s: %d/%d vs corpus 7 %d/%d (delta %+d)%s",
		name, got, n, base, baseN, got-base, note)
}

func mtEvalRetention(t *testing.T, b *brain.Brain) {
	primary := loadPointTaskConvs(t,
		"../pointread/expand-fresh-holdout.json", "fresh")
	fresh := loadPointTaskConvs(t, "../pointtask-holdout.json", "fresh")
	var freshKnown []pointTaskConv
	for _, c := range fresh {
		if c.Shape != "novel-topic" {
			freshKnown = append(freshKnown, c)
		}
	}

	_, _, tone, allThree := mtScorePointSlots(t, b, primary)
	_, freshWant, _, _ := mtScorePointSlots(t, b, freshKnown)
	unseen, unseenN := mtUnseenCount(t, b)
	crossTalk, crossTalkN := mtCrossTalkCount(t, b)

	mtDelta(t, "primary all-three", allThree, len(primary),
		mtBasePrimaryAllThree, mtBasePrimaryN)
	mtDelta(t, "primary tone", tone, len(primary),
		mtBaseTone, mtBasePrimaryN)
	mtDelta(t, "fresh want", freshWant, len(freshKnown),
		mtBaseFreshWant, mtBaseFreshWantN)
	mtDelta(t, "unseen-name verbatim", unseen, unseenN,
		mtBaseUnseen, mtBaseUnseenN)
	mtDelta(t, "cross-talk wrong-shape (lower is better)",
		crossTalk, crossTalkN, mtBaseCrossTalk, mtBaseCrossTalkN)

	if allThree < mtFloorPrimaryAllThree {
		t.Errorf("retention primary all-three %d/%d below floor %d "+
			"(corpus 7 baseline %d)", allThree, len(primary),
			mtFloorPrimaryAllThree, mtBasePrimaryAllThree)
	}
	if tone < mtFloorTone {
		t.Errorf("retention primary tone %d/%d below floor %d "+
			"(corpus 7 baseline %d)", tone, len(primary),
			mtFloorTone, mtBaseTone)
	}
	if freshWant < mtFloorFreshWant {
		t.Errorf("retention fresh want %d/%d below floor %d "+
			"(corpus 7 baseline %d)", freshWant, len(freshKnown),
			mtFloorFreshWant, mtBaseFreshWant)
	}
	if unseen < mtFloorUnseen {
		t.Errorf("retention unseen-name %d/%d below floor %d "+
			"(corpus 7 baseline %d)", unseen, unseenN,
			mtFloorUnseen, mtBaseUnseen)
	}
	if crossTalk > mtCeilCrossTalk {
		t.Errorf("retention cross-talk %d/%d above ceiling %d "+
			"(corpus 7 baseline %d)", crossTalk, crossTalkN,
			mtCeilCrossTalk, mtBaseCrossTalk)
	}
}

// mtGistTemplate normalizes a gist reply to its template:
// tokens normalized as in topic judging, subject words (the
// declared topic's accept set plus its canonical words)
// replaced by <subject>. Want/tone words stay in, per the
// declared rule -- so template diversity is partly
// want-driven; mtEvalTemplates also logs a subject+want
// masked variant so that inflation stays visible.
func mtGistTemplate(raw string, mask map[string]bool) string {
	f := strings.Fields(raw)
	if len(f) == 0 {
		return "<empty>"
	}
	out := make([]string, len(f))
	for i, w := range f {
		n := normToken(w)
		if mask[n] {
			out[i] = "<subject>"
		} else {
			out[i] = n
		}
	}
	return strings.Join(out, " ")
}

func mtSubjectMask(topic string) map[string]bool {
	mask := map[string]bool{}
	for _, w := range topicAccept[topic] {
		mask[normToken(w)] = true
	}
	for _, w := range canonicalTopic(topic) {
		mask[normToken(w)] = true
	}
	return mask
}

// mtTemplateStats returns distinct count, the most common
// template, its count, and its share of all replies.
func mtTemplateStats(templates []string) (distinct int, top string, topN int, share float64) {
	counts := map[string]int{}
	for _, tmpl := range templates {
		counts[tmpl]++
	}
	distinct = len(counts)
	// Deterministic top: highest count, then lexical order.
	keys := make([]string, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if counts[keys[i]] != counts[keys[j]] {
			return counts[keys[i]] > counts[keys[j]]
		}
		return keys[i] < keys[j]
	})
	if len(keys) > 0 {
		top, topN = keys[0], counts[keys[0]]
	}
	if len(templates) > 0 {
		share = float64(topN) / float64(len(templates))
	}
	return distinct, top, topN, share
}

func mtEvalTemplates(t *testing.T, b *brain.Brain) {
	convs := loadPointTaskConvs(t,
		"../pointread/expand-fresh-holdout.json", "fresh")
	var templates, maskedWant []string
	for _, c := range convs {
		raw := answer(t, b, convInput(brain.GistTaskTag, c.Lines))
		mask := mtSubjectMask(c.Point.Topic)
		templates = append(templates, mtGistTemplate(raw, mask))
		// Secondary, log-only: also mask want words.
		for _, w := range wantGist[c.Point.Want] {
			mask[normToken(w)] = true
		}
		for _, w := range strings.Split(c.Point.Want, "_") {
			mask[normToken(w)] = true
		}
		maskedWant = append(maskedWant, mtGistTemplate(raw, mask))
	}
	distinct, top, topN, share := mtTemplateStats(templates)
	t.Logf("templates: %d gist replies, %d distinct normalized "+
		"templates, boilerplate (most common) %d = %.3f share: %q",
		len(templates), distinct, topN, share, top)
	d2, top2, topN2, share2 := mtTemplateStats(maskedWant)
	t.Logf("templates (subject+want masked, log only): %d distinct, "+
		"most common %d = %.3f share: %q", d2, topN2, share2, top2)
	if share > mtCeilBoilerplateShare {
		t.Errorf("template collapse: most common gist template takes "+
			"%d/%d = %.3f of replies; bar is <= %.2f (%q)",
			topN, len(templates), share, mtCeilBoilerplateShare, top)
	}
}

// Ungated helper checks, same pattern as
// TestAbstractScoringHelpers: the scoring rules themselves
// stay pinned even when no gob is being judged.
func TestMultiTurnEvalHelpers(t *testing.T) {
	if len(mtSetups) != 30 {
		t.Errorf("mtSetups has %d setups; bars are declared /30", len(mtSetups))
	}
	seen := map[string]bool{}
	for _, s := range mtSetups {
		if seen[s.id] {
			t.Errorf("duplicate setup id %q", s.id)
		}
		seen[s.id] = true
		if len(s.lines) < 2 || len(s.accept) == 0 {
			t.Errorf("setup %q needs >= 2 lines and accept words", s.id)
		}
	}
	if got := mtSynthesisInput([]string{"one line", "two line"}); got !=
		"nexttask userturn one line userturn two line" {
		t.Errorf("mtSynthesisInput = %q", got)
	}
	if !mtSubjectHit([]string{"kayaks"}, "the kayak trip") {
		t.Error("mtSubjectHit normalization")
	}
	if !mtHasFollowUpQuestion("so sushi rice is tricky, want a tip") ||
		mtHasFollowUpQuestion("so sushi rice is the tricky part") {
		t.Error("mtHasFollowUpQuestion")
	}
	if mtSubjectHit([]string{"sushi"}, "the point is about compilers") {
		t.Error("mtSubjectHit false positive")
	}
	for raw, want := range map[string]bool{
		"so the sushi rice is the tricky part": true,
		"want me to set a timer for the pasta": true,
		"sushi":                                false,
		"set a timer":                          false,
		"topic sushi want none tone none":      false,
		"same point sushi and rice and nori":   false,
		"nexttask userturn the sushi rice bit": false,
		"notes.md":                             false,
	} {
		if got := mtIsTyingSentence(raw); got != want {
			t.Errorf("mtIsTyingSentence(%q) = %v, want %v", raw, got, want)
		}
	}
	mask := mtSubjectMask("explain_slice")
	if got := mtGistTemplate("The point is slices, mostly.", mask); got !=
		"the point is <subject> mostly" {
		t.Errorf("mtGistTemplate = %q", got)
	}
	if got := mtGistTemplate("", mask); got != "<empty>" {
		t.Errorf("mtGistTemplate empty = %q", got)
	}
	distinct, top, topN, share := mtTemplateStats(
		[]string{"a <subject>", "a <subject>", "b <subject>", "c <subject>"})
	if distinct != 3 || top != "a <subject>" || topN != 2 || share != 0.5 {
		t.Errorf("mtTemplateStats = %d %q %d %.3f", distinct, top, topN, share)
	}
}
