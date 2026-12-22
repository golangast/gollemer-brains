package main

import (
	"os"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/brain"
)

// Abstract point-of-conversation judging (design:
// examples/ABSTRACTPOINT.md, 2026-12-21). John: naturally
// guess a subject never seen, idea right even if not exact,
// 0/30 novel is the failure; "do all three" abstract ways
// in one model, on top of corpus 5's copied topic words:
//
//	pointtask  topic <subject words> want Y tone Z
//	gisttask   one plain sentence saying the point
//	nexttask   predict the conversation's next line
//	sametask   "same point <subject>" / "different point
//	           <subject> <subject>" for two conversations
//	           (same = same subject; corpus 7 answer carries
//	           subject words after corpus 6's bare "same
//	           point" became an always-answer shortcut;
//	           bare answers still parse for corpus 6)
//
// Opt-in, old tests untouched:
//
//	ABSTRACT=1 MERGE_GOB=../../commandbrain6.gob go test \
//	  ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskAbstract' -v
//
// Scoring, declared before training. Gist: subject by the
// build-label accept sets (topicMatches over the sentence's
// words), want by gist words below, tone by gist words;
// want/tone "none" is correct when no want/tone gist words
// appear (or the sentence says not asking). Next: subject
// word in the predicted line, and content-word overlap with
// the actual last line, reported separately. Same: accuracy
// on held-out pairs built from the fresh+novel holdout
// conversations (same-topic pairs vs different-topic pairs),
// with the novel-involved subset reported on its own --
// novel subjects landing near their relatives is the signal.
//
// Headline gates: novel gist subject > 0, novel same/different
// accuracy above chance, copied-topic primary bar unchanged
// (>= 22/42, tone >= 28). Everything else is logged per
// shape so the weak shape stays visible.
var wantGist = map[string][]string{
	"backup_photos":    {"back", "backup", "photos"},
	"backup_files":     {"back", "backup", "files"},
	"set_timer":        {"timer"},
	"set_reminder":     {"reminder"},
	"play_music":       {"play", "music"},
	"play_game":        {"play", "game"},
	"create_file":      {"create", "file"},
	"create_folder":    {"create", "folder"},
	"delete_file":      {"delete", "file"},
	"list_files":       {"list", "files"},
	"copy_file":        {"copy", "file"},
	"move_file":        {"move", "file"},
	"rename_photos":    {"rename", "photos"},
	"download_file":    {"download", "file"},
	"compress_files":   {"compress", "files"},
	"compress_logs":    {"compress", "logs"},
	"clean_files":      {"clean", "files"},
	"clean_downloads":  {"clean", "downloads"},
	"empty_trash":      {"empty", "trash"},
	"sync_data":        {"sync", "data"},
	"sync_notes":       {"sync", "notes"},
	"update_mirrors":   {"update", "mirrors"},
	"seed_test_data":   {"seed", "test", "data"},
	"migrate_database": {"migrate", "database"},
	"build_server":     {"build", "server"},
	"deploy_site":      {"deploy", "site"},
	"ask_files_here":   {"files", "folder"},
	"order_food":       {"order", "food"},
	"grocery_list":     {"grocery", "list"},
	"book_travel":      {"book", "travel"},
	"reserve_table":    {"reserve", "table"},
	"send_message":     {"send", "message"},
}

var toneGist = map[string][]string{
	"feelings":   {"feels", "feelings", "mood", "frustrated"},
	"thanks":     {"grateful", "thanking", "thankful", "thanks"},
	"apology":    {"apologizing", "sorry", "apology"},
	"compliment": {"compliment", "impressed", "praising"},
}

func gistWordsPresent(sentence string, words []string) bool {
	toks := map[string]bool{}
	for _, w := range strings.Fields(sentence) {
		toks[normToken(w)] = true
	}
	for _, w := range words {
		if toks[normToken(w)] {
			return true
		}
	}
	return false
}

func gistWantOK(want, sentence string) bool {
	if want == "none" {
		if strings.Contains(sentence, "not asking") {
			return true
		}
		return !strings.Contains(sentence, "wants") &&
			!strings.Contains(sentence, "asking to")
	}
	words, ok := wantGist[want]
	if !ok {
		words = strings.Split(want, "_")
	}
	return gistWordsPresent(sentence, words)
}

func gistToneOK(tone, sentence string) bool {
	if tone == "none" {
		for _, words := range toneGist {
			if gistWordsPresent(sentence, words) {
				return false
			}
		}
		return true
	}
	return gistWordsPresent(sentence, toneGist[tone])
}

func convInput(tag string, lines []string) string {
	if len(lines) > 8 {
		lines = lines[len(lines)-8:]
	}
	return tag + " " + strings.Join(lines,
		" "+brain.LineSeparator+" ")
}

func scoreGist(t *testing.T, b *brain.Brain, name string,
	convs []pointTaskConv) (subject, allThree int) {
	t.Helper()
	var want, tone int
	for _, c := range convs {
		raw := answer(t, b, convInput(brain.GistTaskTag, c.Lines))
		subjOK, _ := topicMatches(c.Point.Topic,
			strings.Fields(raw))
		wantOK := gistWantOK(c.Point.Want, raw)
		toneOK := gistToneOK(c.Point.Tone, raw)
		if subjOK {
			subject++
		}
		if wantOK {
			want++
		}
		if toneOK {
			tone++
		}
		if subjOK && wantOK && toneOK {
			allThree++
		} else {
			t.Logf("gist %s miss %s (%s): declared [%s %s %s] raw %q",
				name, c.ID, c.Shape, c.Point.Topic,
				c.Point.Want, c.Point.Tone, raw)
		}
	}
	t.Logf("gist %s: %d conversations subject %d want %d tone %d all-three %d",
		name, len(convs), subject, want, tone, allThree)
	return subject, allThree
}

var nextStop = map[string]bool{
	"the": true, "and": true, "what": true, "how": true,
	"does": true, "that": true, "this": true, "with": true,
	"from": true, "have": true, "your": true, "about": true,
	"there": true, "would": true, "could": true, "should": true,
	"nextline": true,
}

func contentWords(line string) map[string]bool {
	out := map[string]bool{}
	for _, w := range strings.Fields(line) {
		n := normToken(w)
		if len(n) >= 4 && !nextStop[n] {
			out[n] = true
		}
	}
	return out
}

func scoreNext(t *testing.T, b *brain.Brain, name string,
	convs []pointTaskConv) (subject, overlap int) {
	t.Helper()
	n := 0
	for _, c := range convs {
		if len(c.Lines) < 2 {
			continue
		}
		n++
		raw := answer(t, b, convInput(brain.NextTaskTag,
			c.Lines[:len(c.Lines)-1]))
		subjOK, _ := topicMatches(c.Point.Topic,
			strings.Fields(raw))
		ov := false
		actual := contentWords(c.Lines[len(c.Lines)-1])
		for w := range contentWords(raw) {
			if actual[w] {
				ov = true
			}
		}
		if subjOK {
			subject++
		}
		if ov {
			overlap++
		}
		if !subjOK && !ov {
			t.Logf("next %s miss %s (%s): declared topic %s "+
				"actual last %q predicted %q",
				name, c.ID, c.Shape, c.Point.Topic,
				c.Lines[len(c.Lines)-1], raw)
		}
	}
	t.Logf("next %s: %d conversations subject-word %d "+
		"last-line-overlap %d", name, n, subject, overlap)
	return subject, overlap
}

type samePair struct {
	a, b  pointTaskConv
	same  bool
	novel bool
}

// buildSamePairs makes held-out pairs from holdout
// conversations: same-topic pairs (same point = same
// subject) and different-topic pairs, deterministic, capped.
func buildSamePairs(convs []pointTaskConv, cap int) []samePair {
	var pairs []samePair
	byTopic := map[string][]pointTaskConv{}
	var topics []string
	for _, c := range convs {
		if _, ok := byTopic[c.Point.Topic]; !ok {
			topics = append(topics, c.Point.Topic)
		}
		byTopic[c.Point.Topic] = append(
			byTopic[c.Point.Topic], c)
	}
	for _, topic := range topics {
		cs := byTopic[topic]
		for i := 0; i < len(cs); i++ {
			for j := i + 1; j < len(cs); j++ {
				pairs = append(pairs, samePair{cs[i], cs[j],
					true, cs[i].Shape == "novel-topic"})
			}
		}
	}
	sameCount := len(pairs)
	for i := 0; i < len(convs) && len(pairs) < sameCount+cap; i++ {
		for j := i + 1; j < len(convs); j++ {
			if convs[i].Point.Topic == convs[j].Point.Topic {
				continue
			}
			pairs = append(pairs, samePair{convs[i], convs[j],
				false, convs[i].Shape == "novel-topic" ||
					convs[j].Shape == "novel-topic"})
			break
		}
	}
	if len(pairs) > 2*cap {
		// Keep all same pairs (the scarce side) and cap
		// different pairs to match, never past what exists.
		diff := len(pairs) - sameCount
		if diff > sameCount {
			diff = sameCount
		}
		pairs = append(pairs[:sameCount],
			pairs[sameCount:sameCount+diff]...)
	}
	return pairs
}

// parseSameVerdict reads same/different from a sametask
// answer, subject-carrying (corpus 7) or bare (corpus 6).
func parseSameVerdict(raw string) (same, ok bool) {
	f := strings.Fields(raw)
	if len(f) >= 2 && f[1] == "point" {
		if f[0] == "same" {
			return true, true
		}
		if f[0] == "different" {
			return false, true
		}
	}
	return false, false
}

func scoreSame(t *testing.T, b *brain.Brain,
	pairs []samePair) (acc, novelAcc float64, novelN int) {
	t.Helper()
	correct, novelCorrect := 0, 0
	subjectHit, novelSubjectHit := 0, 0
	for _, p := range pairs {
		lines := func(c pointTaskConv) []string {
			if len(c.Lines) > 5 {
				return c.Lines[len(c.Lines)-5:]
			}
			return c.Lines
		}
		inp := brain.SameTaskTag + " " +
			strings.Join(lines(p.a), " "+brain.LineSeparator+" ") +
			" " + brain.ConvSeparator + " " +
			strings.Join(lines(p.b), " "+brain.LineSeparator+" ")
		raw := answer(t, b, inp)
		gotSame, parsed := parseSameVerdict(raw)
		// Subject hit: same pairs must name the shared
		// subject; different pairs must name both.
		toks := strings.Fields(raw)
		aOK, _ := topicMatches(p.a.Point.Topic, toks)
		bOK, _ := topicMatches(p.b.Point.Topic, toks)
		subjOK := aOK && (p.same || bOK)
		if subjOK {
			subjectHit++
			if p.novel {
				novelSubjectHit++
			}
		}
		if parsed && gotSame == p.same {
			correct++
			if p.novel {
				novelCorrect++
			}
		} else {
			t.Logf("same miss: [%s %s] vs [%s %s] declared "+
				"same=%v raw %q", p.a.ID, p.a.Point.Topic,
				p.b.ID, p.b.Point.Topic, p.same, raw)
		}
		if p.novel {
			novelN++
		}
	}
	if len(pairs) > 0 {
		acc = float64(correct) / float64(len(pairs))
	}
	if novelN > 0 {
		novelAcc = float64(novelCorrect) / float64(novelN)
	}
	t.Logf("same: %d pairs accuracy %.3f subject-hit %d; "+
		"novel-involved %d pairs accuracy %.3f subject-hit %d",
		len(pairs), acc, subjectHit, novelN, novelAcc,
		novelSubjectHit)
	return acc, novelAcc, novelN
}

func TestPointTaskAbstract(t *testing.T) {
	if os.Getenv("ABSTRACT") == "" {
		t.Skip("set ABSTRACT=1 to judge abstract point shapes")
	}
	b := loadMerged(t)
	primary := loadPointTaskConvs(t,
		"../pointread/expand-fresh-holdout.json", "fresh")
	fresh := loadPointTaskConvs(t, "../pointtask-holdout.json",
		"fresh")
	var freshKnown, freshNovel []pointTaskConv
	for _, c := range fresh {
		if c.Shape == "novel-topic" {
			freshNovel = append(freshNovel, c)
		} else {
			freshKnown = append(freshKnown, c)
		}
	}

	// Copied topic (corpus 5 shape, primary bar unchanged).
	allThree, tone := scoreBuildLabel(t, b, "primary", primary)
	scoreBuildLabel(t, b, "fresh", freshKnown)
	scoreBuildLabel(t, b, "fresh-novel", freshNovel)

	// Gist sentence.
	scoreGist(t, b, "primary", primary)
	scoreGist(t, b, "fresh", freshKnown)
	novelSubject, _ := scoreGist(t, b, "fresh-novel", freshNovel)

	// Next line.
	scoreNext(t, b, "primary", primary)
	scoreNext(t, b, "fresh", freshKnown)
	scoreNext(t, b, "fresh-novel", freshNovel)

	// Same/different.
	_, novelAcc, novelN := scoreSame(t, b,
		buildSamePairs(fresh, 90))

	if allThree < 22 || tone < 28 {
		t.Errorf("abstract copied-topic primary all-three "+
			"%d/42 tone %d/42; bar is >= 22 and >= 28",
			allThree, tone)
	}
	if novelSubject == 0 {
		t.Errorf("abstract gist novel subject 0/%d; the "+
			"headline signal is novel > 0", len(freshNovel))
	}
	if novelN >= 10 && novelAcc <= 0.5 {
		t.Errorf("abstract same novel accuracy %.3f over "+
			"%d pairs; headline signal is above chance",
			novelAcc, novelN)
	}
}

func TestAbstractScoringHelpers(t *testing.T) {
	if !gistWantOK("set_timer",
		"he is asking about volcanoes and wants to set a timer") {
		t.Error("gist want timer")
	}
	if !gistWantOK("none",
		"the conversation is about volcanoes, not asking for anything") {
		t.Error("gist want none explicit")
	}
	if gistWantOK("none",
		"he is asking about volcanoes and wants to set a timer") {
		t.Error("gist want none with want clause")
	}
	if !gistToneOK("thanks", "sounds grateful") ||
		gistToneOK("none", "sounds grateful") ||
		!gistToneOK("none", "the point is volcanoes") {
		t.Error("gist tone")
	}
	convs := []pointTaskConv{
		{ID: "a", Shape: "novel-topic"},
		{ID: "b", Shape: "novel-topic"},
		{ID: "c", Shape: "talk-run"},
	}
	convs[0].Point.Topic = "explain_beekeeping"
	convs[1].Point.Topic = "explain_beekeeping"
	convs[2].Point.Topic = "explain_slice"
	pairs := buildSamePairs(convs, 90)
	same, novel := 0, 0
	for _, p := range pairs {
		if p.same {
			same++
		}
		if p.novel {
			novel++
		}
	}
	for raw, want := range map[string]bool{
		"same point": true, "same point beekeeping": true,
		"different point":                    false,
		"different point beekeeping pottery": false,
	} {
		got, ok := parseSameVerdict(raw)
		if !ok || got != want {
			t.Errorf("parseSameVerdict(%q) = %v,%v", raw, got, ok)
		}
	}
	if _, ok := parseSameVerdict("topic slice want none"); ok {
		t.Error("parseSameVerdict accepted non-verdict")
	}
	if same != 1 || novel == 0 {
		t.Errorf("pairs same=%d novel=%d of %d", same, novel,
			len(pairs))
	}
}
