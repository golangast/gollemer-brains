package main

import (
	"os"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/brain"
)

// Build-the-label pointtask judging (design:
// examples/BUILDLABEL.md, 2026-12-21). The topic slot is
// copied subject words from the conversation ("topic slice
// want none tone thanks", "topic http server want ..."),
// not a memorized explain_* label, so a novel subject can
// be named by copying. Want and tone stay closed-set
// labels. The old TestPointTask label scoring is untouched
// for comparison; this test only runs when asked:
//
//	BUILDLABEL=1 MERGE_GOB=../../commandbrain5.gob go test \
//	  ./examples/customcmd/ -run TestPointTaskBuildLabel -v
//
// Topic match rule (declared before training): normalize
// tokens (lowercase, strip punctuation, singularize a
// trailing s); the topic is correct when any emitted topic
// token is in the declared label's accept set below, or
// every canonical subject token was emitted. Accept sets
// are judging-side only -- nothing at run time reads them,
// and no declaration is handed to the model. Emitting the
// old label verbatim also counts, and is reported
// separately so label-style answers cannot hide.
//
// Bar proposal: primary all-three >= 22/42 with tone
// >= 28/42 (same as label scoring), plus novel all-three
// > 0/30 -- the new signal label scoring could never give.
// Per-slot counts are always logged so the weak slot of
// all-three stays visible.
var topicAccept = map[string][]string{
	// Broad known labels: canonical word plus the subject
	// words their conversations actually use.
	"explain_file_io":    {"file", "files", "reading", "writing"},
	"find_file_location": {"files", "file", "location"},
	"ask_files_here":     {"folder", "files", "directory"},
	"media_talk":         {"movies", "music", "songs", "shows"},
	"hobby_talk":         {"hobbies", "hobby"},
	"food_talk":          {"food", "cooking", "meals"},
	"math_help":          {"math", "calculate", "numbers"},
	"read_code":          {"code", "reading"},
	"convert_units":      {"convert", "units", "kilograms", "pounds"},
	"summarize_text":     {"summaries", "summary", "summarizing"},
	"translate_text":     {"translate", "translation"},
	"define_word":        {"word", "definition"},
	"spell_word":         {"spell", "spelling"},
	"search_web":         {"search", "web"},
	"find_recipe":        {"recipe", "cooking"},
	"find_place":         {"place", "cafe"},
	"find_directions":    {"directions", "route"},
	"pet_talk":           {"dog", "dogs", "cat", "cats", "pet"},
	"weather_talk":       {"weather", "rain", "snow"},
	"work_talk":          {"work", "job"},
	// Novel judging subjects: the subject word or the
	// salient related words their lines use. These words
	// are excluded from corpus-5 training subjects.
	"explain_beekeeping":   {"beekeeping", "bees", "bee", "hive", "honey"},
	"explain_telescope":    {"telescope"},
	"explain_sailing":      {"sailing", "sailboat", "sails", "sail", "tacking"},
	"explain_pottery":      {"pottery", "clay", "kiln", "stoneware"},
	"explain_chess":        {"chess", "castling"},
	"explain_birdwatching": {"birdwatching", "birds", "bird"},
	"explain_knitting":     {"knitting", "yarn"},
	"explain_engine":       {"engine", "motor"},
	"explain_houseplants":  {"houseplants", "plants", "plant"},
	"explain_astronomy":    {"astronomy", "stars", "star", "planets"},
}

func normToken(w string) string {
	w = strings.Trim(strings.ToLower(w), ".,!?;:'\"()")
	if len(w) > 3 && strings.HasSuffix(w, "s") {
		w = strings.TrimSuffix(w, "s")
	}
	return w
}

// canonicalTopic mirrors gen_mergedcommands5.py: the
// subject words training teaches for a known label.
func canonicalTopic(label string) []string {
	if accept, ok := topicAccept[label]; ok {
		return []string{accept[0]}
	}
	base := label
	for _, p := range []string{"explain_", "find_", "ask_"} {
		base = strings.TrimPrefix(base, p)
	}
	base = strings.TrimSuffix(base, "_talk")
	base = strings.TrimSuffix(base, "_help")
	return strings.Fields(strings.ReplaceAll(base, "_", " "))
}

func topicMatches(label string, got []string) (ok, labelStyle bool) {
	accept := map[string]bool{}
	for _, w := range topicAccept[label] {
		accept[normToken(w)] = true
	}
	for _, w := range canonicalTopic(label) {
		accept[normToken(w)] = true
	}
	gotSet := map[string]bool{}
	for _, w := range got {
		if w == label {
			labelStyle = true
		}
		gotSet[normToken(w)] = true
		if accept[normToken(w)] {
			ok = true
		}
	}
	// Every canonical token emitted also counts, even when
	// no single token is in the accept set.
	all := true
	for _, w := range canonicalTopic(label) {
		if !gotSet[normToken(w)] {
			all = false
		}
	}
	return ok || all || labelStyle, labelStyle
}

// parseBuildLabel reads "topic <words...> want Y tone Z";
// topic is every token between the topic and want keywords.
func parseBuildLabel(raw string) (topic []string, want, tone string) {
	f := strings.Fields(raw)
	slot := ""
	for _, w := range f {
		switch w {
		case "topic", "want", "tone":
			slot = w
		default:
			switch slot {
			case "topic":
				topic = append(topic, w)
			case "want":
				if want == "" {
					want = w
				}
			case "tone":
				if tone == "" {
					tone = w
				}
			}
		}
	}
	return topic, want, tone
}

func scoreBuildLabel(t *testing.T, b *brain.Brain, name string,
	convs []pointTaskConv) (allThree, tone int) {
	t.Helper()
	var topic, want, labelStyle int
	for _, c := range convs {
		lines := c.Lines
		if len(lines) > 8 {
			lines = lines[len(lines)-8:]
		}
		inp := brain.PointTaskTag + " " +
			strings.Join(lines, " "+brain.LineSeparator+" ")
		raw := answer(t, b, inp)
		gotTopic, gotWant, gotTone := parseBuildLabel(raw)
		topicOK, ls := topicMatches(c.Point.Topic, gotTopic)
		if ls {
			labelStyle++
		}
		if topicOK {
			topic++
		}
		if gotWant == c.Point.Want {
			want++
		}
		if gotTone == c.Point.Tone {
			tone++
		}
		if topicOK && gotWant == c.Point.Want &&
			gotTone == c.Point.Tone {
			allThree++
		} else {
			t.Logf("%s miss %s (%s): declared [%s %s %s] "+
				"got topic=%v want=%q tone=%q raw %q",
				name, c.ID, c.Shape, c.Point.Topic,
				c.Point.Want, c.Point.Tone,
				gotTopic, gotWant, gotTone, raw)
		}
	}
	t.Logf("%s: %d conversations topic %d want %d tone %d "+
		"all-three %d (label-style topic %d)",
		name, len(convs), topic, want, tone, allThree,
		labelStyle)
	return allThree, tone
}

func TestPointTaskBuildLabel(t *testing.T) {
	if os.Getenv("BUILDLABEL") == "" {
		t.Skip("set BUILDLABEL=1 to judge build-the-label")
	}
	b := loadMerged(t)
	primary := loadPointTaskConvs(t,
		"../pointread/expand-fresh-holdout.json", "fresh")
	holdout62 := loadPointTaskConvs(t,
		"../pointread/conversations.json", "holdout")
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
	allThree, tone := scoreBuildLabel(t, b, "primary", primary)
	scoreBuildLabel(t, b, "holdout62", holdout62)
	scoreBuildLabel(t, b, "fresh", freshKnown)
	novel, _ := scoreBuildLabel(t, b, "fresh-novel", freshNovel)
	if allThree < 22 || tone < 28 {
		t.Errorf("build-label primary all-three %d/42 tone "+
			"%d/42; bar is all-three >= 22 and tone >= 28 "+
			"(champion 22/42, tally 16/42)", allThree, tone)
	}
	if novel == 0 {
		t.Errorf("build-label novel all-three 0/%d; the new "+
			"signal is novel > 0", len(freshNovel))
	}
}

func TestBuildLabelParseAndMatch(t *testing.T) {
	topic, want, tone := parseBuildLabel(
		"topic http server want none tone thanks")
	if strings.Join(topic, " ") != "http server" ||
		want != "none" || tone != "thanks" {
		t.Fatalf("parse: %v %q %q", topic, want, tone)
	}
	cases := []struct {
		label string
		got   string
		ok    bool
	}{
		{"explain_slice", "slice", true},
		{"explain_slice", "slices", true},
		{"explain_http_server", "http server", true},
		{"explain_http_server", "server", true},
		{"explain_beekeeping", "bees", true},
		{"explain_beekeeping", "hive", true},
		{"explain_sailing", "sailboat", true},
		{"explain_pottery", "kiln", true},
		{"explain_slice", "struct", false},
		{"explain_beekeeping", "compiler", false},
		{"media_talk", "music", true},
		{"explain_file_io", "files", true},
	}
	for _, c := range cases {
		ok, _ := topicMatches(c.label, strings.Fields(c.got))
		if ok != c.ok {
			t.Errorf("topicMatches(%q, %q) = %v, want %v",
				c.label, c.got, ok, c.ok)
		}
	}
	if ok, ls := topicMatches("explain_slice",
		[]string{"explain_slice"}); !ok || !ls {
		t.Errorf("label-style: ok=%v labelStyle=%v", ok, ls)
	}
}
