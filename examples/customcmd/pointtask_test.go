package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/brain"
)

// Pointtask judging (design: ledger-verify/multiturn-design.md,
// revised 2026-12-13): the merged brain's third job — read a
// short conversation's real lines and answer with its point,
// topic/want/tone in pointread's format. Judged head-to-head
// against the pointread champion (primary 22/42, topic 34,
// want 38, tone 28) and the tally ledger (16/42). Skips
// cleanly when the gob is absent.
//
//	MERGE_GOB=../../commandbrain2.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTask' -v
//
// Ship bar: primary all-three >= 22 with tone >= 28, fences
// and merge probes held (see examples/MERGE.md). The fresh
// sentence holdout and its novel-topic subset are reported,
// not gated: novel subjects have no declared label yet, and
// that wall is measured, not argued.
type pointTaskConv struct {
	ID    string   `json:"id"`
	Shape string   `json:"shape"`
	Lines []string `json:"lines"`
	Point struct {
		Topic string `json:"topic"`
		Want  string `json:"want"`
		Tone  string `json:"tone"`
	} `json:"point"`
}

func loadPointTaskConvs(t *testing.T, path, key string) []pointTaskConv {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var corpus map[string][]pointTaskConv
	if err := json.Unmarshal(raw, &corpus); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	convs, ok := corpus[key]
	if !ok || len(convs) == 0 {
		t.Fatalf("%s: no %q conversations", path, key)
	}
	return convs
}

// parsePointTask reads "topic X want Y tone Z" into its three
// slots; anything else is three empty slots (a miss, logged).
func parsePointTask(raw string) [3]string {
	f := strings.Fields(raw)
	var pt [3]string
	for i := 0; i+1 < len(f); i += 2 {
		switch f[i] {
		case "topic":
			pt[0] = f[i+1]
		case "want":
			pt[1] = f[i+1]
		case "tone":
			pt[2] = f[i+1]
		}
	}
	return pt
}

func scorePointTask(t *testing.T, b *brain.Brain, name string, convs []pointTaskConv) (allThree, tone int) {
	t.Helper()
	var topic, want int
	for _, c := range convs {
		lines := c.Lines
		if len(lines) > 8 {
			lines = lines[len(lines)-8:]
		}
		inp := brain.PointTaskTag + " " +
			strings.Join(lines, " "+brain.LineSeparator+" ")
		raw := answer(t, b, inp)
		got := parsePointTask(raw)
		declared := [3]string{c.Point.Topic, c.Point.Want, c.Point.Tone}
		if got[0] == declared[0] {
			topic++
		}
		if got[1] == declared[1] {
			want++
		}
		if got[2] == declared[2] {
			tone++
		}
		if got == declared {
			allThree++
		} else {
			t.Logf("%s miss %s (%s): declared %v got %v raw %q",
				name, c.ID, c.Shape, declared, got, raw)
		}
	}
	t.Logf("%s: %d conversations topic %d want %d tone %d all-three %d",
		name, len(convs), topic, want, tone, allThree)
	return allThree, tone
}

func TestPointTask(t *testing.T) {
	b := loadMerged(t)
	primary := loadPointTaskConvs(t,
		"../pointread/expand-fresh-holdout.json", "fresh")
	holdout62 := loadPointTaskConvs(t,
		"../pointread/conversations.json", "holdout")
	fresh := loadPointTaskConvs(t, "../pointtask-holdout.json", "fresh")
	var freshKnown, freshNovel []pointTaskConv
	for _, c := range fresh {
		if c.Shape == "novel-topic" {
			freshNovel = append(freshNovel, c)
		} else {
			freshKnown = append(freshKnown, c)
		}
	}
	allThree, tone := scorePointTask(t, b, "primary", primary)
	scorePointTask(t, b, "holdout62", holdout62)
	scorePointTask(t, b, "fresh", freshKnown)
	scorePointTask(t, b, "fresh-novel", freshNovel)
	// Champion bar, declared before training: primary
	// all-three >= 22/42 (tally 16), tone >= 28.
	if allThree < 22 || tone < 28 {
		t.Errorf("pointtask primary all-three %d/42 tone %d/42; "+
			"ship bar is all-three >= 22 and tone >= 28 "+
			"(champion 22/42, tally 16/42)", allThree, tone)
	}
}
