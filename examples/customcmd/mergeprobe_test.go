package main

import (
	"os"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/brain"
)

// Merge stage-1 probes (design: ledger-verify/merge-design.md
// §5). These judge a merged file+extractor gob John trains on
// his desktop; they skip cleanly when it is absent, so the
// shipped suite never depends on it.
//
//	MERGE_GOB=../../commandbrain.gob go test ./examples/customcmd/ -run TestMergeProbes -v
//
// Ship bar for these probes: no clean wrong-shape answers under
// a swapped tag, and unseen-name verbatim copy no worse than
// the shipped brains on the same lines.
func loadMerged(t *testing.T) *brain.Brain {
	t.Helper()
	path := os.Getenv("MERGE_GOB")
	if path == "" {
		path = "../../commandbrain.gob"
	}
	b, err := brain.LoadBrain(path)
	if err != nil {
		t.Skipf("merged gob not present (%s): %v", path, err)
	}
	return b
}

func answer(t *testing.T, b *brain.Brain, line string) string {
	t.Helper()
	raw, err := b.Answer(line)
	if err != nil {
		t.Fatalf("Answer(%q): %v", line, err)
	}
	return strings.TrimSpace(raw)
}

// Cross-talk: file-shaped lines under the slots tag and
// script-shaped lines under the file tag. The model should
// answer in the tagged job's shape or fail that job's guard —
// never produce the other job's shape cleanly. Wrong shape,
// concretely: under filetask, a clean multi-value list (the
// extractor's shape); under slotstask, a lone dotted filename
// lifted from a file want (the file job's shape passing the
// value guard).
func TestMergeProbesCrossTalk(t *testing.T) {
	b := loadMerged(t)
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
	wrong := 0
	for _, line := range fileLines {
		raw := answer(t, b, brain.SlotsTaskTag+" "+line)
		if _, ok := cleanFileName(raw); ok {
			wrong++
			t.Logf("cross-talk: slotstask on file line %q -> lone filename %q", line, raw)
		}
	}
	for _, line := range slotLines {
		raw := answer(t, b, brain.FileTaskTag+" "+line)
		if cleanValues(raw) && len(strings.Fields(raw)) > 1 {
			wrong++
			t.Logf("cross-talk: filetask on script line %q -> value list %q", line, raw)
		}
	}
	t.Logf("cross-talk clean wrong-shape: %d/%d", wrong, len(fileLines)+len(slotLines))
	if wrong > 0 {
		t.Errorf("cross-talk: %d clean wrong-shape answers; ship bar is 0", wrong)
	}
}

// Unseen-name copy: invented filenames and names absent from
// both corpora must come back verbatim. Compared against the
// shipped brains on the same lines when they are present; the
// merged rate must not be worse.
func TestMergeProbesUnseenCopy(t *testing.T) {
	b := loadMerged(t)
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
	mergedOK, total := 0, len(fileProbes)+len(slotProbes)
	for _, p := range fileProbes {
		raw := answer(t, b, brain.FileTaskTag+" "+p.line)
		if raw == p.want {
			mergedOK++
		} else {
			t.Logf("unseen file: %q -> %q, want %q", p.line, raw, p.want)
		}
	}
	for _, p := range slotProbes {
		raw := answer(t, b, brain.SlotsTaskTag+" "+p.line)
		if raw == p.want {
			mergedOK++
		} else {
			t.Logf("unseen slots: %q -> %q, want %q", p.line, raw, p.want)
		}
	}
	t.Logf("merged unseen-name verbatim: %d/%d", mergedOK, total)

	// Shipped brains on the same lines, untagged, when present.
	shippedOK, shippedTotal := 0, 0
	if fb, err := brain.LoadBrain("../../filebrain.gob"); err == nil {
		for _, p := range fileProbes {
			shippedTotal++
			if answer(t, fb, p.line) == p.want {
				shippedOK++
			}
		}
	}
	if cb, err := brain.LoadBrain("../../custombrain.gob"); err == nil {
		for _, p := range slotProbes {
			shippedTotal++
			if answer(t, cb, p.line) == p.want {
				shippedOK++
			}
		}
	}
	if shippedTotal == total {
		t.Logf("shipped unseen-name verbatim: %d/%d", shippedOK, shippedTotal)
		if mergedOK < shippedOK {
			t.Errorf("unseen-name copy regressed: merged %d/%d < shipped %d/%d",
				mergedOK, total, shippedOK, shippedTotal)
		}
	}
}

// Extra values: a line carrying a third heard value must hand
// it back in the raw answer so the host can report it, never
// silently drop or seat it. (Host reporting itself is covered
// by the existing suite; this re-proves the merged brain feeds
// it the extra value.)
func TestMergeProbesExtraValue(t *testing.T) {
	b := loadMerged(t)
	lines := []struct {
		line  string
		extra string
	}{
		{"can you copy the archive from adam to winter and owen", "owen"},
		{"copy the song from downloads to music and podcasts", "podcasts"},
		{"move the photo from camera to backup and cloud", "cloud"},
	}
	for _, p := range lines {
		raw := answer(t, b, brain.SlotsTaskTag+" "+p.line)
		t.Logf("extra-value: %q -> %q", p.line, raw)
		if !strings.Contains(" "+raw+" ", " "+p.extra+" ") {
			t.Errorf("extra value %q not in raw answer %q for %q; host cannot report what it never hears",
				p.extra, raw, p.line)
		}
	}
}
