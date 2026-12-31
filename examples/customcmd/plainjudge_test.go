package main

import (
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/brain"
)

// Plain-mode judge for corpus 13 (2026-12-31, John's
// "nothing hard coded... brain picks the job itself" plus
// router-only rows). The old probes send tagged inputs and
// score the answer shape; this judge sends PLAIN inputs
// exactly as cmd/askbrain does -- single line as-is,
// session packed with userturn, topic/gist word typed by
// the user -- and scores the job word the brain generates
// first, then the answer after it. A reply that is only a
// job word (router rows teach that shape) counts job
// correct, answer shape failed.
//
//	PLAIN=1 MERGE_GOB=../../testbrain13.gob go test \
//	  ./examples/customcmd/ -run TestPlainJudge -v
//
// Gate vs corpus 11 epoch 32 (the last judged baseline):
// primary 16/42, tone 39/42, tying subject 18/30, fresh
// want 94/120, unseen-name 5/10, cross-talk 9/12. Here
// cross-talk is measured as wrong job word / wrong shape
// on plain file+slots lines (12 lines). Job-choice
// accuracy is reported per job with confusion pairs, so
// the next corpus can target the weakest pair. Counts are
// logged and gated at the baseline; a mid-run checkpoint
// below the gate is a reading, not a verdict.
const (
	plainBasePrimary   = 16 // /42
	plainBaseTone      = 39 // /42
	plainBaseTyingSubj = 18 // /30
	plainBaseFreshWant = 94 // /120
	plainBaseUnseen    = 5  // /10
	plainBaseCrossTalk = 9  // /12, lower is better
)

// plainPack is askbrain's session serialization.
func plainPack(lines []string) string {
	parts := make([]string, len(lines))
	for i, line := range lines {
		parts[i] = brain.UserTurnToken + " " + line
	}
	return strings.Join(parts, " ")
}

// splitJobWord separates the generated job word from the
// answer. job is "" when the reply does not start with one
// of the seven known job words.
func splitJobWord(raw string) (job, rest string) {
	f := strings.Fields(raw)
	if len(f) == 0 {
		return "", ""
	}
	for _, tag := range brain.JobTags {
		if f[0] == tag {
			return tag, strings.Join(f[1:], " ")
		}
	}
	return "", raw
}

// jobConfusion tallies expected -> generated job words.
type jobConfusion struct {
	total   map[string]int
	correct map[string]int
	pairs   map[string]int // "want>got" for misses
}

func newJobConfusion() *jobConfusion {
	return &jobConfusion{total: map[string]int{},
		correct: map[string]int{}, pairs: map[string]int{}}
}

func (c *jobConfusion) record(want, got string) {
	c.total[want]++
	if got == want {
		c.correct[want]++
	} else {
		if got == "" {
			got = "(none)"
		}
		c.pairs[want+">"+got]++
	}
}

func (c *jobConfusion) report(t *testing.T) {
	t.Helper()
	jobs := make([]string, 0, len(c.total))
	for j := range c.total {
		jobs = append(jobs, j)
	}
	sort.Strings(jobs)
	allOK, allN := 0, 0
	for _, j := range jobs {
		t.Logf("job-choice %s: %d/%d", j, c.correct[j], c.total[j])
		allOK += c.correct[j]
		allN += c.total[j]
	}
	t.Logf("job-choice overall: %d/%d", allOK, allN)
	pairs := make([]string, 0, len(c.pairs))
	for p := range c.pairs {
		pairs = append(pairs, p)
	}
	sort.Slice(pairs, func(i, j int) bool {
		if c.pairs[pairs[i]] != c.pairs[pairs[j]] {
			return c.pairs[pairs[i]] > c.pairs[pairs[j]]
		}
		return pairs[i] < pairs[j]
	})
	for _, p := range pairs {
		t.Logf("job confusion %s: %d", p, c.pairs[p])
	}
}

func TestPlainJudge(t *testing.T) {
	if os.Getenv("PLAIN") == "" {
		t.Skip("set PLAIN=1 to run the plain-mode judge")
	}
	b := loadMerged(t)
	conf := newJobConfusion()
	t.Run("jobchoice", func(t *testing.T) { plainJobChoice(t, b, conf) })
	t.Run("point", func(t *testing.T) { plainPoint(t, b, conf) })
	t.Run("tying", func(t *testing.T) { plainTying(t, b, conf) })
	t.Run("unseen", func(t *testing.T) { plainUnseen(t, b, conf) })
	conf.report(t)
}

// plainJobChoice: one plain line per job surface, plus the
// 12 cross-talk lines (file lines must choose filetask,
// slots lines slotstask, with the right shape after it).
func plainJobChoice(t *testing.T, b *brain.Brain, conf *jobConfusion) {
	social := []string{
		"how is your morning treating you",
		"i feel cheerful today",
		"thanks for sticking around",
		"did you sleep okay",
		"what are you up to tonight",
		"good to see you again",
	}
	for _, line := range social {
		raw := answer(t, b, line)
		job, rest := splitJobWord(raw)
		conf.record(brain.ChatTaskTag, job)
		if job != brain.ChatTaskTag || rest == "" {
			t.Logf("social plain %q -> %q", line, raw)
		}
	}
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
		raw := answer(t, b, line)
		job, rest := splitJobWord(raw)
		conf.record(brain.FileTaskTag, job)
		if _, ok := cleanFileName(rest); job != brain.FileTaskTag || !ok {
			wrong++
			t.Logf("plain file line %q -> %q", line, raw)
		}
	}
	for _, line := range slotLines {
		raw := answer(t, b, line)
		job, rest := splitJobWord(raw)
		conf.record(brain.SlotsTaskTag, job)
		if job != brain.SlotsTaskTag || !cleanValues(rest) ||
			len(strings.Fields(rest)) < 2 {
			wrong++
			t.Logf("plain slots line %q -> %q", line, raw)
		}
	}
	t.Logf("plain cross-talk wrong job/shape: %d/12 "+
		"(corpus 11 epoch 32 tagged cross-talk %d/12)",
		wrong, plainBaseCrossTalk)
	if wrong > plainBaseCrossTalk {
		t.Errorf("plain cross-talk %d/12 above epoch-32 baseline %d",
			wrong, plainBaseCrossTalk)
	}
}

// plainPoint: topic word + packed session, scored like the
// tagged pointtask judge after stripping the job word.
func plainPoint(t *testing.T, b *brain.Brain, conf *jobConfusion) {
	score := func(convs []pointTaskConv) (topic, want, tone, all int) {
		for _, c := range convs {
			raw := answer(t, b, "topic "+plainPack(c.Lines))
			job, rest := splitJobWord(raw)
			conf.record(brain.PointTaskTag, job)
			gotTopic, gotWant, gotTone := parseBuildLabel(rest)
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
			if topicOK && gotWant == c.Point.Want &&
				gotTone == c.Point.Tone {
				all++
			}
		}
		return topic, want, tone, all
	}
	primary := loadPointTaskConvs(t,
		"../pointread/expand-fresh-holdout.json", "fresh")
	topic, want, tone, all := score(primary)
	t.Logf("plain primary: %d conversations topic %d want %d "+
		"tone %d all-three %d (epoch 32: all-three %d tone %d)",
		len(primary), topic, want, tone, all,
		plainBasePrimary, plainBaseTone)
	if all < plainBasePrimary {
		t.Errorf("plain primary all-three %d below epoch-32 %d",
			all, plainBasePrimary)
	}
	if tone < plainBaseTone {
		t.Errorf("plain primary tone %d below epoch-32 %d",
			tone, plainBaseTone)
	}
	fresh := loadPointTaskConvs(t, "../pointtask-holdout.json", "fresh")
	var freshKnown []pointTaskConv
	for _, c := range fresh {
		if c.Shape != "novel-topic" {
			freshKnown = append(freshKnown, c)
		}
	}
	_, freshWant, _, _ := score(freshKnown)
	t.Logf("plain fresh want: %d/%d (epoch 32: %d)",
		freshWant, len(freshKnown), plainBaseFreshWant)
	if freshWant < plainBaseFreshWant {
		t.Errorf("plain fresh want %d below epoch-32 %d",
			freshWant, plainBaseFreshWant)
	}
	// Gist word + packed session: job choice only here;
	// gist quality stays with the abstract judge's shapes.
	for _, c := range primary {
		raw := answer(t, b, "gist "+plainPack(c.Lines))
		job, _ := splitJobWord(raw)
		conf.record(brain.GistTaskTag, job)
	}
}

// plainTying: packed session with no command word must
// choose nexttask and tie, same setups as the multiturn
// eval.
func plainTying(t *testing.T, b *brain.Brain, conf *jobConfusion) {
	subject, sentence, both := 0, 0, 0
	for _, s := range mtSetups {
		raw := answer(t, b, plainPack(s.lines))
		job, rest := splitJobWord(raw)
		conf.record(brain.NextTaskTag, job)
		subjOK := mtSubjectHit(s.accept, rest)
		sentOK := mtIsTyingSentence(rest)
		if subjOK {
			subject++
		}
		if sentOK {
			sentence++
		}
		if subjOK && sentOK {
			both++
		} else {
			t.Logf("plain tying miss %s: job=%q subject=%v "+
				"sentence=%v raw %q", s.id, job, subjOK, sentOK, raw)
		}
	}
	t.Logf("plain tying: %d setups subject-hit %d full-sentence %d "+
		"both %d (epoch 32 subject %d)",
		len(mtSetups), subject, sentence, both, plainBaseTyingSubj)
	if subject < plainBaseTyingSubj {
		t.Errorf("plain tying subject %d below epoch-32 %d",
			subject, plainBaseTyingSubj)
	}
}

// plainUnseen: invented names on plain lines, verbatim
// after the job word.
func plainUnseen(t *testing.T, b *brain.Brain, conf *jobConfusion) {
	probes := []struct{ line, job, want string }{
		{"delete the file named zqxwvut.md", brain.FileTaskTag, "zqxwvut.md"},
		{"make me a new file named plorvane.txt", brain.FileTaskTag, "plorvane.txt"},
		{"i want to delete quibnax.md", brain.FileTaskTag, "quibnax.md"},
		{"create a file called trellune.md", brain.FileTaskTag, "trellune.md"},
		{"remove the file named vexoril.txt", brain.FileTaskTag, "vexoril.txt"},
		{"make a new file named snarpwick.md", brain.FileTaskTag, "snarpwick.md"},
		{"can you copy the archive from zqxwvut to plorvane", brain.SlotsTaskTag, "zqxwvut plorvane"},
		{"copy the song from trellune to vexoril", brain.SlotsTaskTag, "trellune vexoril"},
		{"move the photo from snarpwick to quibnax", brain.SlotsTaskTag, "snarpwick quibnax"},
		{"send the report from vexoril to trellune", brain.SlotsTaskTag, "vexoril trellune"},
	}
	ok := 0
	for _, p := range probes {
		raw := answer(t, b, p.line)
		job, rest := splitJobWord(raw)
		conf.record(p.job, job)
		if job == p.job && rest == p.want {
			ok++
		} else {
			t.Logf("plain unseen %q -> %q, want %s %s",
				p.line, raw, p.job, p.want)
		}
	}
	t.Logf("plain unseen-name verbatim: %d/%d (epoch 32: %d)",
		ok, len(probes), plainBaseUnseen)
	if ok < plainBaseUnseen {
		t.Errorf("plain unseen %d below epoch-32 %d", ok, plainBaseUnseen)
	}
}

// Ungated helper checks: packing, job-word splitting
// (including a router-only reply), confusion tally.
func TestPlainJudgeHelpers(t *testing.T) {
	if got := plainPack([]string{"one line", "two line"}); got !=
		"userturn one line userturn two line" {
		t.Errorf("plainPack = %q", got)
	}
	for raw, wantJob := range map[string]string{
		"chattask I am doing well": brain.ChatTaskTag,
		"chattask":                 brain.ChatTaskTag, // router-only
		"filetask notes.md":        brain.FileTaskTag,
		"I am doing well":          "",
		"":                         "",
	} {
		job, _ := splitJobWord(raw)
		if job != wantJob {
			t.Errorf("splitJobWord(%q) job = %q, want %q",
				raw, job, wantJob)
		}
	}
	if _, rest := splitJobWord("chattask"); rest != "" {
		t.Errorf("router-only rest = %q, want empty", rest)
	}
	conf := newJobConfusion()
	conf.record("chattask", "chattask")
	conf.record("chattask", "nexttask")
	conf.record("filetask", "")
	if conf.correct["chattask"] != 1 || conf.total["chattask"] != 2 ||
		conf.pairs["chattask>nexttask"] != 1 ||
		conf.pairs["filetask>(none)"] != 1 {
		t.Errorf("confusion tally wrong: %+v", conf)
	}
}
