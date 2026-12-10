package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/cmdmatch"
)

// The ledger tests pin the bookkeeping, not the brains:
// reads are constructed by hand (label, confidence,
// kind — the read's own fields), so what is under test
// is the filing, the decay, and the one answer the bare
// line `topic` prints. The demo's short names come from
// its factor table; with no classifier wired the
// humanized label is the name, which is what these
// tests read.

func ledgerRead(label string, conf float64, kind string) intentRead {
	return intentRead{label: label, conf: conf, kind: kind}
}

func TestLedgerBucketsFromKind(t *testing.T) {
	cases := []struct {
		read intentRead
		want string
		ok   bool
	}{
		{ledgerRead("explain_http_server", 0.9, "find"), bucketTopic, true},
		{ledgerRead("ask_status", 0.9, "find"), bucketTopic, true},
		{ledgerRead("build_server", 0.9, "make"), bucketWant, true},
		{ledgerRead("set_reminder", 0.9, "schedule"), bucketWant, true},
		{ledgerRead("delete_file", 0.9, "remove"), bucketWant, true},
		{ledgerRead("feelings", 0.9, "talk"), bucketTone, true},
		{ledgerRead("thanks", 0.9, "talk"), bucketTone, true},
		{ledgerRead("work_talk", 0.9, "talk"), bucketTopic, true},
		{ledgerRead("greeting", 0.9, "talk"), "", false}, // unlisted talk: no bucket
		{ledgerRead("help_ask", 0.9, "talk"), "", false}, // meta talk: no bucket
		// show is the file neighbourhood — requests to
		// be shown something file as wants to see it.
		{ledgerRead("ask_files_here", 0.9, "show"), bucketWant, true},
		{ledgerRead("list_files", 0.9, "show"), bucketWant, true},
		// A claim with no bound intent files under the
		// claim kind, as a want, at the claim's score.
		{ledgerRead("start-dev-server", 1.5, claimKind), bucketWant, true},
		{ledgerRead("", 0, ""), "", false}, // an abstention files nothing
	}
	for _, c := range cases {
		got, ok := ledgerBucketFor(c.read)
		if got != c.want || ok != c.ok {
			t.Errorf("ledgerBucketFor(%+v) = %q, %v; want %q, %v", c.read, got, ok, c.want, c.ok)
		}
	}
}

func TestLedgerAccumulatesAndDecays(t *testing.T) {
	l := &sessionLedger{weights: map[string]float64{}, buckets: map[string]string{}}
	l.note(ledgerRead("explain_http_server", 0.9, "find"))
	// The session's first topic note carries the anchor:
	// its confidence counts topicAnchor times over.
	if got, want := l.weights["explain_http_server"], 0.9*topicAnchor; got != want {
		t.Fatalf("after one note, weight = %v; want %v (anchored)", got, want)
	}
	// A second line on another topic decays the first
	// by one line's worth before adding its own.
	l.note(ledgerRead("explain_code", 0.8, "find"))
	if got, want := l.weights["explain_http_server"], 0.9*topicAnchor*ledgerDecay; got < want-1e-9 || got > want+1e-9 {
		t.Errorf("decayed weight = %v; want %v", got, want)
	}
	if got := l.standing(bucketTopic, 3); len(got) != 2 || got[0] != "explain_http_server" {
		t.Errorf("standing topic = %v; want [explain_http_server explain_code]", got)
	}
	// Enough abstentions fade a standing topic under
	// the floor: the point is the RECENT conversation.
	for i := 0; i < 20; i++ {
		l.note(ledgerRead("", 0, ""))
	}
	if !l.empty() {
		t.Errorf("after 20 abstentions the ledger should stand empty; weights %v", l.weights)
	}
}

func TestLedgerTopicShiftTakesOver(t *testing.T) {
	l := &sessionLedger{weights: map[string]float64{}, buckets: map[string]string{}}
	for i := 0; i < 4; i++ {
		l.note(ledgerRead("explain_http_server", 0.9, "find"))
	}
	for i := 0; i < 4; i++ {
		l.note(ledgerRead("explain_slice", 0.9, "find"))
	}
	got := l.standing(bucketTopic, 1)
	if len(got) != 1 || got[0] != "explain_slice" {
		t.Errorf("after the shift, top topic = %v; want [explain_slice]", got)
	}
}

func TestTopicFlowEmptyAndStanding(t *testing.T) {
	var out bytes.Buffer
	d := &demo{out: &out}
	d.topicFlow()
	if !strings.Contains(out.String(), "nothing yet — we've barely started") {
		t.Fatalf("empty ledger answer = %q", out.String())
	}
	out.Reset()
	d.ledgerFor().note(ledgerRead("explain_http_server", 0.95, "find"))
	d.ledgerFor().note(ledgerRead("feelings", 0.9, "talk"))
	d.topicFlow()
	got := out.String()
	for _, want := range []string{"the point so far:", "about: http server", "tone: feelings"} {
		if !strings.Contains(got, want) {
			t.Errorf("topic answer %q missing %q", got, want)
		}
	}
	if strings.Contains(got, "want:") {
		t.Errorf("topic answer %q names a want none was noted", got)
	}
}

// TestLedgerNoteAllDecaysOnce: a plan line's several
// claims are noted under ONE decay — the standing
// weight from before the line fades by a single line's
// worth, not once per step the line carried.
func TestLedgerNoteAllDecaysOnce(t *testing.T) {
	l := &sessionLedger{weights: map[string]float64{}, buckets: map[string]string{}}
	l.note(ledgerRead("explain_http_server", 0.9, "find"))
	l.noteAll([]intentRead{
		ledgerRead("explain_slice", 0.9, "find"),
		ledgerRead("explain_array", 0.9, "find"),
	})
	// The standing weight is the anchored first note,
	// decayed exactly once for the plan line.
	if got, want := l.weights["explain_http_server"], 0.9*topicAnchor*ledgerDecay; got < want-1e-9 || got > want+1e-9 {
		t.Errorf("standing weight after a two-claim line = %v; want %v (one decay)", got, want)
	}
	if l.lines != 2 {
		t.Errorf("lines noted = %d; want 2 (the plan is ONE line)", l.lines)
	}
	if got := l.standing(bucketTopic, 3); len(got) != 3 {
		t.Errorf("standing topic = %v; want all three concepts standing", got)
	}
}

// TestClaimReadBoundAndUnbound: a claim files under
// its declaration's declared data — the bound intent's
// label and kind where the registry declares one, the
// command's own name under the claim kind where it
// does not. Both land in the want bucket.
func TestClaimReadBoundAndUnbound(t *testing.T) {
	d := &demo{clf: brainsClf(t)}
	bound := d.claimRead(cmdmatch.Declaration{Name: "make-file", Intent: "create_file"}, 0.77)
	if bound.label != "create_file" || bound.kind != "make" || bound.conf != 0.77 {
		t.Errorf("bound claim read = %+v; want label create_file, kind make, conf 0.77", bound)
	}
	unbound := d.claimRead(cmdmatch.Declaration{Name: "start-dev-server"}, 1.5)
	if unbound.label != "start-dev-server" || unbound.kind != claimKind || unbound.conf != 1.5 {
		t.Errorf("unbound claim read = %+v; want the name, the claim kind, the score", unbound)
	}
	for _, r := range []intentRead{bound, unbound} {
		if b, ok := ledgerBucketFor(r); !ok || b != bucketWant {
			t.Errorf("claim read %+v filed %q, %v; want the want bucket", r, b, ok)
		}
	}
}

// TestFeedLedgerOncePerLine: the shared door notes a
// line once — a second route's feed on the same line
// adds nothing — and handle()'s per-line reset (the
// flag cleared here by hand, as handle clears it)
// lets the next line feed again.
func TestFeedLedgerOncePerLine(t *testing.T) {
	d, _ := brainsDemo(t, nil)
	d.feedLedger(ledgerRead("explain_widget", 0.9, "find"))
	d.feedLedger(ledgerRead("feelings", 0.9, "talk")) // same line: turned away
	d.feedLedgerAll([]intentRead{ledgerRead("build_server", 0.9, "make")})
	l := d.ledgerFor()
	if _, ok := l.weights["feelings"]; ok {
		t.Error("the second feed on one line was noted; want one note per line")
	}
	if _, ok := l.weights["build_server"]; ok {
		t.Error("feedLedgerAll fed a line feedLedger had already noted")
	}
	d.ledgerFed = false // handle() clearing the guard for the next line
	d.feedLedger(ledgerRead("feelings", 0.9, "talk"))
	if got := l.standing(bucketTone, 1); len(got) != 1 || got[0] != "feelings" {
		t.Errorf("after the reset, standing tone = %v; want [feelings]", got)
	}
}

// TestClaimFeedsLedgerThroughHandle: a line the
// matcher claims outright notes its claim — an unbound
// command under its own name, in the want bucket —
// through the ordinary handle path.
func TestClaimFeedsLedgerThroughHandle(t *testing.T) {
	reg := &cmdmatch.Registry{Scripts: []cmdmatch.Declaration{
		{Name: "start-dev-server", Command: "./scripts/dev-server.sh", Description: "starts the local development server for my website"},
	}}
	dir := t.TempDir()
	path := filepath.Join(dir, "commands.json")
	if err := reg.Save(path); err != nil {
		t.Fatal(err)
	}
	d, out := queueDemo(t, path, reg, nil)
	if !d.handle("start the dev server") {
		t.Fatal("handle returned false")
	}
	if !strings.Contains(out.String(), "understood: start-dev-server") {
		t.Fatalf("the line was not claimed:\n%s", out.String())
	}
	if got := d.ledgerFor().standing(bucketWant, 1); len(got) != 1 || got[0] != "start-dev-server" {
		t.Errorf("standing want after a claim = %v; want [start-dev-server]", got)
	}
}

// TestTeachReadFeedsLedger: a want-kind read no brain
// takes still reaches the ledger — the teach offer
// feeds the read that produced it, so an unmet want
// stands in the want bucket.
func TestTeachReadFeedsLedger(t *testing.T) {
	d, _ := brainsDemo(t, []string{""}) // skip the offer it makes
	d.handle("remind me to call mother")
	// No output assertion can see the offer here (the
	// test queue's nextLine never prints its prompt) —
	// and none is needed: on this line's path the teach
	// offer is the ONLY feed point (a schedule-kind
	// read is routed nowhere else), so the standing
	// want is itself the proof the offer fed its read.
	if got := d.ledgerFor().standing(bucketWant, 1); len(got) != 1 || got[0] != "set_reminder" {
		t.Errorf("standing want after a teach offer = %v; want [set_reminder]", got)
	}
}

// TestFileRouteFeedsLedger: the file route notes the
// FILE BRAIN's own read — its label at its confidence
// (the stub's 0.9), not the intent read's.
func TestFileRouteFeedsLedger(t *testing.T) {
	d, _ := brainsDemo(t, nil)
	d.handle("create a file named x")
	if got := d.ledgerFor().weights["create_file"]; got != 0.9 {
		t.Errorf("create_file weight = %v; want 0.9 (the file brain's confidence)", got)
	}
	if got := d.ledgerFor().standing(bucketWant, 1); len(got) != 1 || got[0] != "create_file" {
		t.Errorf("standing want after a file line = %v; want [create_file]", got)
	}
}

// TestPlanClaimsFeedLedger: a plan line notes each
// matched step's claim — both commands stand in the
// want bucket, and the line counts once.
func TestPlanClaimsFeedLedger(t *testing.T) {
	reg := &cmdmatch.Registry{Scripts: []cmdmatch.Declaration{
		{Name: "check-tests", Command: "./check.sh", Description: "checks the test results and reports failures", Stage: "verify"},
		{Name: "stash-photos", Command: "./stash.sh", Description: "stashes the photos on the spare drive", Stage: "prepare"},
	}}
	dir := t.TempDir()
	path := filepath.Join(dir, "commands.json")
	if err := reg.Save(path); err != nil {
		t.Fatal(err)
	}
	reg, err := cmdmatch.LoadRegistry(path)
	if err != nil {
		t.Fatal(err)
	}
	d, _ := planDemo(t, path, reg, nil)
	d.handle("check the tests and stash the photos")
	l := d.ledgerFor()
	got := l.standing(bucketWant, 3)
	if len(got) != 2 {
		t.Errorf("standing want after a plan = %v; want both step claims", got)
	}
	if l.lines != 1 {
		t.Errorf("lines noted = %d; want 1 (one plan line)", l.lines)
	}
}

// TestTopicAnchorHoldsAgainstOneLateChallenger: the
// shape the anchor exists for — the conversation's
// subject, a tone line, then ONE late sub-question read
// at higher confidence. Unanchored, the late read takes
// the topic; anchored, the subject holds it.
func TestTopicAnchorHoldsAgainstOneLateChallenger(t *testing.T) {
	arc := []intentRead{
		ledgerRead("explain_http_server", 0.9, "find"),
		ledgerRead("feelings", 0.9, "talk"),
		ledgerRead("explain_goroutine", 0.95, "find"),
	}
	anchored := &sessionLedger{weights: map[string]float64{}, buckets: map[string]string{}}
	for _, r := range arc {
		anchored.note(r)
	}
	if got := anchored.standing(bucketTopic, 1); len(got) != 1 || got[0] != "explain_http_server" {
		t.Errorf("anchored top topic = %v; want [explain_http_server]", got)
	}
	unanchored := &sessionLedger{weights: map[string]float64{}, buckets: map[string]string{}, anchor: 1.0}
	for _, r := range arc {
		unanchored.note(r)
	}
	if got := unanchored.standing(bucketTopic, 1); len(got) != 1 || got[0] != "explain_goroutine" {
		t.Errorf("unanchored top topic = %v; want [explain_goroutine] (the miss the anchor repairs)", got)
	}
}

// TestTopicAnchorYieldsToAPile: the anchor defends the
// opening subject against a stray read, not against a
// real topic change — a pile of new-topic reads still
// turns the standing topic over.
func TestTopicAnchorYieldsToAPile(t *testing.T) {
	l := &sessionLedger{weights: map[string]float64{}, buckets: map[string]string{}}
	l.note(ledgerRead("explain_http_server", 0.9, "find"))
	for i := 0; i < 3; i++ {
		l.note(ledgerRead("explain_slice", 0.9, "find"))
	}
	if got := l.standing(bucketTopic, 1); len(got) != 1 || got[0] != "explain_slice" {
		t.Errorf("after a pile of slice reads, top topic = %v; want [explain_slice]", got)
	}
}

// TestAnchorSpentOnlyByFirstTopicNote: want, tone,
// abstention and unfiled-talk notes before the subject
// is named do not spend the anchor; the first topic
// note takes it, and every topic note after — the same
// label included — weighs normally.
func TestAnchorSpentOnlyByFirstTopicNote(t *testing.T) {
	l := &sessionLedger{weights: map[string]float64{}, buckets: map[string]string{}}
	l.note(ledgerRead("build_server", 0.9, "make")) // want: no anchor
	l.note(ledgerRead("feelings", 0.9, "talk"))     // tone: no anchor
	l.note(ledgerRead("", 0, ""))                   // abstention: no anchor
	l.note(ledgerRead("greeting", 0.9, "talk"))     // unfiled talk: no anchor
	l.note(ledgerRead("explain_http_server", 0.9, "find"))
	if got, want := l.weights["explain_http_server"], 0.9*topicAnchor; got != want {
		t.Errorf("first topic weight = %v; want %v (anchor unspent until now)", got, want)
	}
	l.note(ledgerRead("explain_http_server", 0.9, "find"))
	if got, want := l.weights["explain_http_server"], 0.9*topicAnchor*ledgerDecay+0.9; got < want-1e-9 || got > want+1e-9 {
		t.Errorf("second note of the anchored label = %v; want %v (normal weight)", got, want)
	}
	l.note(ledgerRead("explain_slice", 0.9, "find"))
	if got := l.weights["explain_slice"]; got != 0.9 {
		t.Errorf("later topic label weight = %v; want 0.9 (anchor spent once)", got)
	}
}

// TestTopicLineIsBareCommand: the bare line `topic` is
// answered by the ledger and nothing else — no matcher,
// no brains — through the ordinary handle path.
func TestTopicLineIsBareCommand(t *testing.T) {
	var out bytes.Buffer
	d := &demo{out: &out, reg: nil}
	// handle reloads the registry from registryPath;
	// an empty path leaves the (nil) registry alone.
	if !d.handle("topic") {
		t.Fatal("handle(topic) = false; want true")
	}
	if !strings.Contains(out.String(), "nothing yet") {
		t.Errorf("handle(topic) printed %q", out.String())
	}
}

// TestLedgerNoteChangesNoAnswer: chat lines answered
// with the ledger noting them print exactly what they
// printed before the ledger existed — the note is
// bookkeeping only. The same demo answers the same
// line twice (the ledger now holding the first read);
// both answers must be byte-identical.
func TestLedgerNoteChangesNoAnswer(t *testing.T) {
	d, out := brainsDemo(t, nil)
	d.chatGists = map[string]string{"explain_widget": "A widget is a small useful thing."}
	line := "what is a widget"
	read, have := d.readIntent(line)
	if !have || read.label != "explain_widget" {
		t.Fatalf("read of %q = %+v, %v", line, read, have)
	}
	if !d.chatRoute(line, nil, read) {
		t.Fatal("chatRoute did not take the line")
	}
	first := out.String()
	out.Reset()
	if !d.chatRoute(line, nil, read) {
		t.Fatal("chatRoute did not take the line the second time")
	}
	if out.String() != first {
		t.Errorf("answer changed after the ledger noted the first read:\nfirst:  %q\nsecond: %q", first, out.String())
	}
	if d.ledger == nil || d.ledger.weights["explain_widget"] == 0 {
		t.Error("the ledger did not note the chat-routed read")
	}
}
