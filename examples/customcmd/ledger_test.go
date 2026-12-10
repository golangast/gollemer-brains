package main

import (
	"bytes"
	"strings"
	"testing"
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
		{ledgerRead("ask_files_here", 0.9, "show"), "", false},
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
	if got := l.weights["explain_http_server"]; got != 0.9 {
		t.Fatalf("after one note, weight = %v; want 0.9", got)
	}
	// A second line on another topic decays the first
	// by one line's worth before adding its own.
	l.note(ledgerRead("explain_code", 0.8, "find"))
	if got, want := l.weights["explain_http_server"], 0.9*ledgerDecay; got != want {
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
