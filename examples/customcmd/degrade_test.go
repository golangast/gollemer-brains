package main

import (
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/cmdmatch"
)

// The gist-provenance tests (round 12). The gist table
// here uses the real modal gists of the meanings the
// round-11 record names, so the cases are the measured
// failure shapes, not inventions.

const findGist = "You are asking where a file lives. I cannot search the disk myself, but find answers it — find . -name followed by the file name looks from here down."
const travelAck = "A flight to new york — that's asking me to book travel. I follow you."

func shedDemo(t *testing.T) *demo {
	t.Helper()
	d, _ := brainsDemo(t, nil)
	d.chatGists = map[string]string{
		"find_file_location": findGist,
		"book_travel":        travelAck,
		"summarize_text":     "You want a summary of this chapter. I understand — that's a summary request.",
	}
	return d
}

// TestGistShed: the three provenance cases — own gist
// stands, another meaning's gist sheds (under a read or
// under an abstention), no gist match stands.
func TestGistShed(t *testing.T) {
	d := shedDemo(t)

	// A reply serving the read's OWN gist is the
	// fallback working: it stands.
	if label, shed := d.gistShed(intentRead{label: "find_file_location"}, findGist); shed {
		t.Errorf("own gist shed as %s; want it to stand", label)
	}
	// The round-11 driving line: a find gist spoken
	// under a hobby_talk read sheds, naming the gist's
	// owner.
	if label, shed := d.gistShed(intentRead{label: "hobby_talk"}, findGist); !shed || label != "find_file_location" {
		t.Errorf("find gist under hobby_talk: shed=%v label=%q; want shed as find_file_location", shed, label)
	}
	// The same gist under an abstention sheds too: a
	// fallback with no read behind it is stale by
	// definition.
	if label, shed := d.gistShed(intentRead{}, findGist); !shed || label != "find_file_location" {
		t.Errorf("find gist under abstention: shed=%v label=%q; want shed as find_file_location", shed, label)
	}
	// A woven ack — the line's own words carrying the
	// gist's verb phrase — still carries the gist's
	// tokens, and sheds.
	woven := "a beach place — that's asking me to book travel. i hear you."
	if label, shed := d.gistShed(intentRead{label: "food_talk"}, woven); !shed || label != "book_travel" {
		t.Errorf("woven travel ack: shed=%v label=%q; want shed as book_travel", shed, label)
	}
	// Genuine generation that serves no gist stands,
	// even under an abstention.
	if label, shed := d.gistShed(intentRead{}, "yes, i like coding a lot. it is one of my favorite topics."); shed {
		t.Errorf("plain generation shed as %s; want it to stand", label)
	}
	// The calibrated blind spot, pinned so it is a
	// decision and not a surprise: a PARAPHRASE of a
	// meaning ("trim a text down" for a gist that says
	// "summary request") shares too few tokens with the
	// modal gist to catch, and stands.
	if label, shed := d.gistShed(intentRead{}, "shorter — that's asking me to trim a text down. i hear you."); shed {
		t.Errorf("paraphrase shed as %s; the modal-gist check is calibrated to miss it", label)
	}
}

// TestDegradedReplyShedsToSilence: end to end through
// the chat route — a talk line whose generated reply
// serves another meaning's gist prints nothing at all
// (the visible failure for talk), and the inspect trace
// names the shed and the gist's owner.
func TestDegradedReplyShedsToSilence(t *testing.T) {
	d, out := brainsDemo(t, nil)
	d.chatGists = map[string]string{"find_file_location": findGist}
	d.chatAnswer = func(line string) (string, error) { return findGist, nil }
	d.inspect = true
	d.handle("hello there friend")
	got := out.String()
	if strings.Contains(got, "chat brain:") {
		t.Errorf("the stale fallback was spoken:\n%s", got)
	}
	if strings.Contains(got, "want to teach me") {
		t.Errorf("a talk line was shed to a teach offer; want silence:\n%s", got)
	}
	if !strings.Contains(got, "degraded: reply matched the find_file_location gist; the line reads greeting") {
		t.Errorf("inspect trace does not name the shed:\n%s", got)
	}
}

// TestDegradedReplyWantLineTeaches: on a want-shaped
// line the read does NOT take for talk (a neighbouring
// script gives it want mass), the shed does not settle
// the line in the chat route — it goes back to the
// caller, whose teach offer is the visible failure for
// wants. A line the read takes for talk, want mass or
// not, sheds to silence instead: the read, not the
// neighbourhood, says what the line is.
func TestDegradedReplyWantLineTeaches(t *testing.T) {
	d := shedDemo(t)
	d.inspect = true // tracef collects only under inspect
	d.chatAnswer = func(line string) (string, error) { return findGist, nil }
	ranked := []cmdmatch.Scored{{Mass: 0.5}}
	if handled := d.chatRoute("the photos from the trip", ranked, intentRead{label: "explain_widget", kind: "find"}); handled {
		t.Error("chatRoute settled a want-shaped shed line; want it returned to the teach path")
	}
	found := false
	for _, tr := range d.trace {
		if strings.Contains(tr, "degraded: reply matched the find_file_location gist") && strings.Contains(tr, "teach path") {
			found = true
		}
	}
	if !found {
		t.Errorf("no degraded trace naming the teach path; traces: %v", d.trace)
	}

	d2 := shedDemo(t)
	d2.chatAnswer = func(line string) (string, error) { return findGist, nil }
	if handled := d2.chatRoute("we are driving to the lake", ranked, intentRead{label: "hobby_talk", kind: "talk"}); !handled {
		t.Error("chatRoute returned a talk-read shed line to the teach path; want silence (handled)")
	}
}
