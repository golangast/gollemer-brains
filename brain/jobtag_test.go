package brain

import (
	"math/rand"
	"strings"
	"testing"
)

func TestStripJobTag(t *testing.T) {
	cases := map[string]string{
		"filetask delete draft.md":                "delete draft.md",
		"slotstask copy from adam to bo":          "copy from adam to bo",
		"pointtask what is a map nextline thanks": "what is a map nextline thanks",
		"gisttask what is a map nextline thanks":  "what is a map nextline thanks",
		"nexttask what is a map":                  "what is a map",
		"sametask what is a map otherconv thanks": "what is a map otherconv thanks",
		"chattask how are you today":              "how are you today",
		"delete draft.md":                         "delete draft.md",
		"filetask":                                "",
		"filetaskish delete draft.md":             "filetaskish delete draft.md",
	}
	for in, want := range cases {
		if got := StripJobTag(in); got != want {
			t.Errorf("StripJobTag(%q) = %q, want %q", in, got, want)
		}
	}
}

// Augmentation must never mangle a leading job tag: the tag is
// how the merged model knows its job.
func TestMutateKeepsJobTag(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	lines := []string{
		"filetask delete the file named cooking.md",
		"slotstask can you copy the archive from adam to winter",
		"pointtask what does the main function do nextline i would love some music nextline my mood is mellow",
		"gisttask what does the main function do nextline thanks",
		"nexttask what does the main function do nextline thanks",
		"sametask what does the main function do otherconv how does main receive arguments",
		"chattask what do you think of cooking and long walks",
	}
	for _, line := range lines {
		tag := strings.SplitN(line, " ", 2)[0]
		for i := 0; i < 2000; i++ {
			out := MutateInput(line, rng)
			if !strings.HasPrefix(out, tag+" ") {
				t.Fatalf("mutation mangled tag: %q -> %q", line, out)
			}
		}
	}
}

// The pointtask separator is a declared token: mutation
// must never mangle, drop, or swap it.
func TestMutateKeepsSeparator(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	line := "pointtask what does the main function do in go nextline how does main receive arguments nextline thanks for spelling it out"
	for i := 0; i < 2000; i++ {
		out := MutateInput(line, rng)
		if n := strings.Count(out, " "+LineSeparator+" "); n != 2 {
			t.Fatalf("mutation touched separator (%d left): %q", n, out)
		}
	}
}

// The sametask conversation separator is a declared token:
// mutation must never mangle, drop, or swap it, and every
// conversation tag is recognized for the augment exemption.
func TestMutateKeepsConvSeparator(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	line := "sametask what does the main function do in go otherconv how does main receive arguments in go"
	for i := 0; i < 2000; i++ {
		out := MutateInput(line, rng)
		if n := strings.Count(out, " "+ConvSeparator+" "); n != 1 {
			t.Fatalf("mutation touched conv separator (%d left): %q", n, out)
		}
	}
	for _, tag := range ConversationTags {
		if !HasConversationTag(tag + " some words") {
			t.Errorf("HasConversationTag missed %q", tag)
		}
	}
	if HasConversationTag("filetask delete draft.md") {
		t.Error("filetask is not a conversation tag")
	}
}

// Corpus 13 conversation rows carry no job tag: the plain
// userturn packing (and topic/gist + packing, and otherconv)
// is what marks them for the augment exemption, while single
// chat/file/slots lines still augment.
func TestIsConversationInputPlainPacking(t *testing.T) {
	conversation := []string{
		"userturn how are you userturn i feel tired",
		"topic userturn what is a map userturn thanks",
		"gist userturn what is a map userturn thanks",
		"userturn what is a map otherconv userturn thanks",
		"pointtask what is a map nextline thanks", // legacy
		"nexttask userturn one line userturn two line",
	}
	for _, line := range conversation {
		if !IsConversationInput(line) {
			t.Errorf("IsConversationInput(%q) = false", line)
		}
	}
	single := []string{
		"how are you",
		"delete the file named cooking.md",
		"can you copy the archive from adam to winter",
		"what is the topic of this gist",
	}
	for _, line := range single {
		if IsConversationInput(line) {
			t.Errorf("IsConversationInput(%q) = true", line)
		}
	}
	// The userturn token itself is declared: mutation must
	// never mangle it on rows that do augment.
	if !DeclaredTokens[UserTurnToken] {
		t.Error("userturn missing from DeclaredTokens")
	}
	rng := rand.New(rand.NewSource(4))
	line := "userturn what does the main function do in go userturn thanks for spelling it out"
	for i := 0; i < 2000; i++ {
		out := MutateInput(line, rng)
		if n := strings.Count(out, UserTurnToken); n != 2 {
			t.Fatalf("mutation touched userturn (%d left): %q", n, out)
		}
	}
}
