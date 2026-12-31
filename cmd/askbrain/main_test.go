package main

import (
	"reflect"
	"testing"
)

// Code never picks the job (corpus 13): a plain first line
// goes in exactly as typed, later plain lines go in packed
// with no tag, and the brain generates its job word.
func TestPlainTurnSendsNoJobTag(t *testing.T) {
	session, input := plainTurn(nil, "how are you")
	if want := "how are you"; input != want {
		t.Fatalf("first line input = %q, want %q", input, want)
	}
	if want := []string{"how are you"}; !reflect.DeepEqual(session, want) {
		t.Fatalf("session = %q, want %q", session, want)
	}

	session, input = plainTurn(session, "i keep reading about origami")
	want := "userturn how are you " +
		"userturn i keep reading about origami"
	if input != want {
		t.Fatalf("second line input = %q, want %q", input, want)
	}

	// Only the last three lines are packed.
	session, _ = plainTurn(session, "paper cranes everywhere")
	session, input = plainTurn(session, "how do i start")
	want = "userturn i keep reading about origami " +
		"userturn paper cranes everywhere " +
		"userturn how do i start"
	if input != want {
		t.Fatalf("fourth line input = %q, want %q", input, want)
	}
}

// The old "chat <line>" habit still works and records the
// bare line, so the session never carries the prefix.
func TestPlainTurnStripsLegacyChatPrefix(t *testing.T) {
	session, input := plainTurn(nil, "chat how are you")
	if want := "how are you"; input != want {
		t.Fatalf("input = %q, want %q", input, want)
	}
	if want := []string{"how are you"}; !reflect.DeepEqual(session, want) {
		t.Fatalf("session = %q, want %q", session, want)
	}
}

// topic/gist carry the word the user typed plus the packed
// session -- no job tag is supplied by code.
func TestCommandInputCarriesTypedWord(t *testing.T) {
	session := []string{"i keep reading about origami",
		"paper cranes everywhere"}
	if got, want := commandInput("topic", session),
		"topic userturn i keep reading about origami "+
			"userturn paper cranes everywhere"; got != want {
		t.Errorf("topic input = %q, want %q", got, want)
	}
	if got, want := commandInput("gist", session),
		"gist userturn i keep reading about origami "+
			"userturn paper cranes everywhere"; got != want {
		t.Errorf("gist input = %q, want %q", got, want)
	}
	if got := commandInput("topic", nil); got != "topic" {
		t.Errorf("empty-session topic input = %q", got)
	}
}

// The generated job word is stripped only when it is one
// of the seven known words at the very start of the reply.
func TestStripJobWord(t *testing.T) {
	cases := map[string]string{
		"chattask I am doing well":        "I am doing well",
		"filetask notes.md":               "notes.md",
		"slotstask adam winter":           "adam winter",
		"pointtask topic sushi want none": "topic sushi want none",
		"nexttask so sushi is the point":  "so sushi is the point",
		"I am doing well":                 "I am doing well",
		"chattaskish hello":               "chattaskish hello",
		"the chattask word stays":         "the chattask word stays",
	}
	for in, want := range cases {
		if got := stripJobWord(in); got != want {
			t.Errorf("stripJobWord(%q) = %q, want %q", in, got, want)
		}
	}
}
