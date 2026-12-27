package main

import (
	"reflect"
	"testing"
)

// A plain first line needs no "chat" prefix to reach the
// social job, and later plain lines reach the tying job
// over the session. The tags stay inside the program.
func TestPlainTurnPicksJobBySessionShape(t *testing.T) {
	session, input := plainTurn(nil, "how are you")
	if want := "chattask how are you"; input != want {
		t.Fatalf("first line input = %q, want %q", input, want)
	}
	if want := []string{"how are you"}; !reflect.DeepEqual(session, want) {
		t.Fatalf("session = %q, want %q", session, want)
	}

	session, input = plainTurn(session, "i keep reading about origami")
	want := "nexttask userturn how are you " +
		"userturn i keep reading about origami"
	if input != want {
		t.Fatalf("second line input = %q, want %q", input, want)
	}

	// Only the last three lines are packed for tying.
	session, _ = plainTurn(session, "paper cranes everywhere")
	session, input = plainTurn(session, "how do i start")
	want = "nexttask userturn i keep reading about origami " +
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
	if want := "chattask how are you"; input != want {
		t.Fatalf("input = %q, want %q", input, want)
	}
	if want := []string{"how are you"}; !reflect.DeepEqual(session, want) {
		t.Fatalf("session = %q, want %q", session, want)
	}
}
