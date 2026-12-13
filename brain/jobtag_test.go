package brain

import (
	"math/rand"
	"strings"
	"testing"
)

func TestStripJobTag(t *testing.T) {
	cases := map[string]string{
		"filetask delete draft.md":       "delete draft.md",
		"slotstask copy from adam to bo": "copy from adam to bo",
		"delete draft.md":                "delete draft.md",
		"filetask":                       "",
		"filetaskish delete draft.md":    "filetaskish delete draft.md",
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
