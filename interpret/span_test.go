package interpret

import (
	"reflect"
	"testing"

	"github.com/golangast/gollemer-brains/cmdmatch"
)

// The file seat (round 8): a file value announced with
// "named" / "called" / "titled" seats the word AFTER the
// announcement, never the announcement word itself —
// against a declaration whose description carries the
// "named" shape, "create a file named jim.go" bound
// file=named before the fix, because the region after the
// "a file" anchor opened with the seat word and the file
// cleaning took the region's first word whole.

func TestSpanBindFileSeatWords(t *testing.T) {
	decl := cmdmatch.Declaration{
		Name:        "run",
		Command:     "./create.sh",
		Description: "create a file named jim.go add text to the first line",
		Slots:       []string{"file"},
	}
	cases := map[string]map[string]string{
		"create a file named jim.go":                              {"file": "jim.go"},
		"create a file named bob.go":                              {"file": "bob.go"},
		"create a file named zeta.txt add text to the first line": {"file": "zeta.txt"},
		"create a file named jim.go add text to the first line":   {"file": "jim.go"},
		"create a file called bob.go add text to the first line":  {"file": "bob.go"},
		"create a file titled bob.go add text to the first line":  {"file": "bob.go"},
	}
	for line, want := range cases {
		if got := SpanBind(decl, line); !reflect.DeepEqual(got, want) {
			t.Errorf("SpanBind(%q) = %v, want %v", line, got, want)
		}
	}
}
