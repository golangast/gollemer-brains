package brain

import (
	"fmt"
	"testing"

	"github.com/golangast/gollemer-model/data"
)

// splitFrac mirrors data.Split's shuffle: at 0.8 the
// partition is identical to the default split, a higher
// fraction's training set is a superset of it, and 1.0
// holds nothing out.
func TestSplitFrac(t *testing.T) {
	pairs := make([]data.Pair, 100)
	for i := range pairs {
		pairs[i] = data.Pair{Input: fmt.Sprintf("in %d", i), Output: fmt.Sprintf("out %d", i)}
	}

	wantTrain, wantHeld := data.Split(pairs)
	gotTrain, gotHeld := splitFrac(pairs, 0.8)
	if len(gotTrain) != len(wantTrain) || len(gotHeld) != len(wantHeld) {
		t.Fatalf("splitFrac 0.8 counts %d/%d, data.Split %d/%d",
			len(gotTrain), len(gotHeld), len(wantTrain), len(wantHeld))
	}
	for i := range wantTrain {
		if gotTrain[i] != wantTrain[i] {
			t.Fatalf("splitFrac 0.8 train[%d] = %v, data.Split %v", i, gotTrain[i], wantTrain[i])
		}
	}
	for i := range wantHeld {
		if gotHeld[i] != wantHeld[i] {
			t.Fatalf("splitFrac 0.8 held[%d] = %v, data.Split %v", i, gotHeld[i], wantHeld[i])
		}
	}

	train95, held95 := splitFrac(pairs, 0.95)
	if len(train95) != 95 || len(held95) != 5 {
		t.Fatalf("splitFrac 0.95 counts %d/%d, want 95/5", len(train95), len(held95))
	}
	for i := range wantTrain {
		if train95[i] != wantTrain[i] {
			t.Fatalf("splitFrac 0.95 train[%d] = %v, want superset prefix %v", i, train95[i], wantTrain[i])
		}
	}

	trainAll, heldNone := splitFrac(pairs, 1.0)
	if len(trainAll) != 100 || len(heldNone) != 0 {
		t.Fatalf("splitFrac 1.0 counts %d/%d, want 100/0", len(trainAll), len(heldNone))
	}
}
