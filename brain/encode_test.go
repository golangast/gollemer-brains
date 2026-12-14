package brain

import "testing"

// Long rows batch fewer at a time (activation memory), short
// rows batch exactly as before.
func TestMakeBatchesTokenBudget(t *testing.T) {
	mk := func(n, length int) []encodedPair {
		var enc []encodedPair
		for i := 0; i < n; i++ {
			enc = append(enc, encodedPair{
				input:  make([]int, length),
				target: make([]int, 2),
			})
		}
		return enc
	}
	if got := makeBatches(mk(64, 12), 32, 0); len(got) != 2 {
		t.Errorf("short rows: %d batches, want 2 (unchanged)", len(got))
	}
	got := makeBatches(mk(64, 128), 32, 0)
	if len(got) != 22 {
		t.Errorf("128-token rows: %d batches, want 22 (3 rows each)", len(got))
	}
	for _, b := range got {
		if len(b.InputIDs)*128 > batchTokenBudget {
			t.Errorf("batch of %d x 128 exceeds budget", len(b.InputIDs))
		}
	}
}
