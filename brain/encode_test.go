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
	if got := makeBatches(mk(64, 12), 32, batchTokenBudget, 0); len(got) != 2 {
		t.Errorf("short rows: %d batches, want 2 (unchanged)", len(got))
	}
	got := makeBatches(mk(64, 128), 32, batchTokenBudget, 0)
	if len(got) != 22 {
		t.Errorf("128-token rows: %d batches, want 22 (3 rows each)", len(got))
	}
	for _, b := range got {
		if len(b.InputIDs)*128 > batchTokenBudget {
			t.Errorf("batch of %d x 128 exceeds budget", len(b.InputIDs))
		}
	}
	// A larger budget with a larger batch cap batches more
	// long rows per step: 64 rows of 128 at budget 1024 is
	// 8 rows per batch.
	if got := makeBatches(mk(64, 128), 64, 1024, 0); len(got) != 8 {
		t.Errorf("128-token rows at budget 1024: %d batches, want 8 (8 rows each)", len(got))
	}
}
