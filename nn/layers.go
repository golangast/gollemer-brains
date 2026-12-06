package nn

import (
	"encoding/gob"
)

func init() {
	gob.Register(&Linear{})
	gob.Register(&MultiHeadCrossAttention{})
}

// safeAccumulate adds src to dst, ensuring we don't go out of bounds.
func safeAccumulate(dst, src []float32) {
	n := len(dst)
	if len(src) < n {
		n = len(src)
	}
	for i := 0; i < n; i++ {
		dst[i] += src[i]
	}
}
