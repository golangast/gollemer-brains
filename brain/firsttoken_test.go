package brain

import (
	"math"
	"testing"

	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tensor"
)

func TestFirstTokenCoeffs(t *testing.T) {
	// w=1: alpha 1, beta 0 (plain mean).
	a, b := firstTokenCoeffs(100, 10, 1)
	if a != 1 || b != 0 {
		t.Fatalf("w=1 coeffs = %v,%v want 1,0", a, b)
	}
	// count=100 rows=10 w=5: denom=140 alpha=100/140 beta=40/140.
	a, b = firstTokenCoeffs(100, 10, 5)
	if math.Abs(a-100.0/140) > 1e-12 || math.Abs(b-40.0/140) > 1e-12 {
		t.Fatalf("w=5 coeffs = %v,%v", a, b)
	}
	// Weighted loss: (100*2 + 4*10*6)/140 = 440/140.
	got := weightedFirstTokenLoss(2, 6, 100, 10, 5)
	if math.Abs(float64(got)-440.0/140) > 1e-6 {
		t.Fatalf("weighted loss = %v want %v", got, 440.0/140)
	}
}

func TestFirstTokenBatchAndCount(t *testing.T) {
	b := seq2seq.LayersBatch{
		PadID:       0,
		TargetIDs:   [][]int{{1, 7, 8, 2}, {1, 9, 2, 0}},
		TargetSurfs: [][]string{{"bos", "job", "x", "eos"}, {"bos", "job2", "eos", ""}},
	}
	if n := batchTokenCount(b); n != 5 {
		t.Fatalf("count = %d want 5", n)
	}
	aux := firstTokenBatch(b)
	for i, row := range aux.TargetIDs {
		if len(row) != 3 || row[2] != 0 {
			t.Fatalf("aux row %d = %v", i, row)
		}
	}
	if aux.TargetIDs[0][1] != 7 || aux.TargetIDs[1][1] != 9 {
		t.Fatalf("aux first tokens = %v", aux.TargetIDs)
	}
	if n := batchTokenCount(aux); n != 2 {
		t.Fatalf("aux count = %d want 2 (one per row)", n)
	}
}

func TestGradRecombine(t *testing.T) {
	p := tensor.NewTensor([]int{2}, []float32{0, 0}, true)
	p.Grad = tensor.NewTensor([]int{2}, []float32{2, 4}, false)
	params := []*tensor.Tensor{p}
	var snap gradSnapshot
	snap.take(params)
	// Aux pass accumulates: grad becomes full+aux.
	p.Grad.Data[0] += 10
	p.Grad.Data[1] += 20
	alpha, beta := firstTokenCoeffs(100, 10, 5)
	snap.recombine(params, alpha, beta)
	want0 := alpha*2 + beta*10
	want1 := alpha*4 + beta*20
	if math.Abs(float64(p.Grad.Data[0])-want0) > 1e-6 || math.Abs(float64(p.Grad.Data[1])-want1) > 1e-6 {
		t.Fatalf("recombined = %v want [%v %v]", p.Grad.Data, want0, want1)
	}
}
