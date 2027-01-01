package brain

import (
	"math"
	"testing"

	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tokenizer"
)

// Engine-level first-token weighting must reproduce the
// brains-side auxiliary-pass gradient (word-loss part; the
// aux method also scaled MoE-aux/head losses by alpha/beta,
// the engine leaves those unweighted, so gradients may differ
// by that small term — tolerance is relative, not exact).
func TestEngineFirstTokenWeightMatchesAux(t *testing.T) {
	v := typoTestVocab("how", "are", "you", "filetask", "notes.txt", "chattask", "good", "thanks")
	tok, err := tokenizer.NewTokenizer(v)
	if err != nil {
		t.Fatal(err)
	}
	base, err := seq2seq.NewSeq2Seq(v.Size(), v.Size(), 32, 64, tok, v)
	if err != nil {
		t.Fatal(err)
	}
	cfg := seq2seq.DefaultLayersConfig()
	cfg.EmbedDim, cfg.HiddenDim, cfg.CharDim = 32, 64, 32
	if err := cfg.Set("char", true); err != nil {
		t.Fatal(err)
	}
	if err := cfg.Set("copy", true); err != nil {
		t.Fatal(err)
	}
	model, err := seq2seq.NewLayersModel(base, cfg, seq2seq.LayersDerivations{})
	if err != nil {
		t.Fatal(err)
	}
	pad := v.PaddingTokenID
	id := func(w string) int { return v.GetTokenID(w) }
	b := seq2seq.LayersBatch{
		InputIDs: [][]int{
			{id("how"), id("are"), id("you"), pad},
			{id("how"), id("are"), pad, pad},
		},
		InputSurfaces: [][]string{{"how", "are", "you", ""}, {"how", "are", "", ""}},
		TargetIDs: [][]int{
			{v.BosID, id("chattask"), id("good"), id("thanks"), v.EosID},
			{v.BosID, id("filetask"), id("notes.txt"), v.EosID, pad},
		},
		TargetSurfs: [][]string{{"", "chattask", "good", "thanks", ""}, {"", "filetask", "notes.txt", "", ""}},
		PadID:       pad,
	}
	zero := func() {
		for _, p := range model.Parameters() {
			if p.Grad != nil {
				for i := range p.Grad.Data {
					p.Grad.Data[i] = 0
				}
			}
		}
	}
	const w = 5.0
	zero()
	fullLoss, err := model.TrainBatchLayers(b)
	if err != nil {
		t.Fatal(err)
	}
	var snap gradSnapshot
	snap.take(model.Parameters())
	auxLoss, err := model.TrainBatchLayers(firstTokenBatch(b))
	if err != nil {
		t.Fatal(err)
	}
	count, rows := batchTokenCount(b), len(b.TargetIDs)
	alpha, beta := firstTokenCoeffs(count, rows, w)
	snap.recombine(model.Parameters(), alpha, beta)
	auxGrads := make([][]float32, len(model.Parameters()))
	for i, p := range model.Parameters() {
		if p.Grad != nil {
			auxGrads[i] = append([]float32(nil), p.Grad.Data...)
		}
	}
	auxWeighted := weightedFirstTokenLoss(fullLoss, auxLoss, count, rows, w)

	zero()
	engLoss, err := model.TrainBatchLayersWeighted(b, w)
	if err != nil {
		t.Fatal(err)
	}
	var maxDiff, maxRef, sumDiff2, sumRef2 float64
	worst := -1
	for i, p := range model.Parameters() {
		if p.Grad == nil || auxGrads[i] == nil {
			continue
		}
		// Last three params are ptrGen Wq/Wg/Bg: the aux
		// method left their gradients as unscaled sums
		// (pre-existing engine behavior); the engine now
		// puts them on weighted-mean scale. Excluded here,
		// numeric-checked in the engine test.
		if i >= len(model.Parameters())-3 {
			continue
		}
		for j := range p.Grad.Data {
			d := math.Abs(float64(p.Grad.Data[j] - auxGrads[i][j]))
			sumDiff2 += d * d
			sumRef2 += float64(auxGrads[i][j]) * float64(auxGrads[i][j])
			if d > maxDiff {
				maxDiff = d
				worst = i
			}
			if r := math.Abs(float64(auxGrads[i][j])); r > maxRef {
				maxRef = r
			}
		}
	}
	t.Logf("aux weighted loss %.6f engine %.6f maxGradDiff %.3g maxGrad %.3g rel %.3g",
		auxWeighted, engLoss, maxDiff, maxRef, maxDiff/maxRef)
	t.Logf("worst param %d of %d shape %v", worst, len(model.Parameters()), model.Parameters()[worst].Shape)
	if math.Abs(float64(engLoss-auxWeighted)) > 0.05 {
		t.Fatalf("loss mismatch aux %.6f engine %.6f", auxWeighted, engLoss)
	}
	rmsRel := math.Sqrt(sumDiff2 / sumRef2)
	t.Logf("rms grad rel diff %.3g", rmsRel)
	if rmsRel > 0.05 {
		t.Fatalf("gradient RMS mismatch rel %.3g", rmsRel)
	}
	// w=1 must equal plain.
	zero()
	l1, err := model.TrainBatchLayersWeighted(b, 1)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(l1-fullLoss)) > 1e-5 {
		t.Fatalf("w=1 loss %.6f plain %.6f", l1, fullLoss)
	}
}
