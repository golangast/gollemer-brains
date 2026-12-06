package seq2seq

import (
	"fmt"
	"math"

	"github.com/golangast/gollemer-brains/nn"
	"github.com/golangast/gollemer-brains/tensor"
)

// headCE computes mean softmax CE of a linear head over rows of x
// ([B*hidden]) against labels, returning the loss and dLogits
// ([B*out], scaled by 1/B) for headBackward.
func (m *LayersModel) headCE(head *nn.Linear, x []float32, labels []int, B int) (float32, []float32) {
	hidden := m.Config.HiddenDim
	out := len(head.Biases.Data)
	dLogits := make([]float32, B*out)
	var sum float64
	for b := 0; b < B; b++ {
		row := x[b*hidden : (b+1)*hidden]
		logits := linearRow(head, row)
		mx := float32(math.Inf(-1))
		for _, v := range logits {
			if v > mx {
				mx = v
			}
		}
		var denom float64
		probs := make([]float32, out)
		for o := 0; o < out; o++ {
			probs[o] = float32(math.Exp(float64(logits[o] - mx)))
			denom += float64(probs[o])
		}
		for o := 0; o < out; o++ {
			probs[o] /= float32(denom)
		}
		y := labels[b]
		p := probs[y]
		if p < 1e-9 {
			p = 1e-9
		}
		sum += -math.Log(float64(p))
		for o := 0; o < out; o++ {
			g := probs[o]
			if o == y {
				g--
			}
			dLogits[b*out+o] = g / float32(B)
		}
	}
	return float32(sum / float64(B)), dLogits
}

// headBackward runs a head's own Backward on a fresh clone of x and
// adds the resulting input grad into dX ([B*hidden]).
func (m *LayersModel) headBackward(head *nn.Linear, x []float32, dLogits []float32, B int, dX []float32) error {
	hidden := m.Config.HiddenDim
	out := len(head.Biases.Data)
	cloneData := make([]float32, B*hidden)
	copy(cloneData, x)
	clone := tensor.NewTensor([]int{B, hidden}, cloneData, true)
	if _, err := head.Forward(clone); err != nil {
		return fmt.Errorf("layers head backward forward: %w", err)
	}
	dT := tensor.NewTensor([]int{B, out}, dLogits, false)
	if err := head.Backward(dT); err != nil {
		return fmt.Errorf("layers head backward: %w", err)
	}
	if clone.Grad == nil {
		return fmt.Errorf("layers: head input grad missing")
	}
	for i := range dX {
		dX[i] += clone.Grad.Data[i]
	}
	return nil
}

// linearRow evaluates a Linear head on one row by values:
// out[o] = sum_i x[i]*W[i*out+o] + Bias[o] (Weights are [in, out]).
func linearRow(head *nn.Linear, x []float32) []float32 {
	out := len(head.Biases.Data)
	res := make([]float32, out)
	copy(res, head.Biases.Data)
	for i, xv := range x {
		if xv == 0 {
			continue
		}
		off := i * out
		for o := 0; o < out; o++ {
			res[o] += xv * head.Weights.Data[off+o]
		}
	}
	return res
}
