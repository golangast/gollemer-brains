package nn

import (
	"fmt"

	. "github.com/golangast/gollemer-brains/tensor"
)

// An LSTMCell is a single LSTM cell: four gates over the
// concatenation of the input and the previous hidden state.
type LSTMCell struct {
	InputSize  int
	HiddenSize int

	// Weight matrices
	Wf, Wi, Wc, Wo *Tensor
	// Bias vectors
	Bf, Bi, Bc, Bo *Tensor

	// Stored for backward pass
	InputTensor    *Tensor
	PrevHidden     *Tensor
	PrevCell       *Tensor
	ft, it, ct, ot *Tensor
	cct            *Tensor
}

// NewLSTMCell creates an LSTMCell. Each gate is a Linear over
// input+hidden; the cell borrows the Linears' weights and
// biases and discards the wrappers.
func NewLSTMCell(inputSize, hiddenSize int) (*LSTMCell, error) {
	wf, err := NewLinear(inputSize+hiddenSize, hiddenSize)
	if err != nil {
		return nil, err
	}
	wi, err := NewLinear(inputSize+hiddenSize, hiddenSize)
	if err != nil {
		return nil, err
	}
	wc, err := NewLinear(inputSize+hiddenSize, hiddenSize)
	if err != nil {
		return nil, err
	}
	wo, err := NewLinear(inputSize+hiddenSize, hiddenSize)
	if err != nil {
		return nil, err
	}

	cell := &LSTMCell{
		InputSize:  inputSize,
		HiddenSize: hiddenSize,
		Wf:         wf.Weights,
		Wi:         wi.Weights,
		Wc:         wc.Weights,
		Wo:         wo.Weights,
		Bf:         wf.Biases,
		Bi:         wi.Biases,
		Bc:         wc.Biases,
		Bo:         wo.Biases,
	}
	cell.SetForgetGateBias(1.0)
	return cell, nil
}

// ClearState releases the tensors Forward saved for Backward.
func (c *LSTMCell) ClearState() {
	if c.InputTensor != nil {
		c.InputTensor.Release()
	}
	if c.PrevHidden != nil {
		c.PrevHidden.Release()
	}
	if c.PrevCell != nil {
		c.PrevCell.Release()
	}
	if c.ft != nil {
		c.ft.Release()
	}
	if c.it != nil {
		c.it.Release()
	}
	if c.ct != nil {
		c.ct.Release()
	}
	if c.ot != nil {
		c.ot.Release()
	}
	if c.cct != nil {
		c.cct.Release()
	}

	c.InputTensor = nil
	c.PrevHidden = nil
	c.PrevCell = nil
	c.ft = nil
	c.it = nil
	c.ct = nil
	c.ot = nil
	c.cct = nil
}

// Parameters returns all learnable parameters of the LSTMCell.
func (c *LSTMCell) Parameters() []*Tensor {
	return []*Tensor{c.Wf, c.Wi, c.Wc, c.Wo, c.Bf, c.Bi, c.Bc, c.Bo}
}

// ToGPU moves the layer's parameters to the GPU.
func (c *LSTMCell) ToGPU() {
	if c.Wf != nil {
		c.Wf.ToGPU()
	}
	if c.Wi != nil {
		c.Wi.ToGPU()
	}
	if c.Wc != nil {
		c.Wc.ToGPU()
	}
	if c.Wo != nil {
		c.Wo.ToGPU()
	}
	if c.Bf != nil {
		c.Bf.ToGPU()
	}
	if c.Bi != nil {
		c.Bi.ToGPU()
	}
	if c.Bc != nil {
		c.Bc.ToGPU()
	}
	if c.Bo != nil {
		c.Bo.ToGPU()
	}
}

// SetForgetGateBias sets the bias for the forget gate.
func (c *LSTMCell) SetForgetGateBias(val float32) {
	if c.Bf != nil {
		for i := range c.Bf.Data {
			c.Bf.Data[i] = val
		}
	}
}

// Forward runs one step: given the input, the previous hidden
// state and the previous cell state, it returns the new hidden
// and cell states.
//
// Each gate's weight matrix stacks an input part over a hidden
// part, W = [W_in; W_hid]. The two parts are sliced out and
// multiplied separately — ft = sigmoid(input·Wf_in +
// prevHidden·Wf_hid + Bf) — instead of concatenating the
// inputs first.
func (c *LSTMCell) Forward(inputs ...*Tensor) (*Tensor, *Tensor, error) {
	if len(inputs) != 3 {
		return nil, nil, fmt.Errorf("LSTMCell.Forward expects 3 inputs (input, prevHidden, prevCell), got %d", len(inputs))
	}
	if inputs[0] == nil || inputs[1] == nil || inputs[2] == nil {
		return nil, nil, fmt.Errorf("LSTMCell.Forward received nil input tensor(s)")
	}
	input, prevHidden, prevCell := inputs[0], inputs[1], inputs[2]

	// Save for Backward.
	c.InputTensor = input
	c.PrevHidden = prevHidden
	c.PrevCell = prevCell

	inputSize := c.InputSize

	wf_in, err := c.Wf.Slice(0, 0, inputSize)
	if err != nil {
		return nil, nil, err
	}
	wf_hid, err := c.Wf.Slice(0, inputSize, c.Wf.Shape[0])
	if err != nil {
		return nil, nil, err
	}

	wi_in, err := c.Wi.Slice(0, 0, inputSize)
	if err != nil {
		return nil, nil, err
	}
	wi_hid, err := c.Wi.Slice(0, inputSize, c.Wi.Shape[0])
	if err != nil {
		return nil, nil, err
	}

	wc_in, err := c.Wc.Slice(0, 0, inputSize)
	if err != nil {
		return nil, nil, err
	}
	wc_hid, err := c.Wc.Slice(0, inputSize, c.Wc.Shape[0])
	if err != nil {
		return nil, nil, err
	}

	wo_in, err := c.Wo.Slice(0, 0, inputSize)
	if err != nil {
		return nil, nil, err
	}
	wo_hid, err := c.Wo.Slice(0, inputSize, c.Wo.Shape[0])
	if err != nil {
		wf_in.Release()
		wf_hid.Release()
		wi_in.Release()
		wi_hid.Release()
		wc_in.Release()
		wc_hid.Release()
		wo_in.Release()
		return nil, nil, err
	}

	// The slices are views on the weights; release them all on
	// the way out, whichever path is taken.
	cleanupSlices := func() {
		wf_in.Release()
		wf_hid.Release()
		wi_in.Release()
		wi_hid.Release()
		wc_in.Release()
		wc_hid.Release()
		wo_in.Release()
		wo_hid.Release()
	}
	defer cleanupSlices()

	// Forget gate
	f_in, err := input.MatMul(wf_in)
	if err != nil {
		return nil, nil, err
	}
	f_hid, err := prevHidden.MatMul(wf_hid)
	if err != nil {
		return nil, nil, err
	}
	ft, err := f_in.Add(f_hid)
	if err != nil {
		return nil, nil, err
	}
	ft, err = ft.AddWithBroadcast(c.Bf)
	if err != nil {
		return nil, nil, err
	}
	ft, err = ft.Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	c.ft = ft
	f_in.Release()
	f_hid.Release()

	// Input gate
	i_in, err := input.MatMul(wi_in)
	if err != nil {
		return nil, nil, err
	}
	i_hid, err := prevHidden.MatMul(wi_hid)
	if err != nil {
		return nil, nil, err
	}
	it, err := i_in.Add(i_hid)
	if err != nil {
		return nil, nil, err
	}
	it, err = it.AddWithBroadcast(c.Bi)
	if err != nil {
		return nil, nil, err
	}
	it, err = it.Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	c.it = it
	i_in.Release()
	i_hid.Release()

	// Candidate cell state
	cc_in, err := input.MatMul(wc_in)
	if err != nil {
		return nil, nil, err
	}
	cc_hid, err := prevHidden.MatMul(wc_hid)
	if err != nil {
		return nil, nil, err
	}
	cct, err := cc_in.Add(cc_hid)
	if err != nil {
		return nil, nil, err
	}
	cct, err = cct.AddWithBroadcast(c.Bc)
	if err != nil {
		return nil, nil, err
	}
	cct, err = cct.Tanh()
	if err != nil {
		return nil, nil, err
	}
	c.cct = cct
	cc_in.Release()
	cc_hid.Release()

	// Output gate
	o_in, err := input.MatMul(wo_in)
	if err != nil {
		return nil, nil, err
	}
	o_hid, err := prevHidden.MatMul(wo_hid)
	if err != nil {
		return nil, nil, err
	}
	ot, err := o_in.Add(o_hid)
	if err != nil {
		return nil, nil, err
	}
	ot, err = ot.AddWithBroadcast(c.Bo)
	if err != nil {
		return nil, nil, err
	}
	ot, err = ot.Sigmoid()
	if err != nil {
		return nil, nil, err
	}
	c.ot = ot

	// Cell state
	// ct = ft * prev_c + it * cct
	term1, err := ft.Mul(prevCell)
	if err != nil {
		return nil, nil, err
	}
	term2, err := it.Mul(cct)
	if err != nil {
		return nil, nil, err
	}
	ct, err := term1.Add(term2)
	if err != nil {
		return nil, nil, err
	}
	c.ct = ct

	// Hidden state
	// ht = ot * tanh(ct)
	ct_tanh, err := ct.Tanh()
	if err != nil {
		return nil, nil, fmt.Errorf("LSTMCell.Forward: Tanh operation failed: %w", err)
	}
	ht, err := ot.Mul(ct_tanh)
	if err != nil {
		return nil, nil, fmt.Errorf("LSTMCell.Forward: Mul operation failed for hidden state: %w", err)
	}

	return ht, ct, nil
}

// Backward performs the backward pass for the LSTMCell.
func (c *LSTMCell) Backward(gradHt, gradCt *Tensor) error {
	// gradHt is dL/dht, gradCt is dL/dct from next timestep

	// 1. dL/dot and dL/d(tanh(ct))
	// ht = ot * tanh(ct)
	ct_tanh, err := c.ct.Tanh()
	if err != nil {
		return err
	}
	gradOt, err := gradHt.Mul(ct_tanh)
	if err != nil {
		return err
	}
	grad_ct_tanh, err := gradHt.Mul(c.ot)
	if err != nil {
		return err
	}

	// 2. dL/dct (total)
	// tanh'(x) = 1 - tanh(x)^2
	grad_ct_from_ht, err := grad_ct_tanh.OneMinusSquareTanh(c.ct)
	if err != nil {
		return err
	}
	gradCt, err = gradCt.Add(grad_ct_from_ht)
	if err != nil {
		return err
	}

	// 3. dL/d(prev_c), dL/dft, dL/dit, dL/dcct
	// ct = ft * prev_c + it * cct
	gradPrevCell, err := gradCt.Mul(c.ft)
	if err != nil {
		return err
	}
	gradFt, err := gradCt.Mul(c.PrevCell)
	if err != nil {
		return err
	}
	gradIt, err := gradCt.Mul(c.cct)
	if err != nil {
		return err
	}
	gradCct, err := gradCt.Mul(c.it)
	if err != nil {
		return err
	}

	// 4. Backprop through activations for gates
	// sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
	gradOt_linear, err := gradOt.SigmoidBackward(c.ot)
	if err != nil {
		return err
	}
	gradFt_linear, err := gradFt.SigmoidBackward(c.ft)
	if err != nil {
		return err
	}
	gradIt_linear, err := gradIt.SigmoidBackward(c.it)
	if err != nil {
		return err
	}
	// tanh'(x) = 1 - tanh(x)^2
	gradCct_linear, err := gradCct.OneMinusSquareTanh(c.cct)
	if err != nil {
		return err
	}

	// 5. Gradients for weights and biases
	combined, err := Concat([]*Tensor{c.InputTensor, c.PrevHidden}, 1)
	if err != nil {
		return err
	}
	combinedT, err := combined.Transpose(0, 1)
	if err != nil {
		return err
	}

	gradWf, err := combinedT.MatMul(gradFt_linear)
	if err != nil {
		return err
	}
	gradWi, err := combinedT.MatMul(gradIt_linear)
	if err != nil {
		return err
	}
	gradWc, err := combinedT.MatMul(gradCct_linear)
	if err != nil {
		return err
	}
	gradWo, err := combinedT.MatMul(gradOt_linear)
	if err != nil {
		return err
	}

	gradBf, err := gradFt_linear.Sum(0)
	if err != nil {
		return err
	}
	gradBi, err := gradIt_linear.Sum(0)
	if err != nil {
		return err
	}
	gradBc, err := gradCct_linear.Sum(0)
	if err != nil {
		return err
	}
	gradBo, err := gradOt_linear.Sum(0)
	if err != nil {
		return err
	}

	// 6. Accumulate gradients for weights and biases
	if c.Wf.RequiresGrad {
		if c.Wf.Grad == nil {
			c.Wf.Grad = NewTensor(c.Wf.Shape, make([]float32, len(c.Wf.Data)), false)
		}
		safeAccumulate(c.Wf.Grad.Data, gradWf.Data)
	}

	if c.Wi.RequiresGrad {
		if c.Wi.Grad == nil {
			c.Wi.Grad = NewTensor(c.Wi.Shape, make([]float32, len(c.Wi.Data)), false)
		}
		safeAccumulate(c.Wi.Grad.Data, gradWi.Data)
	}

	if c.Wc.RequiresGrad {
		if c.Wc.Grad == nil {
			c.Wc.Grad = NewTensor(c.Wc.Shape, make([]float32, len(c.Wc.Data)), false)
		}
		safeAccumulate(c.Wc.Grad.Data, gradWc.Data)
	}

	if c.Wo.RequiresGrad {
		if c.Wo.Grad == nil {
			c.Wo.Grad = NewTensor(c.Wo.Shape, make([]float32, len(c.Wo.Data)), false)
		}
		safeAccumulate(c.Wo.Grad.Data, gradWo.Data)
	}

	if c.Bf.RequiresGrad {
		if c.Bf.Grad == nil {
			c.Bf.Grad = NewTensor(c.Bf.Shape, make([]float32, len(c.Bf.Data)), false)
		}
		safeAccumulate(c.Bf.Grad.Data, gradBf.Data)
	}

	if c.Bi.RequiresGrad {
		if c.Bi.Grad == nil {
			c.Bi.Grad = NewTensor(c.Bi.Shape, make([]float32, len(c.Bi.Data)), false)
		}
		safeAccumulate(c.Bi.Grad.Data, gradBi.Data)
	}

	if c.Bc.RequiresGrad {
		if c.Bc.Grad == nil {
			c.Bc.Grad = NewTensor(c.Bc.Shape, make([]float32, len(c.Bc.Data)), false)
		}
		safeAccumulate(c.Bc.Grad.Data, gradBc.Data)
	}

	if c.Bo.RequiresGrad {
		if c.Bo.Grad == nil {
			c.Bo.Grad = NewTensor(c.Bo.Shape, make([]float32, len(c.Bo.Data)), false)
		}
		safeAccumulate(c.Bo.Grad.Data, gradBo.Data)
	}

	// 7. Gradients for combined input
	transposedWf, err := c.Wf.Transpose(0, 1)
	if err != nil {
		return err
	}
	gradCombined_f, err := gradFt_linear.MatMul(transposedWf)
	if err != nil {
		return err
	}
	transposedWi, err := c.Wi.Transpose(0, 1)
	if err != nil {
		return err
	}
	gradCombined_i, err := gradIt_linear.MatMul(transposedWi)
	if err != nil {
		return err
	}
	transposedWc, err := c.Wc.Transpose(0, 1)
	if err != nil {
		return err
	}
	gradCombined_c, err := gradCct_linear.MatMul(transposedWc)
	if err != nil {
		return err
	}
	transposedWo, err := c.Wo.Transpose(0, 1)
	if err != nil {
		return err
	}
	gradCombined_o, err := gradOt_linear.MatMul(transposedWo)
	if err != nil {
		return err
	}
	transposedWf.Release()
	transposedWi.Release()
	transposedWc.Release()
	transposedWo.Release()

	gradCombined, err := gradCombined_f.Add(gradCombined_i)
	if err != nil {
		return err
	}
	gradCombined, err = gradCombined.Add(gradCombined_c)
	if err != nil {
		return err
	}
	gradCombined, err = gradCombined.Add(gradCombined_o)
	if err != nil {
		return err
	}
	gradCombined_f.Release()
	gradCombined_i.Release()
	gradCombined_c.Release()
	gradCombined_o.Release()

	// 8. Split gradCombined into gradInput and gradPrevHidden
	gradInput, err := gradCombined.Slice(1, 0, c.InputSize)
	if err != nil {
		return err
	}
	gradPrevHidden, err := gradCombined.Slice(1, c.InputSize, c.InputSize+c.HiddenSize)
	if err != nil {
		return err
	}
	gradCombined.Release()

	// 9. Accumulate gradients for inputs
	if c.InputTensor.RequiresGrad {
		if c.InputTensor.Grad == nil {
			c.InputTensor.Grad = NewTensor(c.InputTensor.Shape, make([]float32, len(c.InputTensor.Data)), false)
		}
		c.InputTensor.Grad, err = c.InputTensor.Grad.Add(gradInput)
		if err != nil {
			return err
		}
	}
	if c.PrevHidden.RequiresGrad {
		if c.PrevHidden.Grad == nil {
			c.PrevHidden.Grad = NewTensor(c.PrevHidden.Shape, make([]float32, len(c.PrevHidden.Data)), false)
		}
		c.PrevHidden.Grad, err = c.PrevHidden.Grad.Add(gradPrevHidden)
		if err != nil {
			return err
		}
	}
	if c.PrevCell.RequiresGrad {
		if c.PrevCell.Grad == nil {
			c.PrevCell.Grad = NewTensor(c.PrevCell.Shape, make([]float32, len(c.PrevCell.Data)), false)
		}
		c.PrevCell.Grad, err = c.PrevCell.Grad.Add(gradPrevCell)
		if err != nil {
			return err
		}
	}

	return nil
}
