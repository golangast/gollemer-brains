package nn

import (
	"fmt"
	"log"
	"math/rand"
	"os"

	. "github.com/golangast/gollemer-brains/tensor"
)

func init() {
	log.SetOutput(os.Stderr)
	log.SetFlags(log.LstdFlags | log.Lshortfile)
}

// applyDropout applies dropout to a tensor: during training it
// zeroes a dropoutRate fraction of the values and scales the
// rest by 1/(1-dropoutRate); otherwise it returns the tensor
// unchanged.
func applyDropout(tensor *Tensor, dropoutRate float32, training bool) *Tensor {
	if !training || dropoutRate == 0.0 {
		return tensor
	}

	// Create dropout mask
	mask := NewTensor(tensor.Shape, make([]float32, len(tensor.Data)), false)
	scale := 1.0 / (1.0 - dropoutRate)

	for i := range mask.Data {
		if rand.Float32() < dropoutRate {
			mask.Data[i] = 0.0
		} else {
			mask.Data[i] = scale
		}
	}

	// Apply mask
	output := NewTensor(tensor.Shape, make([]float32, len(tensor.Data)), tensor.RequiresGrad)
	MulVectors(tensor.Data, mask.Data, output.Data)

	return output
}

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

// SetForgetGateBias sets the forget gate bias for all cells in the LSTM.
func (l *LSTM) SetForgetGateBias(val float32) {
	for _, layer := range l.Cells {
		for _, cell := range layer {
			cell.SetForgetGateBias(val)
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

// An LSTM is a stack of LSTM layers, one cell per layer,
// unrolled over time. Forward accepts a whole sequence (3D
// input) or a single step (2D input); Backward runs BPTT for
// the sequence form.
type LSTM struct {
	InputSize     int
	HiddenSize    int
	NumLayers     int
	Cells         [][]*LSTMCell
	timeStepCells [][]*LSTMCell // Stores cells for each timestep for BPTT
	DropoutRate   float32       // Dropout rate between layers (0.0 = no dropout)
	Training      bool          // Whether model is in training mode (dropout active)
}

// NewLSTM creates a new LSTM.
func NewLSTM(inputSize, hiddenSize, numLayers int) (*LSTM, error) {
	cells := make([][]*LSTMCell, numLayers)
	for i := 0; i < numLayers; i++ {
		layerInputSize := inputSize
		if i > 0 {
			layerInputSize = hiddenSize
		}
		cells[i] = make([]*LSTMCell, 1) // One cell per layer.
		cell, err := NewLSTMCell(layerInputSize, hiddenSize)
		if err != nil {
			return nil, err
		}
		cells[i][0] = cell
	}
	return &LSTM{
		InputSize:  inputSize,
		HiddenSize: hiddenSize,
		NumLayers:  numLayers,
		Cells:      cells,
	}, nil
}

// Parameters returns all learnable parameters of the LSTM.
func (l *LSTM) Parameters() []*Tensor {
	params := []*Tensor{}
	for _, layer := range l.Cells {
		for _, cell := range layer {
			params = append(params, cell.Parameters()...)
		}
	}
	return params
}

// ClearState releases every cell's saved tensors, including
// the per-timestep cells kept for BPTT.
func (l *LSTM) ClearState() {
	for _, layer := range l.Cells {
		for _, cell := range layer {
			cell.ClearState()
		}
	}
	if l.timeStepCells != nil {
		for _, layer := range l.timeStepCells {
			for _, cell := range layer {
				if cell != nil {
					cell.ClearState()
				}
			}
		}
	}
	l.timeStepCells = nil
}

// ToGPU moves all cells' parameters to the GPU.
func (l *LSTM) ToGPU() {
	for _, layer := range l.Cells {
		for _, cell := range layer {
			cell.ToGPU()
		}
	}
}

// Forward runs the LSTM over its inputs (input, initialHidden,
// initialCell) and returns the output and the final cell
// state. A 3D input is a sequence, unrolled with a fresh cell
// copy per timestep so Backward can run BPTT; a 2D input is a
// single step through the shared cells.
func (l *LSTM) Forward(inputs ...*Tensor) (*Tensor, *Tensor, error) {
	if len(inputs) != 3 {
		return nil, nil, fmt.Errorf("LSTM.Forward expects 3 inputs (input, initialHidden, initialCell), got %d", len(inputs))
	}
	input, initialHidden, initialCell := inputs[0], inputs[1], inputs[2]

	if len(input.Shape) == 3 { // Sequence input
		batchSize := input.Shape[0]
		sequenceLength := input.Shape[1]

		// One cell copy per timestep, for BPTT.
		l.timeStepCells = make([][]*LSTMCell, l.NumLayers)
		for i := range l.timeStepCells {
			l.timeStepCells[i] = make([]*LSTMCell, sequenceLength)
		}

		layerInput := input
		var lastCellState *Tensor

		for i := 0; i < l.NumLayers; i++ {
			h, c := initialHidden, initialCell
			if i >= len(l.Cells) {
				return nil, nil, fmt.Errorf("LSTM.Forward: missing layer %d in Cells (NumLayers=%d, len(Cells)=%d)", i, l.NumLayers, len(l.Cells))
			}
			if l.Cells[i] == nil || len(l.Cells[i]) == 0 || l.Cells[i][0] == nil {
				return nil, nil, fmt.Errorf("LSTM.Forward: uninitialized LSTM cell at layer %d", i)
			}
			if i > 0 {
				h = NewTensor([]int{batchSize, l.HiddenSize}, make([]float32, batchSize*l.HiddenSize), false)
				c = NewTensor([]int{batchSize, l.HiddenSize}, make([]float32, batchSize*l.HiddenSize), false)
			}

			// Pre-project the whole sequence at once: the four
			// gates' input weights are concatenated into one
			// matrix, so the input half of every gate costs a
			// single MatMul per layer instead of one per step.
			cell0 := l.Cells[i][0]
			inSize := layerInput.Shape[2]

			wf_in, _ := cell0.Wf.Slice(0, 0, inSize)
			wi_in, _ := cell0.Wi.Slice(0, 0, inSize)
			wc_in, _ := cell0.Wc.Slice(0, 0, inSize)
			wo_in, _ := cell0.Wo.Slice(0, 0, inSize)
			w_in_all, _ := Concat([]*Tensor{wf_in, wi_in, wc_in, wo_in}, 1)

			b_all, _ := Concat([]*Tensor{cell0.Bf, cell0.Bi, cell0.Bc, cell0.Bo}, 0)

			// The hidden halves are combined the same way.
			wf_hid, _ := cell0.Wf.Slice(0, inSize, cell0.Wf.Shape[0])
			wi_hid, _ := cell0.Wi.Slice(0, inSize, cell0.Wi.Shape[0])
			wc_hid, _ := cell0.Wc.Slice(0, inSize, cell0.Wc.Shape[0])
			wo_hid, _ := cell0.Wo.Slice(0, inSize, cell0.Wo.Shape[0])
			w_hid_all, _ := Concat([]*Tensor{wf_hid, wi_hid, wc_hid, wo_hid}, 1)

			reshapedInput, _ := layerInput.Reshape([]int{batchSize * sequenceLength, inSize})
			inputProjAll, err := reshapedInput.MatMul(w_in_all)
			if err != nil {
				return nil, nil, fmt.Errorf("failed to pre-project input: %w", err)
			}
			inputProjAll, _ = inputProjAll.AddWithBroadcast(b_all)

			// Transpose to [sequenceLength, batchSize, 4*hiddenSize]
			// so each step's projection is one contiguous slice.
			inputProjAll3D, _ := inputProjAll.Reshape([]int{batchSize, sequenceLength, 4 * l.HiddenSize})
			inputProjTrans, _ := inputProjAll3D.Transpose(0, 1)

			outputs := make([]*Tensor, sequenceLength)
			for t := 0; t < sequenceLength; t++ {
				// This step's pre-projection, as a zero-copy view.
				projTData := inputProjTrans.Data[t*batchSize*4*l.HiddenSize : (t+1)*batchSize*4*l.HiddenSize]
				projT := NewTensor([]int{batchSize, 4 * l.HiddenSize}, projTData, false)

				// A copy of the layer's cell for this timestep,
				// sharing its weights, so each step keeps its own
				// gate activations for BPTT.
				cellForTimeStep := *cell0
				l.timeStepCells[i][t] = &cellForTimeStep

				hidProjAll, _ := h.MatMul(w_hid_all)

				// All four gates at once: input projection + hidden
				// projection, then split.
				gatesAll, _ := projT.Add(hidProjAll)

				ft, _ := gatesAll.Slice(1, 0, l.HiddenSize)
				it, _ := gatesAll.Slice(1, l.HiddenSize, 2*l.HiddenSize)
				cct, _ := gatesAll.Slice(1, 2*l.HiddenSize, 3*l.HiddenSize)
				ot, _ := gatesAll.Slice(1, 3*l.HiddenSize, 4*l.HiddenSize)

				ft, _ = ft.Sigmoid()
				it, _ = it.Sigmoid()
				cct, _ = cct.Tanh()
				ot, _ = ot.Sigmoid()

				cellForTimeStep.ft = ft
				cellForTimeStep.it = it
				cellForTimeStep.cct = cct
				cellForTimeStep.ot = ot
				// Backward needs this step's input to compute the
				// weight gradients.
				inputSlice, _ := layerInput.Slice(1, t, t+1)
				inputT, _ := inputSlice.Reshape([]int{batchSize, inSize})
				cellForTimeStep.InputTensor = inputT
				cellForTimeStep.PrevHidden = h
				cellForTimeStep.PrevCell = c

				// ct = ft * c + it * cct
				term1, _ := ft.Mul(c)
				term2, _ := it.Mul(cct)
				c, _ = term1.Add(term2)
				cellForTimeStep.ct = c

				// ht = ot * tanh(ct)
				ct_tanh, _ := c.Tanh()
				h, _ = ot.Mul(ct_tanh)

				outputs[t] = h
			}

			lastCellState = c

			// Stack the step outputs along dimension 1:
			// [batchSize, sequenceLength, HiddenSize].
			stackedOutputData := make([]float32, batchSize*sequenceLength*l.HiddenSize)
			for t, ht := range outputs {
				for b := 0; b < batchSize; b++ {
					copy(stackedOutputData[(b*sequenceLength+t)*l.HiddenSize:(b*sequenceLength+t+1)*l.HiddenSize], ht.Data[b*l.HiddenSize:(b+1)*l.HiddenSize])
				}
			}
			stackedOutput := NewTensor([]int{batchSize, sequenceLength, l.HiddenSize}, stackedOutputData, true)

			// Backward finds the layer's full input through the
			// step inputs' Creator.
			for t := 0; t < sequenceLength; t++ {
				l.timeStepCells[i][t].InputTensor.Creator = layerInput
			}

			if i < l.NumLayers-1 {
				layerInput = applyDropout(stackedOutput, l.DropoutRate, l.Training)
			} else {
				return stackedOutput, lastCellState, nil
			}
		}
		return nil, nil, fmt.Errorf("LSTM forward loop finished without returning") // Unreachable: the last layer returns.
	} else if len(input.Shape) == 2 { // Single time step
		// No timestep cells: Backward takes the single-step path.
		l.timeStepCells = nil

		var currentHidden, currentCell *Tensor = initialHidden, initialCell
		var layerOutput *Tensor = input

		for i := 0; i < l.NumLayers; i++ {
			if i > 0 {
				layerOutput = currentHidden
				if i < l.NumLayers {
					layerOutput = applyDropout(layerOutput, l.DropoutRate, l.Training)
				}
			}

			ht, ct, err := l.Cells[i][0].Forward(layerOutput, currentHidden, currentCell)
			if err != nil {
				log.Printf("LSTMCell.Forward in LSTM.Forward failed: %+v", err)
				return nil, nil, err
			}
			currentHidden = ht
			currentCell = ct
		}
		return currentHidden, currentCell, nil
	} else {
		return nil, nil, fmt.Errorf("LSTM.Forward expects a 2D or 3D input tensor, got %d dimensions", len(input.Shape))
	}
}

// Backward propagates gradNextHidden and gradNextCell back
// through the LSTM. After a sequence Forward it runs BPTT over
// the per-timestep cells; after a single-step Forward it walks
// the layers in reverse directly.
func (l *LSTM) Backward(gradNextHidden, gradNextCell *Tensor) error {
	if len(l.timeStepCells) == 0 {
		gradH := gradNextHidden
		gradC := gradNextCell
		var err error
		for i := l.NumLayers - 1; i >= 0; i-- {
			cell := l.Cells[i][0]
			err = cell.Backward(gradH, gradC)
			if err != nil {
				return fmt.Errorf("failed to backpropagate through LSTM cell in layer %d: %w", i, err)
			}
			if i > 0 {
				if cell.InputTensor.Grad == nil || cell.PrevHidden.Grad == nil {
					return fmt.Errorf("gradient not computed for input or hidden state in layer %d", i)
				}
				gradH, err = cell.InputTensor.Grad.Add(cell.PrevHidden.Grad)
				if err != nil {
					return err
				}
				gradC = cell.PrevCell.Grad
			}
		}
		return nil
	}

	// --- Backpropagation Through Time (BPTT) ---
	gradH := gradNextHidden
	gradC := gradNextCell

	for i := l.NumLayers - 1; i >= 0; i-- {
		sequenceLength := len(l.timeStepCells[i])
		layerInputTensor := l.timeStepCells[i][0].InputTensor.Creator.(*Tensor)

		if layerInputTensor.Grad == nil {
			layerInputTensor.Grad = NewTensor(layerInputTensor.Shape, make([]float32, len(layerInputTensor.Data)), false)
		}

		// Initialize gradients from future (t+1) as 2D tensors [batchSize, hiddenSize]
		batchSize := gradH.Shape[0]
		gradHFromFuture := NewTensor([]int{batchSize, l.HiddenSize}, make([]float32, batchSize*l.HiddenSize), false)
		gradCFromFuture := NewTensor([]int{batchSize, l.HiddenSize}, make([]float32, batchSize*l.HiddenSize), false)

		for t := sequenceLength - 1; t >= 0; t-- {
			cell := l.timeStepCells[i][t]

			// Total gradient for ht = (grad from layer above) + (grad from h_{t+1})
			// Get incoming gradient for this time step
			var currentStepGradH *Tensor
			if len(gradH.Shape) == 3 {
				// Input gradH is [batchSize, sequenceLength, hiddenSize]
				shSlice, _ := gradH.Slice(1, t, t+1)
				currentStepGradH, _ = shSlice.Squeeze(1)
			} else if t == sequenceLength-1 {
				// Input gradH is [batchSize, hiddenSize], only applies to last step
				currentStepGradH = gradH
			} else {
				// No incoming gradient for this middle step (e.g. if only last step used)
				currentStepGradH = NewTensor(gradHFromFuture.Shape, make([]float32, len(gradHFromFuture.Data)), false)
			}

			totalGradH, err := currentStepGradH.Add(gradHFromFuture)
			if err != nil {
				return err
			}

			// For cell state, normally only gradNextCell (last step) is provided
			totalGradC := gradCFromFuture
			if t == sequenceLength-1 {
				totalGradC, err = gradC.Add(gradCFromFuture)
				if err != nil {
					return err
				}
			}

			err = cell.Backward(totalGradH, totalGradC)
			if err != nil {
				return fmt.Errorf("BPTT: cell.Backward at t=%d, layer=%d failed: %w", t, i, err)
			}

			// Gradients for the previous time step
			gradHFromFuture = cell.PrevHidden.Grad
			gradCFromFuture = cell.PrevCell.Grad

			totalGradH.Release()
			if totalGradC != gradCFromFuture && totalGradC != gradC {
				totalGradC.Release()
			}

			// Accumulate gradient for the input of this layer
			if cell.InputTensor.Grad != nil {
				batchSize := cell.InputTensor.Shape[0]
				inputSize := cell.InputTensor.Shape[1]
				for b := 0; b < batchSize; b++ {
					outOffset := (b*sequenceLength + t) * inputSize
					inOffset := b * inputSize
					if outOffset >= 0 && outOffset+inputSize <= len(layerInputTensor.Grad.Data) && inOffset >= 0 && inOffset+inputSize <= len(cell.InputTensor.Grad.Data) {
						safeAccumulate(layerInputTensor.Grad.Data[outOffset:outOffset+inputSize], cell.InputTensor.Grad.Data[inOffset:inOffset+inputSize])
					} else {
						// Skip invalid indices to prevent panic
					}
				}
			}
		}

		// The input gradient of this layer is the hidden
		// gradient for the layer below. Cell state does not
		// cross layers, so the layer below starts from zero.
		if gradH != layerInputTensor.Grad && gradH != gradNextHidden {
			gradH.Release()
		}
		gradH = layerInputTensor.Grad
		if gradC != gradNextCell {
			gradC.Release()
		}
		gradC = NewTensor(gradC.Shape, make([]float32, len(gradC.Data)), false)
	}
	return nil
}

// GetInputGrad returns the gradient of the sequence input
// after a BPTT backward pass, or nil if there is none.
func (l *LSTM) GetInputGrad() *Tensor {
	if len(l.timeStepCells) > 0 && len(l.timeStepCells[0]) > 0 {
		creator := l.timeStepCells[0][0].InputTensor.Creator
		if creator != nil {
			if t, ok := creator.(*Tensor); ok {
				return t.Grad
			}
		}
	}
	return nil
}

// GetCellState returns the cell state of one layer at one
// timestep of the last sequence Forward, or nil if the
// indices are out of range.
func (l *LSTM) GetCellState(layer, timestep int) *Tensor {
	if layer < 0 || layer >= l.NumLayers || l.timeStepCells == nil || timestep < 0 || timestep >= len(l.timeStepCells[0]) {
		return nil
	}
	return l.timeStepCells[layer][timestep].ct
}

// SetCellState installs hidden and cell as the previous state
// of every layer's cell, for single-step use.
func (l *LSTM) SetCellState(hidden, cell *Tensor) {
	for i := 0; i < l.NumLayers; i++ {
		l.Cells[i][0].PrevHidden = hidden
		l.Cells[i][0].PrevCell = cell
	}
}

// BackwardStep backpropagates through all layers at one
// timestep of the last sequence Forward.
func (l *LSTM) BackwardStep(gradH, gradC *Tensor, timestep int) error {
	if l.timeStepCells == nil || timestep < 0 || timestep >= len(l.timeStepCells[0]) {
		return fmt.Errorf("invalid timestep for BackwardStep")
	}

	currentGradH := gradH
	currentGradC := gradC

	for layer := l.NumLayers - 1; layer >= 0; layer-- {
		cell := l.timeStepCells[layer][timestep]
		err := cell.Backward(currentGradH, currentGradC)
		if err != nil {
			return err
		}
		currentGradH = cell.InputTensor.Grad
		currentGradC = cell.PrevCell.Grad
	}
	return nil
}

// GetPrevHiddenGrad returns the previous-hidden gradient of
// the first layer's first timestep cell, or nil.
func (l *LSTM) GetPrevHiddenGrad() *Tensor {
	if l.timeStepCells == nil || len(l.timeStepCells[0]) == 0 {
		return nil
	}
	return l.timeStepCells[0][0].PrevHidden.Grad
}

// GetPrevCellGrad returns the previous-cell gradient of the
// first layer's first timestep cell, or nil.
func (l *LSTM) GetPrevCellGrad() *Tensor {
	if l.timeStepCells == nil || len(l.timeStepCells[0]) == 0 {
		return nil
	}
	return l.timeStepCells[0][0].PrevCell.Grad
}

// GetInputGradStep returns the input gradient of the first
// layer's cell at timestep t, or nil.
func (l *LSTM) GetInputGradStep(t int) *Tensor {
	if l.timeStepCells == nil || t < 0 || t >= len(l.timeStepCells[0]) {
		return nil
	}
	return l.timeStepCells[0][t].InputTensor.Grad
}

// GetSingleStepInputGrad returns the input gradient from the bottom LSTM layer
// after a single-step (2D input) backward pass.
func (l *LSTM) GetSingleStepInputGrad() *Tensor {
	if len(l.Cells) == 0 || len(l.Cells[0]) == 0 {
		return nil
	}
	return l.Cells[0][0].InputTensor.Grad
}

// GetSingleStepPrevHiddenGrad returns the previous-hidden gradient from the
// bottom LSTM layer after a single-step backward pass.
func (l *LSTM) GetSingleStepPrevHiddenGrad() *Tensor {
	if len(l.Cells) == 0 || len(l.Cells[0]) == 0 {
		return nil
	}
	return l.Cells[0][0].PrevHidden.Grad
}

// GetSingleStepPrevCellGrad returns the previous-cell gradient from the
// bottom LSTM layer after a single-step backward pass.
func (l *LSTM) GetSingleStepPrevCellGrad() *Tensor {
	if len(l.Cells) == 0 || len(l.Cells[0]) == 0 {
		return nil
	}
	return l.Cells[0][0].PrevCell.Grad
}
