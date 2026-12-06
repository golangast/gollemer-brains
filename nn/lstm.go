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

// SetForgetGateBias sets the forget gate bias for all cells in the LSTM.
func (l *LSTM) SetForgetGateBias(val float32) {
	for _, layer := range l.Cells {
		for _, cell := range layer {
			cell.SetForgetGateBias(val)
		}
	}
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
