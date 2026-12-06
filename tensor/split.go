package tensor

import "fmt"

// Concat concatenates tensors along axis. All must have
// the same shape except along that axis.
func Concat(tensors []*Tensor, axis int) (*Tensor, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("Concat requires at least one tensor")
	}

	if axis < 0 || axis >= len(tensors[0].Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, tensors[0].Shape)
	}

	newShape := make([]int, len(tensors[0].Shape))
	copy(newShape, tensors[0].Shape)
	totalSize := 0
	concatDimSize := 0

	for i, t := range tensors {
		if i > 0 && !compareShapesExceptAxis(tensors[0].Shape, t.Shape, axis) {
			return nil, fmt.Errorf("mismatched shapes for concatenation along axis %d: %v and %v", axis, tensors[0].Shape, t.Shape)
		}
		concatDimSize += t.Shape[axis]
		totalSize += len(t.Data)
	}
	newShape[axis] = concatDimSize

	newData := make([]float32, totalSize)

	if axis == 0 {
		// Axis 0: the pieces are already contiguous.
		currentOffset := 0
		for _, t := range tensors {
			copy(newData[currentOffset:], t.Data)
			currentOffset += len(t.Data)
		}
	} else {
		// Other axes: place each element by coordinates.
		outStrides := calculateStrides(newShape)
		currentAxisOffset := 0
		for _, t := range tensors {
			tStrides := calculateStrides(t.Shape)
			for i := 0; i < len(t.Data); i++ {
				coords := getCoords(i, t.Shape, tStrides)
				outCoords := make([]int, len(newShape))
				copy(outCoords, coords)
				outCoords[axis] += currentAxisOffset

				outIdx := 0
				for dim := range newShape {
					outIdx += outCoords[dim] * outStrides[dim]
				}
				newData[outIdx] = t.Data[i]
			}
			currentAxisOffset += t.Shape[axis]
		}
	}

	resultTensor := NewTensor(newShape, newData, false)
	for _, t := range tensors {
		if t.RequiresGrad {
			resultTensor.RequiresGrad = true
			resultTensor.Creator = &ConcatOperation{InputTensors: tensors, Axis: axis}
			break
		}
	}

	return resultTensor, nil
}

// ConcatOperation is Concat's node in the computation graph.
type ConcatOperation struct {
	InputTensors []*Tensor
	Axis         int
}

func (op *ConcatOperation) Inputs() []*Tensor {
	return op.InputTensors
}

func (op *ConcatOperation) Backward(grad *Tensor) error {
	currentOffset := 0
	for _, inputTensor := range op.InputTensors {
		if inputTensor.RequiresGrad {
			sliceSize := 1
			for i, dim := range inputTensor.Shape {
				if i != op.Axis {
					sliceSize *= dim
				}
			}
			sliceSize *= inputTensor.Shape[op.Axis]

			gradSlice, err := grad.Slice(op.Axis, currentOffset, currentOffset+inputTensor.Shape[op.Axis])
			if err != nil {
				return fmt.Errorf("error slicing gradient for concat backward: %w", err)
			}

			if inputTensor.Grad == nil {
				inputTensor.Grad = NewTensor(inputTensor.Shape, make([]float32, len(inputTensor.Data)), false)
			}
			// Assumes the gradient slice is contiguous, like
			// the forward copy.
			copy(inputTensor.Grad.Data, gradSlice.Data)
		}
		currentOffset += inputTensor.Shape[op.Axis]
	}
	return nil
}

// compareShapesExceptAxis reports whether two shapes agree
// everywhere except possibly along ignoredAxis.
func compareShapesExceptAxis(s1, s2 []int, ignoredAxis int) bool {
	if len(s1) != len(s2) {
		return false
	}
	for i := range s1 {
		if i == ignoredAxis {
			continue
		}
		if s1[i] != s2[i] {
			return false
		}
	}
	return true
}

// Split splits a tensor along axis into chunks of the given
// sizes; the sizes must add up to the tensor's size along
// that axis.
func Split(t *Tensor, axis int, splitSizes []int) ([]*Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("Split: input tensor is nil")
	}
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	totalSplitSize := 0
	for _, size := range splitSizes {
		totalSplitSize += size
	}

	if totalSplitSize != t.Shape[axis] {
		return nil, fmt.Errorf("sum of split sizes (%d) does not match tensor dimension along axis %d (%d)", totalSplitSize, axis, t.Shape[axis])
	}

	var resultTensors []*Tensor
	currentStart := 0
	for _, size := range splitSizes {
		end := currentStart + size
		slicedTensor, err := t.Slice(axis, currentStart, end)
		if err != nil {
			return nil, fmt.Errorf("error slicing tensor during split: %w", err)
		}
		resultTensors = append(resultTensors, slicedTensor)
		currentStart = end
	}

	return resultTensors, nil
}

// SplitOperation is Split's node in the computation graph.
type SplitOperation struct {
	InputTensor *Tensor
	Axis        int
	SplitSizes  []int
}

func (op *SplitOperation) Inputs() []*Tensor {
	return []*Tensor{op.InputTensor}
}

func (op *SplitOperation) Backward(grad *Tensor) error {
	if !op.InputTensor.RequiresGrad {
		return nil
	}
	if op.InputTensor.Grad == nil {
		op.InputTensor.Grad = NewTensor(op.InputTensor.Shape, make([]float32, len(op.InputTensor.Data)), false)
	}

	// This backward is a simplification, not the true split
	// gradient. A true one is dL/dt = Concat of one gradient
	// per output, but the Operation interface passes a single
	// grad — so the incoming gradient, taken to be for the
	// whole original tensor, is passed through to the input.
	// Revisit if multi-output operations ever get per-output
	// gradients.

	if len(op.InputTensor.Grad.Data) != len(grad.Data) {
		return fmt.Errorf("mismatched gradient data length for split backward: %d vs %d", len(op.InputTensor.Grad.Data), len(grad.Data))
	}
	for i := range grad.Data {
		op.InputTensor.Grad.Data[i] += grad.Data[i]
	}

	return nil
}
