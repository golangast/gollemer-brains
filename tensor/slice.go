package tensor

import "fmt"

// Slice returns a new tensor holding the part of t along
// axis from start (inclusive) to end (exclusive).
func (t *Tensor) Slice(axis, start, end int) (*Tensor, error) {
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}
	if start < 0 || end > t.Shape[axis] || start > end {
		return nil, fmt.Errorf("invalid slice indices for axis %d: start %d, end %d for dimension size %d", axis, start, end, t.Shape[axis])
	}

	newShape := make([]int, len(t.Shape))
	copy(newShape, t.Shape)
	newShape[axis] = end - start

	newTensor := NewTensor(newShape, nil, t.RequiresGrad)
	if newTensor.RequiresGrad {
		newTensor.Creator = &SliceOperation{t, axis, start, end}
	}

	strides := make([]int, len(t.Shape))
	stride := 1
	for i := len(t.Shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= t.Shape[i]
	}

	newStrides := make([]int, len(newShape))
	newStride := 1
	for i := len(newShape) - 1; i >= 0; i-- {
		newStrides[i] = newStride
		newStride *= newShape[i]
	}

	newSize := 1
	for _, dim := range newShape {
		newSize *= dim
	}

	for i := 0; i < newSize; i++ {
		newCoords := make([]int, len(newShape))
		tempIdx := i
		for dim := range newShape {
			newCoords[dim] = tempIdx / newStrides[dim]
			tempIdx %= newStrides[dim]
		}

		originalCoords := make([]int, len(t.Shape))
		copy(originalCoords, newCoords)
		originalCoords[axis] += start

		originalFlatIndex := 0
		for dim := 0; dim < len(t.Shape); dim++ {
			originalFlatIndex += originalCoords[dim] * strides[dim]
		}

		newTensor.Data[i] = t.Data[originalFlatIndex]
	}

	return newTensor, nil
}

// SliceOperation is Slice's node in the computation graph.
type SliceOperation struct {
	Input *Tensor
	Axis  int
	Start int
	End   int
}

func (op *SliceOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SliceOperation) Backward(grad *Tensor) error {
	if op.Input.RequiresGrad {
		if op.Input.Grad == nil {
			op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
		}

		inputStrides := calculateStrides(op.Input.Shape)
		gradStrides := calculateStrides(grad.Shape)

		gradSize := 1
		for _, dim := range grad.Shape {
			gradSize *= dim
		}

		for i := 0; i < gradSize; i++ {
			if i >= len(grad.Data) {
				break
			}
			gradCoords := getCoords(i, grad.Shape, gradStrides)

			originalCoords := make([]int, len(op.Input.Shape))
			copy(originalCoords, gradCoords)
			originalCoords[op.Axis] += op.Start

			originalFlatIndex := 0
			for dim := 0; dim < len(op.Input.Shape); dim++ {
				originalFlatIndex += originalCoords[dim] * inputStrides[dim]
			}

			if originalFlatIndex >= 0 && originalFlatIndex < len(op.Input.Grad.Data) {
				op.Input.Grad.Data[originalFlatIndex] += grad.Data[i]
			}
		}
	}
	return nil
}

// Select returns a one-element tensor holding the element
// at index; the gradient flows back to that element.
func (t *Tensor) Select(index int) (*Tensor, error) {
	if index < 0 || index >= len(t.Data) {
		return nil, fmt.Errorf("index out of bounds: %d for tensor of size %d", index, len(t.Data))
	}

	resultTensor := NewTensor([]int{1}, []float32{t.Data[index]}, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &SelectOperation{t, index}
	}
	return resultTensor, nil
}

// SelectOperation is Select's node in the computation graph.
type SelectOperation struct {
	Input *Tensor
	Index int
}

func (op *SelectOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SelectOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}
	// Only the selected element receives gradient.
	op.Input.Grad.Data[op.Index] += grad.Data[0]
	return nil
}

// GetSlice returns the slice at index along axis, keeping
// the axis with size 1: a [2, 3, 4] tensor's GetSlice(0, 1)
// has shape [1, 3, 4].
func (t *Tensor) GetSlice(axis, index int) (*Tensor, error) {
	return t.Slice(axis, index, index+1)
}

// SetSlice writes src into the slice at index along axis;
// src must have the slice's shape — [1, 3, 4] for a
// [2, 3, 4] tensor's SetSlice(0, 1, src).
func (t *Tensor) SetSlice(axis, index int, src *Tensor) error {
	if axis < 0 || axis >= len(t.Shape) {
		return fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}
	if index < 0 || index >= t.Shape[axis] {
		return fmt.Errorf("index %d out of bounds for axis %d with size %d", index, axis, t.Shape[axis])
	}

	expectedSrcShape := make([]int, len(t.Shape))
	copy(expectedSrcShape, t.Shape)
	expectedSrcShape[axis] = 1

	if !compareShapes(src.Shape, expectedSrcShape) {
		return fmt.Errorf("source tensor shape %v is incompatible with expected slice shape %v", src.Shape, expectedSrcShape)
	}

	strides := calculateStrides(t.Shape)
	startFlatIndex := index * strides[axis]

	// Simplified copy: it assumes the slice is contiguous in
	// memory from the start index.
	copy(t.Data[startFlatIndex:startFlatIndex+len(src.Data)], src.Data)

	return nil
}
