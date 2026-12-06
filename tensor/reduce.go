package tensor

import (
	"fmt"
	"math"
)

// Sum returns the sum of all elements in a tensor along a given axis.
func (t *Tensor) Sum(axis int) (*Tensor, error) {
	t.ToCPU()
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	newShape := make([]int, 0, len(t.Shape)-1)
	for i, dim := range t.Shape {
		if i != axis {
			newShape = append(newShape, dim)
		}
	}

	newSize := 1
	for _, dim := range newShape {
		newSize *= dim
	}
	newData := make([]float32, newSize)

	// Treat the shape as [prefix, axis, suffix] and walk it
	// directly: O(N), no coordinate math.
	prefix := 1
	for i := 0; i < axis; i++ {
		prefix *= t.Shape[i]
	}
	axisDim := t.Shape[axis]
	suffix := 1
	for i := axis + 1; i < len(t.Shape); i++ {
		suffix *= t.Shape[i]
	}

	for p := 0; p < prefix; p++ {
		pOffset := p * axisDim * suffix
		pResultOffset := p * suffix
		for a := 0; a < axisDim; a++ {
			aOffset := a * suffix
			for s := 0; s < suffix; s++ {
				newData[pResultOffset+s] += t.Data[pOffset+aOffset+s]
			}
		}
	}

	resultTensor := NewTensor(newShape, newData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &SumOperation{t, axis}
	}
	return resultTensor, nil
}

// SumOperation is Sum's node in the computation graph.
type SumOperation struct {
	Input *Tensor
	Axis  int
}

func (op *SumOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SumOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}

	// Sum's gradient broadcasts the incoming gradient back
	// along the summed axis: every input position reads the
	// gradient at its coordinates with the axis dropped.
	inputStrides := calculateStrides(op.Input.Shape)
	gradStrides := calculateStrides(grad.Shape)

	for i := 0; i < len(op.Input.Data); i++ {
		inputCoords := getCoords(i, op.Input.Shape, inputStrides)

		gradCoords := make([]int, 0, len(grad.Shape))
		for dim := 0; dim < len(op.Input.Shape); dim++ {
			if dim != op.Axis {
				gradCoords = append(gradCoords, inputCoords[dim])
			}
		}

		gradIndex := 0
		if len(gradCoords) > 0 {
			for j, coord := range gradCoords {
				gradIndex += coord * gradStrides[j]
			}
		}

		op.Input.Grad.Data[i] += grad.Data[gradIndex]
	}

	return nil
}

// Mean returns the mean of all elements in a tensor along a given axis.
func (t *Tensor) Mean(axis int) (*Tensor, error) {
	t.ToCPU()
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	summed, err := t.Sum(axis)
	if err != nil {
		return nil, fmt.Errorf("failed to sum tensor for mean calculation: %w", err)
	}

	dimSize := float32(t.Shape[axis])
	mean, err := summed.DivScalar(dimSize)
	if err != nil {
		return nil, fmt.Errorf("failed to divide tensor for mean calculation: %w", err)
	}

	return mean, nil
}

// Argmax returns the indices of the maximum values along an axis.
func (t *Tensor) Argmax(axis int) (*Tensor, error) {
	if axis < 0 {
		axis = len(t.Shape) + axis
	}
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	newShape := make([]int, 0, len(t.Shape)-1)
	for i, dim := range t.Shape {
		if i != axis {
			newShape = append(newShape, dim)
		}
	}
	if len(newShape) == 0 {
		newShape = []int{1}
	}

	newSize := 1
	for _, dim := range newShape {
		newSize *= dim
	}
	newData := make([]float32, newSize)

	strides := calculateStrides(t.Shape)
	newStrides := calculateStrides(newShape)

	for i := 0; i < newSize; i++ {
		newCoords := getCoords(i, newShape, newStrides)

		maxVal := float32(-math.MaxFloat32)
		maxIndex := 0

		for k := 0; k < t.Shape[axis]; k++ {
			oldCoords := make([]int, len(t.Shape))
			// copy newCoords to oldCoords, inserting k at the axis
			newCoordIdx := 0
			for oldCoordIdx := 0; oldCoordIdx < len(t.Shape); oldCoordIdx++ {
				if oldCoordIdx == axis {
					oldCoords[oldCoordIdx] = k
				} else {
					if newCoordIdx < len(newCoords) {
						oldCoords[oldCoordIdx] = newCoords[newCoordIdx]
						newCoordIdx++
					}
				}
			}

			flatIndex := 0
			for d, c := range oldCoords {
				flatIndex += c * strides[d]
			}

			if t.Data[flatIndex] > maxVal {
				maxVal = t.Data[flatIndex]
				maxIndex = k
			}
		}
		newData[i] = float32(maxIndex)
	}

	return NewTensor(newShape, newData, false), nil
}
