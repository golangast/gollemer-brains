package tensor

import "fmt"

// Reshape returns a tensor with the given shape over the
// same data; nothing is copied. It errors if the element
// count would change.
func (t *Tensor) Reshape(newShape []int) (*Tensor, error) {
	newSize := 1
	for _, dim := range newShape {
		newSize *= dim
	}

	if newSize != len(t.Data) {
		return nil, fmt.Errorf("cannot reshape tensor from %v to %v: total number of elements mismatch (%d vs %d)", t.Shape, newShape, len(t.Data), newSize)
	}

	resultTensor := &Tensor{
		Data:          t.Data, // shared with t, not copied
		Shape:         newShape,
		RequiresGrad:  t.RequiresGrad,
		Device:        t.Device,
		gpuData:       t.gpuData,
		gpuSync:       t.gpuSync,
		needsSyncHost: t.needsSyncHost,
	}
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &ReshapeOperation{t, t.Shape}
	}
	return resultTensor, nil
}

// ReshapeOperation is Reshape's node in the computation graph.
type ReshapeOperation struct {
	Input    *Tensor
	OldShape []int
}

func (op *ReshapeOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *ReshapeOperation) Backward(grad *Tensor) error {
	if op.Input.RequiresGrad {
		if op.Input.Grad == nil {
			op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
		}
		if len(op.Input.Grad.Data) != len(grad.Data) {
			panic(fmt.Sprintf("ReshapeOperation Backward: Input.Grad len %d != grad len %d", len(op.Input.Grad.Data), len(grad.Data)))
		}
		for i, v := range grad.Data {
			op.Input.Grad.Data[i] += v
		}
	}
	return nil
}

// Squeeze removes a dimension of size 1 from the shape of a tensor.
func (t *Tensor) Squeeze(axis int) (*Tensor, error) {
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	if t.Shape[axis] != 1 {
		// Return a copy of the original tensor if the dimension to squeeze is not 1
		return t.Clone(), nil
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

	return t.Reshape(newShape)
}

// Expand broadcasts the current tensor to a larger shape by repeating data.
func (t *Tensor) Expand(shape []int) *Tensor {
	if t == nil {
		return nil
	}
	totalSize := 1
	for _, s := range shape {
		totalSize *= s
	}
	newData := make([]float32, totalSize)
	for i := 0; i < totalSize; i++ {
		newData[i] = t.Data[i%len(t.Data)]
	}
	return NewTensor(shape, newData, false)
}
