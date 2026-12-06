package tensor

import "fmt"

// TransposeOperation is Transpose's node in the computation graph.
type TransposeOperation struct {
	A     *Tensor
	Axis1 int
	Axis2 int
}

func (op *TransposeOperation) Inputs() []*Tensor {
	return []*Tensor{op.A}
}

func (op *TransposeOperation) Backward(grad *Tensor) error {
	// The gradient of a transpose is the transpose back.
	revGrad, err := grad.Transpose(op.Axis1, op.Axis2)
	if err != nil {
		return err
	}
	if op.A.Grad == nil {
		op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
	}
	for i, v := range revGrad.Data {
		op.A.Grad.Data[i] += v
	}
	return nil
}

// Transpose transposes a tensor by swapping two specified axes.
func (t *Tensor) Transpose(axis1, axis2 int) (*Tensor, error) {
	if axis1 < 0 || axis1 >= len(t.Shape) || axis2 < 0 || axis2 >= len(t.Shape) {
		return nil, fmt.Errorf("axes out of bounds for transpose: %d, %d for shape %v", axis1, axis2, t.Shape)
	}
	if axis1 == axis2 {
		return t, nil // No change if axes are the same
	}

	newShape := make([]int, len(t.Shape))
	copy(newShape, t.Shape)
	newShape[axis1], newShape[axis2] = newShape[axis2], newShape[axis1]

	newData := make([]float32, len(t.Data))

	// Fast path for the common case, a 2D transpose, done in
	// 32×32 blocks for the cache.
	if len(t.Shape) == 2 && ((axis1 == 0 && axis2 == 1) || (axis1 == 1 && axis2 == 0)) {
		rows := t.Shape[0]
		cols := t.Shape[1]
		const blockSize = 32
		for r := 0; r < rows; r += blockSize {
			for c := 0; c < cols; c += blockSize {
				for rb := r; rb < r+blockSize && rb < rows; rb++ {
					for cb := c; cb < c+blockSize && cb < cols; cb++ {
						newData[cb*rows+rb] = t.Data[rb*cols+cb]
					}
				}
			}
		}
		res := NewTensor(newShape, newData, t.RequiresGrad)
		if t.RequiresGrad {
			res.Creator = &TransposeOperation{t, axis1, axis2}
		}
		if t.Device == GPU {
			res.ToGPU()
		}
		return res, nil
	}

	oldStrides := make([]int, len(t.Shape))
	newStrides := make([]int, len(t.Shape))
	stride := 1
	for i := len(t.Shape) - 1; i >= 0; i-- {
		oldStrides[i] = stride
		stride *= t.Shape[i]
	}
	stride = 1
	for i := len(newShape) - 1; i >= 0; i-- {
		newStrides[i] = stride
		stride *= newShape[i]
	}

	totalElements := 1
	for _, dim := range t.Shape {
		totalElements *= dim
	}

	oldCoords := make([]int, len(t.Shape))
	newCoords := make([]int, len(t.Shape))

	for i := 0; i < totalElements; i++ {
		tempIdx := i
		for dim := 0; dim < len(t.Shape); dim++ {
			oldCoords[dim] = tempIdx / oldStrides[dim]
			tempIdx %= oldStrides[dim]
		}

		copy(newCoords, oldCoords)
		newCoords[axis1], newCoords[axis2] = newCoords[axis2], newCoords[axis1]

		newFlatIndex := 0
		for dim := range newShape {
			newFlatIndex += newCoords[dim] * newStrides[dim]
		}
		newData[newFlatIndex] = t.Data[i]
	}
	res := NewTensor(newShape, newData, t.RequiresGrad)
	if t.RequiresGrad {
		res.Creator = &TransposeOperation{t, axis1, axis2}
	}
	if t.Device == GPU {
		res.ToGPU()
	}
	return res, nil
}

// TransposeForScores rearranges a [batch, seq, heads*headSize]
// tensor to [batch, numHeads, seq, headSize], the layout
// attention scores are computed in.
func (t *Tensor) TransposeForScores(numHeads, headSize int) (*Tensor, error) {
	newShape := []int{t.Shape[0], t.Shape[1], numHeads, headSize}
	reshaped, err := t.Reshape(newShape)
	if err != nil {
		return nil, err
	}
	transposed, err := reshaped.Transpose(1, 2)
	if err != nil {
		return nil, err
	}
	return transposed, nil
}
