package tensor

import (
	"fmt"
	"math"
)

// Softmax applies the softmax function along a specified axis.
func (t *Tensor) Softmax(axis int) (*Tensor, error) {
	t.ToCPU()
	if axis < 0 {
		axis = len(t.Shape) + axis
	}
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	outputData := make([]float32, len(t.Data))
	outputTensor := NewTensor(t.Shape, outputData, t.RequiresGrad)

	if outputTensor.RequiresGrad {
		outputTensor.Creator = &SoftmaxOperation{t, outputTensor, axis}
	}

	axisDimSize := t.Shape[axis]

	// Split the index space around the axis: outer × axis × inner.
	outerSize := 1
	for i := 0; i < axis; i++ {
		outerSize *= t.Shape[i]
	}
	innerSize := 1
	for i := axis + 1; i < len(t.Shape); i++ {
		innerSize *= t.Shape[i]
	}

	for i := 0; i < outerSize; i++ {
		for j := 0; j < innerSize; j++ {
			if innerSize == 1 {
				// Fast path for last dimension (common case)
				start := i * axisDimSize
				slice := t.Data[start : start+axisDimSize]
				maxVal := MaxSlice(slice)

				outSlice := outputData[start : start+axisDimSize]
				var sumExp float64
				for k, val := range slice {
					expVal := math.Exp(float64(val - maxVal))
					outSlice[k] = float32(expVal)
					sumExp += expVal
				}

				if sumExp != 0 {
					MulScalar(outSlice, float32(1.0/sumExp), outSlice)
				}
				continue
			}

			maxVal := float32(-math.MaxFloat32)
			for k := 0; k < axisDimSize; k++ {
				idx := i*axisDimSize*innerSize + k*innerSize + j
				if t.Data[idx] > maxVal {
					maxVal = t.Data[idx]
				}
			}

			var sumExp float64
			for k := 0; k < axisDimSize; k++ {
				idx := i*axisDimSize*innerSize + k*innerSize + j
				expVal := math.Exp(float64(t.Data[idx] - maxVal)) // Subtract max for stability
				outputData[idx] = float32(expVal)
				sumExp += expVal
			}

			if sumExp != 0 {
				invSum := float32(1.0 / sumExp)
				for k := 0; k < axisDimSize; k++ {
					idx := i*axisDimSize*innerSize + k*innerSize + j
					outputData[idx] *= invSum
				}
			}
		}
	}

	return outputTensor, nil
}

// SoftmaxOperation is Softmax's node in the computation graph.
type SoftmaxOperation struct {
	Input  *Tensor
	Output *Tensor
	Axis   int
}

func (op *SoftmaxOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SoftmaxOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}

	// Written for the common case — softmax along the last
	// dimension of a 2D or 4D tensor — with a general path
	// for other axes.
	resolvedAxis := op.Axis
	if resolvedAxis < 0 {
		resolvedAxis = len(op.Input.Shape) + resolvedAxis
	}

	axisDimSize := op.Input.Shape[resolvedAxis]
	outerSize := 1
	for i := 0; i < resolvedAxis; i++ {
		outerSize *= op.Input.Shape[i]
	}
	innerSize := 1
	for i := resolvedAxis + 1; i < len(op.Input.Shape); i++ {
		innerSize *= op.Input.Shape[i]
	}

	// Last dimension: the rows are contiguous slices.
	if resolvedAxis == len(op.Input.Shape)-1 {
		for i := 0; i < outerSize; i++ {
			start := i * axisDimSize
			if start+axisDimSize > len(op.Input.Grad.Data) || start+axisDimSize > len(grad.Data) || start+axisDimSize > len(op.Output.Data) {
				continue
			}
			g := grad.Data[start : start+axisDimSize]
			y := op.Output.Data[start : start+axisDimSize]

			sum_dL_dy_y := DotProduct(g, y)

			ig := op.Input.Grad.Data[start : start+axisDimSize]
			for k := 0; k < axisDimSize; k++ {
				ig[k] += y[k] * (g[k] - sum_dL_dy_y)
			}
		}
	} else {
		// General case.
		for i := 0; i < outerSize; i++ {
			for j := 0; j < innerSize; j++ {
				var sum_dL_dy_y float32
				for k := 0; k < axisDimSize; k++ {
					idx := i*axisDimSize*innerSize + k*innerSize + j
					sum_dL_dy_y += grad.Data[idx] * op.Output.Data[idx]
				}

				for k := 0; k < axisDimSize; k++ {
					idx := i*axisDimSize*innerSize + k*innerSize + j
					if idx < len(op.Input.Grad.Data) {
						op.Input.Grad.Data[idx] += op.Output.Data[idx] * (grad.Data[idx] - sum_dL_dy_y)
					}
				}
			}
		}
	}

	return nil
}
