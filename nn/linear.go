package nn

import (
	"errors"
	"fmt"
	"math"
	"math/rand"

	. "github.com/golangast/gollemer-brains/tensor"
)

// A weightIterator walks the positions of a flat weight array
// as a 2D matrix, row by row; GetIndex gives the flat index of
// the current position.
type weightIterator struct {
	inputDim  int
	outputDim int
	row       int
	col       int
}

func (wi *weightIterator) Next() bool {
	wi.col++
	if wi.col >= wi.outputDim {
		wi.col = 0
		wi.row++
	}
	return wi.row < wi.inputDim
}

func (wi *weightIterator) GetIndex() int {
	return wi.row*wi.outputDim + wi.col
}

func newWeightIterator(inputDim, outputDim int) *weightIterator {
	return &weightIterator{inputDim: inputDim, outputDim: outputDim, row: 0, col: -1}
}

// A Linear is a fully connected layer: out = input·Weights +
// Biases.
type Linear struct {
	Weights *Tensor
	Biases  *Tensor

	// Saved by Forward for Backward.
	input *Tensor
}

// NewLinear creates a Linear layer with He-initialized weights
// and zero biases.
func NewLinear(inputDim, outputDim int) (*Linear, error) {
	stdDev := float32(math.Sqrt(2.0 / float64(inputDim)))
	weightsData := make([]float32, inputDim*outputDim)
	wi := newWeightIterator(inputDim, outputDim)
	for wi.Next() {
		idx := wi.GetIndex()
		weightsData[idx] = float32(rand.NormFloat64()) * stdDev
	}

	weights := NewTensor([]int{inputDim, outputDim}, weightsData, true)
	weights.RequiresGrad = true

	biasesData := make([]float32, outputDim)
	biases := NewTensor([]int{outputDim}, biasesData, true)
	biases.RequiresGrad = true

	return &Linear{Weights: weights, Biases: biases}, nil
}

// UpdateWeightsUnrolled replaces every weight with
// updateFn(index, weight). The unroll argument is accepted for
// the caller's convenience and not used.
func (l *Linear) UpdateWeightsUnrolled(updateFn func(idx int, val float32) float32, unroll int) {
	wi := newWeightIterator(l.Weights.Shape[0], l.Weights.Shape[1])
	for wi.Next() {
		idx := wi.GetIndex()
		l.Weights.Data[idx] = updateFn(idx, l.Weights.Data[idx])
	}
}

// Parameters returns all learnable parameters of the layer.
func (l *Linear) Parameters() []*Tensor {
	params := []*Tensor{l.Weights}
	if l.Biases != nil {
		params = append(params, l.Biases)
	}
	return params
}

// Input returns the input tensor of the Linear operation.
func (l *Linear) Input() *Tensor {
	return l.input
}

// ClearState clears the intermediate states to free memory.
func (l *Linear) ClearState() {
	if l.input != nil {
		l.input.Release()
	}
	l.input = nil
}

// ToGPU moves the layer's parameters to the GPU.
func (l *Linear) ToGPU() {
	if l.Weights != nil {
		l.Weights.ToGPU()
	}
	if l.Biases != nil {
		l.Biases.ToGPU()
	}
}

// Forward computes input·Weights + Biases for a 2D input
// [batch, inputDim] or a 3D input [batch, seqLength, inputDim].
// A 3D input is flattened to 2D for the multiply and reshaped
// back; the reshapes do not copy.
func (l *Linear) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("Linear.Forward expects 1 input, got %d", len(inputs))
	}
	input := inputs[0]
	if input == nil {
		return nil, fmt.Errorf("Linear.Forward received a nil input tensor")
	}
	// Save for Backward.
	l.input = input

	var output *Tensor
	var err error

	switch len(input.Shape) {
	case 2:
		output, err = input.MatMul(l.Weights)
		if err != nil {
			return nil, fmt.Errorf("linear layer 2D matrix multiplication failed: %w", err)
		}

	case 3:
		batchSize := input.Shape[0]
		seqLength := input.Shape[1]
		inputDim := input.Shape[2]
		outputDim := l.Weights.Shape[1]

		reshapedInput, err := input.Reshape([]int{batchSize * seqLength, inputDim})
		if err != nil {
			return nil, fmt.Errorf("linear layer 3D reshape failed: %w", err)
		}

		output2D, err := reshapedInput.MatMul(l.Weights)
		if err != nil {
			return nil, fmt.Errorf("linear layer 3D matrix multiplication failed: %w", err)
		}

		output, err = output2D.Reshape([]int{batchSize, seqLength, outputDim})
		if err != nil {
			return nil, fmt.Errorf("linear layer 3D output reshape failed: %w", err)
		}

	default:
		return nil, fmt.Errorf("linear layer only supports 2D or 3D input, got %d dimensions", len(input.Shape))
	}

	if l.Biases != nil {
		output, err = output.AddWithBroadcast(l.Biases)
		if err != nil {
			return nil, fmt.Errorf("linear layer bias addition failed: %w", err)
		}
	}

	output.RequiresGrad = input.RequiresGrad || l.Weights.RequiresGrad || (l.Biases != nil && l.Biases.RequiresGrad)
	if output.RequiresGrad {
		output.Creator = l
	}

	return output, nil
}

// Backward accumulates the gradients of Weights, Biases and
// the input from grad, the gradient w.r.t. Forward's output.
// The multiplies call MatMulRaw directly: Tensor.MatMul
// silently returns zeros on large matrices.
func (l *Linear) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}
	if l.input == nil {
		return errors.New("linear layer backward called before forward (input is nil)")
	}

	if l.Weights.RequiresGrad && l.Weights.Grad == nil {
		l.Weights.Grad = NewTensor(l.Weights.Shape, make([]float32, len(l.Weights.Data)), false)
	}
	if l.Biases != nil && l.Biases.RequiresGrad {
		if l.Biases.Grad == nil {
			l.Biases.Grad = NewTensor(l.Biases.Shape, make([]float32, len(l.Biases.Data)), false)
		}
	}

	// Gradient w.r.t. Weights: dW = inputᵀ·grad.
	var inputTranspose *Tensor
	var err error

	switch len(l.input.Shape) {
	case 2:
		inputTranspose, err = l.input.Transpose(0, 1)
		if err != nil {
			return fmt.Errorf("linear layer backward: failed to transpose input (2D): %w", err)
		}
		if l.Weights.RequiresGrad {
			m2 := inputTranspose.Shape[0]
			k2 := inputTranspose.Shape[1]
			n2 := grad.Shape[1]
			dWeightsData2D := make([]float32, m2*n2)

			MatMulRaw(inputTranspose.Data, grad.Data, dWeightsData2D, m2, n2, k2)
			AddAccumulate(l.Weights.Grad.Data, dWeightsData2D)
		}

	case 3:
		// Flatten the 3D input and gradient to 2D, as in Forward.
		batchSize := l.input.Shape[0]
		seqLength := l.input.Shape[1]
		inputDim := l.input.Shape[2]
		outputDim := l.Weights.Shape[1]

		reshapedInput, err := l.input.Reshape([]int{batchSize * seqLength, inputDim})
		if err != nil {
			return err
		}
		if len(grad.Data) < batchSize*seqLength*outputDim {
			return fmt.Errorf("linear layer backward (3D): grad data length %d is too small for shape [%d, %d]", len(grad.Data), batchSize*seqLength, outputDim)
		}
		reshapedGrad, err := grad.Reshape([]int{batchSize * seqLength, outputDim})
		if err != nil {
			return err
		}

		inputTranspose, err = reshapedInput.Transpose(0, 1)
		if err != nil {
			return fmt.Errorf("linear layer backward: failed to transpose reshaped input (3D): %w", err)
		}

		if l.Weights.RequiresGrad {
			m := inputTranspose.Shape[0] // inputDim
			k := inputTranspose.Shape[1] // batch*seqLen
			n := reshapedGrad.Shape[1]   // outputDim
			dWeightsData := make([]float32, m*n)

			MatMulRaw(inputTranspose.Data, reshapedGrad.Data, dWeightsData, m, n, k)

			// Clip this layer's weight gradient to a norm of 50:
			// the 3D path runs over whole sequences, where an
			// unclipped gradient can explode.
			var dwNorm float32
			for _, v := range dWeightsData {
				dwNorm += v * v
			}
			dwNorm = float32(math.Sqrt(float64(dwNorm)))
			const maxGradNorm = float32(50.0)
			if dwNorm > maxGradNorm {
				scale := maxGradNorm / dwNorm
				for i := range dWeightsData {
					dWeightsData[i] *= scale
				}
			}

			safeAccumulate(l.Weights.Grad.Data, dWeightsData)
		}

	default:
		return fmt.Errorf("linear layer backward only supports 2D or 3D input, got %d dimensions", len(l.input.Shape))
	}

	// Gradient w.r.t. Biases: sum grad over every row.
	if l.Biases != nil && l.Biases.RequiresGrad {
		grad.ToCPU()
		outputDim := l.Biases.Shape[0]
		for i := 0; i < len(grad.Data); i += outputDim {
			end := i + outputDim
			if end > len(grad.Data) {
				end = len(grad.Data)
			}
			if i < end {
				chunk := grad.Data[i:end]
				for j, v := range chunk {
					if j < len(l.Biases.Grad.Data) {
						l.Biases.Grad.Data[j] += v
					}
				}
			}
		}
	}

	// Gradient w.r.t. the input: dInput = grad·Weightsᵀ.
	if l.input.RequiresGrad {
		if l.input.Grad == nil {
			l.input.Grad = NewTensor(l.input.Shape, make([]float32, len(l.input.Data)), false)
		}

		weightsTranspose, err := l.Weights.Transpose(0, 1)
		if err != nil {
			if inputTranspose != nil {
				inputTranspose.Release()
			}
			return fmt.Errorf("linear layer backward: failed to transpose weights: %w", err)
		}

		var dInput *Tensor
		switch len(grad.Shape) {
		case 2:
			rows2 := grad.Shape[0]
			cols2 := grad.Shape[1]
			inDim2 := weightsTranspose.Shape[1]
			dInputData2 := make([]float32, rows2*inDim2)
			MatMulRaw(grad.Data, weightsTranspose.Data, dInputData2, rows2, inDim2, cols2)
			dInput = NewTensor([]int{rows2, inDim2}, dInputData2, false)
		case 3:
			batchSize := grad.Shape[0]
			seqLength := grad.Shape[1]
			outputDim := grad.Shape[2]
			inputDim := l.Weights.Shape[0]

			if len(grad.Data) < batchSize*seqLength*outputDim {
				weightsTranspose.Release()
				if inputTranspose != nil {
					inputTranspose.Release()
				}
				return fmt.Errorf("linear layer backward (3D res): grad data length %d is too small for shape [%d, %d]", len(grad.Data), batchSize*seqLength, outputDim)
			}
			reshapedGrad, err := grad.Reshape([]int{batchSize * seqLength, outputDim})
			if err != nil {
				weightsTranspose.Release()
				if inputTranspose != nil {
					inputTranspose.Release()
				}
				return err
			}

			bSL := reshapedGrad.Shape[0]      // batch*seqLen
			oDim := reshapedGrad.Shape[1]     // outputDim
			iDim := weightsTranspose.Shape[1] // inputDim
			dInput2DData := make([]float32, bSL*iDim)
			MatMulRaw(reshapedGrad.Data, weightsTranspose.Data, dInput2DData, bSL, iDim, oDim)
			dInput2D := NewTensor([]int{bSL, iDim}, dInput2DData, false)
			dInput, err = dInput2D.Reshape([]int{batchSize, seqLength, inputDim})
			if err != nil {
				weightsTranspose.Release()
				if inputTranspose != nil {
					inputTranspose.Release()
				}
				dInput2D.Release()
				return err
			}
			dInput2D.Release()
			reshapedGrad.Release()

		default:
			weightsTranspose.Release()
			if inputTranspose != nil {
				inputTranspose.Release()
			}
			return fmt.Errorf("linear layer backward only supports 2D or 3D gradient, got %d dimensions", len(grad.Shape))
		}

		safeAccumulate(l.input.Grad.Data, dInput.Data)
		dInput.Release()
		weightsTranspose.Release()
	}

	if inputTranspose != nil {
		inputTranspose.Release()
	}

	return nil
}

// Inputs returns the input tensors of the Linear operation.
func (l *Linear) Inputs() []*Tensor {
	if l.input != nil {
		return []*Tensor{l.input}
	}
	return []*Tensor{}
}

// SetMode sets the linear layer to training or inference
// mode. A Linear has no mode-specific behaviour; the method
// exists so the layer satisfies the same interface as the
// attention layers above.
func (l *Linear) SetMode(training bool) {
}
