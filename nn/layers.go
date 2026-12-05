package nn

import (
	"encoding/gob"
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

func init() {
	gob.Register(&Linear{})
	gob.Register(&MultiHeadCrossAttention{})
}

// safeAccumulate adds src to dst, ensuring we don't go out of bounds.
func safeAccumulate(dst, src []float32) {
	n := len(dst)
	if len(src) < n {
		n = len(src)
	}
	for i := 0; i < n; i++ {
		dst[i] += src[i]
	}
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

// LayerNormalization is a layer normalization layer over the
// last dimension of its input. (LayerNorm in layer_norm.go is
// the same operation with a row-at-a-time backward; this one
// keeps the per-row statistics as tensors.)
type LayerNormalization struct {
	Gamma           *Tensor // Scale
	Beta            *Tensor // Shift
	Epsilon         float32 // Guards the division by the standard deviation
	mean            *Tensor
	invStdDev       *Tensor // 1 / sqrt(variance + epsilon)
	normalizedInput *Tensor // Input after normalization, before scale and shift
	inputTensor     *Tensor
	inputShape      []int // Saved by Forward for Backward
}

// NewLayerNormalization creates a LayerNormalization over rows
// of length dimModel, with gamma starting at 1 and beta at 0.
func NewLayerNormalization(dimModel int) *LayerNormalization {
	gammaData := make([]float32, dimModel)
	betaData := make([]float32, dimModel)
	for i := range gammaData {
		gammaData[i] = 1.0
		betaData[i] = 0.0
	}
	gamma := NewTensor([]int{dimModel}, gammaData, true)
	beta := NewTensor([]int{dimModel}, betaData, true)

	return &LayerNormalization{
		Gamma:   gamma,
		Beta:    beta,
		Epsilon: 1e-5,
	}
}

// Parameters returns all learnable parameters of the layer.
func (l *LayerNormalization) Parameters() []*Tensor {
	return []*Tensor{l.Gamma, l.Beta}
}

// ClearState clears intermediate tensors.
func (l *LayerNormalization) ClearState() {
	if l.inputTensor != nil {
		l.inputTensor.Release()
	}
	if l.normalizedInput != nil {
		l.normalizedInput.Release()
	}
	if l.mean != nil {
		l.mean.Release()
	}
	if l.invStdDev != nil {
		l.invStdDev.Release()
	}
	l.inputTensor = nil
	l.normalizedInput = nil
	l.mean = nil
	l.invStdDev = nil
}

// ToGPU moves the layer's parameters to the GPU.
func (l *LayerNormalization) ToGPU() {
	if l.Gamma != nil {
		l.Gamma.ToGPU()
	}
	if l.Beta != nil {
		l.Beta.ToGPU()
	}
}

func (l *LayerNormalization) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}
	if l.normalizedInput == nil || l.invStdDev == nil || l.mean == nil {
		return fmt.Errorf("LayerNormalization backward called before forward")
	}

	grad.ToCPU()
	l.inputTensor.ToCPU()
	l.normalizedInput.ToCPU()
	l.invStdDev.ToCPU()
	l.mean.ToCPU()
	l.Gamma.ToCPU()
	l.Beta.ToCPU()

	lastDimSize := l.inputShape[len(l.inputShape)-1]
	numElementsToNormalize := len(l.normalizedInput.Data) / lastDimSize

	if l.inputTensor != nil && l.inputTensor.RequiresGrad {
		if l.inputTensor.Grad == nil {
			l.inputTensor.Grad = NewTensor(l.inputTensor.Shape, make([]float32, len(l.inputTensor.Data)), false)
		} else if len(l.inputTensor.Grad.Data) != len(l.inputTensor.Data) {
			// A gradient left over from a previous batch has the
			// wrong size; replace it rather than accumulate into it.
			l.inputTensor.Grad = NewTensor(l.inputTensor.Shape, make([]float32, len(l.inputTensor.Data)), false)
		}
	}
	if l.Gamma.RequiresGrad {
		if l.Gamma.Grad == nil {
			l.Gamma.Grad = NewTensor(l.Gamma.Shape, make([]float32, len(l.Gamma.Data)), false)
		}
	}
	if l.Beta.RequiresGrad {
		if l.Beta.Grad == nil {
			l.Beta.Grad = NewTensor(l.Beta.Shape, make([]float32, len(l.Beta.Data)), false)
		}
	}

	// Gradient w.r.t. Beta: sum grad over all dims except the last.
	if l.Beta.RequiresGrad {
		for i := 0; i < len(grad.Data); i++ {
			biasIndex := i % lastDimSize
			if biasIndex < len(l.Beta.Grad.Data) {
				l.Beta.Grad.Data[biasIndex] += grad.Data[i]
			}
		}
	}

	// Gradient w.r.t. Gamma: sum grad·normalizedInput over all
	// dims except the last.
	if l.Gamma.RequiresGrad {
		if l.Gamma.Grad == nil {
			l.Gamma.Grad = NewTensor(l.Gamma.Shape, make([]float32, len(l.Gamma.Data)), false)
		}
		for i := range numElementsToNormalize {
			for j := range lastDimSize {
				flatIndex := i*lastDimSize + j
				if flatIndex < len(grad.Data) && flatIndex < len(l.normalizedInput.Data) && j < len(l.Gamma.Grad.Data) {
					l.Gamma.Grad.Data[j] += grad.Data[flatIndex] * l.normalizedInput.Data[flatIndex]
				}
			}
		}
	}

	// Gradient w.r.t. the normalized input: grad·gamma.
	dLoss_dNormalizedInputData := make([]float32, len(grad.Data))
	for i := range numElementsToNormalize {
		for j := range lastDimSize {
			flatIndex := i*lastDimSize + j
			if flatIndex < len(grad.Data) && j < len(l.Gamma.Data) {
				dLoss_dNormalizedInputData[flatIndex] = grad.Data[flatIndex] * l.Gamma.Data[j]
			}
		}
	}

	// Through the normalization itself:
	//   dL/dx = dL/dNorm·(1/std) + dL/dStd·(x-mean)/(std²·N) + dL/dMean/N
	// where N is lastDimSize, and per row
	//   dL/dStd  = sum(dL/dNorm·(x-mean)) over the last dimension
	//   dL/dMean = sum(dL/dNorm·(-1/std)) over the last dimension.
	// Non-finite intermediate gradients are zeroed rather than
	// propagated: one bad row must not poison the whole batch.
	dLoss_dStdDevData := make([]float32, numElementsToNormalize)
	dLoss_dMeanData := make([]float32, numElementsToNormalize)

	for i := range numElementsToNormalize {
		sum_dL_dNorm_x_minus_mean := float32(0.0)
		sum_dL_dNorm := float32(0.0) // Needed for dLoss/dMean calculation

		for j := range lastDimSize {
			flatIndex := i*lastDimSize + j
			if flatIndex < len(l.inputTensor.Data) && i < len(l.mean.Data) && flatIndex < len(dLoss_dNormalizedInputData) {
				x_minus_mean := l.inputTensor.Data[flatIndex] - l.mean.Data[i] // Assuming inputTensor is stored
				sum_dL_dNorm_x_minus_mean += dLoss_dNormalizedInputData[flatIndex] * x_minus_mean
				sum_dL_dNorm += dLoss_dNormalizedInputData[flatIndex]
			}
		}

		stdDev := 1.0 / l.invStdDev.Data[i]
		if math.IsNaN(float64(stdDev)) || math.IsInf(float64(stdDev), 0) {
			stdDev = 1e-5
		}
		// d(1/std)/dstd = -1/std².
		dLoss_dStdDevData[i] = sum_dL_dNorm_x_minus_mean * (-1.0 / (stdDev*stdDev + 1e-9))
		dLoss_dMeanData[i] = sum_dL_dNorm * (-l.invStdDev.Data[i])

		if math.IsNaN(float64(dLoss_dStdDevData[i])) || math.IsInf(float64(dLoss_dStdDevData[i]), 0) {
			dLoss_dStdDevData[i] = 0
		}
		if math.IsNaN(float64(dLoss_dMeanData[i])) || math.IsInf(float64(dLoss_dMeanData[i]), 0) {
			dLoss_dMeanData[i] = 0
		}
	}

	if l.inputTensor.RequiresGrad {
		if l.inputTensor.Grad == nil {
			l.inputTensor.Grad = NewTensor(l.inputTensor.Shape, make([]float32, len(l.inputTensor.Data)), false)
		}
		// One row (one token's vector) at a time; the two sums
		// are shared by every element of the row.
		for i := range numElementsToNormalize {
			sum_dL_dNorm := float32(0.0)
			sum_dL_dNorm_x_minus_mean := float32(0.0)
			for k := range lastDimSize {
				flatIndex_k := i*lastDimSize + k
				if flatIndex_k < len(dLoss_dNormalizedInputData) && flatIndex_k < len(l.inputTensor.Data) && i < len(l.mean.Data) {
					sum_dL_dNorm += dLoss_dNormalizedInputData[flatIndex_k]
					sum_dL_dNorm_x_minus_mean += dLoss_dNormalizedInputData[flatIndex_k] * (l.inputTensor.Data[flatIndex_k] - l.mean.Data[i])
				}
			}

			invStdDev_i := l.invStdDev.Data[i]

			for j := range lastDimSize {
				flatIndex := i*lastDimSize + j
				if flatIndex < len(l.inputTensor.Data) && i < len(l.mean.Data) && flatIndex < len(dLoss_dNormalizedInputData) && flatIndex < len(l.inputTensor.Grad.Data) {
					x_j_minus_mean_i := l.inputTensor.Data[flatIndex] - l.mean.Data[i]

					dL_dx_j := invStdDev_i * (dLoss_dNormalizedInputData[flatIndex] - sum_dL_dNorm/float32(lastDimSize) - x_j_minus_mean_i*invStdDev_i*invStdDev_i*sum_dL_dNorm_x_minus_mean/float32(lastDimSize))
					if math.IsNaN(float64(dL_dx_j)) || math.IsInf(float64(dL_dx_j), 0) {
					}

					l.inputTensor.Grad.Data[flatIndex] += dL_dx_j
				}
			}
		}
	}
	return nil
}

// Inputs returns the stored input tensor, or nothing.
func (l *LayerNormalization) Inputs() []*Tensor {
	if l.inputTensor != nil {
		return []*Tensor{l.inputTensor}
	}
	return []*Tensor{}
}

// Forward normalizes each row of the input over its last
// dimension, then scales by Gamma and shifts by Beta. The
// per-row mean, inverse standard deviation and normalized
// input are saved for Backward.
func (l *LayerNormalization) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("LayerNormalization.Forward expects 1 input, got %d", len(inputs))
	}
	input := inputs[0]
	input.ToCPU()
	l.Gamma.ToCPU()
	l.Beta.ToCPU()
	l.inputTensor = input
	l.inputShape = input.Shape

	for i, val := range input.Data {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			return nil, fmt.Errorf("input to LayerNormalization contains NaN or Inf at index %d", i)
		}
	}

	l.inputTensor = input
	if input == nil || input.Data == nil {
		return nil, errors.New("input tensor is nil or has no data")
	}
	if len(input.Shape) == 0 {
		return nil, errors.New("input tensor cannot be a scalar for layer normalization")
	}
	if l.Gamma == nil || l.Beta == nil {
		return nil, errors.New("layer normalization Gamma or Beta is nil")
	}
	if len(l.Gamma.Shape) != 1 || l.Gamma.Shape[0] != input.Shape[len(input.Shape)-1] ||
		len(l.Beta.Shape) != 1 || l.Beta.Shape[0] != input.Shape[len(input.Shape)-1] {
		return nil, fmt.Errorf("layer normalization Gamma/bias shape mismatch with input last dimension: %v vs %d", l.Gamma.Shape, input.Shape[len(input.Shape)-1])
	}

	l.inputShape = input.Shape

	// Mean and variance across the last dimension, one row at a time.
	lastDimSize := input.Shape[len(input.Shape)-1]
	numElementsToNormalize := len(input.Data) / lastDimSize

	meanData := make([]float32, numElementsToNormalize)
	varianceData := make([]float32, numElementsToNormalize)
	normalizedInputData := make([]float32, len(input.Data))
	meanShape := make([]int, len(input.Shape)-1)
	copy(meanShape, input.Shape[:len(input.Shape)-1])

	l.mean = NewTensor(meanShape, meanData, false)
	l.invStdDev = NewTensor(meanShape, make([]float32, numElementsToNormalize), false)
	l.normalizedInput = NewTensor(input.Shape, normalizedInputData, false)
	for i := range numElementsToNormalize {
		sum := float32(0.0)
		for j := range lastDimSize {
			sum += input.Data[i*lastDimSize+j]
		}
		l.mean.Data[i] = sum / float32(lastDimSize)

		sumSqDiff := float32(0.0)
		for j := range lastDimSize {
			diff := input.Data[i*lastDimSize+j] - l.mean.Data[i]
			sumSqDiff += diff * diff
		}
		varianceData[i] = sumSqDiff / float32(lastDimSize)

		variance := float32(math.Max(0, float64(varianceData[i]))) // Variance cannot be negative; guard the rounding.
		invStdDev := float32(1.0 / math.Sqrt(float64(variance+l.Epsilon)))
		l.invStdDev.Data[i] = invStdDev

		for j := range lastDimSize {
			l.normalizedInput.Data[i*lastDimSize+j] = (input.Data[i*lastDimSize+j] - l.mean.Data[i]) * invStdDev
		}
	}

	// Scale and shift.
	outputData := make([]float32, len(input.Data))
	for i := range numElementsToNormalize {
		for j := range lastDimSize {
			outputData[i*lastDimSize+j] = l.Gamma.Data[j]*l.normalizedInput.Data[i*lastDimSize+j] + l.Beta.Data[j]
		}
	}

	outputTensor := NewTensor(input.Shape, outputData, false)
	outputTensor.RequiresGrad = input.RequiresGrad || l.Gamma.RequiresGrad || l.Beta.RequiresGrad
	if outputTensor.RequiresGrad {
		outputTensor.Creator = l
	}

	return outputTensor, nil
}

// MultiHeadAttention is a multi-head self-attention layer:
// the input serves as query, key and value alike.
type MultiHeadAttention struct {
	NumHeads        int
	DimModel        int
	HeadDim         int // DimModel / NumHeads
	Depth           int
	attentionOutput *Tensor
	// Saved by Forward for Backward.
	inputTensor                 *Tensor // The original input
	q, k, v                     *Tensor // Q, K, V after linear projection and splitting heads
	attentionScores             *Tensor // Q @ K^T
	attentionWeights            *Tensor // Softmax(attentionScores) + Mask
	attentionOutputBeforeConcat *Tensor // attentionWeights @ V (before concatenating heads)
	QueryLinear                 *Linear
	KeyLinear                   *Linear
	ValueLinear                 *Linear
	OutputLinear                *Linear
}

// NewMultiHeadAttention creates a MultiHeadAttention with all
// four projections at dimModel×dimModel. numKVHeads is
// accepted but not used separately: keys and values get as
// many heads as queries.
func NewMultiHeadAttention(dimModel, numHeads, numKVHeads int) (*MultiHeadAttention, error) {
	if dimModel%numHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numHeads (%d)", dimModel, numHeads)
	}
	headDim := dimModel / numHeads

	queryLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create query linear layer: %w", err)
	}
	keyLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create key linear layer: %w", err)
	}
	valueLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create value linear layer: %w", err)
	}
	outputLinear, err := NewLinear(dimModel, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create output linear layer: %w", err)
	}

	return &MultiHeadAttention{
		NumHeads:     numHeads,
		DimModel:     dimModel,
		HeadDim:      headDim,
		Depth:        headDim,
		QueryLinear:  queryLinear,
		KeyLinear:    keyLinear,
		ValueLinear:  valueLinear,
		OutputLinear: outputLinear,
	}, nil
}

// Parameters returns all learnable parameters of the layer.
func (mha *MultiHeadAttention) Parameters() []*Tensor {
	params := mha.QueryLinear.Parameters()
	params = append(params, mha.KeyLinear.Parameters()...)
	params = append(params, mha.ValueLinear.Parameters()...)
	params = append(params, mha.OutputLinear.Parameters()...)
	return params
}

// ToGPU moves the layer's parameters to the GPU.
func (mha *MultiHeadAttention) ToGPU() {
	if mha.QueryLinear != nil {
		mha.QueryLinear.ToGPU()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ToGPU()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ToGPU()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ToGPU()
	}
}

// ClearState clears the intermediate states to free memory.
func (mha *MultiHeadAttention) ClearState() {
	if mha.attentionOutput != nil {
		mha.attentionOutput.Release()
	}
	if mha.inputTensor != nil {
		mha.inputTensor.Release()
	}
	if mha.q != nil {
		mha.q.Release()
	}
	if mha.k != nil {
		mha.k.Release()
	}
	if mha.v != nil {
		mha.v.Release()
	}
	if mha.attentionScores != nil {
		mha.attentionScores.Release()
	}
	if mha.attentionWeights != nil {
		mha.attentionWeights.Release()
	}
	if mha.attentionOutputBeforeConcat != nil {
		mha.attentionOutputBeforeConcat.Release()
	}

	mha.attentionOutput = nil
	mha.inputTensor = nil
	mha.q = nil
	mha.k = nil
	mha.v = nil
	mha.attentionScores = nil
	mha.attentionWeights = nil
	mha.attentionOutputBeforeConcat = nil

	if mha.QueryLinear != nil {
		mha.QueryLinear.ClearState()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ClearState()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ClearState()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ClearState()
	}
}

// Backward propagates grad — the gradient w.r.t. the layer's
// output, after the final linear — back through the output
// projection, the value multiply, the softmax, the score
// scaling and the Q·Kᵀ multiply, in that order.
func (mha *MultiHeadAttention) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if mha.attentionOutput == nil {
		return errors.New("mha.attentionOutput is nil in backward pass")
	}
	if mha.attentionOutput.Grad == nil {
		mha.attentionOutput.Grad = NewTensor(grad.Shape, make([]float32, len(grad.Data)), false)
	}
	safeAccumulate(mha.attentionOutput.Grad.Data, grad.Data)

	if mha.OutputLinear != nil {
		err := mha.OutputLinear.Backward(mha.attentionOutput.Grad)
		if err != nil {
			return err
		}
	}

	batchSize := mha.attentionOutput.Grad.Shape[0]
	seqLength := mha.attentionOutput.Grad.Shape[1]
	dimModel := mha.attentionOutput.Grad.Shape[2]
	numHeads := mha.NumHeads
	depth := mha.Depth

	// 1. Gradient w.r.t. the output projection's input:
	//    grad·Weightsᵀ, reshaped [b, s, dim] -> [b, s, heads, depth]
	//    -> [b, heads, s, depth].
	weightsT, wtErr := mha.OutputLinear.Weights.Transpose(0, 1)
	if wtErr != nil {
		return fmt.Errorf("MHA backward: transpose output weights failed: %w", wtErr)
	}
	batchSeq := batchSize * seqLength
	gradFlat := NewTensor([]int{batchSeq, dimModel}, mha.attentionOutput.Grad.Data, false)
	gradContextFlat, matErr := gradFlat.MatMul(weightsT)
	if matErr != nil {
		return fmt.Errorf("MHA backward: grad @ OutputWeights^T failed: %w", matErr)
	}
	gradContext3D := NewTensor([]int{batchSize, seqLength, dimModel}, gradContextFlat.Data, false)
	gradReshaped, reshErr := gradContext3D.Reshape([]int{batchSize, seqLength, numHeads, depth})
	if reshErr != nil {
		return fmt.Errorf("MHA backward: reshape grad failed: %w", reshErr)
	}
	gradBeforeConcat, transpErr := gradReshaped.Transpose(1, 2)
	if transpErr != nil {
		weightsT.Release()
		gradFlat.Release()
		gradContextFlat.Release()
		gradContext3D.Release()
		gradReshaped.Release()
		return fmt.Errorf("MHA backward: transpose grad failed: %w", transpErr)
	}
	weightsT.Release()
	gradFlat.Release()
	gradContextFlat.Release()
	gradContext3D.Release()
	gradReshaped.Release()

	// 2. Through the attentionWeights·V multiply.
	vTransposed, _ := mha.v.Transpose(2, 3)
	gradAttentionWeights, _ := gradBeforeConcat.MatMul(vTransposed)
	vTransposed.Release()
	if len(gradAttentionWeights.Data) != len(mha.attentionWeights.Data) {
		return fmt.Errorf("MHA backward: gradAttentionWeights size mismatch: %d vs %d", len(gradAttentionWeights.Data), len(mha.attentionWeights.Data))
	}

	if mha.attentionWeights.RequiresGrad {
		if mha.attentionWeights.Grad == nil {
			mha.attentionWeights.Grad = NewTensor(mha.attentionWeights.Shape, make([]float32, len(mha.attentionWeights.Data)), false)
		}
		safeAccumulate(mha.attentionWeights.Grad.Data, gradAttentionWeights.Data)
	}

	attentionWeightsTransposed, _ := mha.attentionWeights.Transpose(2, 3)
	gradV_per_head, _ := attentionWeightsTransposed.MatMul(gradBeforeConcat)
	attentionWeightsTransposed.Release()

	if mha.v.RequiresGrad {
		if mha.v.Grad == nil {
			mha.v.Grad = NewTensor(mha.v.Shape, make([]float32, len(mha.v.Data)), false)
		}
		safeAccumulate(mha.v.Grad.Data, gradV_per_head.Data)
	}
	gradV_per_head.Release()

	// 3. Through the softmax: dL/dS[i] = P[i]·(dL/dP[i] − dot(dL/dP, P)),
	// one row at a time.
	var gradAttentionScores *Tensor
	{
		attScoresShape := mha.attentionWeights.Shape // [b, h, s, s]
		b0 := attScoresShape[0]
		h0 := attScoresShape[1]
		s0 := attScoresShape[2]
		s1 := attScoresShape[3]
		gradScoresData := make([]float32, len(mha.attentionWeights.Data))
		for b := range b0 {
			for h := range h0 {
				for i := range s0 {
					base := (b*h0*s0 + h*s0 + i) * s1
					p := mha.attentionWeights.Data[base : base+s1]
					dp := gradAttentionWeights.Data[base : base+s1]
					out := gradScoresData[base : base+s1]
					SoftmaxBackwardRow(p, dp, out)
				}
			}
		}
		gradAttentionScores = NewTensor(attScoresShape, gradScoresData, false)
	}
	gradAttentionWeights.Release()

	// 4. Through the 1/sqrt(HeadDim) scaling.
	scale := float32(1.0 / math.Sqrt(float64(mha.HeadDim)))
	scaledGradScoresData := make([]float32, len(gradAttentionScores.Data))
	MulScalar(gradAttentionScores.Data, scale, scaledGradScoresData)
	gradAttentionScores = NewTensor(gradAttentionScores.Shape, scaledGradScoresData, false)

	// 5. Through the Q·Kᵀ multiply. When K was stored flat —
	// [batch, dim] against a [batch, N, N] or [batch, 1, N, N]
	// score gradient — broadcast it over the sequence (and
	// heads) first so the shapes line up.
	kForMatMul := mha.k
	if (len(gradAttentionScores.Shape) == 3 || len(gradAttentionScores.Shape) == 4) && len(mha.k.Shape) == 2 {
		b := gradAttentionScores.Shape[0]
		var kSeq int
		if len(gradAttentionScores.Shape) == 3 {
			kSeq = gradAttentionScores.Shape[2]
		} else {
			kSeq = gradAttentionScores.Shape[3]
		}
		dim := mha.k.Shape[1]

		if kSeq > 1 {
			newData := make([]float32, b*kSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.k.Data) {
					continue
				}
				src := mha.k.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < kSeq; s++ {
					dstStart := (i*kSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradAttentionScores.Shape) == 4 {
				// Broadcast over heads: [b, h, kSeq, dim]
				h := gradAttentionScores.Shape[1]
				fullData := make([]float32, b*h*kSeq*dim)
				chunkSize := kSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				kForMatMul = NewTensor([]int{b, h, kSeq, dim}, fullData, mha.k.RequiresGrad)
			} else {
				kForMatMul = NewTensor([]int{b, kSeq, dim}, newData, mha.k.RequiresGrad)
			}
		}
	}
	gradQ_per_head, err := gradAttentionScores.MatMul(kForMatMul)
	if err != nil {
		return fmt.Errorf("MHA backward: gradQ MatMul failed: %w", err)
	}
	if mha.q.RequiresGrad {
		if mha.q.Grad == nil {
			mha.q.Grad = NewTensor(mha.q.Shape, make([]float32, len(mha.q.Data)), false)
		}
		safeAccumulate(mha.q.Grad.Data, gradQ_per_head.Data)
	}

	gradScoresTransposed, _ := gradAttentionScores.Transpose(2, 3)

	// The same broadcast for Q, against the transposed gradient.
	qForMatMul := mha.q
	if (len(gradScoresTransposed.Shape) == 3 || len(gradScoresTransposed.Shape) == 4) && len(mha.q.Shape) == 2 {
		b := gradScoresTransposed.Shape[0]
		var qSeq int
		if len(gradScoresTransposed.Shape) == 3 {
			qSeq = gradScoresTransposed.Shape[2]
		} else {
			qSeq = gradScoresTransposed.Shape[3]
		}
		dim := mha.q.Shape[1]

		if qSeq > 1 {
			newData := make([]float32, b*qSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.q.Data) {
					continue
				}
				src := mha.q.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < qSeq; s++ {
					dstStart := (i*qSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradScoresTransposed.Shape) == 4 {
				// Broadcast over heads: [b, h, qSeq, dim]
				h := gradScoresTransposed.Shape[1]
				fullData := make([]float32, b*h*qSeq*dim)
				chunkSize := qSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				qForMatMul = NewTensor([]int{b, h, qSeq, dim}, fullData, mha.q.RequiresGrad)
			} else {
				qForMatMul = NewTensor([]int{b, qSeq, dim}, newData, mha.q.RequiresGrad)
			}
		}
	}
	gradK_per_head, err := gradScoresTransposed.MatMul(qForMatMul)
	if err != nil {
		return fmt.Errorf("MHA backward: gradK MatMul failed: %w", err)
	}
	if mha.k.RequiresGrad {
		if mha.k.Grad == nil {
			mha.k.Grad = NewTensor(mha.k.Shape, make([]float32, len(mha.k.Data)), false)
		}
		safeAccumulate(mha.k.Grad.Data, gradK_per_head.Data)
	}

	// 6. Merge the per-head gradients ([b, h, s, d] -> [b, s, dim])
	// and hand them to the projection layers.
	if mha.q.Grad != nil {
		qGradTransposed, _ := mha.q.Grad.Transpose(1, 2)
		gradQCombined, _ := qGradTransposed.Reshape([]int{batchSize, seqLength, dimModel})
		err = mha.QueryLinear.Backward(gradQCombined)
		if err != nil {
			return err
		}
	}

	if mha.k.Grad != nil {
		kGradTransposed, _ := mha.k.Grad.Transpose(1, 2)
		gradKCombined, _ := kGradTransposed.Reshape([]int{batchSize, seqLength, dimModel})
		err = mha.KeyLinear.Backward(gradKCombined)
		if err != nil {
			return err
		}
	}

	if mha.v.Grad != nil {
		vGradTransposed, _ := mha.v.Grad.Transpose(1, 2)
		gradVCombined, _ := vGradTransposed.Reshape([]int{batchSize, seqLength, dimModel})
		err = mha.ValueLinear.Backward(gradVCombined)
		if err != nil {
			return err
		}
	}

	return nil
}

// Forward runs self-attention over a single input of shape
// [batch, seqLength, DimModel]: the input is query, key and
// value at once, and its Mask, if set, is added to the scores
// before the softmax. The intermediates are saved for Backward.
func (mha *MultiHeadAttention) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("MultiHeadAttention.Forward expects 1 input, got %d", len(inputs))
	}
	value := inputs[0]

	query := value
	key := value
	mask := value.Mask

	mha.inputTensor = query

	batchSize := query.Shape[0]
	qSeqLength := query.Shape[1]
	kvSeqLength := key.Shape[1]

	// Project to Q, K, V.
	q, err := mha.QueryLinear.Forward(query)
	if err != nil {
		return nil, fmt.Errorf("multihead attention query linear failed: %w", err)
	}
	k, err := mha.KeyLinear.Forward(key)
	if err != nil {
		return nil, fmt.Errorf("multihead attention key linear failed: %w", err)
	}
	v, err := mha.ValueLinear.Forward(value)
	if err != nil {
		return nil, fmt.Errorf("multihead attention value linear failed: %w", err)
	}

	// Split each projection into heads:
	// [batch, seq, dim] -> [batch, heads, seq, headDim].
	qReshaped, err := q.Reshape([]int{batchSize, qSeqLength, mha.NumHeads, mha.HeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape query tensor: %w", err)
	}

	qTransposed, err := qReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose query tensor: %w", err)
	}
	mha.q = qTransposed

	kReshaped, err := k.Reshape([]int{batchSize, kvSeqLength, mha.NumHeads, mha.HeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape key tensor: %w", err)
	}

	kTransposed, err := kReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose key tensor: %w", err)
	}
	mha.k = kTransposed

	vReshaped, err := v.Reshape([]int{batchSize, kvSeqLength, mha.NumHeads, mha.HeadDim})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape value tensor: %w", err)
	}

	vTransposed, err := vReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose value tensor: %w", err)
	}
	mha.v = vTransposed

	// Scores: Q·Kᵀ, with Kᵀ of shape [batch, heads, headDim, kvSeq].
	kT_Transposed, err := kTransposed.Transpose(2, 3)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose key tensor for multiplication: %w", err)
	}

	attentionScores, err := qTransposed.MatMul(kT_Transposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate attention scores (Q@K^T): %w", err)
	}
	for i, val := range attentionScores.Data {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			return nil, fmt.Errorf("attentionScores contains NaN or Inf at index %d", i)
		}
	}
	mha.attentionScores = attentionScores

	// Scale by 1/sqrt(headDim).
	scale := float32(1.0 / math.Sqrt(float64(mha.HeadDim)))
	scaledAttentionScores, err := attentionScores.MulScalar(scale)
	if err != nil {
		return nil, fmt.Errorf("failed to scale attention scores: %w", err)
	}
	for i, val := range scaledAttentionScores.Data {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			return nil, fmt.Errorf("scaledAttentionScores contains NaN or Inf at index %d", i)
		}
	}

	// Add the mask, if any: masked positions carry large
	// negative values, so the softmax gives them no weight.
	if mask != nil {
		maskedAttentionScores, err := scaledAttentionScores.AddWithBroadcast(mask)
		if err != nil {
			return nil, fmt.Errorf("failed to apply mask to attention scores: %w", err)
		}
		scaledAttentionScores = maskedAttentionScores
	}

	// Softmax along the last dimension gives the attention weights.
	attentionWeights, err := scaledAttentionScores.Softmax(len(scaledAttentionScores.Shape) - 1)
	if err != nil {
		return nil, fmt.Errorf("failed to apply softmax to attention scores: %w", err)
	}
	mha.attentionWeights = attentionWeights

	// Weigh the values: weights·V.
	contextLayer, err := attentionWeights.MatMul(vTransposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate context layer (Attention@V): %w", err)
	}

	mha.attentionOutputBeforeConcat = contextLayer

	// Concatenate the heads back to [batch, qSeq, DimModel] and
	// run the output projection.
	contextLayerTransposed, err := contextLayer.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose context layer: %w", err)
	}

	outputShape := []int{batchSize, qSeqLength, mha.DimModel}
	contextLayerReshaped, err := contextLayerTransposed.Reshape(outputShape)
	if err != nil {
		return nil, fmt.Errorf("failed to reshape context layer: %w", err)
	}

	output, err := mha.OutputLinear.Forward(contextLayerReshaped)
	if err != nil {
		return nil, fmt.Errorf("multihead attention output linear failed: %w", err)
	}

	outputRequiresGrad := query.RequiresGrad || key.RequiresGrad || value.RequiresGrad ||
		mha.QueryLinear.Weights.RequiresGrad || (mha.QueryLinear.Biases != nil && mha.QueryLinear.Biases.RequiresGrad) ||
		mha.KeyLinear.Weights.RequiresGrad || (mha.KeyLinear.Biases != nil && mha.KeyLinear.Biases.RequiresGrad) ||
		mha.ValueLinear.Weights.RequiresGrad || (mha.ValueLinear.Biases != nil && mha.ValueLinear.Biases.RequiresGrad) ||
		mha.OutputLinear.Weights.RequiresGrad || (mha.OutputLinear.Biases != nil && mha.OutputLinear.Biases.RequiresGrad)

	output.RequiresGrad = outputRequiresGrad
	if output.RequiresGrad {
		output.Creator = mha
	}

	mha.attentionOutput = output

	return output, nil
}

// Inputs returns the stored input tensor, or nothing.
func (mha *MultiHeadAttention) Inputs() []*Tensor {
	if mha.inputTensor != nil {
		return []*Tensor{mha.inputTensor}
	}
	return []*Tensor{}
}

// MultiHeadCrossAttention is a multi-head cross-attention
// layer: queries come from the decoder, keys and values from
// the encoder output.
type MultiHeadCrossAttention struct {
	NumQHeads  int
	NumKVHeads int
	DimModel   int
	DimKVHeads int // Head dimension for keys and values
	Depth      int // Head dimension for queries

	// An extra gradient added to the attention weights in
	// Backward, rewarding target–query grammatical alignment.
	AttentionWeightsReward *Tensor

	// Saved by Forward for Backward.
	queryTensor                 *Tensor // Query input, from the decoder
	keyTensor                   *Tensor // Key input, from the encoder
	valueTensor                 *Tensor // Value input, from the encoder
	q, k, v                     *Tensor // Q, K, V after projection and head split
	attentionScores             *Tensor // Q·Kᵀ
	attentionWeights            *Tensor // Softmax(attentionScores) + mask
	attentionOutputBeforeConcat *Tensor // attentionWeights·V, before the heads are concatenated
	attentionOutput             *Tensor // The layer's final output
	QueryLinear                 *Linear
	KeyLinear                   *Linear
	ValueLinear                 *Linear
	OutputLinear                *Linear
	Wo                          *Linear // Appears to duplicate OutputLinear; unused by Forward and Backward.
}

func (m *MultiHeadCrossAttention) Query() *Tensor { return m.queryTensor }
func (m *MultiHeadCrossAttention) Key() *Tensor   { return m.keyTensor }
func (m *MultiHeadCrossAttention) Value() *Tensor { return m.valueTensor }

func (m *MultiHeadCrossAttention) GetAttentionWeights() *Tensor {
	return m.attentionWeights
}

func (m *MultiHeadCrossAttention) SetInput(q *Tensor) {
	m.queryTensor = q
}

// NewMultiHeadCrossAttention creates a MultiHeadCrossAttention
// whose projections map queryDim (queries, and the output) and
// kvDim (keys and values) through dimModel.
func NewMultiHeadCrossAttention(dimModel, queryDim, kvDim, numQHeads, numKVHeads int) (*MultiHeadCrossAttention, error) {
	if dimModel%numQHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numQHeads (%d)", dimModel, numQHeads)
	}
	if dimModel%numKVHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numKVHeads (%d)", dimModel, numKVHeads)
	}
	dimKVHeads := dimModel / numKVHeads

	queryLinear, err := NewLinear(queryDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention query linear layer: %w", err)
	}
	keyLinear, err := NewLinear(kvDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention key linear layer: %w", err)
	}
	valueLinear, err := NewLinear(kvDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention value linear layer: %w", err)
	}
	outputLinear, err := NewLinear(dimModel, queryDim)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention output linear layer: %w", err)
	}

	return &MultiHeadCrossAttention{
		NumQHeads:    numQHeads,
		NumKVHeads:   numKVHeads,
		DimModel:     dimModel,
		DimKVHeads:   dimKVHeads,
		Depth:        dimModel / numQHeads,
		QueryLinear:  queryLinear,
		KeyLinear:    keyLinear,
		ValueLinear:  valueLinear,
		OutputLinear: outputLinear,
	}, nil
}

// Parameters returns all learnable parameters of the layer.
func (mha *MultiHeadCrossAttention) Parameters() []*Tensor {
	params := mha.QueryLinear.Parameters()
	params = append(params, mha.KeyLinear.Parameters()...)
	params = append(params, mha.ValueLinear.Parameters()...)
	params = append(params, mha.OutputLinear.Parameters()...)
	return params
}

// ToGPU moves the layer's parameters to the GPU.
func (mha *MultiHeadCrossAttention) ToGPU() {
	if mha.QueryLinear != nil {
		mha.QueryLinear.ToGPU()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ToGPU()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ToGPU()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ToGPU()
	}
}

// ClearState clears the intermediate states to free memory.
func (mha *MultiHeadCrossAttention) ClearState() {
	mha.attentionOutput = nil
	mha.queryTensor = nil
	mha.keyTensor = nil
	mha.valueTensor = nil
	mha.q = nil
	mha.k = nil
	mha.v = nil
	mha.attentionScores = nil
	mha.attentionWeights = nil
	mha.attentionOutputBeforeConcat = nil

	if mha.QueryLinear != nil {
		mha.QueryLinear.ClearState()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ClearState()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ClearState()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ClearState()
	}
}

// Inputs returns the stored query, key and value tensors, or
// nothing. The mask is not included: it carries no gradient.
func (mha *MultiHeadCrossAttention) Inputs() []*Tensor {
	if mha.queryTensor != nil && mha.keyTensor != nil && mha.valueTensor != nil {
		return []*Tensor{mha.queryTensor, mha.keyTensor, mha.valueTensor}
	}
	return []*Tensor{}
}

func (mha *MultiHeadCrossAttention) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if mha.attentionOutput == nil {
		return errors.New("mha.attentionOutput is nil in backward pass")
	}
	if mha.attentionOutput.Grad == nil {
		mha.attentionOutput.Grad = NewTensor(grad.Shape, make([]float32, len(grad.Data)), false)
	}
	if len(mha.attentionOutput.Grad.Data) != len(grad.Data) {
		return fmt.Errorf("MHCA backward: gradient data length mismatch: expected %d, got %d", len(mha.attentionOutput.Grad.Data), len(grad.Data))
	}
	safeAccumulate(mha.attentionOutput.Grad.Data, grad.Data)

	if mha.OutputLinear != nil {
		err := mha.OutputLinear.Backward(mha.attentionOutput.Grad)
		if err != nil {
			return err
		}
	}

	batchSize := mha.attentionOutput.Grad.Shape[0]
	querySeqLen := mha.attentionOutput.Grad.Shape[1]
	dimModel := mha.attentionOutput.Grad.Shape[2]
	numQHeads := mha.NumQHeads
	depth := mha.Depth

	// 1. Gradient w.r.t. the output projection's input:
	//    grad·Weightsᵀ, reshaped to [b, numQHeads, qSeq, depth].
	weightsT, wtErr := mha.OutputLinear.Weights.Transpose(0, 1)
	if wtErr != nil {
		return fmt.Errorf("MHCA backward: transpose output weights failed: %w", wtErr)
	}
	batchSeq := batchSize * querySeqLen
	gradFlat := NewTensor([]int{batchSeq, dimModel}, mha.attentionOutput.Grad.Data, false)
	gradContextFlat, matErr := gradFlat.MatMul(weightsT)
	if matErr != nil {
		return fmt.Errorf("MHCA backward: grad @ OutputWeights^T failed: %w", matErr)
	}
	gradContext3D := NewTensor([]int{batchSize, querySeqLen, dimModel}, gradContextFlat.Data, false)
	gradReshaped, reshErr := gradContext3D.Reshape([]int{batchSize, querySeqLen, numQHeads, depth})
	if reshErr != nil {
		return fmt.Errorf("MHCA backward: reshape grad failed: %w", reshErr)
	}
	gradBeforeConcat, transpErr := gradReshaped.Transpose(1, 2)
	if transpErr != nil {
		return fmt.Errorf("MHCA backward: transpose grad failed: %w", transpErr)
	}

	// 2. Through the attentionWeights·V multiply;
	// mha.v is [batch, heads, seqV, depth].
	vTransposed, _ := mha.v.Transpose(2, 3)
	gradAttentionWeights, _ := gradBeforeConcat.MatMul(vTransposed)
	if len(gradAttentionWeights.Data) != len(mha.attentionWeights.Data) {
		return fmt.Errorf("MHCA backward: gradAttentionWeights size mismatch: %d vs %d", len(gradAttentionWeights.Data), len(mha.attentionWeights.Data))
	}

	// The softmax backward below reads attentionWeights.Grad,
	// so store the gradient unconditionally.
	if mha.attentionWeights.Grad == nil {
		mha.attentionWeights.Grad = NewTensor(mha.attentionWeights.Shape, make([]float32, len(mha.attentionWeights.Data)), false)
	}
	safeAccumulate(mha.attentionWeights.Grad.Data, gradAttentionWeights.Data)

	if mha.AttentionWeightsReward != nil && len(mha.AttentionWeightsReward.Data) == len(mha.attentionWeights.Grad.Data) {
		safeAccumulate(mha.attentionWeights.Grad.Data, mha.AttentionWeightsReward.Data)
	}

	attentionWeightsTransposed, _ := mha.attentionWeights.Transpose(2, 3)
	gradV_per_head, _ := attentionWeightsTransposed.MatMul(gradBeforeConcat)

	// Likewise gradV, needed to reach ValueLinear and the
	// encoder output.
	if mha.v.Grad == nil {
		mha.v.Grad = NewTensor(mha.v.Shape, make([]float32, len(mha.v.Data)), false)
	}
	safeAccumulate(mha.v.Grad.Data, gradV_per_head.Data)

	// 3. Through the softmax: dL/dS[i] = P[i]·(dL/dP[i] − dot(dL/dP, P)),
	// one row at a time.
	var gradAttentionScoresMHCA *Tensor
	{
		attScoresShape := mha.attentionWeights.Shape // [b, h, q_seq, kv_seq]
		b0 := attScoresShape[0]
		h0 := attScoresShape[1]
		s0 := attScoresShape[2]
		s1 := attScoresShape[3]
		gradScoresData := make([]float32, len(mha.attentionWeights.Data))
		for b := range b0 {
			for h := range h0 {
				for i := range s0 {
					base := (b*h0*s0 + h*s0 + i) * s1
					p := mha.attentionWeights.Data[base : base+s1]
					dp := mha.attentionWeights.Grad.Data[base : base+s1]
					out := gradScoresData[base : base+s1]
					SoftmaxBackwardRow(p, dp, out)
				}
			}
		}
		gradAttentionScoresMHCA = NewTensor(attScoresShape, gradScoresData, false)
	}

	// 4. Through the 1/sqrt(Depth) scaling.
	scale := float32(1.0 / math.Sqrt(float64(mha.Depth)))
	scaledGradScoresData := make([]float32, len(gradAttentionScoresMHCA.Data))
	MulScalar(gradAttentionScoresMHCA.Data, scale, scaledGradScoresData)
	gradAttentionScoresMHCA = NewTensor(gradAttentionScoresMHCA.Shape, scaledGradScoresData, false)

	// 5. Through the Q·Kᵀ multiply. When K was stored flat —
	// [batch, dim] against a [batch, N, N] or [batch, 1, N, N]
	// score gradient — broadcast it over the sequence (and
	// heads) first so the shapes line up.
	kForMatMul := mha.k
	if (len(gradAttentionScoresMHCA.Shape) == 3 || len(gradAttentionScoresMHCA.Shape) == 4) && len(mha.k.Shape) == 2 {
		b := gradAttentionScoresMHCA.Shape[0]
		var kvSeq int
		if len(gradAttentionScoresMHCA.Shape) == 3 {
			kvSeq = gradAttentionScoresMHCA.Shape[2]
		} else {
			kvSeq = gradAttentionScoresMHCA.Shape[3]
		}
		dim := mha.k.Shape[1]

		if kvSeq > 1 {
			newData := make([]float32, b*kvSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.k.Data) {
					continue
				}
				src := mha.k.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < kvSeq; s++ {
					dstStart := (i*kvSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradAttentionScoresMHCA.Shape) == 4 {
				// Broadcast over heads: [b, h, kvSeq, dim]
				h := gradAttentionScoresMHCA.Shape[1]
				fullData := make([]float32, b*h*kvSeq*dim)
				chunkSize := kvSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				kForMatMul = NewTensor([]int{b, h, kvSeq, dim}, fullData, mha.k.RequiresGrad)
			} else {
				kForMatMul = NewTensor([]int{b, kvSeq, dim}, newData, mha.k.RequiresGrad)
			}
		}
	}

	gradQ_per_head, err := gradAttentionScoresMHCA.MatMul(kForMatMul)
	if err != nil {
		return fmt.Errorf("MHCA backward: gradQ MatMul failed: %w", err)
	}
	// Store gradQ unconditionally: QueryLinear and the decoder
	// hidden state both need it.
	if mha.q.Grad == nil {
		mha.q.Grad = NewTensor(mha.q.Shape, make([]float32, len(mha.q.Data)), false)
	}
	safeAccumulate(mha.q.Grad.Data, gradQ_per_head.Data)

	gradScoresMHCATransposed, _ := gradAttentionScoresMHCA.Transpose(2, 3)

	// The same broadcast for Q, against the transposed gradient.
	qForMatMul := mha.q
	if (len(gradScoresMHCATransposed.Shape) == 3 || len(gradScoresMHCATransposed.Shape) == 4) && len(mha.q.Shape) == 2 {
		b := gradScoresMHCATransposed.Shape[0]
		var qSeq int
		if len(gradScoresMHCATransposed.Shape) == 3 {
			qSeq = gradScoresMHCATransposed.Shape[2]
		} else {
			qSeq = gradScoresMHCATransposed.Shape[3]
		}
		dim := mha.q.Shape[1]

		if qSeq > 1 {
			newData := make([]float32, b*qSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.q.Data) {
					continue
				}
				src := mha.q.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < qSeq; s++ {
					dstStart := (i*qSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradScoresMHCATransposed.Shape) == 4 {
				// Broadcast over heads: [b, h, qSeq, dim]
				h := gradScoresMHCATransposed.Shape[1]
				fullData := make([]float32, b*h*qSeq*dim)
				chunkSize := qSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				qForMatMul = NewTensor([]int{b, h, qSeq, dim}, fullData, mha.q.RequiresGrad)
			} else {
				qForMatMul = NewTensor([]int{b, qSeq, dim}, newData, mha.q.RequiresGrad)
			}
		}
	}
	gradK_per_head, err := gradScoresMHCATransposed.MatMul(qForMatMul)
	if err != nil {
		return fmt.Errorf("MHCA backward: gradK MatMul failed: %w", err)
	}
	// Likewise gradK, for KeyLinear and the encoder output.
	if mha.k.Grad == nil {
		mha.k.Grad = NewTensor(mha.k.Shape, make([]float32, len(mha.k.Data)), false)
	}
	safeAccumulate(mha.k.Grad.Data, gradK_per_head.Data)

	// 6. Merge the per-head gradients, hand them to the
	// projection layers, and then propagate each one onward:
	// queries to the decoder state, keys and values to the
	// encoder output.
	qGradTransposed, _ := mha.q.Grad.Transpose(1, 2)
	gradQCombined, _ := qGradTransposed.Reshape([]int{batchSize, querySeqLen, dimModel})
	if err = mha.QueryLinear.Backward(gradQCombined); err != nil {
		return err
	}
	if mha.queryTensor != nil {
		if mha.queryTensor.Grad == nil {
			mha.queryTensor.Grad = NewTensor(mha.queryTensor.Shape, make([]float32, len(mha.queryTensor.Data)), false)
		}
		if mha.QueryLinear.Input() != nil && mha.QueryLinear.Input().Grad != nil {
			qlg := mha.QueryLinear.Input().Grad
			if len(qlg.Data) == len(mha.queryTensor.Grad.Data) {
				safeAccumulate(mha.queryTensor.Grad.Data, qlg.Data)
			}
		}
	}

	kvSeqLen := mha.k.Shape[2]
	kGradTransposed, _ := mha.k.Grad.Transpose(1, 2)
	gradKCombined, _ := kGradTransposed.Reshape([]int{batchSize, kvSeqLen, dimModel})
	if err = mha.KeyLinear.Backward(gradKCombined); err != nil {
		return err
	}
	if mha.keyTensor != nil {
		if mha.keyTensor.Grad == nil {
			mha.keyTensor.Grad = NewTensor(mha.keyTensor.Shape, make([]float32, len(mha.keyTensor.Data)), false)
		}
		if mha.KeyLinear.Input() != nil && mha.KeyLinear.Input().Grad != nil {
			klg := mha.KeyLinear.Input().Grad
			if len(klg.Data) == len(mha.keyTensor.Grad.Data) {
				safeAccumulate(mha.keyTensor.Grad.Data, klg.Data)
			}
		}
	}

	vkvSeqLen := mha.v.Shape[2]
	vGradTransposed, _ := mha.v.Grad.Transpose(1, 2)
	gradVCombined, _ := vGradTransposed.Reshape([]int{batchSize, vkvSeqLen, dimModel})
	if err = mha.ValueLinear.Backward(gradVCombined); err != nil {
		return err
	}
	if mha.valueTensor != nil {
		if mha.valueTensor.Grad == nil {
			mha.valueTensor.Grad = NewTensor(mha.valueTensor.Shape, make([]float32, len(mha.valueTensor.Data)), false)
		}
		if mha.ValueLinear.Input() != nil && mha.ValueLinear.Input().Grad != nil {
			vlg := mha.ValueLinear.Input().Grad
			if len(vlg.Data) == len(mha.valueTensor.Grad.Data) {
				safeAccumulate(mha.valueTensor.Grad.Data, vlg.Data)
			}
		}
	}

	if mha.AttentionWeightsReward != nil {
		mha.AttentionWeightsReward.Release()
		mha.AttentionWeightsReward = nil
	}
	return nil
}

// Forward runs cross-attention over three or four inputs:
// query (from the decoder, [batch, targetSeq, queryDim]), key
// and value (from the encoder output, [batch, sourceSeq,
// kvDim]), and an optional mask. The intermediates are saved
// for Backward.
func (mha *MultiHeadCrossAttention) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) < 3 || len(inputs) > 4 {
		return nil, fmt.Errorf("MultiHeadCrossAttention.Forward expects 3 or 4 inputs (query, key, value, optional mask), got %d", len(inputs))
	}

	query := inputs[0]
	key := inputs[1]
	value := inputs[2]
	var mask *Tensor
	if len(inputs) == 4 {
		mask = inputs[3]
	}

	// Save for Backward.
	mha.queryTensor = query
	mha.keyTensor = key
	mha.valueTensor = value

	batchSize := query.Shape[0]
	qSeqLength := query.Shape[1]
	kvSeqLength := key.Shape[1] // Key and value share a sequence length.

	// Project to Q, K, V.
	q, err := mha.QueryLinear.Forward(query)
	if err != nil {
		return nil, fmt.Errorf("cross-attention query linear failed: %w", err)
	}
	k, err := mha.KeyLinear.Forward(key)
	if err != nil {
		return nil, fmt.Errorf("cross-attention key linear failed: %w", err)
	}
	v, err := mha.ValueLinear.Forward(value)
	if err != nil {
		return nil, fmt.Errorf("cross-attention value linear failed: %w", err)
	}

	// Split each projection into heads:
	// [batch, seq, dim] -> [batch, heads, seq, headDim].
	qReshaped, err := q.Reshape([]int{batchSize, qSeqLength, mha.NumQHeads, mha.DimModel / mha.NumQHeads})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention query tensor: %w", err)
	}

	qTransposed, err := qReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose cross-attention query tensor: %w", err)
	}
	mha.q = qTransposed

	kReshaped, err := k.Reshape([]int{batchSize, kvSeqLength, mha.NumKVHeads, mha.DimKVHeads})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention key tensor: %w", err)
	}
	kTransposed, err := kReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose cross-attention key tensor: %w", err)
	}
	mha.k = kTransposed

	vReshaped, err := v.Reshape([]int{batchSize, kvSeqLength, mha.NumKVHeads, mha.DimKVHeads})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention value tensor: %w", err)
	}
	vTransposed, err := vReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose cross-attention value tensor: %w", err)
	}
	mha.v = vTransposed

	// Scores: Q·Kᵀ. The multiply needs one K head per Q head,
	// so unequal head counts are refused rather than broadcast.
	kT_Transposed, err := kTransposed.Transpose(len(kTransposed.Shape)-2, len(kTransposed.Shape)-1)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose key tensor for cross-attention multiplication: %w", err)
	}

	if mha.NumQHeads != mha.NumKVHeads {
		return nil, errors.New("cross-attention simplified model requires NumQHeads == NumKVHeads")
	}

	attentionScores, err := qTransposed.MatMul(kT_Transposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate cross-attention scores (Q@K^T): %w", err)
	}
	mha.attentionScores = attentionScores

	// Scale by 1/sqrt(headDim).
	scale := float32(1.0 / math.Sqrt(float64(mha.DimModel/mha.NumQHeads)))
	scaledAttentionScores, err := attentionScores.MulScalar(scale)
	if err != nil {
		return nil, fmt.Errorf("failed to scale cross-attention scores: %w", err)
	}

	// Add the mask, if any. The common padding-mask shape
	// [batch, 1, 1, kvSeq] is broadcast by hand; anything else
	// goes through AddWithBroadcast.
	if mask != nil {
		if len(mask.Shape) == 4 && mask.Shape[1] == 1 && mask.Shape[2] == 1 && mask.Shape[0] == scaledAttentionScores.Shape[0] && mask.Shape[3] == scaledAttentionScores.Shape[3] {
			resultData := make([]float32, len(scaledAttentionScores.Data))
			kvSeq := scaledAttentionScores.Shape[3]
			qSeq := scaledAttentionScores.Shape[2]
			heads := scaledAttentionScores.Shape[1]
			batchSize := scaledAttentionScores.Shape[0]

			for b := 0; b < batchSize; b++ {
				mOffset := b * kvSeq
				for h := 0; h < heads; h++ {
					for q := 0; q < qSeq; q++ {
						offset := ((b*heads+h)*qSeq + q) * kvSeq
						for k := 0; k < kvSeq; k++ {
							resultData[offset+k] = scaledAttentionScores.Data[offset+k] + mask.Data[mOffset+k]
						}
					}
				}
			}
			maskedScores := NewTensor(scaledAttentionScores.Shape, resultData, scaledAttentionScores.RequiresGrad || mask.RequiresGrad)
			if maskedScores.RequiresGrad {
				maskedScores.Creator = &AddWithBroadcastOperation{A: scaledAttentionScores, B: mask}
			}
			scaledAttentionScores = maskedScores
		} else {
			maskedAttentionScores, err := scaledAttentionScores.AddWithBroadcast(mask)
			if err != nil {
				return nil, fmt.Errorf("failed to apply mask to cross-attention scores: %w", err)
			}
			scaledAttentionScores = maskedAttentionScores
		}
	}

	// Softmax along the last dimension gives the attention weights.
	attentionWeights, err := scaledAttentionScores.Softmax(len(scaledAttentionScores.Shape) - 1)
	if err != nil {
		return nil, fmt.Errorf("failed to apply softmax to attention scores: %w", err)
	}
	mha.attentionWeights = attentionWeights

	// Weigh the values: weights·V.
	contextLayer, err := attentionWeights.MatMul(vTransposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate context layer (Attention@V): %w", err)
	}

	mha.attentionOutputBeforeConcat = contextLayer

	// Concatenate the heads back to [batch, qSeq, DimModel] and
	// run the output projection.
	contextLayerTransposed, err := contextLayer.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose context layer: %w", err)
	}

	outputShape := []int{batchSize, qSeqLength, mha.DimModel}
	contextLayerReshaped, err := contextLayerTransposed.Reshape(outputShape)
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention context layer: %w", err)
	}

	output, err := mha.OutputLinear.Forward(contextLayerReshaped)
	if err != nil {
		return nil, fmt.Errorf("cross-attention output linear failed: %w", err)
	}

	mha.attentionOutput = output

	outputRequiresGrad := query.RequiresGrad || key.RequiresGrad || value.RequiresGrad ||
		mha.QueryLinear.Weights.RequiresGrad || (mha.QueryLinear.Biases != nil && mha.QueryLinear.Biases.RequiresGrad) ||
		mha.KeyLinear.Weights.RequiresGrad || (mha.KeyLinear.Biases != nil && mha.KeyLinear.Biases.RequiresGrad) ||
		mha.ValueLinear.Weights.RequiresGrad || (mha.ValueLinear.Biases != nil && mha.ValueLinear.Biases.RequiresGrad) ||
		mha.OutputLinear.Weights.RequiresGrad || (mha.OutputLinear.Biases != nil && mha.OutputLinear.Biases.RequiresGrad)

	output.RequiresGrad = outputRequiresGrad
	if output.RequiresGrad {
		output.Creator = mha
	}

	mha.attentionOutput = output

	return output, nil
}

// SetMode sets the attention layer to training or inference mode.
func (mha *MultiHeadAttention) SetMode(training bool) {
	if mha.QueryLinear != nil {
		mha.QueryLinear.SetMode(training)
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.SetMode(training)
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.SetMode(training)
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.SetMode(training)
	}
}

// SetMode sets the cross-attention layer to training or inference mode.
func (mhca *MultiHeadCrossAttention) SetMode(training bool) {
	if mhca.QueryLinear != nil {
		mhca.QueryLinear.SetMode(training)
	}
	if mhca.KeyLinear != nil {
		mhca.KeyLinear.SetMode(training)
	}
	if mhca.ValueLinear != nil {
		mhca.ValueLinear.SetMode(training)
	}
	if mhca.OutputLinear != nil {
		mhca.OutputLinear.SetMode(training)
	}
}

// SetMode sets the linear layer to training or inference
// mode. A Linear has no mode-specific behaviour; the method
// exists so the layer satisfies the same interface as the
// attention layers above.
func (l *Linear) SetMode(training bool) {
}
