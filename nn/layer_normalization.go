package nn

import (
	"errors"
	"fmt"
	"math"

	. "github.com/golangast/gollemer-brains/tensor"
)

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
