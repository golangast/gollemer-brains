package tensor

import (
	"fmt"
	"math"
)

// Tanh applies the hyperbolic tangent function element-wise to the tensor.
func (t *Tensor) Tanh() (*Tensor, error) {
	resultData := make([]float32, len(t.Data))
	for i, val := range t.Data {
		resultData[i] = float32(math.Tanh(float64(val)))
	}

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &TanhOperation{t}
	}
	return resultTensor, nil
}

// TanhOperation is Tanh's node in the computation graph.
type TanhOperation struct {
	Input *Tensor
}

func (op *TanhOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *TanhOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}

	// d(tanh(x))/dx = 1 - tanh(x)^2
	for i := range grad.Data {
		tanhVal := float32(math.Tanh(float64(op.Input.Data[i])))
		op.Input.Grad.Data[i] += grad.Data[i] * (1 - tanhVal*tanhVal)
	}
	return nil
}

// Sigmoid applies the sigmoid function element-wise to the tensor.
func (t *Tensor) Sigmoid() (*Tensor, error) {
	resultData := make([]float32, len(t.Data))
	for i, val := range t.Data {
		resultData[i] = float32(1.0 / (1.0 + math.Exp(-float64(val))))
	}

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &SigmoidOperation{t}
	}
	return resultTensor, nil
}

// ReLU applies the Rectified Linear Unit function element-wise to the tensor.
func (t *Tensor) ReLU() (*Tensor, error) {
	t.ToCPU()
	resultData := make([]float32, len(t.Data))
	copy(resultData, t.Data)
	ReLUVector(resultData)

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &ReLUOperation{t}
	}
	return resultTensor, nil
}

// ReLUOperation is ReLU's node in the computation graph.
type ReLUOperation struct {
	Input *Tensor
}

func (op *ReLUOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *ReLUOperation) Backward(grad *Tensor) error {
	if op.Input.RequiresGrad {
		if op.Input.Grad == nil {
			op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
		}
		for i, v := range grad.Data {
			if op.Input.Data[i] > 0 {
				op.Input.Grad.Data[i] += v
			}
		}
	}
	return nil
}

// Clip clamps the tensor values between min and max in-place.
func (t *Tensor) Clip(min, max float32) {
	for i := 0; i < len(t.Data); i++ {
		if t.Data[i] < min {
			t.Data[i] = min
		} else if t.Data[i] > max {
			t.Data[i] = max
		}
	}
}

// SigmoidOperation is Sigmoid's node in the computation graph.
type SigmoidOperation struct {
	Input *Tensor
}

func (op *SigmoidOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SigmoidOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}

	// d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x))
	for i := range grad.Data {
		sigmoidVal := float32(1.0 / (1.0 + math.Exp(-float64(op.Input.Data[i]))))
		op.Input.Grad.Data[i] += grad.Data[i] * sigmoidVal * (1 - sigmoidVal)
	}
	return nil
}

// TanhBackward computes the gradient of tanh(x) given the output gradient and tanh(x).
func (t *Tensor) TanhBackward(tanhOutput *Tensor) (*Tensor, error) {
	if !compareShapes(t.Shape, tanhOutput.Shape) {
		return nil, fmt.Errorf("mismatched shapes for TanhBackward: %v and %v", t.Shape, tanhOutput.Shape)
	}

	resultData := make([]float32, len(t.Data))
	for i := range t.Data {
		// d(tanh(x))/dx = 1 - tanh(x)^2
		resultData[i] = t.Data[i] * (1 - tanhOutput.Data[i]*tanhOutput.Data[i])
	}
	return NewTensor(t.Shape, resultData, false), nil
}

// SigmoidBackward computes the gradient of sigmoid(x) given the output gradient and sigmoid(x).
func (t *Tensor) SigmoidBackward(sigmoidOutput *Tensor) (*Tensor, error) {
	if !compareShapes(t.Shape, sigmoidOutput.Shape) {
		return nil, fmt.Errorf("mismatched shapes for SigmoidBackward: %v and %v", t.Shape, sigmoidOutput.Shape)
	}

	resultData := make([]float32, len(t.Data))
	for i := range t.Data {
		// d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x))
		resultData[i] = t.Data[i] * sigmoidOutput.Data[i] * (1 - sigmoidOutput.Data[i])
	}
	return NewTensor(t.Shape, resultData, false), nil
}

// OneMinusSquareTanh computes grad * (1 - tanh(x)^2).
func (t *Tensor) OneMinusSquareTanh(inputTensor *Tensor) (*Tensor, error) {
	if !compareShapes(t.Shape, inputTensor.Shape) {
		return nil, fmt.Errorf("mismatched shapes for OneMinusSquareTanh: %v and %v", t.Shape, inputTensor.Shape)
	}

	resultData := make([]float32, len(t.Data))
	for i := range t.Data {
		tanhVal := float32(math.Tanh(float64(inputTensor.Data[i])))
		resultData[i] = t.Data[i] * (1 - tanhVal*tanhVal)
	}
	return NewTensor(t.Shape, resultData, false), nil
}
