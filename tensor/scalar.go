package tensor

// DivScalar divides every element by val.
func (t *Tensor) DivScalar(val float32) (*Tensor, error) {
	resultData := make([]float32, len(t.Data))
	divScalar(t.Data, val, resultData)

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &DivScalarOperation{t, val}
	}
	return resultTensor, nil
}

// DivScalarOperation is DivScalar's node in the computation graph.
type DivScalarOperation struct {
	Input  *Tensor
	Scalar float32
}

func (op *DivScalarOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *DivScalarOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}
	if len(op.Input.Grad.Data) != len(grad.Data) {
		panic("DivScalarOperation Backward: length mismatch")
	}
	for i, v := range grad.Data {
		op.Input.Grad.Data[i] += v / op.Scalar
	}
	return nil
}

// MulScalar performs element-wise multiplication by a scalar.
func (t *Tensor) MulScalar(val float32) (*Tensor, error) {
	resultData := make([]float32, len(t.Data))
	mulScalar(t.Data, val, resultData)

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &MulScalarOperation{t, val}
	}
	return resultTensor, nil
}

// MulScalarOperation is MulScalar's node in the computation graph.
type MulScalarOperation struct {
	Input  *Tensor
	Scalar float32
}

func (op *MulScalarOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *MulScalarOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}
	if len(op.Input.Grad.Data) != len(grad.Data) {
		panic("MulScalarOperation Backward: length mismatch")
	}
	for i, v := range grad.Data {
		op.Input.Grad.Data[i] += v * op.Scalar
	}
	return nil
}
