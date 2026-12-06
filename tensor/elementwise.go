package tensor

import (
	"fmt"
	"math"
)

// Add performs element-wise addition of two tensors.
func (t *Tensor) Add(other *Tensor) (*Tensor, error) {
	t.ToCPU()
	other.ToCPU()
	// Shapes must be identical; there is no broadcasting here.
	if !compareShapes(t.Shape, other.Shape) {
		return nil, fmt.Errorf("mismatched shapes for Add operation: %v and %v", t.Shape, other.Shape)
	}

	resultData := make([]float32, len(t.Data))
	addVectors(t.Data, other.Data, resultData)

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad || other.RequiresGrad)

	if resultTensor.RequiresGrad {
		resultTensor.Creator = &AddOperation{t, other}
	}

	return resultTensor, nil
}

// AddOperation is Add's node in the computation graph.
type AddOperation struct {
	A *Tensor
	B *Tensor
}

func (op *AddOperation) Inputs() []*Tensor {
	return []*Tensor{op.A, op.B}
}

func (op *AddOperation) Backward(grad *Tensor) error {
	// Addition passes the gradient through to both inputs.
	if op.A.RequiresGrad {
		if op.A.Grad == nil {
			op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
		}
		if len(op.A.Grad.Data) != len(grad.Data) {
			panic(fmt.Sprintf("AddOperation Backward: A.Grad len %d != grad len %d", len(op.A.Grad.Data), len(grad.Data)))
		}
		for i, v := range grad.Data {
			op.A.Grad.Data[i] += v
		}
	}

	if op.B.RequiresGrad {
		if op.B.Grad == nil {
			op.B.Grad = NewTensor(op.B.Shape, make([]float32, len(op.B.Data)), false)
		}
		if len(op.B.Grad.Data) != len(grad.Data) {
			panic(fmt.Sprintf("AddOperation Backward: B.Grad len %d != grad len %d", len(op.B.Grad.Data), len(grad.Data)))
		}
		for i, v := range grad.Data {
			op.B.Grad.Data[i] += v
		}
	}

	return nil
}

// compareShapes reports whether two shapes are identical.
func compareShapes(s1, s2 []int) bool {
	if len(s1) != len(s2) {
		return false
	}
	for i := range s1 {
		if s1[i] != s2[i] {
			return false
		}
	}
	return true
}

// AddWithBroadcast adds two tensors, broadcasting the
// smaller shape against the larger.
func (t *Tensor) AddWithBroadcast(other *Tensor) (*Tensor, error) {
	maxDims := max(len(t.Shape), len(other.Shape))
	resultShape := make([]int, maxDims)

	// Left-pad both shapes with 1s to the same rank.
	paddedTShape := make([]int, maxDims)
	copy(paddedTShape[maxDims-len(t.Shape):], t.Shape)
	for i := 0; i < maxDims-len(t.Shape); i++ {
		paddedTShape[i] = 1
	}

	paddedOtherShape := make([]int, maxDims)
	copy(paddedOtherShape[maxDims-len(other.Shape):], other.Shape)
	for i := 0; i < maxDims-len(other.Shape); i++ {
		paddedOtherShape[i] = 1
	}

	for i := 0; i < maxDims; i++ {
		dimT := paddedTShape[i]
		dimOther := paddedOtherShape[i]

		if dimT != dimOther && dimT != 1 && dimOther != 1 {
			return nil, fmt.Errorf("unsupported shapes for AddWithBroadcast operation: %v and %v (dimension mismatch at index %d: %d vs %d)", t.Shape, other.Shape, i, dimT, dimOther)
		}
		resultShape[i] = max(dimT, dimOther)
	}

	stridesT := calculateStrides(paddedTShape)
	stridesOther := calculateStrides(paddedOtherShape)
	stridesResult := calculateStrides(resultShape)

	resultSize := 1
	for _, dim := range resultShape {
		resultSize *= dim
	}
	resultData := make([]float32, resultSize)

	if resultSize == 0 {
		return NewTensor(resultShape, resultData, t.RequiresGrad || other.RequiresGrad), nil
	}

	// Fast path when other's data tiles the result — a bias
	// added to every row, for instance.
	lastDimMatch := true
	if len(other.Shape) <= len(t.Shape) {
		for i := 0; i < len(other.Shape); i++ {
			if other.Shape[len(other.Shape)-1-i] != t.Shape[len(t.Shape)-1-i] {
				lastDimMatch = false
				break
			}
		}
	} else {
		lastDimMatch = false
	}

	if lastDimMatch && len(other.Shape) > 0 {
		otherSize := len(other.Data)
		if otherSize == 0 {
			return nil, fmt.Errorf("AddWithBroadcast: other tensor has no data (shape %v)", other.Shape)
		}
		if len(t.Data) < resultSize {
			return nil, fmt.Errorf("AddWithBroadcast: t.Data length %d < resultSize %d. t.Shape: %v, other.Shape: %v", len(t.Data), resultSize, t.Shape, other.Shape)
		}
		for i := 0; i < resultSize; i += otherSize {
			end := i + otherSize
			if end > len(t.Data) {
				end = len(t.Data)
			}
			sliceSize := end - i
			addVectors(t.Data[i:i+sliceSize], other.Data[:sliceSize], resultData[i:i+sliceSize])
		}
	} else if resultSize == len(t.Data) && len(other.Data) == 1 {
		// Scalar broadcast.
		addScalar(t.Data, other.Data[0], resultData)
	} else {
		// General case: walk the result by coordinates.
		if len(other.Data) == 0 {
			return nil, fmt.Errorf("AddWithBroadcast: other tensor has no data (shape %v)", other.Shape)
		}
		for i := 0; i < resultSize; i++ {
			coords := getCoords(i, resultShape, stridesResult)
			idxT := 0
			for dim := 0; dim < maxDims; dim++ {
				if paddedTShape[dim] != 1 {
					idxT += coords[dim] * stridesT[dim]
				}
			}
			idxOther := 0
			for dim := 0; dim < maxDims; dim++ {
				if paddedOtherShape[dim] != 1 {
					idxOther += coords[dim] * stridesOther[dim]
				}
			}
			// Malformed tensors get an error, not a panic.
			if idxT < 0 || idxT >= len(t.Data) || idxOther < 0 || idxOther >= len(other.Data) {
				return nil, fmt.Errorf("AddWithBroadcast: computed index out of bounds idxT=%d idxOther=%d tLen=%d otherLen=%d; shapes %v + %v => %v", idxT, idxOther, len(t.Data), len(other.Data), t.Shape, other.Shape, resultShape)
			}
			resultData[i] = t.Data[idxT] + other.Data[idxOther]
		}
	}

	resultTensor := NewTensor(resultShape, resultData, t.RequiresGrad || other.RequiresGrad)

	if resultTensor.RequiresGrad {
		resultTensor.Creator = &AddWithBroadcastOperation{t, other}
	}

	return resultTensor, nil
}

// MulWithBroadcast multiplies two tensors element-wise,
// broadcasting the smaller shape against the larger.
func (t *Tensor) MulWithBroadcast(other *Tensor) (*Tensor, error) {
	maxDims := max(len(t.Shape), len(other.Shape))
	resultShape := make([]int, maxDims)

	// Left-pad both shapes with 1s to the same rank.
	paddedTShape := make([]int, maxDims)
	copy(paddedTShape[maxDims-len(t.Shape):], t.Shape)
	for i := 0; i < maxDims-len(t.Shape); i++ {
		paddedTShape[i] = 1
	}

	paddedOtherShape := make([]int, maxDims)
	copy(paddedOtherShape[maxDims-len(other.Shape):], other.Shape)
	for i := 0; i < maxDims-len(other.Shape); i++ {
		paddedOtherShape[i] = 1
	}

	for i := 0; i < maxDims; i++ {
		dimT := paddedTShape[i]
		dimOther := paddedOtherShape[i]

		if dimT != dimOther && dimT != 1 && dimOther != 1 {
			return nil, fmt.Errorf("unsupported shapes for MulWithBroadcast operation: %v and %v", t.Shape, other.Shape)
		}
		resultShape[i] = max(dimT, dimOther)
	}

	stridesT := calculateStrides(paddedTShape)
	stridesOther := calculateStrides(paddedOtherShape)
	stridesResult := calculateStrides(resultShape)

	resultSize := 1
	for _, dim := range resultShape {
		resultSize *= dim
	}
	resultData := make([]float32, resultSize)

	// No fast path: the general broadcast below is the whole
	// implementation.
	if len(other.Data) == 0 {
		return nil, fmt.Errorf("MulWithBroadcast: other tensor has no data (shape %v)", other.Shape)
	}
	for i := 0; i < resultSize; i++ {
		coords := getCoords(i, resultShape, stridesResult)
		idxT := 0
		for dim := 0; dim < maxDims; dim++ {
			if paddedTShape[dim] != 1 {
				idxT += coords[dim] * stridesT[dim]
			}
		}
		idxOther := 0
		for dim := 0; dim < maxDims; dim++ {
			if paddedOtherShape[dim] != 1 {
				idxOther += coords[dim] * stridesOther[dim]
			}
		}
		if idxT < 0 || idxT >= len(t.Data) || idxOther < 0 || idxOther >= len(other.Data) {
			return nil, fmt.Errorf("MulWithBroadcast: computed index out of bounds idxT=%d idxOther=%d tLen=%d otherLen=%d; shapes %v + %v => %v", idxT, idxOther, len(t.Data), len(other.Data), t.Shape, other.Shape, resultShape)
		}
		resultData[i] = t.Data[idxT] * other.Data[idxOther]
	}

	resultTensor := NewTensor(resultShape, resultData, t.RequiresGrad || other.RequiresGrad)

	if resultTensor.RequiresGrad {
		resultTensor.Creator = &MulWithBroadcastOperation{t, other}
	}

	return resultTensor, nil
}

// MulWithBroadcastOperation is MulWithBroadcast's node in
// the computation graph.
type MulWithBroadcastOperation struct {
	A *Tensor
	B *Tensor
}

func (op *MulWithBroadcastOperation) Inputs() []*Tensor {
	return []*Tensor{op.A, op.B}
}

func (op *MulWithBroadcastOperation) Backward(grad *Tensor) error {
	// dL/dA = sum_over_broadcast_dims(dL/dC * B)
	if op.A.RequiresGrad {
		if op.A.Grad == nil {
			op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
		}
		term, err := grad.MulWithBroadcast(op.B)
		if err != nil {
			return err
		}
		gradA := sumTo(term, op.A.Shape)
		for i := range op.A.Grad.Data {
			op.A.Grad.Data[i] += gradA.Data[i]
		}
	}
	// dL/dB = sum_over_broadcast_dims(dL/dC * A)
	if op.B.RequiresGrad {
		if op.B.Grad == nil {
			op.B.Grad = NewTensor(op.B.Shape, make([]float32, len(op.B.Data)), false)
		}
		term, err := grad.MulWithBroadcast(op.A)
		if err != nil {
			return err
		}
		gradB := sumTo(term, op.B.Shape)
		for i := range op.B.Grad.Data {
			op.B.Grad.Data[i] += gradB.Data[i]
		}
	}
	return nil
}

// AddWithBroadcastOperation is AddWithBroadcast's node in
// the computation graph.
type AddWithBroadcastOperation struct {
	A *Tensor
	B *Tensor
}

func (op *AddWithBroadcastOperation) Inputs() []*Tensor {
	return []*Tensor{op.A, op.B}
}

func (op *AddWithBroadcastOperation) Backward(grad *Tensor) error {
	expectedSize := 1
	for _, d := range grad.Shape {
		expectedSize *= d
	}
	if len(grad.Data) != expectedSize {
		return fmt.Errorf("AddWithBroadcast backward: grad data length %d does not match shape %v (expected %d)", len(grad.Data), grad.Shape, expectedSize)
	}

	if op.A.RequiresGrad {
		if op.A.Grad == nil {
			op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
		}
		gradA := sumTo(grad, op.A.Shape)
		if gradA == nil {
			return fmt.Errorf("AddWithBroadcast backward: sumTo returned nil for A")
		}
		for i := range op.A.Grad.Data {
			if i >= len(gradA.Data) {
				break
			}
			op.A.Grad.Data[i] += gradA.Data[i]
		}
	}
	if op.B.RequiresGrad {
		if op.B.Grad == nil {
			op.B.Grad = NewTensor(op.B.Shape, make([]float32, len(op.B.Data)), false)
		}
		gradB := sumTo(grad, op.B.Shape)
		if gradB == nil {
			return fmt.Errorf("AddWithBroadcast backward: sumTo returned nil for B")
		}
		for i := range op.B.Grad.Data {
			if i >= len(gradB.Data) {
				break
			}
			op.B.Grad.Data[i] += gradB.Data[i]
		}
	}
	return nil
}

// sumTo sums grad down to shape, undoing a broadcast: the
// axes the broadcast added, and the axes it stretched from
// 1, are summed away.
func sumTo(grad *Tensor, shape []int) *Tensor {
	if compareShapes(grad.Shape, shape) {
		return grad
	}

	nGrad := len(grad.Shape)
	nShape := len(shape)

	var sumAxes []int
	for i := 0; i < nGrad-nShape; i++ {
		sumAxes = append(sumAxes, i)
	}

	padded := make([]int, nGrad)
	copy(padded[nGrad-nShape:], shape)
	for i := 0; i < nGrad-nShape; i++ {
		padded[i] = 1
	}

	for i := nGrad - nShape; i < nGrad; i++ {
		if grad.Shape[i] != padded[i] && padded[i] == 1 {
			sumAxes = append(sumAxes, i)
		}
	}

	summed := grad
	for i := len(sumAxes) - 1; i >= 0; i-- {
		summed = sumAlongAxis(summed, sumAxes[i])
	}

	reshaped, _ := summed.Reshape(shape)
	return reshaped
}

func sumAlongAxis(t *Tensor, axis int) *Tensor {
	newShape := []int{}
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

	// Split the index space around the axis: outer × axis × inner.
	outerSize := 1
	for i := 0; i < axis; i++ {
		outerSize *= t.Shape[i]
	}
	axisDimSize := t.Shape[axis]
	innerSize := 1
	for i := axis + 1; i < len(t.Shape); i++ {
		innerSize *= t.Shape[i]
	}

	// Last axis: each output is one contiguous run.
	if axis == len(t.Shape)-1 {
		for i := 0; i < outerSize; i++ {
			start := i * axisDimSize
			if start+axisDimSize > len(t.Data) {
				continue
			}
			newData[i] = sumVector(t.Data[start : start+axisDimSize])
		}
	} else {
		// General case: sum across strides.
		for i := 0; i < outerSize; i++ {
			for k := 0; k < axisDimSize; k++ {
				sourceOffset := i*axisDimSize*innerSize + k*innerSize
				targetOffset := i * innerSize
				if sourceOffset+innerSize > len(t.Data) {
					continue
				}
				src := t.Data[sourceOffset : sourceOffset+innerSize]
				for j, v := range src {
					if targetOffset+j >= len(newData) {
						continue // safeguard against malformed shapes
					}
					newData[targetOffset+j] += v
				}
			}
		}
	}

	return NewTensor(newShape, newData, false)
}

// Log applies the natural logarithm element-wise to the tensor.
func (t *Tensor) Log() (*Tensor, error) {
	resultData := make([]float32, len(t.Data))
	for i, val := range t.Data {
		if val <= 0 {
			return nil, fmt.Errorf("logarithm of non-positive value: %f", val)
		}
		resultData[i] = float32(math.Log(float64(val)))
	}

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &LogOperation{t}
	}
	return resultTensor, nil
}

// LogOperation is Log's node in the computation graph.
type LogOperation struct {
	Input *Tensor
}

func (op *LogOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *LogOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}

	for i := range grad.Data {
		op.Input.Grad.Data[i] += grad.Data[i] / op.Input.Data[i]
	}
	return nil
}

// Mul performs element-wise multiplication of two tensors.
func (t *Tensor) Mul(other *Tensor) (*Tensor, error) {
	if !compareShapes(t.Shape, other.Shape) {
		return nil, fmt.Errorf("mismatched shapes for Mul operation: %v and %v", t.Shape, other.Shape)
	}

	resultData := make([]float32, len(t.Data))
	mulVectors(t.Data, other.Data, resultData)

	resultTensor := NewTensor(t.Shape, resultData, t.RequiresGrad || other.RequiresGrad)

	if resultTensor.RequiresGrad {
		resultTensor.Creator = &MulOperation{t, other}
	}

	return resultTensor, nil
}

// MulOperation is Mul's node in the computation graph.
type MulOperation struct {
	A *Tensor
	B *Tensor
}

func (op *MulOperation) Inputs() []*Tensor {
	return []*Tensor{op.A, op.B}
}

func (op *MulOperation) Backward(grad *Tensor) error {
	// dL/dA = grad * B
	if op.A.RequiresGrad {
		if op.A.Grad == nil {
			op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
		}
		if len(op.A.Grad.Data) != len(grad.Data) || len(op.B.Data) != len(grad.Data) {
			panic("MulOperation Backward: length mismatch")
		}
		for i, v := range grad.Data {
			op.A.Grad.Data[i] += v * op.B.Data[i]
		}
	}

	// dL/dB = grad * A
	if op.B.RequiresGrad {
		if op.B.Grad == nil {
			op.B.Grad = NewTensor(op.B.Shape, make([]float32, len(op.B.Data)), false)
		}
		if len(op.B.Grad.Data) != len(grad.Data) || len(op.A.Data) != len(grad.Data) {
			panic("MulOperation Backward: length mismatch")
		}
		for i, v := range grad.Data {
			op.B.Grad.Data[i] += v * op.A.Data[i]
		}
	}
	return nil
}
