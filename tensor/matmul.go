package tensor

import (
	"fmt"
	"os"
	"runtime"
	"sync"
)

// MatMul multiplies two tensors. It supports 2D, batched
// 3D, batched 4D (batch, heads, rows, cols), and 3D×2D with
// the 2D operand broadcast over the batch.
func (t *Tensor) MatMul(other *Tensor) (*Tensor, error) {
	// GPU path: if either input is on the GPU, both go there
	// and the backend gets first try.
	if t.Device == GPU || other.Device == GPU {
		// Move the other one to the GPU too.
		if t.Device != GPU {
			t.ToGPU()
		}
		if other.Device != GPU {
			other.ToGPU()
		}

		fmt.Fprintf(os.Stderr, "💎 MatMul GPU: %v x %v\n", t.Shape, other.Shape)
		if res, err := DispatchGPUMatMul(t, other); err == nil {
			if res.RequiresGrad {
				res.Creator = &MatMulOperation{t, other}
			}
			return res, nil
		}
		// Dispatch failed: both must be back on the host
		// before the CPU paths below.
		t.ToCPU()
		other.ToCPU()
	}

	// Case 1: 2D × 2D.
	if len(t.Shape) == 2 && len(other.Shape) == 2 {
		if t.Shape[1] != other.Shape[0] {
			return nil, fmt.Errorf("incompatible shapes for 2D matrix multiplication: %v and %v", t.Shape, other.Shape)
		}

		rowsA := t.Shape[0]
		colsA := t.Shape[1]
		colsB := other.Shape[1]

		resultRows := rowsA
		resultCols := colsB
		resultData := make([]float32, resultRows*resultCols)

		MatMulRaw(t.Data, other.Data, resultData, rowsA, colsB, colsA)

		resultTensor := NewTensor([]int{resultRows, resultCols}, resultData, t.RequiresGrad || other.RequiresGrad)
		if resultTensor.RequiresGrad {
			resultTensor.Creator = &MatMulOperation{t, other}
		}
		return resultTensor, nil
	}

	// Case 2: batched 4D × 4D.
	if len(t.Shape) == 4 && len(other.Shape) == 4 {
		if t.Shape[0] != other.Shape[0] || // batch size must match
			t.Shape[1] != other.Shape[1] || // num heads must match
			t.Shape[3] != other.Shape[2] { // inner dimensions must match for multiplication
			return nil, fmt.Errorf("incompatible shapes for 4D batched matrix multiplication: %v and %v", t.Shape, other.Shape)
		}

		batchSize := t.Shape[0]
		numHeads := t.Shape[1]

		rowsA := t.Shape[2]
		colsA := t.Shape[3]

		colsB := other.Shape[3]

		resultRows := rowsA
		resultCols := colsB
		var ms runtime.MemStats
		runtime.ReadMemStats(&ms)
		resultData := make([]float32, batchSize*numHeads*resultRows*resultCols)
		resultShape := []int{batchSize, numHeads, resultRows, resultCols}

		totalSlices := batchSize * numHeads
		for s := 0; s < totalSlices; s++ {
			b := s / numHeads
			h := s % numHeads
			tOffset := (b*numHeads + h) * rowsA * colsA
			otherOffset := (b*numHeads + h) * colsA * colsB
			resultOffset := (b*numHeads + h) * resultRows * resultCols

			if tOffset+rowsA*colsA > len(t.Data) {
				return nil, fmt.Errorf("t.Data out of bounds in 4D MatMul: offset %d, size %d, len %d", tOffset, rowsA*colsA, len(t.Data))
			}
			if otherOffset+colsA*colsB > len(other.Data) {
				return nil, fmt.Errorf("other.Data out of bounds in 4D MatMul: offset %d, size %d, len %d", otherOffset, colsA*colsB, len(other.Data))
			}
			if resultOffset+resultRows*resultCols > len(resultData) {
				return nil, fmt.Errorf("resultData out of bounds in 4D MatMul: offset %d, size %d, len %d", resultOffset, resultRows*resultCols, len(resultData))
			}

			MatMulRaw(t.Data[tOffset:tOffset+rowsA*colsA], other.Data[otherOffset:otherOffset+colsA*colsB], resultData[resultOffset:resultOffset+resultRows*resultCols], rowsA, colsB, colsA)
		}

		resultTensor := NewTensor(resultShape, resultData, t.RequiresGrad || other.RequiresGrad)
		if resultTensor.RequiresGrad {
			resultTensor.Creator = &MatMulOperation{t, other}
		}
		return resultTensor, nil
	}

	// Case 3: batched 3D × 3D.
	if len(t.Shape) == 3 && len(other.Shape) == 3 {
		if t.Shape[0] != other.Shape[0] || t.Shape[2] != other.Shape[1] {
			return nil, fmt.Errorf("incompatible shapes for 3D batched matrix multiplication: %v and %v", t.Shape, other.Shape)
		}

		batchSize := t.Shape[0]
		rowsA := t.Shape[1]
		colsA := t.Shape[2]
		colsB := other.Shape[2]

		resultShape := []int{batchSize, rowsA, colsB}
		resultData := make([]float32, batchSize*rowsA*colsB)
		fmt.Fprintf(os.Stderr, "💎 MatMul CPU (3D): %v x %v\n", t.Shape, other.Shape)

		// One goroutine per batch slice.
		var wg sync.WaitGroup
		for b := 0; b < batchSize; b++ {
			wg.Add(1)
			go func(b int) {
				defer wg.Done()
				tOffset := b * rowsA * colsA
				otherOffset := b * colsA * colsB
				resultOffset := b * rowsA * colsB

				MatMulRaw(t.Data[tOffset:tOffset+rowsA*colsA], other.Data[otherOffset:otherOffset+colsA*colsB], resultData[resultOffset:resultOffset+rowsA*colsB], rowsA, colsB, colsA)
			}(b)
		}
		wg.Wait()

		resultTensor := NewTensor(resultShape, resultData, t.RequiresGrad || other.RequiresGrad)
		if resultTensor.RequiresGrad {
			resultTensor.Creator = &MatMulOperation{t, other}
		}
		return resultTensor, nil
	}

	// Case 4: 3D × 2D, the 2D operand shared across the batch.
	if len(t.Shape) == 3 && len(other.Shape) == 2 {
		if t.Shape[2] != other.Shape[0] {
			// Auto-broadcast: a [1, D] other against [B, S, S] is
			// treated as [S, D] — attention scores [1, 12, 12]
			// times a single key vector [1, 64], for instance.
			if other.Shape[0] == 1 {
				batchSize := t.Shape[0]
				colsA := t.Shape[2]     // S
				colsB := other.Shape[1] // D

				// Repeat other's single row into a [batchSize, colsA, colsB]
				// tensor, then take the 3D × 3D case.
				broadcastedData := make([]float32, batchSize*colsA*colsB)
				for b := 0; b < batchSize; b++ {
					for i := 0; i < colsA; i++ {
						offset := (b*colsA + i) * colsB
						copy(broadcastedData[offset:], other.Data)
					}
				}
				broadcastedOther := NewTensor([]int{batchSize, colsA, colsB}, broadcastedData, other.RequiresGrad)
				return t.MatMul(broadcastedOther)
			}
			return nil, fmt.Errorf("incompatible shapes for 3D x 2D matrix multiplication: %v and %v", t.Shape, other.Shape)
		}

		batchSize := t.Shape[0]
		rowsA := t.Shape[1]
		colsA := t.Shape[2]
		colsB := other.Shape[1]

		resultShape := []int{batchSize, rowsA, colsB}
		resultData := make([]float32, batchSize*rowsA*colsB)
		fmt.Fprintf(os.Stderr, "💎 MatMul CPU (3D x 2D): %v x %v\n", t.Shape, other.Shape)

		numWorkers := runtime.NumCPU()
		if batchSize*rowsA*colsB < 2000 || numWorkers <= 1 {
			for b := 0; b < batchSize; b++ {
				tOffset := b * rowsA * colsA
				resultOffset := b * rowsA * colsB
				MatMulRaw(t.Data[tOffset:tOffset+rowsA*colsA], other.Data, resultData[resultOffset:resultOffset+rowsA*colsB], rowsA, colsB, colsA)
			}
		} else {
			var wg sync.WaitGroup
			slicesPerWorker := (batchSize + numWorkers - 1) / numWorkers
			for w := 0; w < numWorkers; w++ {
				startSlice := w * slicesPerWorker
				endSlice := min((w+1)*slicesPerWorker, batchSize)
				if startSlice >= endSlice {
					break
				}
				wg.Add(1)
				go func(start, end int) {
					defer wg.Done()
					for b := start; b < end; b++ {
						tOffset := b * rowsA * colsA
						resultOffset := b * rowsA * colsB
						MatMulRaw(t.Data[tOffset:tOffset+rowsA*colsA], other.Data, resultData[resultOffset:resultOffset+rowsA*colsB], rowsA, colsB, colsA)
					}
				}(startSlice, endSlice)
			}
			wg.Wait()
		}

		resultTensor := NewTensor(resultShape, resultData, t.RequiresGrad || other.RequiresGrad)
		if resultTensor.RequiresGrad {
			resultTensor.Creator = &MatMulOperation{t, other}
		}
		return resultTensor, nil
	}

	return nil, fmt.Errorf("MatMul operation currently only supports 2D or 4D tensors. Got %v and %v", t.Shape, other.Shape)
}

// MatMulOperation is MatMul's node in the computation graph.
type MatMulOperation struct {
	A *Tensor
	B *Tensor
}

func (op *MatMulOperation) Inputs() []*Tensor {
	return []*Tensor{op.A, op.B}
}

func (op *MatMulOperation) Backward(grad *Tensor) error {
	fmt.Fprintf(os.Stderr, "💎 MatMul Backward: grad %v, A %v, B %v\n", grad.Shape, op.A.Shape, op.B.Shape)
	// Handle 2D case
	if len(op.A.Shape) == 2 {
		// dL/dA = grad * B^T
		if op.A.RequiresGrad {
			bt, err := op.B.Transpose(0, 1)
			if err != nil {
				return fmt.Errorf("MatMul backward (2D): failed to transpose B: %w", err)
			}
			gradA, err := grad.MatMul(bt)
			if err != nil {
				return fmt.Errorf("MatMul backward (2D): failed to calculate gradA: %w", err)
			}
			if op.A.Grad == nil {
				op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
			}
			if len(op.A.Grad.Data) < len(gradA.Data) {
				return fmt.Errorf("MatMul backward (2D): gradA size %d > A.Grad size %d", len(gradA.Data), len(op.A.Grad.Data))
			}
			for i, v := range gradA.Data {
				if i >= len(op.A.Grad.Data) {
					break
				}
				op.A.Grad.Data[i] += v
			}
		}

		// dL/dB = A^T * grad
		if op.B.RequiresGrad {
			at, err := op.A.Transpose(0, 1)
			if err != nil {
				return fmt.Errorf("MatMul backward (2D): failed to transpose A: %w", err)
			}
			gradB, err := at.MatMul(grad)
			if err != nil {
				return fmt.Errorf("MatMul backward (2D): failed to calculate gradB: %w", err)
			}
			if op.B.Grad == nil {
				op.B.Grad = NewTensor(op.B.Shape, make([]float32, len(op.B.Data)), false)
			}
			if len(op.B.Grad.Data) < len(gradB.Data) {
				return fmt.Errorf("MatMul backward (2D): gradB size %d > B.Grad size %d", len(gradB.Data), len(op.B.Grad.Data))
			}
			for i, v := range gradB.Data {
				if i >= len(op.B.Grad.Data) {
					break
				}
				op.B.Grad.Data[i] += v
			}
		}
		return nil
	}

	// Handle 4D case
	if len(op.A.Shape) == 4 {
		// dL/dA = grad * B^T
		if op.A.RequiresGrad {
			bt, err := op.B.Transpose(2, 3) // Transpose inner matrices
			if err != nil {
				return fmt.Errorf("MatMul backward (4D): failed to transpose B: %w", err)
			}
			gradA, err := grad.MatMul(bt)
			if err != nil {
				return fmt.Errorf("MatMul backward (4D): failed to calculate gradA: %w", err)
			}
			if op.A.Grad == nil {
				op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
			}
			if len(op.A.Grad.Data) < len(gradA.Data) {
				return fmt.Errorf("MatMul backward (4D): gradA size %d > A.Grad size %d", len(gradA.Data), len(op.A.Grad.Data))
			}
			for i, v := range gradA.Data {
				if i >= len(op.A.Grad.Data) {
					break
				}
				op.A.Grad.Data[i] += v
			}
		}

		// dL/dB = A^T * grad
		if op.B.RequiresGrad {
			at, err := op.A.Transpose(2, 3) // Transpose inner matrices
			if err != nil {
				return fmt.Errorf("MatMul backward (4D): failed to transpose A: %w", err)
			}
			gradB, err := at.MatMul(grad)
			if err != nil {
				return fmt.Errorf("MatMul backward (4D): failed to calculate gradB: %w", err)
			}
			if op.B.Grad == nil {
				op.B.Grad = NewTensor(op.B.Shape, make([]float32, len(op.B.Data)), false)
			}
			if len(op.B.Grad.Data) < len(gradB.Data) {
				return fmt.Errorf("MatMul backward (4D): gradB size %d > B.Grad size %d", len(gradB.Data), len(op.B.Grad.Data))
			}
			for i, v := range gradB.Data {
				if i >= len(op.B.Grad.Data) {
					break
				}
				op.B.Grad.Data[i] += v
			}
		}
		return nil
	}

	// Handle 3D case
	if len(op.A.Shape) == 3 {
		// dL/dA = grad * B^T
		if op.A.RequiresGrad {
			var bt *Tensor
			var err error
			if len(op.B.Shape) == 2 {
				bt, err = op.B.Transpose(0, 1)
			} else {
				bt, err = op.B.Transpose(1, 2)
			}
			if err != nil {
				return fmt.Errorf("MatMul backward (3D): failed to transpose B: %w", err)
			}
			gradA, err := grad.MatMul(bt)
			if err != nil {
				return fmt.Errorf("MatMul backward (3D): failed to calculate gradA: %w", err)
			}
			if op.A.Grad == nil {
				op.A.Grad = NewTensor(op.A.Shape, make([]float32, len(op.A.Data)), false)
			}
			if len(op.A.Grad.Data) < len(gradA.Data) {
				return fmt.Errorf("MatMul backward (3D): gradA size %d > A.Grad size %d", len(gradA.Data), len(op.A.Grad.Data))
			}
			for i, v := range gradA.Data {
				if i >= len(op.A.Grad.Data) {
					break
				}
				op.A.Grad.Data[i] += v
			}
		}

		// dL/dB = A^T * grad
		if op.B.RequiresGrad {
			at, err := op.A.Transpose(1, 2)
			if err != nil {
				return fmt.Errorf("MatMul backward (3D): failed to transpose A: %w", err)
			}
			gradB, err := at.MatMul(grad)
			if err != nil {
				return fmt.Errorf("MatMul backward (3D): failed to calculate gradB: %w", err)
			}
			if len(op.B.Shape) == 2 {
				// If B was 2D, we need to sum gradients over the batch dimension
				gradB = sumAlongAxis(gradB, 0)
			}
			if op.B.Grad == nil {
				op.B.Grad = NewTensor(op.B.Shape, make([]float32, len(op.B.Data)), false)
			}
			if len(op.B.Grad.Data) < len(gradB.Data) {
				return fmt.Errorf("MatMul backward (3D): gradB size %d > B.Grad size %d", len(gradB.Data), len(op.B.Grad.Data))
			}
			for i, v := range gradB.Data {
				if i >= len(op.B.Grad.Data) {
					break
				}
				op.B.Grad.Data[i] += v
			}
		}
		return nil
	}

	return fmt.Errorf("MatMul backward only supports 2D or 4D tensors, got %d dimensions", len(op.A.Shape))
}
