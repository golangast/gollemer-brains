package tensor

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

// Gather returns the rows of a 2D tensor picked by indices:
// result row i is row indices[i] of t. (MoE gathers from
// [batch*seq, dim] this way.)
func (t *Tensor) Gather(indices []int) (*Tensor, error) {
	if len(t.Shape) != 2 {
		return nil, fmt.Errorf("Gather currently only supports 2D tensors, got shape %v", t.Shape)
	}
	cols := t.Shape[1]

	newShape := []int{len(indices), cols}
	newData := make([]float32, len(indices)*cols)

	numWorkers := runtime.NumCPU()
	if len(indices) < 128 {
		numWorkers = 1
	}
	indicesPerWorker := (len(indices) + numWorkers - 1) / numWorkers

	var wg sync.WaitGroup
	for w := 0; w < numWorkers; w++ {
		start := w * indicesPerWorker
		end := (w + 1) * indicesPerWorker
		if start >= len(indices) {
			break
		}
		if end > len(indices) {
			end = len(indices)
		}

		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			for i := s; i < e; i++ {
				idx := indices[i]
				srcRow := t.Data[idx*cols : (idx+1)*cols]
				dstRow := newData[i*cols : (i+1)*cols]

				// Unrolled row copy
				k := 0
				for ; k <= cols-4; k += 4 {
					dstRow[k] = srcRow[k]
					dstRow[k+1] = srcRow[k+1]
					dstRow[k+2] = srcRow[k+2]
					dstRow[k+3] = srcRow[k+3]
				}
				for ; k < cols; k++ {
					dstRow[k] = srcRow[k]
				}
			}
		}(start, end)
	}
	wg.Wait()

	resultTensor := NewTensor(newShape, newData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &GatherOperation{Input: t, Indices: indices}
	}
	return resultTensor, nil
}

// GatherOperation is Gather's node in the computation graph.
type GatherOperation struct {
	Input   *Tensor
	Indices []int
}

func (op *GatherOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *GatherOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if grad == nil {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}

	// Scatter-add the gradients back to the input rows.
	cols := op.Input.Shape[1]
	numIndices := len(op.Indices)

	numWorkers := runtime.NumCPU()
	if numIndices < 128 {
		numWorkers = 1
	}
	indicesPerWorker := (numIndices + numWorkers - 1) / numWorkers

	var wg sync.WaitGroup
	for w := 0; w < numWorkers; w++ {
		start := w * indicesPerWorker
		end := (w + 1) * indicesPerWorker
		if start >= numIndices {
			break
		}
		if end > numIndices {
			end = numIndices
		}

		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			for i := s; i < e; i++ {
				idx := op.Indices[i]
				gradRow := grad.Data[i*cols : (i+1)*cols]
				inputGradRow := op.Input.Grad.Data[idx*cols : (idx+1)*cols]

				// Unrolled Atomic Add
				k := 0
				for ; k <= cols-4; k += 4 {
					AtomicAddFloat32(&inputGradRow[k], gradRow[k])
					AtomicAddFloat32(&inputGradRow[k+1], gradRow[k+1])
					AtomicAddFloat32(&inputGradRow[k+2], gradRow[k+2])
					AtomicAddFloat32(&inputGradRow[k+3], gradRow[k+3])
				}
				for ; k < cols; k++ {
					AtomicAddFloat32(&inputGradRow[k], gradRow[k])
				}
			}
		}(start, end)
	}
	wg.Wait()
	return nil
}

// AtomicAddFloat32 adds delta to *val atomically, with a
// compare-and-swap loop: there is no atomic float add.
func AtomicAddFloat32(val *float32, delta float32) {
	for {
		old := math.Float32bits(*val)
		new := math.Float32bits(math.Float32frombits(old) + delta)
		if atomic.CompareAndSwapUint32((*uint32)(unsafe.Pointer(val)), old, new) {
			return
		}
	}
}
