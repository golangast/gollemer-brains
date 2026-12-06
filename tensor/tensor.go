// Package tensor provides the float32 tensor and the autograd
// operations the transformer is built from: each operation
// records its inputs and knows how to pass a gradient back
// through itself.
//
// Layer 2 of 4 (the model) — see the repository map in the README.
package tensor

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
	"unsafe"
)

// A Device is the hardware a tensor's data resides on.
type Device int

const (
	CPU Device = iota
	GPU
)

// A MatMulIterator walks the result of a matrix multiplication
// chunk by chunk, yielding each chunk's start row and column.
type MatMulIterator struct {
	resultRows int
	resultCols int

	chunkRows int
	chunkCols int

	currentI int
	currentJ int

	hasMore bool
}

func NewMatMulIterator(resultRows, resultCols, chunkRows, chunkCols int) *MatMulIterator {
	return &MatMulIterator{
		resultRows: resultRows,
		resultCols: resultCols,
		chunkRows:  chunkRows,
		chunkCols:  chunkCols,
		currentI:   0,
		currentJ:   -chunkCols, // Start before the first chunk
		hasMore:    true,
	}
}

// Next moves the iterator to the next chunk.
func (it *MatMulIterator) Next() bool {
	it.currentJ += it.chunkCols
	if it.currentJ >= it.resultCols {
		it.currentJ = 0
		it.currentI += it.chunkRows
	}
	it.hasMore = it.currentI < it.resultRows
	return it.hasMore
}

// Current returns the current starting row (i) and column (j) of the chunk.
func (it *MatMulIterator) Current() (i, j int) {
	return it.currentI, it.currentJ
}

// CurrentChunkSize returns the actual size of the current chunk.
func (it *MatMulIterator) CurrentChunkSize() (rows, cols int) {
	rows = it.chunkRows
	if it.currentI+rows > it.resultRows {
		rows = it.resultRows - it.currentI
	}
	cols = it.chunkCols
	if it.currentJ+cols > it.resultCols {
		cols = it.resultCols - it.currentJ
	}
	return rows, cols
}

// A MatMul4DIterator walks the result of a 4D batched matrix
// multiplication chunk by chunk, yielding each chunk's
// (batch, head, row, col) indices.
type MatMul4DIterator struct {
	batchSize  int
	numHeads   int
	resultRows int // rows in each 2D result slice
	resultCols int // columns in each 2D result slice

	chunkSizeRows int
	chunkSizeCols int

	currentB int // current batch
	currentH int // current head
	currentI int // current chunk's start row in the 2D slice
	currentJ int // current chunk's start column in the 2D slice
}

// NewMatMul4DIterator returns an iterator over the chunks of
// a 4D batched MatMul result, in 32×32 chunks, starting
// before the first chunk.
func NewMatMul4DIterator(batchSize, numHeads, resultRows, resultCols int) *MatMul4DIterator {
	return &MatMul4DIterator{
		batchSize:  batchSize,
		numHeads:   numHeads,
		resultRows: resultRows,
		resultCols: resultCols,

		chunkSizeRows: 32,
		chunkSizeCols: 32,

		currentB: 0,
		currentH: 0,
		currentI: 0,
		currentJ: -1, // before column 0, so the first Next lands on (0, 0, 0, 0)
	}
}

// Next advances to the next chunk and reports whether one remains.
func (it *MatMul4DIterator) Next() bool {
	it.currentJ += it.chunkSizeCols

	if it.currentJ >= it.resultCols {
		it.currentJ = 0
		it.currentI += it.chunkSizeRows

		if it.currentI >= it.resultRows {
			it.currentI = 0
			it.currentH++

			if it.currentH >= it.numHeads {
				it.currentH = 0
				it.currentB++
			}
		}
	}

	return it.currentB < it.batchSize
}

// An Operation is one node in the computation graph: it
// knows its inputs and how to pass a gradient back through
// itself.
type Operation interface {
	Inputs() []*Tensor
	Backward(grad *Tensor) error
}

// A Tensor is a multi-dimensional array of float32 values,
// plus the autograd state to train it. The gob:"-" fields
// are working state, not data: a loaded tensor rebuilds them.
type Tensor struct {
	Data         []float32
	Shape        []int
	Device       Device
	Grad         *Tensor `gob:"-"`
	Mask         *Tensor
	timidMask    []bool    `gob:"-"` // stagnant weights, one entry per parameter
	accGrads     []float32 `gob:"-"` // accumulated gradient velocity
	Creator      Operation `gob:"-"`
	RequiresGrad bool
	Operation    Operation `gob:"-"`
	IsRouter     bool      // router tensors train at a different learning rate

	needsSyncHost bool `gob:"-"`
	gpuData       any  `gob:"-"`
	gpuSync       bool `gob:"-"`
}

// GobEncode implements gob.GobEncoder. The layout is the
// shape, the data, the RequiresGrad flag, and the mask if
// any; gradients and the computation graph are not saved.
func (t *Tensor) GobEncode() ([]byte, error) {
	var buf bytes.Buffer

	shapeLen := int32(len(t.Shape))
	if err := binary.Write(&buf, binary.LittleEndian, shapeLen); err != nil {
		return nil, err
	}
	for _, dim := range t.Shape {
		if err := binary.Write(&buf, binary.LittleEndian, int32(dim)); err != nil {
			return nil, err
		}
	}

	dataLen := int32(len(t.Data))
	if err := binary.Write(&buf, binary.LittleEndian, dataLen); err != nil {
		return nil, err
	}
	if err := binary.Write(&buf, binary.LittleEndian, t.Data); err != nil {
		return nil, err
	}

	var reqGradByte byte
	if t.RequiresGrad {
		reqGradByte = 1
	}
	if err := buf.WriteByte(reqGradByte); err != nil {
		return nil, err
	}

	if t.Mask == nil {
		if err := buf.WriteByte(0); err != nil {
			return nil, err
		}
	} else {
		if err := buf.WriteByte(1); err != nil {
			return nil, err
		}
		maskBytes, err := t.Mask.GobEncode()
		if err != nil {
			return nil, err
		}
		maskLen := int32(len(maskBytes))
		if err := binary.Write(&buf, binary.LittleEndian, maskLen); err != nil {
			return nil, err
		}
		if _, err := buf.Write(maskBytes); err != nil {
			return nil, err
		}
	}

	return buf.Bytes(), nil
}

// GobDecode implements gob.GobDecoder, reading the layout
// GobEncode writes.
func (t *Tensor) GobDecode(data []byte) error {
	reader := bytes.NewReader(data)

	var shapeLen int32
	if err := binary.Read(reader, binary.LittleEndian, &shapeLen); err != nil {
		return err
	}
	t.Shape = make([]int, shapeLen)
	for i := range t.Shape {
		var dim int32
		if err := binary.Read(reader, binary.LittleEndian, &dim); err != nil {
			return err
		}
		t.Shape[i] = int(dim)
	}

	var dataLen int32
	if err := binary.Read(reader, binary.LittleEndian, &dataLen); err != nil {
		return err
	}
	t.Data = make([]float32, dataLen)
	if err := binary.Read(reader, binary.LittleEndian, t.Data); err != nil {
		return err
	}

	reqGradByte, err := reader.ReadByte()
	if err != nil {
		return err
	}
	t.RequiresGrad = reqGradByte == 1

	maskFlag, err := reader.ReadByte()
	if err != nil {
		return err
	}
	if maskFlag == 0 {
		t.Mask = nil
	} else {
		var maskLen int32
		if err := binary.Read(reader, binary.LittleEndian, &maskLen); err != nil {
			return err
		}
		maskBytes := make([]byte, maskLen)
		if _, err := reader.Read(maskBytes); err != nil {
			return err
		}
		t.Mask = &Tensor{}
		if err := t.Mask.GobDecode(maskBytes); err != nil {
			return err
		}
	}

	t.Device = CPU // decoded tensors start on the CPU
	return nil
}

// NewTensor returns a tensor with the given shape on the
// CPU. Nil data makes a zero tensor of the shape's size.
func NewTensor(shape []int, data []float32, requiresGrad bool) *Tensor {
	if data == nil {
		size := 1
		for _, dim := range shape {
			size *= dim
		}
		data = make([]float32, size)
	}
	return &Tensor{
		Data:         data,
		Shape:        shape,
		Device:       CPU,
		RequiresGrad: requiresGrad,
	}
}

// TimidMask returns the stagnant weight mask.
func (t *Tensor) TimidMask() []bool {
	return t.timidMask
}

// SetTimidMask sets the stagnant weight mask.
func (t *Tensor) SetTimidMask(mask []bool) {
	t.timidMask = mask
}

// AccGrads returns the accumulated gradients.
func (t *Tensor) AccGrads() []float32 {
	return t.accGrads
}

// SetAccGrads sets the accumulated gradients.
func (t *Tensor) SetAccGrads(grads []float32) {
	t.accGrads = grads
}

// Clone makes a deep copy of the data and shape. The copy
// starts with no gradient and no creator: a new leaf in
// the graph.
func (t *Tensor) Clone() *Tensor {
	newData := make([]float32, len(t.Data))
	copy(newData, t.Data)
	newShape := make([]int, len(t.Shape))
	copy(newShape, t.Shape)

	return &Tensor{
		Data:         newData,
		Shape:        newShape,
		Device:       t.Device,
		RequiresGrad: t.RequiresGrad,
		Grad:         nil,
		Creator:      nil,
	}
}

// SyncToHost is a no-op: no build overrides it, and the
// data callers read is already on the host.
func (t *Tensor) SyncToHost() {
}

// SetNeedsSyncHost is a no-op, like SyncToHost.
func (t *Tensor) SetNeedsSyncHost(needs bool) {
}

// ZeroGrad resets the gradient of the tensor to zeros.
func (t *Tensor) ZeroGrad() {
	if t.RequiresGrad {
		if t.Grad == nil {
			t.Grad = NewTensor(t.Shape, make([]float32, len(t.Data)), false)
		} else {
			for i := range t.Grad.Data {
				t.Grad.Data[i] = 0
			}
		}
	}
}

// L2Norm returns the L2 (Euclidean) norm of the tensor's data.
func (t *Tensor) L2Norm() float32 {
	if len(t.Data) == 0 {
		return 0
	}
	var normSq float64
	for _, v := range t.Data {
		normSq += float64(v * v)
	}
	return float32(math.Sqrt(normSq))
}

// ClipGrad performs L2-norm based gradient clipping on the tensor's data.
func (t *Tensor) ClipGrad(maxNorm float32) {
	if len(t.Data) == 0 {
		return
	}
	norm := float32(0.0)
	for _, v := range t.Data {
		norm += v * v
	}
	norm = float32(math.Sqrt(float64(norm)))
	if norm > maxNorm {
		scale := maxNorm / (norm + 1e-9)
		for i := range t.Data {
			t.Data[i] *= scale
		}
	}
}

// Inputs satisfies Operation: a tensor is a leaf, so it has
// no inputs.
func (t *Tensor) Inputs() []*Tensor {
	return []*Tensor{}
}

const UnrollFactor = 4

// Current returns the current batch, head, row, and column indices.
func (it *MatMul4DIterator) Current() (b, h, i, j int) {
	b = it.currentB
	h = it.currentH
	i = it.currentI
	j = it.currentJ
	return b, h, i, j
}

// CurrentChunkSize returns the current chunk's size; the
// last chunk in a dimension may be smaller.
func (it *MatMul4DIterator) CurrentChunkSize() (rows, cols int) {
	rows = it.chunkSizeRows
	cols = it.chunkSizeCols

	if it.currentI+rows > it.resultRows {
		rows = it.resultRows - it.currentI
	}
	if it.currentJ+cols > it.resultCols {
		cols = it.resultCols - it.currentJ
	}
	return rows, cols
}

// Next advances to the next batch/head pair and reports
// whether one remains.
func (it *BatchHeadIterator) Next() bool {
	it.currentH++
	if it.currentH >= it.numHeads {
		it.currentH = 0
		it.currentB++
	}
	return it.currentB < it.batchSize
}

// Current returns the current batch and head indices.
func (it *BatchHeadIterator) Current() (b, h int) {
	return it.currentB, it.currentH
}

// A RowIterator walks the rows of a 2D tensor.
type RowIterator struct {
	rows       int
	cols       int
	currentRow int
}

func NewRowIterator(rows, cols int) *RowIterator {
	return &RowIterator{
		rows:       rows,
		cols:       cols,
		currentRow: -1, // start before the first row
	}
}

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

// calculateStrides returns the row-major strides of a shape.
func calculateStrides(shape []int) []int {
	strides := make([]int, len(shape))
	stride := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// getCoords converts a flat index to coordinates in a shape.
func getCoords(flatIndex int, shape, strides []int) []int {
	coords := make([]int, len(shape))
	tempIdx := flatIndex
	for dim := range shape {
		coords[dim] = tempIdx / strides[dim]
		tempIdx %= strides[dim]
	}
	return coords
}

// Reshape returns a tensor with the given shape over the
// same data; nothing is copied. It errors if the element
// count would change.
func (t *Tensor) Reshape(newShape []int) (*Tensor, error) {
	newSize := 1
	for _, dim := range newShape {
		newSize *= dim
	}

	if newSize != len(t.Data) {
		return nil, fmt.Errorf("cannot reshape tensor from %v to %v: total number of elements mismatch (%d vs %d)", t.Shape, newShape, len(t.Data), newSize)
	}

	resultTensor := &Tensor{
		Data:          t.Data, // shared with t, not copied
		Shape:         newShape,
		RequiresGrad:  t.RequiresGrad,
		Device:        t.Device,
		gpuData:       t.gpuData,
		gpuSync:       t.gpuSync,
		needsSyncHost: t.needsSyncHost,
	}
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &ReshapeOperation{t, t.Shape}
	}
	return resultTensor, nil
}

// ReshapeOperation is Reshape's node in the computation graph.
type ReshapeOperation struct {
	Input    *Tensor
	OldShape []int
}

func (op *ReshapeOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *ReshapeOperation) Backward(grad *Tensor) error {
	if op.Input.RequiresGrad {
		if op.Input.Grad == nil {
			op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
		}
		if len(op.Input.Grad.Data) != len(grad.Data) {
			panic(fmt.Sprintf("ReshapeOperation Backward: Input.Grad len %d != grad len %d", len(op.Input.Grad.Data), len(grad.Data)))
		}
		for i, v := range grad.Data {
			op.Input.Grad.Data[i] += v
		}
	}
	return nil
}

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

// Backward performs backpropagation starting from this tensor.
func (t *Tensor) Backward(grad *Tensor) error {
	topo := []*Tensor{}
	visited := map[*Tensor]bool{}
	stack := []*Tensor{}

	stack = append(stack, t)

	for len(stack) > 0 {
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]

		if v == nil || visited[v] {
			continue
		}
		visited[v] = true

		if v.Creator != nil {
			for _, child := range v.Creator.Inputs() {
				if !visited[child] {
					stack = append(stack, child)
				}
			}
		}
		topo = append(topo, v)
	}

	// The DFS above collects the order backwards; reverse it.
	for i, j := 0, len(topo)-1; i < j; i, j = i+1, j-1 {
		topo[i], topo[j] = topo[j], topo[i]
	}

	for _, v := range topo {
		if v.Grad == nil {
			v.Grad = NewTensor(v.Shape, make([]float32, len(v.Data)), false)
		}
	}

	// Seed the output's gradient with the incoming one.
	if t.Grad == nil {
		t.Grad = NewTensor(t.Shape, make([]float32, len(t.Data)), false)
	}
	copy(t.Grad.Data, grad.Data)

	for i := len(topo) - 1; i >= 0; i-- {
		v := topo[i]
		if v.Creator != nil {

			err := v.Creator.Backward(v.Grad)
			if err != nil {
				return fmt.Errorf("error during backward pass for tensor with shape %v: %w", v.Shape, err)
			}
		}
	}
	return nil
}

// BatchHeadIterator iterates over the batch and head dimensions of a 4D tensor.
type BatchHeadIterator struct {
	batchSize int
	numHeads  int
	currentB  int
	currentH  int
}

// NewBatchHeadIterator creates a new iterator for 4D tensor batches and heads.
func NewBatchHeadIterator(batchSize, numHeads int) *BatchHeadIterator {
	return &BatchHeadIterator{
		batchSize: batchSize,
		numHeads:  numHeads,
		currentB:  0,
		currentH:  -1, // Start before the first head to make the first call to Next() correct.
	}
}

// Slice returns a new tensor holding the part of t along
// axis from start (inclusive) to end (exclusive).
func (t *Tensor) Slice(axis, start, end int) (*Tensor, error) {
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}
	if start < 0 || end > t.Shape[axis] || start > end {
		return nil, fmt.Errorf("invalid slice indices for axis %d: start %d, end %d for dimension size %d", axis, start, end, t.Shape[axis])
	}

	newShape := make([]int, len(t.Shape))
	copy(newShape, t.Shape)
	newShape[axis] = end - start

	newTensor := NewTensor(newShape, nil, t.RequiresGrad)
	if newTensor.RequiresGrad {
		newTensor.Creator = &SliceOperation{t, axis, start, end}
	}

	strides := make([]int, len(t.Shape))
	stride := 1
	for i := len(t.Shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= t.Shape[i]
	}

	newStrides := make([]int, len(newShape))
	newStride := 1
	for i := len(newShape) - 1; i >= 0; i-- {
		newStrides[i] = newStride
		newStride *= newShape[i]
	}

	newSize := 1
	for _, dim := range newShape {
		newSize *= dim
	}

	for i := 0; i < newSize; i++ {
		newCoords := make([]int, len(newShape))
		tempIdx := i
		for dim := range newShape {
			newCoords[dim] = tempIdx / newStrides[dim]
			tempIdx %= newStrides[dim]
		}

		originalCoords := make([]int, len(t.Shape))
		copy(originalCoords, newCoords)
		originalCoords[axis] += start

		originalFlatIndex := 0
		for dim := 0; dim < len(t.Shape); dim++ {
			originalFlatIndex += originalCoords[dim] * strides[dim]
		}

		newTensor.Data[i] = t.Data[originalFlatIndex]
	}

	return newTensor, nil
}

// SliceOperation is Slice's node in the computation graph.
type SliceOperation struct {
	Input *Tensor
	Axis  int
	Start int
	End   int
}

func (op *SliceOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SliceOperation) Backward(grad *Tensor) error {
	if op.Input.RequiresGrad {
		if op.Input.Grad == nil {
			op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
		}

		inputStrides := calculateStrides(op.Input.Shape)
		gradStrides := calculateStrides(grad.Shape)

		gradSize := 1
		for _, dim := range grad.Shape {
			gradSize *= dim
		}

		for i := 0; i < gradSize; i++ {
			if i >= len(grad.Data) {
				break
			}
			gradCoords := getCoords(i, grad.Shape, gradStrides)

			originalCoords := make([]int, len(op.Input.Shape))
			copy(originalCoords, gradCoords)
			originalCoords[op.Axis] += op.Start

			originalFlatIndex := 0
			for dim := 0; dim < len(op.Input.Shape); dim++ {
				originalFlatIndex += originalCoords[dim] * inputStrides[dim]
			}

			if originalFlatIndex >= 0 && originalFlatIndex < len(op.Input.Grad.Data) {
				op.Input.Grad.Data[originalFlatIndex] += grad.Data[i]
			}
		}
	}
	return nil
}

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

// Select returns a one-element tensor holding the element
// at index; the gradient flows back to that element.
func (t *Tensor) Select(index int) (*Tensor, error) {
	if index < 0 || index >= len(t.Data) {
		return nil, fmt.Errorf("index out of bounds: %d for tensor of size %d", index, len(t.Data))
	}

	resultTensor := NewTensor([]int{1}, []float32{t.Data[index]}, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &SelectOperation{t, index}
	}
	return resultTensor, nil
}

// SelectOperation is Select's node in the computation graph.
type SelectOperation struct {
	Input *Tensor
	Index int
}

func (op *SelectOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SelectOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}
	// Only the selected element receives gradient.
	op.Input.Grad.Data[op.Index] += grad.Data[0]
	return nil
}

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

// Get returns the element at the given indices. It panics
// if the indices do not match the shape.
func (t *Tensor) Get(indices []int) float32 {
	if len(indices) != len(t.Shape) {
		panic(fmt.Sprintf("Get: number of indices %d does not match tensor dimensions %d", len(indices), len(t.Shape)))
	}
	strides := calculateStrides(t.Shape)
	flatIndex := 0
	for i, index := range indices {
		if index < 0 || index >= t.Shape[i] {
			panic(fmt.Sprintf("Get: index %d out of bounds for dimension %d (size %d)", index, i, t.Shape[i]))
		}
		flatIndex += index * strides[i]
	}
	return t.Data[flatIndex]
}

// Set writes value at the given indices, with the same
// panics as Get.
func (t *Tensor) Set(indices []int, value float32) {
	if len(indices) != len(t.Shape) {
		panic(fmt.Sprintf("Set: number of indices %d does not match tensor dimensions %d", len(indices), len(t.Shape)))
	}
	strides := calculateStrides(t.Shape)
	flatIndex := 0
	for i, index := range indices {
		if index < 0 || index >= t.Shape[i] {
			panic(fmt.Sprintf("Set: index %d out of bounds for dimension %d (size %d)", index, i, t.Shape[i]))
		}
		flatIndex += index * strides[i]
	}
	t.Data[flatIndex] = value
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

// Sum returns the sum of all elements in a tensor along a given axis.
func (t *Tensor) Sum(axis int) (*Tensor, error) {
	t.ToCPU()
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	newShape := make([]int, 0, len(t.Shape)-1)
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

	// Treat the shape as [prefix, axis, suffix] and walk it
	// directly: O(N), no coordinate math.
	prefix := 1
	for i := 0; i < axis; i++ {
		prefix *= t.Shape[i]
	}
	axisDim := t.Shape[axis]
	suffix := 1
	for i := axis + 1; i < len(t.Shape); i++ {
		suffix *= t.Shape[i]
	}

	for p := 0; p < prefix; p++ {
		pOffset := p * axisDim * suffix
		pResultOffset := p * suffix
		for a := 0; a < axisDim; a++ {
			aOffset := a * suffix
			for s := 0; s < suffix; s++ {
				newData[pResultOffset+s] += t.Data[pOffset+aOffset+s]
			}
		}
	}

	resultTensor := NewTensor(newShape, newData, t.RequiresGrad)
	if resultTensor.RequiresGrad {
		resultTensor.Creator = &SumOperation{t, axis}
	}
	return resultTensor, nil
}

// SumOperation is Sum's node in the computation graph.
type SumOperation struct {
	Input *Tensor
	Axis  int
}

func (op *SumOperation) Inputs() []*Tensor {
	return []*Tensor{op.Input}
}

func (op *SumOperation) Backward(grad *Tensor) error {
	if !op.Input.RequiresGrad {
		return nil
	}
	if op.Input.Grad == nil {
		op.Input.Grad = NewTensor(op.Input.Shape, make([]float32, len(op.Input.Data)), false)
	}

	// Sum's gradient broadcasts the incoming gradient back
	// along the summed axis: every input position reads the
	// gradient at its coordinates with the axis dropped.
	inputStrides := calculateStrides(op.Input.Shape)
	gradStrides := calculateStrides(grad.Shape)

	for i := 0; i < len(op.Input.Data); i++ {
		inputCoords := getCoords(i, op.Input.Shape, inputStrides)

		gradCoords := make([]int, 0, len(grad.Shape))
		for dim := 0; dim < len(op.Input.Shape); dim++ {
			if dim != op.Axis {
				gradCoords = append(gradCoords, inputCoords[dim])
			}
		}

		gradIndex := 0
		if len(gradCoords) > 0 {
			for j, coord := range gradCoords {
				gradIndex += coord * gradStrides[j]
			}
		}

		op.Input.Grad.Data[i] += grad.Data[gradIndex]
	}

	return nil
}

// Mean returns the mean of all elements in a tensor along a given axis.
func (t *Tensor) Mean(axis int) (*Tensor, error) {
	t.ToCPU()
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	summed, err := t.Sum(axis)
	if err != nil {
		return nil, fmt.Errorf("failed to sum tensor for mean calculation: %w", err)
	}

	dimSize := float32(t.Shape[axis])
	mean, err := summed.DivScalar(dimSize)
	if err != nil {
		return nil, fmt.Errorf("failed to divide tensor for mean calculation: %w", err)
	}

	return mean, nil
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

// GetSlice returns the slice at index along axis, keeping
// the axis with size 1: a [2, 3, 4] tensor's GetSlice(0, 1)
// has shape [1, 3, 4].
func (t *Tensor) GetSlice(axis, index int) (*Tensor, error) {
	return t.Slice(axis, index, index+1)
}

// SetSlice writes src into the slice at index along axis;
// src must have the slice's shape — [1, 3, 4] for a
// [2, 3, 4] tensor's SetSlice(0, 1, src).
func (t *Tensor) SetSlice(axis, index int, src *Tensor) error {
	if axis < 0 || axis >= len(t.Shape) {
		return fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}
	if index < 0 || index >= t.Shape[axis] {
		return fmt.Errorf("index %d out of bounds for axis %d with size %d", index, axis, t.Shape[axis])
	}

	expectedSrcShape := make([]int, len(t.Shape))
	copy(expectedSrcShape, t.Shape)
	expectedSrcShape[axis] = 1

	if !compareShapes(src.Shape, expectedSrcShape) {
		return fmt.Errorf("source tensor shape %v is incompatible with expected slice shape %v", src.Shape, expectedSrcShape)
	}

	strides := calculateStrides(t.Shape)
	startFlatIndex := index * strides[axis]

	// Simplified copy: it assumes the slice is contiguous in
	// memory from the start index.
	copy(t.Data[startFlatIndex:startFlatIndex+len(src.Data)], src.Data)

	return nil
}

// Squeeze removes a dimension of size 1 from the shape of a tensor.
func (t *Tensor) Squeeze(axis int) (*Tensor, error) {
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	if t.Shape[axis] != 1 {
		// Return a copy of the original tensor if the dimension to squeeze is not 1
		return t.Clone(), nil
	}

	newShape := make([]int, 0, len(t.Shape)-1)
	for i, dim := range t.Shape {
		if i != axis {
			newShape = append(newShape, dim)
		}
	}
	if len(newShape) == 0 {
		newShape = []int{1}
	}

	return t.Reshape(newShape)
}

// Concat concatenates tensors along axis. All must have
// the same shape except along that axis.
func Concat(tensors []*Tensor, axis int) (*Tensor, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("Concat requires at least one tensor")
	}

	if axis < 0 || axis >= len(tensors[0].Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, tensors[0].Shape)
	}

	newShape := make([]int, len(tensors[0].Shape))
	copy(newShape, tensors[0].Shape)
	totalSize := 0
	concatDimSize := 0

	for i, t := range tensors {
		if i > 0 && !compareShapesExceptAxis(tensors[0].Shape, t.Shape, axis) {
			return nil, fmt.Errorf("mismatched shapes for concatenation along axis %d: %v and %v", axis, tensors[0].Shape, t.Shape)
		}
		concatDimSize += t.Shape[axis]
		totalSize += len(t.Data)
	}
	newShape[axis] = concatDimSize

	newData := make([]float32, totalSize)

	if axis == 0 {
		// Axis 0: the pieces are already contiguous.
		currentOffset := 0
		for _, t := range tensors {
			copy(newData[currentOffset:], t.Data)
			currentOffset += len(t.Data)
		}
	} else {
		// Other axes: place each element by coordinates.
		outStrides := calculateStrides(newShape)
		currentAxisOffset := 0
		for _, t := range tensors {
			tStrides := calculateStrides(t.Shape)
			for i := 0; i < len(t.Data); i++ {
				coords := getCoords(i, t.Shape, tStrides)
				outCoords := make([]int, len(newShape))
				copy(outCoords, coords)
				outCoords[axis] += currentAxisOffset

				outIdx := 0
				for dim := range newShape {
					outIdx += outCoords[dim] * outStrides[dim]
				}
				newData[outIdx] = t.Data[i]
			}
			currentAxisOffset += t.Shape[axis]
		}
	}

	resultTensor := NewTensor(newShape, newData, false)
	for _, t := range tensors {
		if t.RequiresGrad {
			resultTensor.RequiresGrad = true
			resultTensor.Creator = &ConcatOperation{InputTensors: tensors, Axis: axis}
			break
		}
	}

	return resultTensor, nil
}

// ConcatOperation is Concat's node in the computation graph.
type ConcatOperation struct {
	InputTensors []*Tensor
	Axis         int
}

func (op *ConcatOperation) Inputs() []*Tensor {
	return op.InputTensors
}

func (op *ConcatOperation) Backward(grad *Tensor) error {
	currentOffset := 0
	for _, inputTensor := range op.InputTensors {
		if inputTensor.RequiresGrad {
			sliceSize := 1
			for i, dim := range inputTensor.Shape {
				if i != op.Axis {
					sliceSize *= dim
				}
			}
			sliceSize *= inputTensor.Shape[op.Axis]

			gradSlice, err := grad.Slice(op.Axis, currentOffset, currentOffset+inputTensor.Shape[op.Axis])
			if err != nil {
				return fmt.Errorf("error slicing gradient for concat backward: %w", err)
			}

			if inputTensor.Grad == nil {
				inputTensor.Grad = NewTensor(inputTensor.Shape, make([]float32, len(inputTensor.Data)), false)
			}
			// Assumes the gradient slice is contiguous, like
			// the forward copy.
			copy(inputTensor.Grad.Data, gradSlice.Data)
		}
		currentOffset += inputTensor.Shape[op.Axis]
	}
	return nil
}

// compareShapesExceptAxis reports whether two shapes agree
// everywhere except possibly along ignoredAxis.
func compareShapesExceptAxis(s1, s2 []int, ignoredAxis int) bool {
	if len(s1) != len(s2) {
		return false
	}
	for i := range s1 {
		if i == ignoredAxis {
			continue
		}
		if s1[i] != s2[i] {
			return false
		}
	}
	return true
}

// Split splits a tensor along axis into chunks of the given
// sizes; the sizes must add up to the tensor's size along
// that axis.
func Split(t *Tensor, axis int, splitSizes []int) ([]*Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("Split: input tensor is nil")
	}
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	totalSplitSize := 0
	for _, size := range splitSizes {
		totalSplitSize += size
	}

	if totalSplitSize != t.Shape[axis] {
		return nil, fmt.Errorf("sum of split sizes (%d) does not match tensor dimension along axis %d (%d)", totalSplitSize, axis, t.Shape[axis])
	}

	var resultTensors []*Tensor
	currentStart := 0
	for _, size := range splitSizes {
		end := currentStart + size
		slicedTensor, err := t.Slice(axis, currentStart, end)
		if err != nil {
			return nil, fmt.Errorf("error slicing tensor during split: %w", err)
		}
		resultTensors = append(resultTensors, slicedTensor)
		currentStart = end
	}

	return resultTensors, nil
}

// SplitOperation is Split's node in the computation graph.
type SplitOperation struct {
	InputTensor *Tensor
	Axis        int
	SplitSizes  []int
}

func (op *SplitOperation) Inputs() []*Tensor {
	return []*Tensor{op.InputTensor}
}

func (op *SplitOperation) Backward(grad *Tensor) error {
	if !op.InputTensor.RequiresGrad {
		return nil
	}
	if op.InputTensor.Grad == nil {
		op.InputTensor.Grad = NewTensor(op.InputTensor.Shape, make([]float32, len(op.InputTensor.Data)), false)
	}

	// This backward is a simplification, not the true split
	// gradient. A true one is dL/dt = Concat of one gradient
	// per output, but the Operation interface passes a single
	// grad — so the incoming gradient, taken to be for the
	// whole original tensor, is passed through to the input.
	// Revisit if multi-output operations ever get per-output
	// gradients.

	if len(op.InputTensor.Grad.Data) != len(grad.Data) {
		return fmt.Errorf("mismatched gradient data length for split backward: %d vs %d", len(op.InputTensor.Grad.Data), len(grad.Data))
	}
	for i := range grad.Data {
		op.InputTensor.Grad.Data[i] += grad.Data[i]
	}

	return nil
}

// Next moves the iterator to the next row.
func (it *RowIterator) Next() bool {
	it.currentRow++
	return it.currentRow < it.rows
}

// Current returns the current row index.
func (it *RowIterator) Current() int {
	return it.currentRow
}

// GetRow returns a slice representing the data of the current row.
func (it *RowIterator) GetRow(data []float32) []float32 {
	start := it.currentRow * it.cols
	end := start + it.cols
	return data[start:end]
}

// SetRow sets the data of the current row from a slice.
func (it *RowIterator) SetRow(data []float32, rowData []float32) {
	start := it.currentRow * it.cols
	end := start + it.cols
	copy(data[start:end], rowData)
}

// Argmax returns the indices of the maximum values along an axis.
func (t *Tensor) Argmax(axis int) (*Tensor, error) {
	if axis < 0 {
		axis = len(t.Shape) + axis
	}
	if axis < 0 || axis >= len(t.Shape) {
		return nil, fmt.Errorf("axis %d out of bounds for tensor with shape %v", axis, t.Shape)
	}

	newShape := make([]int, 0, len(t.Shape)-1)
	for i, dim := range t.Shape {
		if i != axis {
			newShape = append(newShape, dim)
		}
	}
	if len(newShape) == 0 {
		newShape = []int{1}
	}

	newSize := 1
	for _, dim := range newShape {
		newSize *= dim
	}
	newData := make([]float32, newSize)

	strides := calculateStrides(t.Shape)
	newStrides := calculateStrides(newShape)

	for i := 0; i < newSize; i++ {
		newCoords := getCoords(i, newShape, newStrides)

		maxVal := float32(-math.MaxFloat32)
		maxIndex := 0

		for k := 0; k < t.Shape[axis]; k++ {
			oldCoords := make([]int, len(t.Shape))
			// copy newCoords to oldCoords, inserting k at the axis
			newCoordIdx := 0
			for oldCoordIdx := 0; oldCoordIdx < len(t.Shape); oldCoordIdx++ {
				if oldCoordIdx == axis {
					oldCoords[oldCoordIdx] = k
				} else {
					if newCoordIdx < len(newCoords) {
						oldCoords[oldCoordIdx] = newCoords[newCoordIdx]
						newCoordIdx++
					}
				}
			}

			flatIndex := 0
			for d, c := range oldCoords {
				flatIndex += c * strides[d]
			}

			if t.Data[flatIndex] > maxVal {
				maxVal = t.Data[flatIndex]
				maxIndex = k
			}
		}
		newData[i] = float32(maxIndex)
	}

	return NewTensor(newShape, newData, false), nil
}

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

// ApplyTemperature scales the tensor elements by 1/temperature.
func (t *Tensor) ApplyTemperature(temperature float32) {
	if temperature == 0 {
		return
	}
	invTemp := float32(1.0) / temperature
	MulScalar(t.Data, invTemp, t.Data)
}

// ApplyRepetitionPenalty applies a penalty to the logits of tokens that have already appeared.
func (t *Tensor) ApplyRepetitionPenalty(indices []int, penalty float32) {
	for _, idx := range indices {
		if idx >= 0 && idx < len(t.Data) {
			if t.Data[idx] < 0 {
				t.Data[idx] *= penalty
			} else {
				t.Data[idx] /= penalty
			}
		}
	}
}

type indexValue struct {
	Index int
	Value float32
}

// SampleTopP performs nucleus (top-p) sampling on the
// tensor, assumed to be logits.
func (t *Tensor) SampleTopP(p float32) (int, error) {
	probs, err := t.Softmax(len(t.Shape) - 1)
	if err != nil {
		return 0, err
	}

	pairs := make([]indexValue, len(probs.Data))
	for i, v := range probs.Data {
		pairs[i] = indexValue{Index: i, Value: v}
	}

	sort.Slice(pairs, func(i, j int) bool {
		return pairs[i].Value > pairs[j].Value
	})

	var cumulativeProb float32
	cutoffIndex := len(pairs) - 1
	for i, pair := range pairs {
		cumulativeProb += pair.Value
		if cumulativeProb >= p {
			cutoffIndex = i
			break
		}
	}

	filteredProbs := make([]float32, cutoffIndex+1)
	var sumFiltered float32
	for i := 0; i <= cutoffIndex; i++ {
		filteredProbs[i] = pairs[i].Value
		sumFiltered += pairs[i].Value
	}

	// Draw against the filtered mass, which renormalizes it.
	r := rand.Float32() * sumFiltered
	var currentSum float32
	for i, prob := range filteredProbs {
		currentSum += prob
		if r <= currentSum {
			return pairs[i].Index, nil
		}
	}

	return pairs[0].Index, nil // Fallback
}

// AddJitter injects small random noise into the tensor's data.
func (t *Tensor) AddJitter(scale float32) {
	if t == nil {
		return
	}
	for i := range t.Data {
		t.Data[i] += (rand.Float32()*2 - 1.0) * scale
	}
}

// ApplyJitter is an alias for AddJitter.
func (t *Tensor) ApplyJitter(scale float32) {
	t.AddJitter(scale)
}

// CopyFrom copies data from another tensor into this one.
func (t *Tensor) CopyFrom(other *Tensor) {
	if t == nil || other == nil {
		return
	}
	if len(t.Data) == len(other.Data) {
		copy(t.Data, other.Data)
	}
}

// MultiplyScalar multiplies each element in the tensor by a scalar.
func (t *Tensor) MultiplyScalar(s float32) *Tensor {
	if t == nil {
		return nil
	}
	newData := make([]float32, len(t.Data))
	for i, v := range t.Data {
		newData[i] = v * s
	}
	return NewTensor(t.Shape, newData, false)
}

// Scale is an alias for MultiplyScalar.
func (t *Tensor) Scale(s float32) *Tensor {
	return t.MultiplyScalar(s)
}

// Expand broadcasts the current tensor to a larger shape by repeating data.
func (t *Tensor) Expand(shape []int) *Tensor {
	if t == nil {
		return nil
	}
	totalSize := 1
	for _, s := range shape {
		totalSize *= s
	}
	newData := make([]float32, totalSize)
	for i := 0; i < totalSize; i++ {
		newData[i] = t.Data[i%len(t.Data)]
	}
	return NewTensor(shape, newData, false)
}
