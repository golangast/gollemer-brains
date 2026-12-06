package tensor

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
