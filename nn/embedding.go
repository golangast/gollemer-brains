package nn

import (
	"encoding/gob"
	"fmt"
	"log"
	"math"
	"math/rand"
	"time"

	. "github.com/golangast/gollemer-brains/tensor"
)

// tenThousand is the base of the sinusoidal positional encoding.
const tenThousand = 10000.0

// An Embedding is a token embedding layer: a lookup table from
// token IDs to vectors.
type Embedding struct {
	RequiresGrad    bool
	DimModel        int
	VocabSize       int
	Weight          *Tensor
	ControlTokenIDs map[int]bool // Control/prefix tokens, scaled down in Forward and Backward

	// Saved by Forward for Backward.
	inputTokenIDs []int
	inputShape    []int
	inputTensor   *Tensor
}

// A PositionalEmbedding adds a fixed sinusoidal position vector
// to each position of its input.
type PositionalEmbedding struct {
	MaxSequenceLength  int
	DimModel           int
	PositionEmbeddings *Tensor // Not learnable

	// Saved by Forward for Backward.
	inputTensor *Tensor
}

// NewEmbedding creates an Embedding with weights drawn
// uniformly from [-0.1, 0.1].
func NewEmbedding(vocabSize, dimModel int) *Embedding {
	weightsShape := []int{vocabSize, dimModel}
	weightsData := make([]float32, vocabSize*dimModel)
	for i := range weightsData {
		weightsData[i] = (rand.Float32()*2 - 1) * 0.1
	}
	weights := NewTensor(weightsShape, weightsData, true)
	weights.RequiresGrad = true

	return &Embedding{
		Weight:          weights,
		DimModel:        dimModel,
		VocabSize:       vocabSize,
		ControlTokenIDs: make(map[int]bool),
	}
}

// LoadPretrainedWeights copies pretrained vectors into the
// weight table, one per token ID. A vector longer than DimModel
// is truncated; a token ID outside the vocabulary is skipped.
func (e *Embedding) LoadPretrainedWeights(weights map[int][]float32) {
	for tokenID, vector := range weights {
		if tokenID >= e.VocabSize {
			continue
		}
		offset := tokenID * e.DimModel
		copyLen := min(len(vector), e.DimModel)
		copy(e.Weight.Data[offset:offset+copyLen], vector[:copyLen])
	}
}

// Parameters returns all learnable parameters of the layer.
func (e *Embedding) Parameters() []*Tensor {
	return []*Tensor{e.Weight}
}

// ToGPU moves the layer's parameters to the GPU.
func (e *Embedding) ToGPU() {
	if e.Weight != nil {
		e.Weight.ToGPU()
	}
}

// ClearState clears the intermediate states to free memory.
func (e *Embedding) ClearState() {
	if e.inputTensor != nil {
		e.inputTensor.Release()
	}
	e.inputTensor = nil
	e.inputTokenIDs = nil
}

// SetInput records the input for Backward, for callers that
// reuse the layer in a loop (an RNN, say) instead of calling
// Forward each step.
func (e *Embedding) SetInput(input *Tensor) {
	e.inputShape = input.Shape
	e.inputTensor = input
	if e.inputTokenIDs == nil || len(e.inputTokenIDs) != len(input.Data) {
		e.inputTokenIDs = make([]int, len(input.Data))
	}
	for i, v := range input.Data {
		e.inputTokenIDs[i] = int(v)
	}
}

// Backward accumulates grad into the weight rows of the tokens
// Forward saw: each token's row collects the gradients of every
// position where the token appeared. Control tokens accumulate
// at 0.1 scale, matching Forward.
func (e *Embedding) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if e.Weight == nil || !e.Weight.RequiresGrad {
		log.Printf("Embedding.Backward: Embedding weights do not require gradients. Returning.\n")
		return nil
	}
	if e.inputTokenIDs == nil || len(e.inputTokenIDs) != len(grad.Data)/e.Weight.Shape[1] {
		return fmt.Errorf("Embedding backward called before forward or with mismatched input/gradient shapes")
	}

	vocabSize := e.Weight.Shape[0]
	dimModel := e.Weight.Shape[1]
	batchSize := e.inputShape[0]
	seqLength := e.inputShape[1]

	if e.Weight.Grad == nil {
		e.Weight.Grad = NewTensor(e.Weight.Shape, make([]float32, len(e.Weight.Data)), false)
		e.Weight.Grad.RequiresGrad = false
	}

	// grad has the shape of Forward's output:
	// [batchSize, seqLength, dimModel], walked flat.
	gradFlatIndex := 0
	for i := range batchSize {
		for j := range seqLength {
			tokenID := e.inputTokenIDs[i*seqLength+j]
			if tokenID < 0 || tokenID >= vocabSize {
				// Cannot happen after a clean Forward; check anyway.
				log.Printf("Warning: Invalid token ID %d encountered during Embedding backward.\n", tokenID)
				continue
			}

			embeddingGradStart := tokenID * dimModel
			gradVectorStart := gradFlatIndex

			scale := float32(1.0)
			if e.ControlTokenIDs != nil && e.ControlTokenIDs[tokenID] {
				scale = 0.1
			}

			for k := range dimModel {
				if embeddingGradStart+k >= len(e.Weight.Grad.Data) || gradVectorStart+k >= len(grad.Data) || embeddingGradStart+k < 0 || gradVectorStart+k < 0 {
					return fmt.Errorf("gradient data index out of bounds during Embedding backward accumulation")
				}
				e.Weight.Grad.Data[embeddingGradStart+k] += grad.Data[gradVectorStart+k] * scale
			}

			gradFlatIndex += dimModel
		}
	}
	return nil
}

// Backward passes grad through to the input: the position
// vectors are fixed, so there is nothing else to update.
func (pe *PositionalEmbedding) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if pe.inputTensor != nil && pe.inputTensor.RequiresGrad {
		if pe.inputTensor.Grad == nil {
			pe.inputTensor.Grad = NewTensor(pe.inputTensor.Shape, make([]float32, len(pe.inputTensor.Data)), false)
		}
		for i := range grad.Data {
			pe.inputTensor.Grad.Data[i] += grad.Data[i]
		}
	}

	return nil
}

// Parameters returns the position tensor only if it was
// explicitly made learnable; by default there are none.
func (pe *PositionalEmbedding) Parameters() []*Tensor {
	if pe.PositionEmbeddings != nil && pe.PositionEmbeddings.RequiresGrad {
		return []*Tensor{pe.PositionEmbeddings}
	}
	return []*Tensor{}
}

// ToGPU moves the layer's parameters to the GPU.
func (pe *PositionalEmbedding) ToGPU() {
	if pe.PositionEmbeddings != nil {
		pe.PositionEmbeddings.ToGPU()
	}
}

// ClearState clears the intermediate states to free memory.
func (pe *PositionalEmbedding) ClearState() {
	if pe.inputTensor != nil {
		pe.inputTensor.Release()
	}
	pe.inputTensor = nil
}

// Inputs returns the stored input tensor, or nothing: the
// input is token IDs, not a node in the backprop graph.
func (e *Embedding) Inputs() []*Tensor {
	if e.inputTensor != nil {
		return []*Tensor{e.inputTensor}
	}
	return []*Tensor{}
}

func (pe *PositionalEmbedding) Inputs() []*Tensor {
	return []*Tensor{pe.inputTensor}
}

// Forward looks up the embedding of each token ID in inputIDs,
// a [batchSize, seqLength] tensor whose elements are token IDs.
// The result is [batchSize, seqLength, DimModel].
func (e *Embedding) Forward(inputIDs *Tensor) (*Tensor, error) {
	if len(inputIDs.Shape) != 2 {
		return nil, fmt.Errorf("embedding input must be 2D, got %v", inputIDs.Shape)
	}

	// Save the IDs for Backward.
	e.inputShape = inputIDs.Shape
	e.inputTensor = inputIDs
	if e.inputTokenIDs == nil || len(e.inputTokenIDs) != len(inputIDs.Data) {
		e.inputTokenIDs = make([]int, len(inputIDs.Data))
	}

	batchSize := inputIDs.Shape[0]
	seqLength := inputIDs.Shape[1]

	outputShape := []int{batchSize, seqLength, e.DimModel}
	outputData := make([]float32, batchSize*seqLength*e.DimModel)

	for i, idAsFloat := range inputIDs.Data {
		tokenID := int(idAsFloat)
		e.inputTokenIDs[i] = tokenID

		// An out-of-vocabulary ID (a vocab mismatch between two
		// models sharing this layer) falls back to UNK, token 1,
		// or to 0 when the vocabulary is too small even for that.
		if tokenID < 0 || tokenID >= e.VocabSize {
			log.Printf("Warning: token ID %d is out of vocabulary range [0, %d). Forcing fallback to UNK.", tokenID, e.VocabSize)
			tokenID = 1
			if tokenID >= e.VocabSize {
				tokenID = 0
			}
		}

		weightsOffset := tokenID * e.DimModel
		outputOffset := i * e.DimModel
		copy(outputData[outputOffset:outputOffset+e.DimModel], e.Weight.Data[weightsOffset:weightsOffset+e.DimModel])

		// Control tokens are scaled down so a prefix cannot
		// overpower the tokens that carry the meaning.
		if e.ControlTokenIDs != nil && e.ControlTokenIDs[tokenID] {
			for d := 0; d < e.DimModel; d++ {
				outputData[outputOffset+d] *= 0.1
			}
		}
	}
	outputTensor := NewTensor(outputShape, outputData, e.Weight.RequiresGrad)
	if outputTensor.RequiresGrad {
		outputTensor.Creator = e
	}
	return outputTensor, nil
}

// NewPositionalEmbedding creates a PositionalEmbedding with the
// standard sinusoidal pattern: even dimensions are sines, odd
// dimensions cosines.
func NewPositionalEmbedding(maxSequenceLength, dimModel int) *PositionalEmbedding {
	positionEmbeddingsData := make([]float32, maxSequenceLength*dimModel)
	// Initialize with sinusoidal positional embeddings
	for pos := range maxSequenceLength {
		for i := range dimModel {
			if i%2 == 0 {
				positionEmbeddingsData[pos*dimModel+i] = float32(math.Sin(float64(pos) / math.Pow(tenThousand, float64(i)/float64(dimModel))))
			} else {
				positionEmbeddingsData[pos*dimModel+i] = float32(math.Cos(float64(pos) / math.Pow(tenThousand, float64(i-1)/float64(dimModel))))
			}
		}
	}
	positionEmbeddings := NewTensor([]int{maxSequenceLength, dimModel}, positionEmbeddingsData, false)
	positionEmbeddings.RequiresGrad = false

	return &PositionalEmbedding{
		MaxSequenceLength:  maxSequenceLength,
		DimModel:           dimModel,
		PositionEmbeddings: positionEmbeddings,
	}
}

// Forward adds the position vector of each position to the
// input, a [batchSize, seqLength, DimModel] tensor of token
// embeddings. Positions past MaxSequenceLength are left as they
// are: there is no vector to add for them.
func (pe *PositionalEmbedding) Forward(inputTensor *Tensor) (*Tensor, error) {
	pe.inputTensor = inputTensor

	if len(inputTensor.Shape) != 3 || inputTensor.Shape[2] != pe.DimModel {
		return nil, fmt.Errorf("positional embedding input must be 3D with embedding_dim %d, got %v", pe.DimModel, inputTensor.Shape)
	}

	batchSize := inputTensor.Shape[0]
	seqLength := inputTensor.Shape[1]
	dimModel := inputTensor.Shape[2]

	outputData := make([]float32, len(inputTensor.Data))
	copy(outputData, inputTensor.Data)

	for b := range batchSize {
		for s := range seqLength {
			if s >= pe.MaxSequenceLength {
				continue
			}

			outputOffset := (b*seqLength + s) * dimModel
			posEmbOffset := s * dimModel

			for d := range dimModel {
				outputData[outputOffset+d] += pe.PositionEmbeddings.Data[posEmbOffset+d]
			}
		}
	}

	outputTensor := NewTensor(inputTensor.Shape, outputData, inputTensor.RequiresGrad)
	if outputTensor.RequiresGrad {
		outputTensor.Creator = pe
	}
	return outputTensor, nil
}

func init() {
	gob.Register(&Embedding{})
	rand.Seed(time.Now().UnixNano())
}
