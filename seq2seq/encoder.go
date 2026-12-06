package seq2seq

import (
	"fmt"

	"github.com/golangast/gollemer-brains/nn"
	"github.com/golangast/gollemer-brains/tensor"
)

// Encoder is the encoder part of the Seq2Seq model.
type Encoder struct {
	Embedding *nn.Embedding
	LSTM      *nn.LSTM
}

// NewEncoder creates a new Encoder.
func NewEncoder(inputVocabSize, embeddingDim, hiddenDim int) (*Encoder, error) {
	lstm, err := nn.NewLSTM(embeddingDim, hiddenDim, 1)
	if err != nil {
		return nil, fmt.Errorf("failed to create LSTM for encoder: %w", err)
	}
	return &Encoder{
		Embedding: nn.NewEmbedding(inputVocabSize, embeddingDim),
		LSTM:      lstm,
	}, nil
}

// Forward performs a forward pass through the encoder.
func (e *Encoder) Forward(inputIDs *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	// inputIDs: [batch_size, sequence_length]
	embedded, err := e.Embedding.Forward(inputIDs)
	if err != nil {
		return nil, nil, fmt.Errorf("encoder embedding forward failed: %w", err)
	}

	batchSize := inputIDs.Shape[0]
	seqLength := inputIDs.Shape[1]
	hiddenSize := e.LSTM.HiddenSize

	hidden := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)
	cell := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)

	for t := range seqLength {
		// Get the input for the current time step
		timeStepInput, err := embedded.Slice(1, t, t+1)
		if err != nil {
			return nil, nil, err
		}
		timeStepInput, err = timeStepInput.Reshape([]int{batchSize, e.Embedding.DimModel})
		if err != nil {
			return nil, nil, err
		}

		hidden, cell, err = e.LSTM.Forward(timeStepInput, hidden, cell)
		if err != nil {
			return nil, nil, fmt.Errorf("encoder LSTM forward failed at step %d: %w", t, err)
		}
	}

	return hidden, cell, nil
}

// ForwardWithOutputs performs a forward pass through the encoder, returning
// the per-timestep hidden states [B, seq_len, H] in addition to the final
// (hidden, cell). The per-timestep outputs are needed for cross-attention.
func (e *Encoder) ForwardWithOutputs(inputIDs *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	// inputIDs: [batch_size, sequence_length]
	embedded, err := e.Embedding.Forward(inputIDs)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("encoder embedding forward failed: %w", err)
	}

	batchSize := inputIDs.Shape[0]
	seqLength := inputIDs.Shape[1]
	hiddenSize := e.LSTM.HiddenSize

	hidden := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)
	cell := tensor.NewTensor([]int{batchSize, hiddenSize}, make([]float32, batchSize*hiddenSize), true)

	// Collect per-timestep hidden states for cross-attention.
	outputs := tensor.NewTensor([]int{batchSize, seqLength, hiddenSize}, make([]float32, batchSize*seqLength*hiddenSize), false)

	for t := range seqLength {
		// Get the input for the current time step
		timeStepInput, err := embedded.Slice(1, t, t+1)
		if err != nil {
			return nil, nil, nil, err
		}
		timeStepInput, err = timeStepInput.Reshape([]int{batchSize, e.Embedding.DimModel})
		if err != nil {
			return nil, nil, nil, err
		}

		hidden, cell, err = e.LSTM.Forward(timeStepInput, hidden, cell)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("encoder LSTM forward failed at step %d: %w", t, err)
		}

		// Copy hidden [B, H] into outputs [B, seq_len, H] at position t.
		for b := 0; b < batchSize; b++ {
			srcOff := b * hiddenSize
			dstOff := (b*seqLength + t) * hiddenSize
			copy(outputs.Data[dstOff:dstOff+hiddenSize], hidden.Data[srcOff:srcOff+hiddenSize])
		}
	}

	return outputs, hidden, cell, nil
}

// Parameters returns all learnable parameters of the Encoder.
func (e *Encoder) Parameters() []*tensor.Tensor {
	params := []*tensor.Tensor{}
	params = append(params, e.Embedding.Parameters()...)
	params = append(params, e.LSTM.Parameters()...)
	return params
}
