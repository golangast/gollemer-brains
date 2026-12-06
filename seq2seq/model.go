package seq2seq

import (
	"encoding/gob"
	"fmt"
	"log"
	"os"

	"github.com/golangast/gollemer-brains/tensor"
	"github.com/golangast/gollemer-brains/tokenizer"
	"github.com/golangast/gollemer-brains/vocab"
)

// SerializableSeq2Seq is a struct for saving and loading the model.
type SerializableSeq2Seq struct {
	Encoder     *Encoder
	Decoder     *Decoder
	OutputVocab *vocab.Vocabulary
	HiddenDim   int
	ExactMap    map[string]string
}

// Seq2Seq is the complete Encoder-Decoder model.
type Seq2Seq struct {
	Encoder     *Encoder
	Decoder     *Decoder
	Tokenizer   *tokenizer.Tokenizer // For encoding/decoding text
	OutputVocab *vocab.Vocabulary    // Vocabulary for the output descriptions
	HiddenDim   int
	ExactMap    map[string]string
	// BeamWidth > 1 makes PredictWithTrace decode by beam search
	// (cumulative log-probability, no length normalization) instead of
	// greedy argmax. Zero keeps the greedy loop. Only the chat's
	// social model opts in; every other domain, and training/eval,
	// keeps greedy. Not serialized: a freshly loaded model stays
	// greedy until a caller opts in.
	BeamWidth int
}

// NewSeq2Seq creates a new Seq2Seq model.
func NewSeq2Seq(inputVocabSize, outputVocabSize, embeddingDim, hiddenDim int, tok *tokenizer.Tokenizer, outVocab *vocab.Vocabulary) (*Seq2Seq, error) {
	encoder, err := NewEncoder(inputVocabSize, embeddingDim, hiddenDim)
	if err != nil {
		return nil, err
	}
	decoder, err := NewDecoder(outputVocabSize, embeddingDim, hiddenDim)
	if err != nil {
		return nil, err
	}
	return &Seq2Seq{
		Encoder:     encoder,
		Decoder:     decoder,
		Tokenizer:   tok,
		OutputVocab: outVocab,
		HiddenDim:   hiddenDim,
		ExactMap:    make(map[string]string),
	}, nil
}

func (m *Seq2Seq) SetExactMap(mappings map[string]string) {
	if m == nil {
		return
	}
	if mappings == nil {
		m.ExactMap = make(map[string]string)
		return
	}
	m.ExactMap = mappings
}

// Parameters returns all learnable parameters of the Seq2Seq model.
func (m *Seq2Seq) Parameters() []*tensor.Tensor {
	params := []*tensor.Tensor{}
	params = append(params, m.Encoder.Parameters()...)
	params = append(params, m.Decoder.Parameters()...)
	return params
}

// Forward performs a forward pass through the Seq2Seq model for training.
// It takes input sequence IDs and target output sequence IDs.
func (m *Seq2Seq) Forward(inputIDs, targetIDs *tensor.Tensor) (*tensor.Tensor, error) {
	// inputIDs: [batch_size, input_seq_len]
	// targetIDs: [batch_size, target_seq_len] (includes BOS and EOS)
	// Teacher forcing should predict the next token at each step, not the current token.
	// We feed targetIDs[:, t] and train against targetIDs[:, t+1], so the model learns
	// to map the prefix to the next token. This is the standard seq2seq objective.

	batchSize := inputIDs.Shape[0]
	targetSeqLen := targetIDs.Shape[1]
	if targetSeqLen <= 1 {
		return nil, fmt.Errorf("seq2seq target sequence must have at least 2 tokens (BOS + EOS)")
	}
	outputVocabSize := m.OutputVocab.Size()

	encoderOutputs, encoderHidden, encoderCell, err := m.Encoder.ForwardWithOutputs(inputIDs)
	if err != nil {
		return nil, fmt.Errorf("seq2seq encoder forward failed: %w", err)
	}

	stepOutputs := make([]*tensor.Tensor, 0, targetSeqLen-1)
	decoderHidden := encoderHidden
	decoderCell := encoderCell

	// Copy history: per batch row, the decoder's own past LSTM states and
	// the token ids that produced them. Only used when the decoder carries
	// a copy gate.
	useCopy := m.Decoder.Copy != nil
	histStates := make([][][]float32, batchSize)
	histTokens := make([][]int, batchSize)

	// Encoder input token ids per batch row, for the encoder-side copy
	// gate. Extracted once from the input tensor.
	var encInputIDs [][]int
	if m.Decoder.EncoderCopy != nil {
		encLen := inputIDs.Shape[1]
		encInputIDs = make([][]int, batchSize)
		for b := 0; b < batchSize; b++ {
			encInputIDs[b] = make([]int, encLen)
			for t := 0; t < encLen; t++ {
				encInputIDs[b][t] = int(inputIDs.Data[b*encLen+t])
			}
		}
	}

	for t := 0; t < targetSeqLen-1; t++ {
		decoderInputData := make([]float32, batchSize)
		for b := 0; b < batchSize; b++ {
			decoderInputData[b] = targetIDs.Data[b*targetSeqLen+t]
		}
		decoderInput := tensor.NewTensor([]int{batchSize, 1}, decoderInputData, true)

		prediction, hidden, cell, err := m.Decoder.ForwardCopy(decoderInput, decoderHidden, decoderCell, histStates, histTokens, encoderOutputs, encInputIDs)
		if err != nil {
			return nil, fmt.Errorf("seq2seq decoder forward failed at step %d: %w", t, err)
		}

		reshapedPrediction, err := prediction.Reshape([]int{batchSize, 1, outputVocabSize})
		if err != nil {
			return nil, fmt.Errorf("seq2seq decoder reshape at step %d failed: %w", t, err)
		}
		stepOutputs = append(stepOutputs, reshapedPrediction)

		if useCopy {
			hiddenDim := hidden.Shape[1]
			for b := 0; b < batchSize; b++ {
				hOff := b * hiddenDim
				hs := append([]float32(nil), hidden.Data[hOff:hOff+hiddenDim]...)
				histStates[b] = append(histStates[b], hs)
				histTokens[b] = append(histTokens[b], int(decoderInputData[b]))
			}
		}

		decoderHidden = hidden
		decoderCell = cell
	}

	decoderOutputs, err := tensor.Concat(stepOutputs, 1)
	if err != nil {
		return nil, fmt.Errorf("seq2seq decoder output concat failed: %w", err)
	}
	return decoderOutputs, nil
}

// Save saves the Seq2Seq model to a file.
func (m *Seq2Seq) Save(filePath string) error {
	file, err := os.Create(filePath)
	if err != nil {
		return fmt.Errorf("failed to create file for saving model: %w", err)
	}
	defer file.Close()

	encoder := gob.NewEncoder(file)

	// Create a serializable version of the model
	serializableModel := &SerializableSeq2Seq{
		Encoder:     m.Encoder,
		Decoder:     m.Decoder,
		OutputVocab: m.OutputVocab,
		HiddenDim:   m.HiddenDim,
		ExactMap:    m.ExactMap,
	}

	if err := encoder.Encode(serializableModel); err != nil {
		return fmt.Errorf("failed to encode model: %w", err)
	}

	log.Printf("Seq2Seq model saved to %s", filePath)
	return nil
}

// Load loads the Seq2Seq model from a file.
func Load(filePath string, tok *tokenizer.Tokenizer) (*Seq2Seq, error) {
	file, err := os.Open(filePath)
	if err != nil {
		return nil, fmt.Errorf("failed to open file for loading model: %w", err)
	}
	defer file.Close()

	decoder := gob.NewDecoder(file)

	var serializableModel SerializableSeq2Seq
	if err := decoder.Decode(&serializableModel); err != nil {
		return nil, fmt.Errorf("failed to decode model: %w", err)
	}

	// Create a new Seq2Seq model from the loaded data
	model := &Seq2Seq{
		Encoder:     serializableModel.Encoder,
		Decoder:     serializableModel.Decoder,
		Tokenizer:   tok, // Tokenizer is not saved, it's passed in
		OutputVocab: serializableModel.OutputVocab,
		HiddenDim:   serializableModel.HiddenDim,
		ExactMap:    serializableModel.ExactMap,
	}

	log.Printf("Seq2Seq model loaded from %s", filePath)
	return model, nil
}
