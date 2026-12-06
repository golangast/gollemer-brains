package nn

import (
	"errors"
	"fmt"
	"math"

	. "github.com/golangast/gollemer-brains/tensor"
)

// MultiHeadCrossAttention is a multi-head cross-attention
// layer: queries come from the decoder, keys and values from
// the encoder output.
type MultiHeadCrossAttention struct {
	NumQHeads  int
	NumKVHeads int
	DimModel   int
	DimKVHeads int // Head dimension for keys and values
	Depth      int // Head dimension for queries

	// An extra gradient added to the attention weights in
	// Backward, rewarding target–query grammatical alignment.
	AttentionWeightsReward *Tensor

	// Saved by Forward for Backward.
	queryTensor                 *Tensor // Query input, from the decoder
	keyTensor                   *Tensor // Key input, from the encoder
	valueTensor                 *Tensor // Value input, from the encoder
	q, k, v                     *Tensor // Q, K, V after projection and head split
	attentionScores             *Tensor // Q·Kᵀ
	attentionWeights            *Tensor // Softmax(attentionScores) + mask
	attentionOutputBeforeConcat *Tensor // attentionWeights·V, before the heads are concatenated
	attentionOutput             *Tensor // The layer's final output
	QueryLinear                 *Linear
	KeyLinear                   *Linear
	ValueLinear                 *Linear
	OutputLinear                *Linear
	Wo                          *Linear // Appears to duplicate OutputLinear; unused by Forward and Backward.
}

func (m *MultiHeadCrossAttention) Query() *Tensor { return m.queryTensor }
func (m *MultiHeadCrossAttention) Key() *Tensor   { return m.keyTensor }
func (m *MultiHeadCrossAttention) Value() *Tensor { return m.valueTensor }

func (m *MultiHeadCrossAttention) GetAttentionWeights() *Tensor {
	return m.attentionWeights
}

func (m *MultiHeadCrossAttention) SetInput(q *Tensor) {
	m.queryTensor = q
}

// NewMultiHeadCrossAttention creates a MultiHeadCrossAttention
// whose projections map queryDim (queries, and the output) and
// kvDim (keys and values) through dimModel.
func NewMultiHeadCrossAttention(dimModel, queryDim, kvDim, numQHeads, numKVHeads int) (*MultiHeadCrossAttention, error) {
	if dimModel%numQHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numQHeads (%d)", dimModel, numQHeads)
	}
	if dimModel%numKVHeads != 0 {
		return nil, fmt.Errorf("dimModel (%d) must be divisible by numKVHeads (%d)", dimModel, numKVHeads)
	}
	dimKVHeads := dimModel / numKVHeads

	queryLinear, err := NewLinear(queryDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention query linear layer: %w", err)
	}
	keyLinear, err := NewLinear(kvDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention key linear layer: %w", err)
	}
	valueLinear, err := NewLinear(kvDim, dimModel)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention value linear layer: %w", err)
	}
	outputLinear, err := NewLinear(dimModel, queryDim)
	if err != nil {
		return nil, fmt.Errorf("failed to create cross-attention output linear layer: %w", err)
	}

	return &MultiHeadCrossAttention{
		NumQHeads:    numQHeads,
		NumKVHeads:   numKVHeads,
		DimModel:     dimModel,
		DimKVHeads:   dimKVHeads,
		Depth:        dimModel / numQHeads,
		QueryLinear:  queryLinear,
		KeyLinear:    keyLinear,
		ValueLinear:  valueLinear,
		OutputLinear: outputLinear,
	}, nil
}

// Parameters returns all learnable parameters of the layer.
func (mha *MultiHeadCrossAttention) Parameters() []*Tensor {
	params := mha.QueryLinear.Parameters()
	params = append(params, mha.KeyLinear.Parameters()...)
	params = append(params, mha.ValueLinear.Parameters()...)
	params = append(params, mha.OutputLinear.Parameters()...)
	return params
}

// ToGPU moves the layer's parameters to the GPU.
func (mha *MultiHeadCrossAttention) ToGPU() {
	if mha.QueryLinear != nil {
		mha.QueryLinear.ToGPU()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ToGPU()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ToGPU()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ToGPU()
	}
}

// ClearState clears the intermediate states to free memory.
func (mha *MultiHeadCrossAttention) ClearState() {
	mha.attentionOutput = nil
	mha.queryTensor = nil
	mha.keyTensor = nil
	mha.valueTensor = nil
	mha.q = nil
	mha.k = nil
	mha.v = nil
	mha.attentionScores = nil
	mha.attentionWeights = nil
	mha.attentionOutputBeforeConcat = nil

	if mha.QueryLinear != nil {
		mha.QueryLinear.ClearState()
	}
	if mha.KeyLinear != nil {
		mha.KeyLinear.ClearState()
	}
	if mha.ValueLinear != nil {
		mha.ValueLinear.ClearState()
	}
	if mha.OutputLinear != nil {
		mha.OutputLinear.ClearState()
	}
}

// Inputs returns the stored query, key and value tensors, or
// nothing. The mask is not included: it carries no gradient.
func (mha *MultiHeadCrossAttention) Inputs() []*Tensor {
	if mha.queryTensor != nil && mha.keyTensor != nil && mha.valueTensor != nil {
		return []*Tensor{mha.queryTensor, mha.keyTensor, mha.valueTensor}
	}
	return []*Tensor{}
}

func (mha *MultiHeadCrossAttention) Backward(grad *Tensor) error {
	if grad == nil || grad.Data == nil {
		return nil
	}

	if mha.attentionOutput == nil {
		return errors.New("mha.attentionOutput is nil in backward pass")
	}
	if mha.attentionOutput.Grad == nil {
		mha.attentionOutput.Grad = NewTensor(grad.Shape, make([]float32, len(grad.Data)), false)
	}
	if len(mha.attentionOutput.Grad.Data) != len(grad.Data) {
		return fmt.Errorf("MHCA backward: gradient data length mismatch: expected %d, got %d", len(mha.attentionOutput.Grad.Data), len(grad.Data))
	}
	safeAccumulate(mha.attentionOutput.Grad.Data, grad.Data)

	if mha.OutputLinear != nil {
		err := mha.OutputLinear.Backward(mha.attentionOutput.Grad)
		if err != nil {
			return err
		}
	}

	batchSize := mha.attentionOutput.Grad.Shape[0]
	querySeqLen := mha.attentionOutput.Grad.Shape[1]
	dimModel := mha.attentionOutput.Grad.Shape[2]
	numQHeads := mha.NumQHeads
	depth := mha.Depth

	// 1. Gradient w.r.t. the output projection's input:
	//    grad·Weightsᵀ, reshaped to [b, numQHeads, qSeq, depth].
	weightsT, wtErr := mha.OutputLinear.Weights.Transpose(0, 1)
	if wtErr != nil {
		return fmt.Errorf("MHCA backward: transpose output weights failed: %w", wtErr)
	}
	batchSeq := batchSize * querySeqLen
	gradFlat := NewTensor([]int{batchSeq, dimModel}, mha.attentionOutput.Grad.Data, false)
	gradContextFlat, matErr := gradFlat.MatMul(weightsT)
	if matErr != nil {
		return fmt.Errorf("MHCA backward: grad @ OutputWeights^T failed: %w", matErr)
	}
	gradContext3D := NewTensor([]int{batchSize, querySeqLen, dimModel}, gradContextFlat.Data, false)
	gradReshaped, reshErr := gradContext3D.Reshape([]int{batchSize, querySeqLen, numQHeads, depth})
	if reshErr != nil {
		return fmt.Errorf("MHCA backward: reshape grad failed: %w", reshErr)
	}
	gradBeforeConcat, transpErr := gradReshaped.Transpose(1, 2)
	if transpErr != nil {
		return fmt.Errorf("MHCA backward: transpose grad failed: %w", transpErr)
	}

	// 2. Through the attentionWeights·V multiply;
	// mha.v is [batch, heads, seqV, depth].
	vTransposed, _ := mha.v.Transpose(2, 3)
	gradAttentionWeights, _ := gradBeforeConcat.MatMul(vTransposed)
	if len(gradAttentionWeights.Data) != len(mha.attentionWeights.Data) {
		return fmt.Errorf("MHCA backward: gradAttentionWeights size mismatch: %d vs %d", len(gradAttentionWeights.Data), len(mha.attentionWeights.Data))
	}

	// The softmax backward below reads attentionWeights.Grad,
	// so store the gradient unconditionally.
	if mha.attentionWeights.Grad == nil {
		mha.attentionWeights.Grad = NewTensor(mha.attentionWeights.Shape, make([]float32, len(mha.attentionWeights.Data)), false)
	}
	safeAccumulate(mha.attentionWeights.Grad.Data, gradAttentionWeights.Data)

	if mha.AttentionWeightsReward != nil && len(mha.AttentionWeightsReward.Data) == len(mha.attentionWeights.Grad.Data) {
		safeAccumulate(mha.attentionWeights.Grad.Data, mha.AttentionWeightsReward.Data)
	}

	attentionWeightsTransposed, _ := mha.attentionWeights.Transpose(2, 3)
	gradV_per_head, _ := attentionWeightsTransposed.MatMul(gradBeforeConcat)

	// Likewise gradV, needed to reach ValueLinear and the
	// encoder output.
	if mha.v.Grad == nil {
		mha.v.Grad = NewTensor(mha.v.Shape, make([]float32, len(mha.v.Data)), false)
	}
	safeAccumulate(mha.v.Grad.Data, gradV_per_head.Data)

	// 3. Through the softmax: dL/dS[i] = P[i]·(dL/dP[i] − dot(dL/dP, P)),
	// one row at a time.
	var gradAttentionScoresMHCA *Tensor
	{
		attScoresShape := mha.attentionWeights.Shape // [b, h, q_seq, kv_seq]
		b0 := attScoresShape[0]
		h0 := attScoresShape[1]
		s0 := attScoresShape[2]
		s1 := attScoresShape[3]
		gradScoresData := make([]float32, len(mha.attentionWeights.Data))
		for b := range b0 {
			for h := range h0 {
				for i := range s0 {
					base := (b*h0*s0 + h*s0 + i) * s1
					p := mha.attentionWeights.Data[base : base+s1]
					dp := mha.attentionWeights.Grad.Data[base : base+s1]
					out := gradScoresData[base : base+s1]
					SoftmaxBackwardRow(p, dp, out)
				}
			}
		}
		gradAttentionScoresMHCA = NewTensor(attScoresShape, gradScoresData, false)
	}

	// 4. Through the 1/sqrt(Depth) scaling.
	scale := float32(1.0 / math.Sqrt(float64(mha.Depth)))
	scaledGradScoresData := make([]float32, len(gradAttentionScoresMHCA.Data))
	MulScalar(gradAttentionScoresMHCA.Data, scale, scaledGradScoresData)
	gradAttentionScoresMHCA = NewTensor(gradAttentionScoresMHCA.Shape, scaledGradScoresData, false)

	// 5. Through the Q·Kᵀ multiply. When K was stored flat —
	// [batch, dim] against a [batch, N, N] or [batch, 1, N, N]
	// score gradient — broadcast it over the sequence (and
	// heads) first so the shapes line up.
	kForMatMul := mha.k
	if (len(gradAttentionScoresMHCA.Shape) == 3 || len(gradAttentionScoresMHCA.Shape) == 4) && len(mha.k.Shape) == 2 {
		b := gradAttentionScoresMHCA.Shape[0]
		var kvSeq int
		if len(gradAttentionScoresMHCA.Shape) == 3 {
			kvSeq = gradAttentionScoresMHCA.Shape[2]
		} else {
			kvSeq = gradAttentionScoresMHCA.Shape[3]
		}
		dim := mha.k.Shape[1]

		if kvSeq > 1 {
			newData := make([]float32, b*kvSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.k.Data) {
					continue
				}
				src := mha.k.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < kvSeq; s++ {
					dstStart := (i*kvSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradAttentionScoresMHCA.Shape) == 4 {
				// Broadcast over heads: [b, h, kvSeq, dim]
				h := gradAttentionScoresMHCA.Shape[1]
				fullData := make([]float32, b*h*kvSeq*dim)
				chunkSize := kvSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				kForMatMul = NewTensor([]int{b, h, kvSeq, dim}, fullData, mha.k.RequiresGrad)
			} else {
				kForMatMul = NewTensor([]int{b, kvSeq, dim}, newData, mha.k.RequiresGrad)
			}
		}
	}

	gradQ_per_head, err := gradAttentionScoresMHCA.MatMul(kForMatMul)
	if err != nil {
		return fmt.Errorf("MHCA backward: gradQ MatMul failed: %w", err)
	}
	// Store gradQ unconditionally: QueryLinear and the decoder
	// hidden state both need it.
	if mha.q.Grad == nil {
		mha.q.Grad = NewTensor(mha.q.Shape, make([]float32, len(mha.q.Data)), false)
	}
	safeAccumulate(mha.q.Grad.Data, gradQ_per_head.Data)

	gradScoresMHCATransposed, _ := gradAttentionScoresMHCA.Transpose(2, 3)

	// The same broadcast for Q, against the transposed gradient.
	qForMatMul := mha.q
	if (len(gradScoresMHCATransposed.Shape) == 3 || len(gradScoresMHCATransposed.Shape) == 4) && len(mha.q.Shape) == 2 {
		b := gradScoresMHCATransposed.Shape[0]
		var qSeq int
		if len(gradScoresMHCATransposed.Shape) == 3 {
			qSeq = gradScoresMHCATransposed.Shape[2]
		} else {
			qSeq = gradScoresMHCATransposed.Shape[3]
		}
		dim := mha.q.Shape[1]

		if qSeq > 1 {
			newData := make([]float32, b*qSeq*dim)
			for i := 0; i < b; i++ {
				srcStart := i * dim
				if srcStart+dim > len(mha.q.Data) {
					continue
				}
				src := mha.q.Data[srcStart : srcStart+dim] // [dim]
				for s := 0; s < qSeq; s++ {
					dstStart := (i*qSeq + s) * dim
					copy(newData[dstStart:dstStart+dim], src)
				}
			}

			if len(gradScoresMHCATransposed.Shape) == 4 {
				// Broadcast over heads: [b, h, qSeq, dim]
				h := gradScoresMHCATransposed.Shape[1]
				fullData := make([]float32, b*h*qSeq*dim)
				chunkSize := qSeq * dim
				for i := 0; i < b; i++ {
					srcChunk := newData[i*chunkSize : (i+1)*chunkSize]
					for j := 0; j < h; j++ {
						dstStart := (i*h + j) * chunkSize
						copy(fullData[dstStart:dstStart+chunkSize], srcChunk)
					}
				}
				qForMatMul = NewTensor([]int{b, h, qSeq, dim}, fullData, mha.q.RequiresGrad)
			} else {
				qForMatMul = NewTensor([]int{b, qSeq, dim}, newData, mha.q.RequiresGrad)
			}
		}
	}
	gradK_per_head, err := gradScoresMHCATransposed.MatMul(qForMatMul)
	if err != nil {
		return fmt.Errorf("MHCA backward: gradK MatMul failed: %w", err)
	}
	// Likewise gradK, for KeyLinear and the encoder output.
	if mha.k.Grad == nil {
		mha.k.Grad = NewTensor(mha.k.Shape, make([]float32, len(mha.k.Data)), false)
	}
	safeAccumulate(mha.k.Grad.Data, gradK_per_head.Data)

	// 6. Merge the per-head gradients, hand them to the
	// projection layers, and then propagate each one onward:
	// queries to the decoder state, keys and values to the
	// encoder output.
	qGradTransposed, _ := mha.q.Grad.Transpose(1, 2)
	gradQCombined, _ := qGradTransposed.Reshape([]int{batchSize, querySeqLen, dimModel})
	if err = mha.QueryLinear.Backward(gradQCombined); err != nil {
		return err
	}
	if mha.queryTensor != nil {
		if mha.queryTensor.Grad == nil {
			mha.queryTensor.Grad = NewTensor(mha.queryTensor.Shape, make([]float32, len(mha.queryTensor.Data)), false)
		}
		if mha.QueryLinear.Input() != nil && mha.QueryLinear.Input().Grad != nil {
			qlg := mha.QueryLinear.Input().Grad
			if len(qlg.Data) == len(mha.queryTensor.Grad.Data) {
				safeAccumulate(mha.queryTensor.Grad.Data, qlg.Data)
			}
		}
	}

	kvSeqLen := mha.k.Shape[2]
	kGradTransposed, _ := mha.k.Grad.Transpose(1, 2)
	gradKCombined, _ := kGradTransposed.Reshape([]int{batchSize, kvSeqLen, dimModel})
	if err = mha.KeyLinear.Backward(gradKCombined); err != nil {
		return err
	}
	if mha.keyTensor != nil {
		if mha.keyTensor.Grad == nil {
			mha.keyTensor.Grad = NewTensor(mha.keyTensor.Shape, make([]float32, len(mha.keyTensor.Data)), false)
		}
		if mha.KeyLinear.Input() != nil && mha.KeyLinear.Input().Grad != nil {
			klg := mha.KeyLinear.Input().Grad
			if len(klg.Data) == len(mha.keyTensor.Grad.Data) {
				safeAccumulate(mha.keyTensor.Grad.Data, klg.Data)
			}
		}
	}

	vkvSeqLen := mha.v.Shape[2]
	vGradTransposed, _ := mha.v.Grad.Transpose(1, 2)
	gradVCombined, _ := vGradTransposed.Reshape([]int{batchSize, vkvSeqLen, dimModel})
	if err = mha.ValueLinear.Backward(gradVCombined); err != nil {
		return err
	}
	if mha.valueTensor != nil {
		if mha.valueTensor.Grad == nil {
			mha.valueTensor.Grad = NewTensor(mha.valueTensor.Shape, make([]float32, len(mha.valueTensor.Data)), false)
		}
		if mha.ValueLinear.Input() != nil && mha.ValueLinear.Input().Grad != nil {
			vlg := mha.ValueLinear.Input().Grad
			if len(vlg.Data) == len(mha.valueTensor.Grad.Data) {
				safeAccumulate(mha.valueTensor.Grad.Data, vlg.Data)
			}
		}
	}

	if mha.AttentionWeightsReward != nil {
		mha.AttentionWeightsReward.Release()
		mha.AttentionWeightsReward = nil
	}
	return nil
}

// Forward runs cross-attention over three or four inputs:
// query (from the decoder, [batch, targetSeq, queryDim]), key
// and value (from the encoder output, [batch, sourceSeq,
// kvDim]), and an optional mask. The intermediates are saved
// for Backward.
func (mha *MultiHeadCrossAttention) Forward(inputs ...*Tensor) (*Tensor, error) {
	if len(inputs) < 3 || len(inputs) > 4 {
		return nil, fmt.Errorf("MultiHeadCrossAttention.Forward expects 3 or 4 inputs (query, key, value, optional mask), got %d", len(inputs))
	}

	query := inputs[0]
	key := inputs[1]
	value := inputs[2]
	var mask *Tensor
	if len(inputs) == 4 {
		mask = inputs[3]
	}

	// Save for Backward.
	mha.queryTensor = query
	mha.keyTensor = key
	mha.valueTensor = value

	batchSize := query.Shape[0]
	qSeqLength := query.Shape[1]
	kvSeqLength := key.Shape[1] // Key and value share a sequence length.

	// Project to Q, K, V.
	q, err := mha.QueryLinear.Forward(query)
	if err != nil {
		return nil, fmt.Errorf("cross-attention query linear failed: %w", err)
	}
	k, err := mha.KeyLinear.Forward(key)
	if err != nil {
		return nil, fmt.Errorf("cross-attention key linear failed: %w", err)
	}
	v, err := mha.ValueLinear.Forward(value)
	if err != nil {
		return nil, fmt.Errorf("cross-attention value linear failed: %w", err)
	}

	// Split each projection into heads:
	// [batch, seq, dim] -> [batch, heads, seq, headDim].
	qReshaped, err := q.Reshape([]int{batchSize, qSeqLength, mha.NumQHeads, mha.DimModel / mha.NumQHeads})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention query tensor: %w", err)
	}

	qTransposed, err := qReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose cross-attention query tensor: %w", err)
	}
	mha.q = qTransposed

	kReshaped, err := k.Reshape([]int{batchSize, kvSeqLength, mha.NumKVHeads, mha.DimKVHeads})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention key tensor: %w", err)
	}
	kTransposed, err := kReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose cross-attention key tensor: %w", err)
	}
	mha.k = kTransposed

	vReshaped, err := v.Reshape([]int{batchSize, kvSeqLength, mha.NumKVHeads, mha.DimKVHeads})
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention value tensor: %w", err)
	}
	vTransposed, err := vReshaped.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose cross-attention value tensor: %w", err)
	}
	mha.v = vTransposed

	// Scores: Q·Kᵀ. The multiply needs one K head per Q head,
	// so unequal head counts are refused rather than broadcast.
	kT_Transposed, err := kTransposed.Transpose(len(kTransposed.Shape)-2, len(kTransposed.Shape)-1)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose key tensor for cross-attention multiplication: %w", err)
	}

	if mha.NumQHeads != mha.NumKVHeads {
		return nil, errors.New("cross-attention simplified model requires NumQHeads == NumKVHeads")
	}

	attentionScores, err := qTransposed.MatMul(kT_Transposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate cross-attention scores (Q@K^T): %w", err)
	}
	mha.attentionScores = attentionScores

	// Scale by 1/sqrt(headDim).
	scale := float32(1.0 / math.Sqrt(float64(mha.DimModel/mha.NumQHeads)))
	scaledAttentionScores, err := attentionScores.MulScalar(scale)
	if err != nil {
		return nil, fmt.Errorf("failed to scale cross-attention scores: %w", err)
	}

	// Add the mask, if any. The common padding-mask shape
	// [batch, 1, 1, kvSeq] is broadcast by hand; anything else
	// goes through AddWithBroadcast.
	if mask != nil {
		if len(mask.Shape) == 4 && mask.Shape[1] == 1 && mask.Shape[2] == 1 && mask.Shape[0] == scaledAttentionScores.Shape[0] && mask.Shape[3] == scaledAttentionScores.Shape[3] {
			resultData := make([]float32, len(scaledAttentionScores.Data))
			kvSeq := scaledAttentionScores.Shape[3]
			qSeq := scaledAttentionScores.Shape[2]
			heads := scaledAttentionScores.Shape[1]
			batchSize := scaledAttentionScores.Shape[0]

			for b := 0; b < batchSize; b++ {
				mOffset := b * kvSeq
				for h := 0; h < heads; h++ {
					for q := 0; q < qSeq; q++ {
						offset := ((b*heads+h)*qSeq + q) * kvSeq
						for k := 0; k < kvSeq; k++ {
							resultData[offset+k] = scaledAttentionScores.Data[offset+k] + mask.Data[mOffset+k]
						}
					}
				}
			}
			maskedScores := NewTensor(scaledAttentionScores.Shape, resultData, scaledAttentionScores.RequiresGrad || mask.RequiresGrad)
			if maskedScores.RequiresGrad {
				maskedScores.Creator = &AddWithBroadcastOperation{A: scaledAttentionScores, B: mask}
			}
			scaledAttentionScores = maskedScores
		} else {
			maskedAttentionScores, err := scaledAttentionScores.AddWithBroadcast(mask)
			if err != nil {
				return nil, fmt.Errorf("failed to apply mask to cross-attention scores: %w", err)
			}
			scaledAttentionScores = maskedAttentionScores
		}
	}

	// Softmax along the last dimension gives the attention weights.
	attentionWeights, err := scaledAttentionScores.Softmax(len(scaledAttentionScores.Shape) - 1)
	if err != nil {
		return nil, fmt.Errorf("failed to apply softmax to attention scores: %w", err)
	}
	mha.attentionWeights = attentionWeights

	// Weigh the values: weights·V.
	contextLayer, err := attentionWeights.MatMul(vTransposed)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate context layer (Attention@V): %w", err)
	}

	mha.attentionOutputBeforeConcat = contextLayer

	// Concatenate the heads back to [batch, qSeq, DimModel] and
	// run the output projection.
	contextLayerTransposed, err := contextLayer.Transpose(1, 2)
	if err != nil {
		return nil, fmt.Errorf("failed to transpose context layer: %w", err)
	}

	outputShape := []int{batchSize, qSeqLength, mha.DimModel}
	contextLayerReshaped, err := contextLayerTransposed.Reshape(outputShape)
	if err != nil {
		return nil, fmt.Errorf("failed to reshape cross-attention context layer: %w", err)
	}

	output, err := mha.OutputLinear.Forward(contextLayerReshaped)
	if err != nil {
		return nil, fmt.Errorf("cross-attention output linear failed: %w", err)
	}

	mha.attentionOutput = output

	outputRequiresGrad := query.RequiresGrad || key.RequiresGrad || value.RequiresGrad ||
		mha.QueryLinear.Weights.RequiresGrad || (mha.QueryLinear.Biases != nil && mha.QueryLinear.Biases.RequiresGrad) ||
		mha.KeyLinear.Weights.RequiresGrad || (mha.KeyLinear.Biases != nil && mha.KeyLinear.Biases.RequiresGrad) ||
		mha.ValueLinear.Weights.RequiresGrad || (mha.ValueLinear.Biases != nil && mha.ValueLinear.Biases.RequiresGrad) ||
		mha.OutputLinear.Weights.RequiresGrad || (mha.OutputLinear.Biases != nil && mha.OutputLinear.Biases.RequiresGrad)

	output.RequiresGrad = outputRequiresGrad
	if output.RequiresGrad {
		output.Creator = mha
	}

	mha.attentionOutput = output

	return output, nil
}

// SetMode sets the cross-attention layer to training or inference mode.
func (mhca *MultiHeadCrossAttention) SetMode(training bool) {
	if mhca.QueryLinear != nil {
		mhca.QueryLinear.SetMode(training)
	}
	if mhca.KeyLinear != nil {
		mhca.KeyLinear.SetMode(training)
	}
	if mhca.ValueLinear != nil {
		mhca.ValueLinear.SetMode(training)
	}
	if mhca.OutputLinear != nil {
		mhca.OutputLinear.SetMode(training)
	}
}
