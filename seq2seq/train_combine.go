package seq2seq

import (
	"github.com/golangast/gollemer-brains/nn"
	"github.com/golangast/gollemer-brains/tensor"
)

// combineRows adds the class and char contributions to base
// embedding values, returning a fresh [B*T*embDim] slice. Positions
// whose id is the pad token keep the base values untouched (they
// are masked by the loss; class/char of padding is class 0 anyway).
func (m *LayersModel) combineRows(baseData []float32, ids [][]int, surfaces [][]string, B, T int) []float32 {
	embDim := m.Config.EmbedDim
	out := make([]float32, B*T*embDim)
	copy(out, baseData)
	if !m.Config.Class && !m.Config.Char {
		return out
	}
	tmp := make([]float32, embDim)
	for b := 0; b < B; b++ {
		for t := 0; t < T; t++ {
			id := ids[b][t]
			off := (b*T + t) * embDim
			if m.Config.Class && m.ClassTable != nil {
				c := m.classOf(id)
				coff := c * embDim
				for k := 0; k < embDim; k++ {
					out[off+k] += m.ClassTable.Weight.Data[coff+k]
				}
			}
			if m.Config.Char && m.CharTable != nil {
				surf := ""
				if surfaces != nil && t < len(surfaces[b]) {
					surf = surfaces[b][t]
				}
				m.charVectorInto(surf, m.isSpecialID(id), tmp)
				for k := 0; k < embDim; k++ {
					out[off+k] += tmp[k]
				}
			}
		}
	}
	return out
}

// scatterCombined distributes a combined-embedding gradient into
// the class and char tables (the base embedding's own Backward
// consumes the same grad tensor separately).
func (m *LayersModel) scatterCombined(grad []float32, ids [][]int, surfaces [][]string, B, T int) {
	embDim := m.Config.EmbedDim
	for b := 0; b < B; b++ {
		for t := 0; t < T; t++ {
			id := ids[b][t]
			off := (b*T + t) * embDim
			row := grad[off : off+embDim]
			if m.Config.Class && m.ClassTable != nil {
				m.scatterEmb(m.ClassTable, m.classOf(id), row, 1)
			}
			if m.Config.Char && m.CharTable != nil && !m.isSpecialID(id) {
				surf := ""
				if surfaces != nil && t < len(surfaces[b]) {
					surf = surfaces[b][t]
				}
				if surf == "" {
					continue
				}
				bs := CharBucketsFor(surf, m.Config.CharBuckets)
				inv := 1 / float32(len(bs))
				for _, bk := range bs {
					m.scatterEmb(m.CharTable, bk, row, inv)
				}
			}
		}
	}
}

// addEmbRow adds embedding row idx of emb into dst (length = row width).
func (m *LayersModel) addEmbRow(dst []float32, emb *nn.Embedding, idx int) {
	m.addEmbRowScaled(dst, emb, idx, 1)
}

func (m *LayersModel) addEmbRowScaled(dst []float32, emb *nn.Embedding, idx int, scale float32) {
	// The row width comes from the embedding's own shape, never
	// from len(dst): callers pass row slices of a larger buffer.
	dim := emb.Weight.Shape[1]
	off := idx * dim
	for k := 0; k < dim; k++ {
		dst[k] += scale * emb.Weight.Data[off+k]
	}
}

// scatterEmb adds scale*row into emb's gradient at row idx. The
// row width comes from the embedding's own shape (see
// addEmbRowScaled); callers pass exactly one row of gradient.
func (m *LayersModel) scatterEmb(emb *nn.Embedding, idx int, row []float32, scale float32) {
	if emb == nil || emb.Weight == nil {
		return
	}
	if emb.Weight.Grad == nil {
		emb.Weight.Grad = tensor.NewTensor(emb.Weight.Shape, make([]float32, len(emb.Weight.Data)), false)
	}
	dim := emb.Weight.Shape[1]
	off := idx * dim
	for k := 0; k < dim; k++ {
		emb.Weight.Grad.Data[off+k] += scale * row[k]
	}
}

// blendLogitGrad accumulates one batch row's softmax-weighted-sum
// Jacobian term into dz (the row's slice of the top head's logit
// gradient): for blend = Σ_k p_k·e_k with p = softmax(z) and
// upstream gradient g = dL/dblend, dL/dz_j += p_j·(g·e_j − g·blend).
// This is the term that lets the losses downstream of a blend
// train the distribution that produced it.
func blendLogitGrad(dz []float32, probs []float32, emb *nn.Embedding, blend, g []float32) {
	dim := emb.Weight.Shape[1]
	var gBlend float32
	for i := 0; i < dim; i++ {
		gBlend += g[i] * blend[i]
	}
	for j, p := range probs {
		if p == 0 {
			continue
		}
		off := j * dim
		var ge float32
		for i := 0; i < dim; i++ {
			ge += g[i] * emb.Weight.Data[off+i]
		}
		dz[j] += p * (ge - gBlend)
	}
}
