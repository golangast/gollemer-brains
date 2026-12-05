package nn

import (
	"encoding/gob"
	"fmt"
	"github.com/golangast/gollemer-brains/tensor"
)

func init() {
	gob.Register(&GCNLayer{})
}

// A GCNLayer is one graph convolution: out = A·X·W, where A is
// the (usually normalized) adjacency matrix.
type GCNLayer struct {
	Linear *Linear

	// Saved by Forward for Backward.
	adj       *tensor.Tensor
	linearOut *tensor.Tensor
}

// NewGCNLayer creates a GCNLayer with a linear map from
// inFeatures to outFeatures.
func NewGCNLayer(inFeatures, outFeatures int) (*GCNLayer, error) {
	l, err := NewLinear(inFeatures, outFeatures)
	if err != nil {
		return nil, err
	}
	return &GCNLayer{Linear: l}, nil
}

func (l *GCNLayer) Parameters() []*tensor.Tensor {
	return l.Linear.Parameters()
}

// ToGPU moves the parameters to the GPU.
func (l *GCNLayer) ToGPU() {
	if l.Linear != nil {
		l.Linear.ToGPU()
	}
}

// ClearState drops the tensors Forward saved for Backward.
func (l *GCNLayer) ClearState() {
	l.adj = nil
	l.linearOut = nil
	if l.Linear != nil {
		l.Linear.ClearState()
	}
}

// Forward computes A·(X·W). inputs is [num_nodes, in_features]
// or [batch, num_nodes, in_features]; adj is the adjacency
// matrix of matching rank, [num_nodes, num_nodes] or
// [batch, num_nodes, num_nodes].
func (l *GCNLayer) Forward(inputs, adj *tensor.Tensor) (*tensor.Tensor, error) {
	// 1. Transform: X·W.
	linearOut, err := l.Linear.Forward(inputs)
	if err != nil {
		return nil, fmt.Errorf("GCN linear forward failed: %w", err)
	}

	// 2. Aggregate: A·(X·W). MatMul batches only over 4D
	// [batch, heads, rows, cols], so 3D operands are reshaped
	// to 4D with a single head, and the result reshaped back.
	var out *tensor.Tensor

	if len(linearOut.Shape) == 3 && len(adj.Shape) == 3 {
		batchSize := linearOut.Shape[0]
		nodes := linearOut.Shape[1]
		feats := linearOut.Shape[2]

		lin4D, err := linearOut.Reshape([]int{batchSize, 1, nodes, feats})
		if err != nil {
			return nil, err
		}

		adj4D, err := adj.Reshape([]int{batchSize, 1, nodes, nodes})
		if err != nil {
			return nil, err
		}

		out4D, err := adj4D.MatMul(lin4D)
		if err != nil {
			return nil, err
		}

		out, err = out4D.Reshape([]int{batchSize, nodes, l.Linear.Weights.Shape[1]})
		if err != nil {
			return nil, err
		}

	} else if len(linearOut.Shape) == 2 && len(adj.Shape) == 2 {
		var err error
		out, err = adj.MatMul(linearOut)
		if err != nil {
			return nil, err
		}
	} else {
		return nil, fmt.Errorf("GCN dimension mismatch/unsupported: adj %v, input %v", adj.Shape, inputs.Shape)
	}

	l.adj = adj
	l.linearOut = linearOut

	return out, nil
}

// Backward: out = adj·linearOut, so dL/dLinearOut = adjᵀ·grad.
// The result is handed to the linear layer's Backward.
func (l *GCNLayer) Backward(grad *tensor.Tensor) error {
	var adjT *tensor.Tensor
	var err error

	if len(l.adj.Shape) == 3 {
		adjT, err = l.adj.Transpose(1, 2)
	} else {
		adjT, err = l.adj.Transpose(0, 1)
	}
	if err != nil {
		return fmt.Errorf("GCN backward transpose failed: %w", err)
	}

	// As in Forward, a 3D gradient goes through 4D for MatMul.
	var dLinearOut *tensor.Tensor
	if len(grad.Shape) == 3 {
		b, n, f := grad.Shape[0], grad.Shape[1], grad.Shape[2]
		grad4D, err := grad.Reshape([]int{b, 1, n, f})
		if err != nil {
			return fmt.Errorf("GCN backward grad reshape failed: %w", err)
		}
		adjT4D, err := adjT.Reshape([]int{b, 1, n, n})
		if err != nil {
			return fmt.Errorf("GCN backward adjT reshape failed: %w", err)
		}

		res4D, err := adjT4D.MatMul(grad4D)
		if err != nil {
			return fmt.Errorf("GCN backward matmul failed: %w", err)
		}
		dLinearOut, err = res4D.Reshape([]int{b, n, f})
		if err != nil {
			return fmt.Errorf("GCN backward res reshape failed: %w", err)
		}
	} else {
		dLinearOut, err = adjT.MatMul(grad)
		if err != nil {
			return err
		}
	}

	// Linear.Backward takes the gradient w.r.t. its output,
	// which is exactly dLinearOut.
	return l.Linear.Backward(dLinearOut)
}
