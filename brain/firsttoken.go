package brain

import (
	"fmt"
	"sort"

	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tensor"
)

// First-token loss weighting, brains-side.
//
// In corpus 13 the first output token is the job word the
// model must choose itself (chattask/filetask/...), but it is
// 1 token in an output averaging many, so plain mean loss
// dilutes the routing signal — epoch 8 routing collapsed to
// pointtask while average loss fell. The engine's
// TrainBatchLayers owns the loss reduction and has no
// per-position weights, so instead of forking the engine we
// run an auxiliary batch whose targets are truncated to
// [BOS, first, pad]: its loss is exactly the mean first-token
// loss, and its gradient is exactly that loss's gradient.
// The full and auxiliary gradients recombine into the exact
// weighted-mean gradient:
//
//	weighted loss = (sum_all + (w-1)*sum_first)
//	                / (count + (w-1)*rows)
//	grad = alpha*fullGrad + beta*auxGrad
//	alpha = count/denom, beta = (w-1)*rows/denom
//
// where fullGrad is the gradient of the mean over count
// tokens and auxGrad the gradient of the mean over rows
// first tokens. w=1 is bit-identical to no weighting (the
// auxiliary pass is skipped entirely).
//
// Cost: one extra forward/backward per batch with a 2-step
// decoder (encoder forward dominates), plus a gradient
// snapshot copy. Measured in the corpus 13 A/B; see
// examples/MULTITURN.md.

// firstTokenCoeffs returns alpha, beta for recombining the
// full-batch and auxiliary gradients, and the weighted loss
// from the two mean losses.
func firstTokenCoeffs(count, rows int, w float64) (alpha, beta float64) {
	denom := float64(count) + (w-1)*float64(rows)
	return float64(count) / denom, (w - 1) * float64(rows) / denom
}

func weightedFirstTokenLoss(fullLoss, auxLoss float32, count, rows int, w float64) float32 {
	alpha, beta := firstTokenCoeffs(count, rows, w)
	return float32(alpha*float64(fullLoss) + beta*float64(auxLoss))
}

// batchTokenCount counts non-pad target labels in a batch:
// the denominator of the engine's mean word loss (labels are
// TargetIDs[1:]).
func batchTokenCount(b seq2seq.LayersBatch) int {
	n := 0
	for _, row := range b.TargetIDs {
		for _, id := range row[1:] {
			if id != b.PadID {
				n++
			}
		}
	}
	return n
}

// firstTokenBatch truncates every target to [BOS, first, pad]
// so the engine's mean loss over the batch is the mean
// first-token loss. Inputs and surfaces are shared read-only.
func firstTokenBatch(b seq2seq.LayersBatch) seq2seq.LayersBatch {
	out := b
	out.TargetIDs = make([][]int, len(b.TargetIDs))
	out.TargetSurfs = make([][]string, len(b.TargetSurfs))
	for i, row := range b.TargetIDs {
		tg := []int{row[0], b.PadID, b.PadID}
		if len(row) > 1 {
			tg[1] = row[1]
		}
		out.TargetIDs[i] = tg
		surfs := []string{"", "", ""}
		if i < len(b.TargetSurfs) {
			copy(surfs, b.TargetSurfs[i])
			surfs[2] = ""
		}
		out.TargetSurfs[i] = surfs
	}
	return out
}

// gradSnapshot copies every parameter gradient so the
// auxiliary pass's contribution can be separated from the
// full pass's. Buffers are reused across batches.
type gradSnapshot struct {
	bufs [][]float32
}

func (s *gradSnapshot) take(params []*tensor.Tensor) {
	if len(s.bufs) != len(params) {
		s.bufs = make([][]float32, len(params))
	}
	for i, p := range params {
		if p.Grad == nil {
			s.bufs[i] = nil
			continue
		}
		if len(s.bufs[i]) != len(p.Grad.Data) {
			s.bufs[i] = make([]float32, len(p.Grad.Data))
		}
		copy(s.bufs[i], p.Grad.Data)
	}
}

// recombine rewrites grads (currently full+aux) as
// alpha*full + beta*aux using the snapshot of full.
func (s *gradSnapshot) recombine(params []*tensor.Tensor, alpha, beta float64) {
	a, b := float32(alpha), float32(beta)
	for i, p := range params {
		if p.Grad == nil || s.bufs[i] == nil {
			continue
		}
		g, snap := p.Grad.Data, s.bufs[i]
		for j := range g {
			g[j] = a*snap[j] + b*(g[j]-snap[j])
		}
	}
}

// jobStats accumulates per-job attributed loss for one epoch.
// Batch loss is a mean over mixed jobs, so attribution is by
// each job's share of the batch's target tokens — approximate,
// and labeled as such in the log. It exists to make a job's
// collapse visible, not as an exact per-job loss.
type jobStats struct {
	rows   map[string]int
	tokens map[string]int
	loss   map[string]float64 // token-weighted attributed loss sum
}

func newJobStats() *jobStats {
	return &jobStats{rows: map[string]int{}, tokens: map[string]int{}, loss: map[string]float64{}}
}

func (s *jobStats) add(meta batchMeta, batchLoss float32) {
	for job, toks := range meta.jobTokens {
		s.tokens[job] += toks
		s.loss[job] += float64(batchLoss) * float64(toks)
	}
	for job, rows := range meta.jobRows {
		s.rows[job] += rows
	}
}

// summary renders "job rows=N loss~X" sorted by job name.
func (s *jobStats) summary() string {
	jobs := make([]string, 0, len(s.rows))
	for j := range s.rows {
		jobs = append(jobs, j)
	}
	sort.Strings(jobs)
	out := ""
	for i, j := range jobs {
		if i > 0 {
			out += " "
		}
		avg := 0.0
		if s.tokens[j] > 0 {
			avg = s.loss[j] / float64(s.tokens[j])
		}
		out += j + "=" + itoa(s.rows[j]) + "/" + ftoa3(avg)
	}
	return out
}

func itoa(n int) string { return fmt.Sprintf("%d", n) }

func ftoa3(f float64) string { return fmt.Sprintf("%.3f", f) }
