package brain

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// Adaptive job sampling: training-data weighting, not
// hardcoding.
//
// Corpus 13 epoch 9 (2027-01-01): chat and tying recovered
// under first-token weighting, but filetask still chose
// pointtask 12/12 and slotstask 7/10, while per-job
// attributed loss was chat 0.873, file 0.537, point 0.284,
// gist 0.296, slots 0.223. Jobs that are already learned
// (point/gist near-perfect job choice) keep taking the same
// share of every epoch as jobs that are still collapsing.
//
// This sampler changes only HOW OFTEN each training row is
// drawn, based on the job word in its own training output
// and that job's measured loss last epoch. It does not
// tell the model what any line means, does not supply or
// force a job word at run time, and does not exist outside
// training: askbrain and the shipped brain never see it.
// The model still has to learn the choice itself from the
// rows; the rows for hard jobs are simply shown more often
// and the rows for learned jobs less often, within caps.
//
// Mechanics: each epoch draws len(encoded) rows with
// replacement, probability proportional to the row's job
// weight. After the epoch, each job's target weight is
// (jobLoss / meanLoss)^strength, clamped to
// [jobWeightMin, jobWeightMax], then EMA-damped toward the
// target so weights cannot oscillate epoch to epoch, then
// renormalized so the row-weighted mean weight is 1 (epoch
// size and average dose stay put; only the mix shifts).
// Strength 0 (the default) is off: no resampling, training
// is bit-identical to before. Deployable mid-run at a
// resume: weights start at 1 and adapt from the first
// completed epoch's per-job loss, no checkpoint change.
const (
	jobWeightMin = 0.5
	jobWeightMax = 2.5
	jobWeightEMA = 0.3 // fraction of the way to target per epoch
)

type jobSampler struct {
	strength float64
	weights  map[string]float64
	rng      *rand.Rand
}

func newJobSampler(strength float64, seed int64) *jobSampler {
	return &jobSampler{
		strength: strength,
		weights:  map[string]float64{},
		rng:      rand.New(rand.NewSource(seed)),
	}
}

func (s *jobSampler) weight(job string) float64 {
	if w, ok := s.weights[job]; ok {
		return w
	}
	return 1
}

// draw returns len(enc) rows sampled with replacement by
// job weight. Rows with no job word weigh 1.
func (s *jobSampler) draw(enc []encodedPair) []encodedPair {
	cum := make([]float64, len(enc))
	total := 0.0
	for i, p := range enc {
		total += s.weight(p.job)
		cum[i] = total
	}
	out := make([]encodedPair, len(enc))
	for i := range out {
		x := s.rng.Float64() * total
		j := sort.Search(len(cum), func(j int) bool { return cum[j] > x })
		if j >= len(enc) {
			j = len(enc) - 1
		}
		out[i] = enc[j]
	}
	// Batches are built from length-sorted rows; the draw
	// is in random order, so restore the sort the batcher
	// assumes.
	sort.Slice(out, func(i, j int) bool {
		return len(out[i].input) < len(out[j].input)
	})
	return out
}

// update moves weights toward loss-proportional targets.
// losses is per-job attributed loss, rows the job's row
// counts in the full encoded set (for renormalization).
func (s *jobSampler) update(losses map[string]float64, rows map[string]int) {
	if len(losses) == 0 {
		return
	}
	mean, n := 0.0, 0
	for _, l := range losses {
		if l > 0 && !math.IsNaN(l) && !math.IsInf(l, 0) {
			mean += l
			n++
		}
	}
	if n == 0 || mean == 0 {
		return
	}
	mean /= float64(n)
	for job, l := range losses {
		if l <= 0 || math.IsNaN(l) || math.IsInf(l, 0) {
			continue
		}
		target := math.Pow(l/mean, s.strength)
		target = math.Max(jobWeightMin, math.Min(jobWeightMax, target))
		cur := s.weight(job)
		s.weights[job] = cur + jobWeightEMA*(target-cur)
	}
	// Renormalize: row-weighted mean weight back to 1, then
	// re-clamp (renormalizing can push a capped weight a
	// little past its cap; the cap is a guardrail, keep it).
	sum, tot := 0.0, 0
	for job, r := range rows {
		sum += s.weight(job) * float64(r)
		tot += r
	}
	if tot == 0 || sum == 0 {
		return
	}
	scale := float64(tot) / sum
	for job := range s.weights {
		w := s.weights[job] * scale
		s.weights[job] = math.Max(jobWeightMin, math.Min(jobWeightMax, w))
	}
}

// summary renders "job=w" sorted, for the epoch log.
func (s *jobSampler) summary() string {
	jobs := make([]string, 0, len(s.weights))
	for j := range s.weights {
		jobs = append(jobs, j)
	}
	sort.Strings(jobs)
	out := ""
	for i, j := range jobs {
		if i > 0 {
			out += " "
		}
		out += fmt.Sprintf("%s=%.2f", j, s.weights[j])
	}
	return out
}

// jobLosses exposes per-job attributed loss from jobStats
// for the sampler (same approximation as the log line).
func (s *jobStats) jobLosses() map[string]float64 {
	out := map[string]float64{}
	for job, toks := range s.tokens {
		if toks > 0 {
			out[job] = s.loss[job] / float64(toks)
		}
	}
	return out
}
