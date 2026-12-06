package tensor

import (
	"math/rand"
	"sort"
)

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
