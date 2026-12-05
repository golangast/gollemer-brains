package nn

import (
	"compress/gzip"
	"encoding/gob"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"

	. "github.com/golangast/gollemer-brains/tensor"
)

// OptimizerState is the serializable Adam state — step counter
// and moments — saved with a checkpoint so a resumed run does
// not pay the cold-start regression of zeroed moments.
type OptimizerState struct {
	T     int         // Global step counter
	MData [][]float32 // 1st moment, indexed by parameter order
	VData [][]float32 // 2nd moment, indexed by parameter order
}

// An Optimizer updates a fixed set of parameters from their
// gradients, one Step at a time.
type Optimizer interface {
	Step()
	ZeroGrad()
	ClipGradients()
	SetLearningRate(lr float32)
	GetLearningRate() float32
	ResetStagnantMoments(t *Tensor)
	// ResetAllMoments wipes all Adam m/v accumulators so bad momentum can't
	// keep pushing weights in the wrong direction after a divergence event.
	ResetAllMoments()
}

// A TrainingProfile is a named preset of training
// hyperparameters; see GetProfile.
type TrainingProfile struct {
	Name          string
	LR            float32
	Lambda        float32 // Weight Decay
	ClipThreshold float32 // Gradient Clipping
	HealThreshold float32 // When to reset experts (e.g., 0.85)
	WarmupSteps   int     // Steps before applying full LR
}

func GetProfile(name string) TrainingProfile {
	switch name {
	case "aggressive":
		return TrainingProfile{
			Name: "Aggressive", LR: 2e-3, Lambda: 0.005,
			ClipThreshold: 2.0, HealThreshold: 0.70, WarmupSteps: 100,
		}
	case "stable":
		return TrainingProfile{
			Name: "Stable", LR: 5e-4, Lambda: 0.01,
			ClipThreshold: 1.0, HealThreshold: 0.90, WarmupSteps: 500,
		}
	default: // "standard", and anything unrecognized
		return TrainingProfile{
			Name: "Standard", LR: 1e-3, Lambda: 0.01,
			ClipThreshold: 1.0, HealThreshold: 0.85, WarmupSteps: 200,
		}
	}
}

// Adam is the Adam optimizer, with decoupled weight decay
// (AdamW), per-parameter gradient clipping by global norm, and
// a separate, higher learning rate for router parameters.
type Adam struct {
	parameters    []*Tensor
	learningRate  float32
	beta1         float32
	beta2         float32
	epsilon       float32
	t             int
	m             map[*Tensor]*Tensor // 1st moment vector
	v             map[*Tensor]*Tensor // 2nd moment vector
	ClipThreshold float32
	Lambda        float32 // Weight decay (Lambda)
	HealThreshold float32 // When to reset experts (e.g., 0.85)
	WarmupSteps   int     // Steps before applying full LR
	RouterLR      float32 // Different learning rate for router parameters
}

// NewOptimizer creates an Adam optimizer over parameters. The
// moment tensors are allocated lazily on the first Step: eager
// allocation would spike memory by 2× the parameter count,
// enough to trip the OOM killer on small machines.
func NewOptimizer(parameters []*Tensor, learningRate float32, clipThreshold float32) Optimizer {
	o := &Adam{
		parameters:    parameters,
		learningRate:  learningRate,
		beta1:         0.9,
		beta2:         0.999,
		epsilon:       1e-8,
		t:             0,
		m:             make(map[*Tensor]*Tensor),
		v:             make(map[*Tensor]*Tensor),
		ClipThreshold: clipThreshold,
		Lambda:        0.001,
		RouterLR:      learningRate * 15.0,
	}
	return o
}

// ClipGradients scales all gradients by one factor when their
// total L2 norm exceeds ClipThreshold, so the relative sizes of
// the gradients are preserved.
func (o *Adam) ClipGradients() {
	if o.ClipThreshold <= 0 {
		return
	}
	totalNorm := float32(0.0)
	for _, p := range o.parameters {
		if p.Grad != nil {
			for _, g := range p.Grad.Data {
				totalNorm += g * g
			}
		}
	}
	totalNorm = float32(math.Sqrt(float64(totalNorm)))
	if totalNorm > o.ClipThreshold {
		scale := o.ClipThreshold / totalNorm
		for _, p := range o.parameters {
			if p.Grad != nil {
				MulScalar(p.Grad.Data, scale, p.Grad.Data)
			}
		}
	}
}

// ResetStagnantMoments zeroes the moments of the weights t's
// timid mask marks stagnant, so accumulated history cannot
// damp the effect of a perturbation nudge.
func (o *Adam) ResetStagnantMoments(t *Tensor) {
	if t.TimidMask() == nil {
		return
	}
	m, okM := o.m[t]
	v, okV := o.v[t]
	if !okM || !okV {
		return
	}
	for i, stagnant := range t.TimidMask() {
		if stagnant {
			m.Data[i] = 0
			v.Data[i] = 0
		}
	}
}

// ResetAllMoments zeroes every moment accumulator and the
// step counter. Call it after a divergence rollback, so stale
// momentum cannot keep driving the weights the wrong way at
// the reduced learning rate.
func (o *Adam) ResetAllMoments() {
	for _, p := range o.parameters {
		if m, ok := o.m[p]; ok {
			for i := range m.Data {
				m.Data[i] = 0
			}
		}
		if v, ok := o.v[p]; ok {
			for i := range v.Data {
				v.Data[i] = 0
			}
		}
	}
	o.t = 0 // Restart the bias-correction schedule.
}

// SnapshotParameters copies every parameter's values into a
// map keyed by tensor pointer — a "best checkpoint" snapshot
// for RestoreParameters.
func (o *Adam) SnapshotParameters() map[*Tensor][]float32 {
	snap := make(map[*Tensor][]float32, len(o.parameters))
	for _, p := range o.parameters {
		clone := make([]float32, len(p.Data))
		copy(clone, p.Data)
		snap[p] = clone
	}
	return snap
}

// RestoreParameters writes a snapshotted weight copy back into the live
// parameter tensors and resets all Adam moments so training restarts cleanly.
func (o *Adam) RestoreParameters(snap map[*Tensor][]float32) {
	for _, p := range o.parameters {
		if saved, ok := snap[p]; ok && len(saved) == len(p.Data) {
			copy(p.Data, saved)
		}
	}
	o.ResetAllMoments()
}

// SaveState writes the step counter and moments to path as
// gzip-compressed gob. It streams one tensor at a time:
// encoding the whole state at once would spike memory.
func (o *Adam) SaveState(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("optimizer SaveState: create file: %w", err)
	}
	defer f.Close()
	gz := gzip.NewWriter(f)
	defer gz.Close()
	enc := gob.NewEncoder(gz)

	if err := enc.Encode(o.t); err != nil {
		return err
	}
	if err := enc.Encode(len(o.parameters)); err != nil {
		return err
	}
	for _, p := range o.parameters {
		if m, ok := o.m[p]; ok {
			if err := enc.Encode(m.Data); err != nil {
				return err
			}
		} else {
			if err := enc.Encode([]float32(nil)); err != nil {
				return err
			}
		}
		if v, ok := o.v[p]; ok {
			if err := enc.Encode(v.Data); err != nil {
				return err
			}
		} else {
			if err := enc.Encode([]float32(nil)); err != nil {
				return err
			}
		}
	}
	return nil
}

// LoadState restores the state SaveState wrote.
func (o *Adam) LoadState(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("optimizer LoadState: open: %w", err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return fmt.Errorf("optimizer LoadState: gzip: %w", err)
	}
	defer gz.Close()
	dec := gob.NewDecoder(gz)

	var t, count int
	if err := dec.Decode(&t); err != nil {
		return err
	}
	if err := dec.Decode(&count); err != nil {
		return err
	}
	o.t = t

	for i, p := range o.parameters {
		if i >= count {
			break
		}
		var mData, vData []float32
		if err := dec.Decode(&mData); err != nil {
			return err
		}
		if err := dec.Decode(&vData); err != nil {
			return err
		}

		if len(mData) == len(p.Data) {
			o.m[p] = NewTensor(p.Shape, mData, false)
		}
		if len(vData) == len(p.Data) {
			o.v[p] = NewTensor(p.Shape, vData, false)
		}
	}
	return nil
}

// SnapshotState captures the full Adam state (step counter + m/v
// moments, indexed by parameter order) as plain data. Together with a
// parameter snapshot it makes a restart lossless: RestoreState on a
// fresh Adam over identical parameters reproduces the exact next
// update the original optimizer would have taken. Parameters whose
// moments were never allocated (lazy init) snapshot as zeros.
func (o *Adam) SnapshotState() *OptimizerState {
	st := &OptimizerState{
		T:     o.t,
		MData: make([][]float32, len(o.parameters)),
		VData: make([][]float32, len(o.parameters)),
	}
	for i, p := range o.parameters {
		m := make([]float32, len(p.Data))
		v := make([]float32, len(p.Data))
		if mt, ok := o.m[p]; ok {
			copy(m, mt.Data)
		}
		if vt, ok := o.v[p]; ok {
			copy(v, vt.Data)
		}
		st.MData[i] = m
		st.VData[i] = v
	}
	return st
}

// RestoreState loads a SnapshotState into this optimizer. It refuses
// (returns an error, leaving the optimizer untouched) when the state
// does not match this optimizer's parameter list in count or shape,
// so a mismatched state can never silently corrupt a resumed run.
func (o *Adam) RestoreState(st *OptimizerState) error {
	if st == nil {
		return fmt.Errorf("optimizer RestoreState: nil state")
	}
	if len(st.MData) != len(o.parameters) || len(st.VData) != len(o.parameters) {
		return fmt.Errorf("optimizer RestoreState: state covers %d/%d params, optimizer has %d",
			len(st.MData), len(st.VData), len(o.parameters))
	}
	for i, p := range o.parameters {
		if len(st.MData[i]) != len(p.Data) || len(st.VData[i]) != len(p.Data) {
			return fmt.Errorf("optimizer RestoreState: param %d shape mismatch (%d/%d vs %d)",
				i, len(st.MData[i]), len(st.VData[i]), len(p.Data))
		}
	}
	o.t = st.T
	for i, p := range o.parameters {
		m := make([]float32, len(p.Data))
		copy(m, st.MData[i])
		o.m[p] = NewTensor(p.Shape, m, false)
		v := make([]float32, len(p.Data))
		copy(v, st.VData[i])
		o.v[p] = NewTensor(p.Shape, v, false)
	}
	return nil
}

// Step performs one optimization step. Parameters update in
// parallel across worker goroutines. A parameter whose timid
// mask marks a weight stagnant updates that weight at 3× the
// learning rate; router parameters are clamped to [-2.5, 2.5]
// after the update so the router cannot collapse onto one
// expert.
func (o *Adam) Step() {
	o.t++

	// Allocate the moment tensors up front, single-threaded:
	// the workers below read the maps concurrently.
	for _, p := range o.parameters {
		if p.Grad != nil {
			if _, ok := o.m[p]; !ok {
				o.m[p] = NewTensor(p.Shape, make([]float32, len(p.Data)), false)
				o.v[p] = NewTensor(p.Shape, make([]float32, len(p.Data)), false)
			}
		}
	}

	var wg sync.WaitGroup
	// Cap the workers: past 16, context switching costs more
	// than the parallelism gains.
	numWorkers := runtime.NumCPU()
	if numWorkers > 16 {
		numWorkers = 16
	}

	paramChan := make(chan *Tensor, len(o.parameters))
	for _, p := range o.parameters {
		if p.Grad != nil {
			paramChan <- p
		}
	}
	close(paramChan)

	for i := 0; i < numWorkers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range paramChan {
				m := o.m[p].Data
				v := o.v[p].Data
				grad := p.Grad.Data
				param := p.Data

				lr := o.learningRate
				if p.IsRouter {
					lr = o.RouterLR
				}

				if p.TimidMask() != nil {
					b1t := float32(1.0 - math.Pow(float64(o.beta1), float64(o.t)))
					b2t := float32(1.0 - math.Pow(float64(o.beta2), float64(o.t)))

					mask := p.TimidMask()
					for i := range param {
						m[i] = o.beta1*m[i] + (1-o.beta1)*grad[i]
						v[i] = o.beta2*v[i] + (1-o.beta2)*grad[i]*grad[i]

						effectiveLR := lr
						if mask[i] {
							effectiveLR *= 3.0
						}

						mHat := m[i] / b1t
						vHat := v[i] / b2t
						denom := float32(math.Sqrt(float64(vHat))) + o.epsilon

						update := (mHat / denom) + (o.Lambda * param[i])
						param[i] -= effectiveLR * update
					}
				} else {
					AdamWUpdate(param, grad, m, v, lr, o.beta1, o.beta2, o.epsilon, o.Lambda, o.t)
				}

				if p.IsRouter {
					for i := range param {
						if param[i] > 2.5 {
							param[i] = 2.5
						}
						if param[i] < -2.5 {
							param[i] = -2.5
						}
					}
				}
			}
		}()
	}
	wg.Wait()
}

// ZeroGrad resets the gradients of all parameters in parallel.
func (o *Adam) ZeroGrad() {
	var wg sync.WaitGroup
	numWorkers := runtime.NumCPU()
	if numWorkers > 16 {
		numWorkers = 16
	}

	workCh := make(chan *Tensor, len(o.parameters))
	for _, p := range o.parameters {
		workCh <- p
	}
	close(workCh)

	for i := 0; i < numWorkers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range workCh {
				p.ZeroGrad()
			}
		}()
	}
	wg.Wait()
}

func (o *Adam) SetLearningRate(lr float32) {
	o.learningRate = lr
	o.RouterLR = lr * 15.0 // Routers learn faster, for exploration.
}

// GetLearningRate returns the current learning rate.
func (o *Adam) GetLearningRate() float32 {
	return o.learningRate
}

// SetRouterLR sets the router-specific learning rate.
func (o *Adam) SetRouterLR(lr float32) {
	o.RouterLR = lr
}

// GetRouterLR returns the router-specific learning rate.
func (o *Adam) GetRouterLR() float32 {
	return o.RouterLR
}

// A CoolingOptimizer wraps an Optimizer with a circuit
// breaker: Trigger drops the learning rate for a fixed number
// of steps so shaken weights can settle, then restores it.
type CoolingOptimizer struct {
	Base       Optimizer
	Cooldown   int // Steps remaining in the current cooldown
	IsActive   bool
	OriginalLR float32 // Learning rate to restore when cooling ends
}

// Step counts down the cooldown, restoring the original
// learning rate when it expires, then steps the base optimizer.
func (o *CoolingOptimizer) Step() {
	if o.IsActive {
		o.Cooldown--
		if o.Cooldown <= 0 {
			o.IsActive = false
			fmt.Printf("❄️ Recovery period over. Experts stabilized. Resuming LR: %.6f\n", o.OriginalLR)
			o.Base.SetLearningRate(o.OriginalLR)
		}
	}
	o.Base.Step()
}

// ZeroGrad resets the gradients of all parameters.
func (o *CoolingOptimizer) ZeroGrad() {
	o.Base.ZeroGrad()
}

// ClipGradients scales the gradients of all parameters.
func (o *CoolingOptimizer) ClipGradients() {
	o.Base.ClipGradients()
}

// SetLearningRate sets the base optimizer's learning rate.
// During a cooldown it instead records lr as the rate to
// restore when cooling ends, so a schedule change is not lost.
func (o *CoolingOptimizer) SetLearningRate(lr float32) {
	if o.IsActive {
		o.OriginalLR = lr
	} else {
		o.Base.SetLearningRate(lr)
	}
}

// GetLearningRate returns the base optimizer's learning rate.
func (o *CoolingOptimizer) GetLearningRate() float32 {
	return o.Base.GetLearningRate()
}

// ResetStagnantMoments delegates to the base optimizer.
func (o *CoolingOptimizer) ResetStagnantMoments(t *Tensor) {
	o.Base.ResetStagnantMoments(t)
}

// ResetAllMoments delegates to the base optimizer.
func (o *CoolingOptimizer) ResetAllMoments() {
	o.Base.ResetAllMoments()
}

// SnapshotParameters delegates to the base optimizer when it
// is an Adam; otherwise there is nothing to snapshot.
func (o *CoolingOptimizer) SnapshotParameters() map[*Tensor][]float32 {
	if adam, ok := o.Base.(*Adam); ok {
		return adam.SnapshotParameters()
	}
	return nil
}

// RestoreParameters delegates to the base optimizer when it
// is an Adam.
func (o *CoolingOptimizer) RestoreParameters(snap map[*Tensor][]float32) {
	if adam, ok := o.Base.(*Adam); ok {
		adam.RestoreParameters(snap)
	}
}

// Trigger starts a cooldown of the given length, with the
// learning rate immediately multiplied by reduction.
func (o *CoolingOptimizer) Trigger(steps int, reduction float32) {
	if !o.IsActive {
		o.OriginalLR = o.Base.GetLearningRate()
	}

	o.IsActive = true
	o.Cooldown = steps

	current := o.Base.GetLearningRate()
	o.Base.SetLearningRate(current * reduction)
	fmt.Printf("📉 Circuit Breaker: Cooling for %d steps at LR %f (Was: %f)\n", steps, current*reduction, current)
}

// SaveState saves the base optimizer's state when it is an
// Adam; with any other base it is a no-op.
func (o *CoolingOptimizer) SaveState(path string) error {
	if adam, ok := o.Base.(*Adam); ok {
		return adam.SaveState(path)
	}
	return nil
}

// LoadState restores the base optimizer's state when it is an
// Adam; with any other base it is a no-op.
func (o *CoolingOptimizer) LoadState(path string) error {
	if adam, ok := o.Base.(*Adam); ok {
		return adam.LoadState(path)
	}
	return nil
}
