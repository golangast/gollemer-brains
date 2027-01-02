package brain

// The trainer. Its loop discipline:
//
//   - batch 32, Adam at lr 1e-3, gradient clip 1.0, LR halved
//     every 40 epochs; size and recipe default to embed 128 /
//     hidden 256 / lr 1e-3 / clip 1.0 / no warmup, and
//     TrainOptions can override each (a wider model wants a
//     gentler recipe — see the pointread bigger round);
//   - divergence rollback: a NaN/Inf epoch, or an epoch after
//     epoch 5 landing above 3x the best loss, restores the best
//     weights and halves the LR; more than 5 rollbacks stops
//     the run;
//   - best-on-train-loss selection: the output .gob is written
//     once, at the end, from the best weights seen;
//   - checkpoints next to the output file: <out>.ckpt (+ .json
//     sidecar) holds the best weights, refreshed on improvement
//     with a 2-epoch minimum spacing; <out>.latest (+ .json) is
//     rewritten every epoch with the current weights, so a
//     killed run resumes where it stopped instead of replaying
//     from the last improvement — TrainOptions.CheckpointEvery
//     can space those .latest writes out (every N epochs),
//     trading a few replayed epochs for less checkpoint I/O;
//   - resume refuses a checkpoint whose vocabulary fingerprint
//     or layer config differs from the current run's — a vocab
//     index shift would silently corrupt the weights;
//   - early stop after 30 epochs without improvement.
//
// Only the char and copy layers are supported (see
// SupportedLayers); the others need corpus derivations this
// repo does not compute.

import (
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/golangast/gollemer-model/bpe"
	"github.com/golangast/gollemer-model/data"
	"github.com/golangast/gollemer-model/nn"
	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tokenizer"
	"github.com/golangast/gollemer-model/vocab"
)

const (
	batchSize = 32
	baseLR    = 1e-3
	gradClip  = 1.0
	embedDim  = 128
	hiddenDim = 256
)

// SupportedLayers are the layer names Train accepts: the ones
// that need no corpus derivations beyond the pairs themselves.
// "char" is the character-trigram layer; "copy" is the copy
// mechanism.
var SupportedLayers = []string{"char", "copy"}

// droppedLayers are layers whose derivations this repo does
// not compute; naming one is a clear error, not a silent no-op.
var droppedLayers = []string{"class", "frame", "frame-top", "frame-slots", "frame-soft", "turn", "memory"}

// TrainOptions configures one training run.
type TrainOptions struct {
	Layers []string // layer names to switch on (see SupportedLayers)
	Epochs int      // total epochs to reach (resume counts from the checkpoint)
	Resume bool     // continue from <out>.ckpt/.latest when usable
	// Augment is the probability that a pair's input is
	// replaced by a mutated variant in any given epoch (see
	// mutate.go). 0 (the default) is off. Each epoch re-rolls,
	// so over a run a pair is seen both clean and mangled.
	Augment float64
	// Synonyms is the probability that a pair's input has
	// one word swapped for a known synonym in any given
	// epoch (see synonyms.go). 0 (the default) is off. It
	// composes with Augment: the two rolls are independent.
	Synonyms float64
	// Tokenizer selects the text<->id layer: "" or "word"
	// is the original whole-word tokenizer; "bpe" trains a
	// byte-pair-encoding tokenizer on the training split
	// and builds the vocabulary from its pieces (see the
	// bpe package). The choice is recorded in the saved
	// brain file; LoadBrain restores the matching one and
	// refuses a file it cannot interpret.
	Tokenizer string
	// BPEMerges caps how many merges BPE learns (only used
	// when Tokenizer is "bpe"). 0 means the default, 700.
	BPEMerges int
	// CheckpointEvery spaces the <out>.latest checkpoint
	// writes: 0 or 1 (the default) rewrites it every epoch;
	// N > 1 rewrites it every N epochs, so a killed run
	// replays at most N-1 epochs on resume.
	// The best checkpoint (<out>.ckpt) is not affected — it
	// is already gated on improvement.
	CheckpointEvery int
	// EmbedDim and HiddenDim size the model. 0 (the
	// default) keeps the shipped 128/256. A wider model
	// is a different checkpoint configuration: resume
	// refuses to cross sizes, as it should.
	EmbedDim  int
	HiddenDim int
	// LR is Adam's starting learning rate; 0 keeps 1e-3.
	// The 40-epoch halving and the divergence rollback
	// scale from whatever start is given.
	LR float64
	// GradClip is the gradient clip norm; 0 keeps 1.0.
	GradClip float64
	// WarmupEpochs ramps the effective LR linearly from
	// LR/WarmupEpochs at epoch 1 to the full scheduled LR
	// at epoch WarmupEpochs. 0 (the default) is no warmup.
	WarmupEpochs int
	// TrainFrac is the fraction of pairs that train; the
	// rest are held out. 0 (the default) keeps the
	// historical 80/20 split (data.Split) exactly. The
	// held-out pairs are never scored during training —
	// checkpoint selection is training loss, and five of
	// them are only printed at the end as a spot check —
	// so a run judged on external frozen sets can raise
	// this (e.g. 0.95) and train on nearly everything.
	// 1.0 trains on all of it and skips the spot check.
	// The split shuffles with data.Split's seed, so 0.8
	// here partitions identically to the default. The
	// fraction is recorded in checkpoint sidecars and
	// resume refuses to cross fractions.
	TrainFrac float64
	// BatchSize caps rows per batch; 0 keeps 32. A larger
	// batch means fewer optimizer steps per epoch (and a
	// different loss averaging), so it is a recipe change,
	// not just a speed knob — see BatchTokenBudget.
	BatchSize int
	// BatchTokenBudget caps one batch's padded input cells
	// (rows x longest input); 0 keeps 384. The 384 default
	// was sized for VM memory at 1024 wide: long
	// conversation rows batch only 3-8 at a time, which
	// starves the matmul workers on a many-thread desktop.
	// Raising it (with BatchSize) batches more rows per
	// step; activation memory grows with the budget.
	BatchTokenBudget int
	// FirstTokenWeight weights the first output token's loss
	// relative to every other token (weighted mean). 0 or 1
	// keeps plain mean loss, bit-identical. In corpus 13 the
	// first token is the job word the model chooses itself;
	// weighting it counters routing collapse, where one job's
	// shape crowds out the rest while average loss falls.
	// Implemented brains-side via an auxiliary first-token
	// batch (see firsttoken.go); no engine change.
	FirstTokenWeight float64
	// AdaptiveJobSampling is the strength of per-job
	// resampling by last epoch's per-job loss (see
	// jobsample.go): rows of high-loss jobs are drawn
	// more often, rows of learned jobs less, weights
	// EMA-damped and capped [0.5, 2.5]. 0 (the default)
	// is off and training is bit-identical to before.
	// 1.0 makes target weights proportional to relative
	// job loss. This is training-data weighting only;
	// nothing at run time knows it exists.
	AdaptiveJobSampling float64
}

// Train trains a brain on pairs and writes it to outPath.
// pairs is the FULL dataset: Train applies the deterministic
// split itself (80/20 via data.Split, or TrainOptions.
// TrainFrac of it), builds the vocabulary from the training
// split, and prints a few held-out predictions at the end.
func Train(pairs []data.Pair, outPath string, opts TrainOptions) error {
	cfg := seq2seq.DefaultLayersConfig()
	for _, name := range opts.Layers {
		switch {
		case contains(SupportedLayers, name):
			if err := cfg.Set(name, true); err != nil {
				return err
			}
		case contains(droppedLayers, name):
			return fmt.Errorf("layer %q is not in the standalone extraction: its corpus derivations live in Gollemer's chat package (see README)", name)
		default:
			return fmt.Errorf("unknown layer %q (supported: %s)", name, strings.Join(SupportedLayers, ", "))
		}
	}
	if opts.Augment < 0 || opts.Augment > 1 {
		return fmt.Errorf("augment probability %v is outside [0, 1]", opts.Augment)
	}
	if opts.Synonyms < 0 || opts.Synonyms > 1 {
		return fmt.Errorf("synonyms probability %v is outside [0, 1]", opts.Synonyms)
	}
	kind := opts.Tokenizer
	if kind == "" {
		kind = "word"
	}
	if kind != "word" && kind != "bpe" {
		return fmt.Errorf("unknown tokenizer %q (want \"word\" or \"bpe\")", opts.Tokenizer)
	}
	if opts.BPEMerges < 0 {
		return fmt.Errorf("bpe merges %d is negative", opts.BPEMerges)
	}
	epochs := opts.Epochs
	if epochs <= 0 {
		epochs = 200
	}
	eDim, hDim := opts.EmbedDim, opts.HiddenDim
	if eDim == 0 {
		eDim = embedDim
	}
	if hDim == 0 {
		hDim = hiddenDim
	}
	if eDim < 0 || hDim < 0 {
		return fmt.Errorf("embed/hidden dims must be positive (got %d/%d; 0 keeps the %d/%d default)", opts.EmbedDim, opts.HiddenDim, embedDim, hiddenDim)
	}
	lr0 := opts.LR
	if lr0 == 0 {
		lr0 = baseLR
	}
	if lr0 < 0 {
		return fmt.Errorf("learning rate %v is negative (0 keeps the %v default)", opts.LR, baseLR)
	}
	clip := opts.GradClip
	if clip == 0 {
		clip = gradClip
	}
	if clip < 0 {
		return fmt.Errorf("gradient clip %v is negative (0 keeps the %v default)", opts.GradClip, gradClip)
	}
	if opts.WarmupEpochs < 0 {
		return fmt.Errorf("warmup epochs %d is negative", opts.WarmupEpochs)
	}
	bSize := opts.BatchSize
	if bSize == 0 {
		bSize = batchSize
	}
	if bSize < 0 {
		return fmt.Errorf("batch size %d is negative (0 keeps the %d default)", opts.BatchSize, batchSize)
	}
	bBudget := opts.BatchTokenBudget
	if bBudget == 0 {
		bBudget = batchTokenBudget
	}
	if bBudget < 0 {
		return fmt.Errorf("batch token budget %d is negative (0 keeps the %d default)", opts.BatchTokenBudget, batchTokenBudget)
	}
	if opts.FirstTokenWeight < 0 {
		return fmt.Errorf("first-token weight %v is negative (0 or 1 keeps plain mean loss)", opts.FirstTokenWeight)
	}
	if opts.AdaptiveJobSampling < 0 {
		return fmt.Errorf("adaptive job sampling strength %v is negative (0 is off)", opts.AdaptiveJobSampling)
	}
	if opts.TrainFrac < 0 || opts.TrainFrac > 1 {
		return fmt.Errorf("train fraction %v is outside [0, 1] (0 keeps the default 80/20 split)", opts.TrainFrac)
	}
	// CharDim is not a free choice (the char vector adds
	// into token embeddings); the engine forces it to
	// EmbedDim at construction and stores it in the model
	// config, so set it here too or a wider model's
	// checkpoint would refuse to resume against itself.
	cfg.EmbedDim, cfg.HiddenDim, cfg.CharDim = eDim, hDim, eDim

	// Label-only rows (an intent, no output) are command
	// examples, not chat pairs: there is no reply for the
	// seq2seq to learn, so they stay out of its split and
	// vocabulary. They still train the intent classifier at
	// the end of the run (see trainIntents).
	chatPairs := make([]data.Pair, 0, len(pairs))
	for _, p := range pairs {
		if strings.TrimSpace(p.Output) != "" {
			chatPairs = append(chatPairs, p)
		}
	}
	labelOnly := len(pairs) - len(chatPairs)
	if len(chatPairs) < 10 {
		return fmt.Errorf("need at least 10 pairs with outputs to train, have %d (label-only intent rows do not count)", len(chatPairs))
	}

	// trainingSplit re-applies the label-only filter above;
	// sharing it (and buildBPEVocab below) with
	// WrapCheckpoint is what guarantees a wrapped checkpoint
	// gets the merges its own run learned.
	trainPairs, heldPairs, err := trainingSplit(pairs, opts.TrainFrac)
	if err != nil {
		return err
	}
	if opts.TrainFrac != 0 {
		log.Printf("[train] train fraction %.2f: training on nearly all of it, %d held out for the end-of-training spot check", opts.TrainFrac, len(heldPairs))
	}
	var v *vocab.Vocabulary
	var tok *tokenizer.Tokenizer
	var bpeTok *bpe.Tokenizer
	if kind == "bpe" {
		v, bpeTok = buildBPEVocab(trainPairs, opts.BPEMerges)
		tok, err = tokenizer.NewTokenizer(v)
		if err != nil {
			return err
		}
		log.Printf("[train] tokenizer: bpe — %d merges learned, %d pieces", len(bpeTok.Merges()), len(bpeTok.Pieces()))
	} else {
		v, tok, err = BuildVocab(trainPairs)
		if err != nil {
			return err
		}
	}
	enc := &encoder{v: v, tok: tok, bpe: bpeTok}
	log.Printf("[train] dataset: %d pairs -> %d train, %d held out; vocab size=%d", len(chatPairs), len(trainPairs), len(heldPairs), v.Size())
	if labelOnly > 0 {
		log.Printf("[train] %d of the %d rows are label-only (intent, no output): skipped for the brain, used by the intent classifier", labelOnly, len(pairs))
	}

	encoded := make([]encodedPair, 0, len(trainPairs))
	for _, p := range trainPairs {
		ep, ok := encodePair(p, enc)
		if !ok {
			continue
		}
		encoded = append(encoded, ep)
	}
	if len(encoded) == 0 {
		return fmt.Errorf("no encodable training pairs")
	}
	sort.Slice(encoded, func(i, j int) bool { return len(encoded[i].input) < len(encoded[j].input) })

	curFP := VocabFingerprint(v)
	ckptPath, metaPath, latestPath, latestMetaPath := ckptPathsFor(outPath)
	latestEvery := opts.CheckpointEvery
	if latestEvery < 1 {
		latestEvery = 1
	}

	startEpoch := 1
	lr := float32(lr0)
	best := float32(math.Inf(1))
	epochsNoImprove := 0
	lastCheckpointBest := float32(math.Inf(1))
	lastCheckpointEpoch := 0
	var model *seq2seq.LayersModel
	var pendingLatest *seq2seq.LayersModel

	checkCfg := func(m *seq2seq.LayersModel) error {
		if m.Config != cfg {
			return fmt.Errorf("checkpoint config %+v does not match requested %+v; refusing to resume across configurations", m.Config, cfg)
		}
		return nil
	}

	if opts.Resume {
		bm, bmeta, berr := loadCheckpoint(tok, curFP, opts.TrainFrac, ckptPath, metaPath)
		lm, lmeta, lerr := loadCheckpoint(tok, curFP, opts.TrainFrac, latestPath, latestMetaPath)
		if berr == nil {
			berr = checkCfg(bm)
		}
		if lerr == nil {
			lerr = checkCfg(lm)
		}
		switch {
		case lerr == nil && (berr != nil || lmeta.Epoch > bmeta.Epoch):
			startEpoch = lmeta.Epoch + 1
			lr = lmeta.LR
			best = float32(lmeta.Best)
			epochsNoImprove = lmeta.EpochsNoImprove
			if berr == nil {
				lastCheckpointBest = float32(bmeta.LastCheckpointBest)
				lastCheckpointEpoch = bmeta.Epoch
			} else {
				lastCheckpointBest = float32(lmeta.LastCheckpointBest)
			}
			if berr == nil && !(lmeta.Best < lmeta.LastCheckpointBest) {
				model = bm
				pendingLatest = lm
			} else {
				model = lm
			}
			log.Printf("[train] RESUMED from latest checkpoint: completed epoch=%d best=%.6f lr=%.6f no-improve=%d (continuing at epoch %d)",
				lmeta.Epoch, lmeta.Best, lmeta.LR, lmeta.EpochsNoImprove, startEpoch)
		case berr == nil:
			model = bm
			startEpoch = bmeta.Epoch + 1
			lr = bmeta.LR
			best = float32(bmeta.Best)
			lastCheckpointBest = float32(bmeta.LastCheckpointBest)
			lastCheckpointEpoch = bmeta.Epoch
			epochsNoImprove = bmeta.EpochsNoImprove
			log.Printf("[train] RESUMED from checkpoint: completed epoch=%d best=%.6f lr=%.6f (continuing at epoch %d)",
				bmeta.Epoch, bmeta.Best, bmeta.LR, startEpoch)
		default:
			log.Printf("[train] -resume given but checkpoint unusable (%v); starting fresh from epoch 1", berr)
		}
	}
	if opts.Resume && opts.LR > 0 && model != nil && float32(opts.LR) != lr {
		// An explicit -lr on resume is a recipe change the
		// caller asked for (e.g. batch-size step correction);
		// the sidecar LR would otherwise silently win.
		log.Printf("[train] resume LR override: sidecar %.6f -> flag %.6f", lr, opts.LR)
		lr = float32(opts.LR)
	}
	if model == nil {
		base, err := seq2seq.NewSeq2Seq(v.Size(), v.Size(), eDim, hDim, tok, v)
		if err != nil {
			return err
		}
		model, err = seq2seq.NewLayersModel(base, cfg, seq2seq.LayersDerivations{})
		if err != nil {
			return err
		}
	} else {
		cfg = model.Config
	}
	opt := nn.NewOptimizer(model.Parameters(), float32(lr0), float32(clip))
	adam, ok := opt.(*nn.Adam)
	if !ok {
		return fmt.Errorf("optimizer is not *nn.Adam")
	}
	adam.SetLearningRate(lr)
	bestParams := adam.SnapshotParameters()
	if pendingLatest != nil {
		if err := copyWeightsInto(model, pendingLatest); err != nil {
			return err
		}
		pendingLatest = nil
	}
	rollbacks := 0

	batches, batchMetas := makeBatchesWithMeta(encoded, bSize, bBudget, v.PaddingTokenID)
	log.Printf("[train] %d encoded pairs, %d batches/epoch, embed=%d hidden=%d lr=%.6f clip=%.2f warmup=%d, layers=%v, epochs<=%d, batch=%d token-budget=%d",
		len(encoded), len(batches), eDim, hDim, lr, clip, opts.WarmupEpochs, opts.Layers, epochs, bSize, bBudget)

	// warmupFactor scales the scheduled LR during the
	// opening epochs (1 when warmup is off or finished).
	// The checkpoint sidecars store the scheduled LR, so a
	// resumed run recomputes the factor from its epoch.
	warmupFactor := func(epoch int) float32 {
		if opts.WarmupEpochs <= 0 || epoch >= opts.WarmupEpochs {
			return 1
		}
		return float32(epoch) / float32(opts.WarmupEpochs)
	}

	// The augmentation stream exists only when an
	// augmentation is on; with both at 0 the loop below
	// trains on the prebuilt batches untouched.
	var augRng *rand.Rand
	if opts.Augment > 0 || opts.Synonyms > 0 {
		augRng = rand.New(rand.NewSource(augmentSeed))
	}
	if opts.Augment > 0 {
		log.Printf("[train] mutation augmentation on: each pair's input is re-rolled every epoch with probability %.2f (seed %d)", opts.Augment, augmentSeed)
	}
	if opts.Synonyms > 0 {
		log.Printf("[train] synonym augmentation on: each pair's input may swap one word for a known synonym every epoch with probability %.2f", opts.Synonyms)
	}
	// Adaptive job sampling (jobsample.go). Weights start
	// at 1 even on resume and adapt from the first
	// completed epoch, so it can deploy mid-run.
	var sampler *jobSampler
	jobRowCounts := map[string]int{}
	if opts.AdaptiveJobSampling > 0 {
		sampler = newJobSampler(opts.AdaptiveJobSampling, 20270101)
		for _, p := range encoded {
			if p.job != "" {
				jobRowCounts[p.job]++
			}
		}
		log.Printf("[train] adaptive job sampling on: strength %.2f, weights capped [%.1f, %.1f], updated per epoch from per-job loss", opts.AdaptiveJobSampling, jobWeightMin, jobWeightMax)
	}

	for epoch := startEpoch; epoch <= epochs; epoch++ {
		if epoch > 1 && (epoch-1)%40 == 0 {
			lr *= 0.5
		}
		effLR := lr * warmupFactor(epoch)
		adam.SetLearningRate(effLR)
		epochBatches := batches
		epochMetas := batchMetas
		epochEncoded := encoded
		if sampler != nil {
			epochEncoded = sampler.draw(encoded)
		}
		if augRng != nil {
			epochBatches, epochMetas = makeBatchesWithMeta(rerollEncoded(epochEncoded, augRng, opts.Augment, opts.Synonyms, enc), bSize, bBudget, v.PaddingTokenID)
		} else if sampler != nil {
			epochBatches, epochMetas = makeBatchesWithMeta(epochEncoded, bSize, bBudget, v.PaddingTokenID)
		}
		var epochLoss float64
		stats := newJobStats()
		for bi, b := range epochBatches {
			adam.ZeroGrad()
			loss, err := model.TrainBatchLayersWeighted(b, opts.FirstTokenWeight)
			if err != nil {
				return fmt.Errorf("epoch %d: %w", epoch, err)
			}
			epochLoss += float64(loss)
			stats.add(epochMetas[bi], loss)
			adam.ClipGradients()
			adam.Step()
		}
		avg := float32(epochLoss / float64(len(epochBatches)))

		if math.IsNaN(float64(avg)) || math.IsInf(float64(avg), 0) || (epoch > 5 && avg > best*3) {
			rollbacks++
			log.Printf("[train] DIVERGENCE at epoch=%d loss=%.6f (best=%.6f); rolling back (lr %.6f -> %.6f)",
				epoch, avg, best, lr, lr*0.5)
			adam.RestoreParameters(bestParams)
			lr *= 0.5
			adam.SetLearningRate(lr * warmupFactor(epoch))
			if rollbacks > 5 {
				log.Printf("[train] too many rollbacks; stopping")
				break
			}
			continue
		}

		if avg < best {
			best = avg
			bestParams = adam.SnapshotParameters()
			epochsNoImprove = 0
		} else {
			epochsNoImprove++
		}
		log.Printf("[train] epoch=%d avg_loss=%.6f best=%.6f lr=%.6f", epoch, avg, best, effLR)
		log.Printf("[train] epoch=%d per-job rows/attributed-loss~ %s", epoch, stats.summary())
		if sampler != nil {
			sampler.update(stats.jobLosses(), jobRowCounts)
			log.Printf("[train] epoch=%d job sampling weights for next epoch: %s", epoch, sampler.summary())
		}

		if best < lastCheckpointBest && epoch-lastCheckpointEpoch >= 2 {
			adam.RestoreParameters(bestParams)
			meta := ckptMeta{
				Epoch:              epoch,
				Best:               float64(best),
				LastCheckpointBest: float64(best),
				LR:                 lr,
				EpochsNoImprove:    epochsNoImprove,
				VocabFP:            curFP,
				TrainFrac:          opts.TrainFrac,
			}
			if err := saveCheckpoint(model, meta, ckptPath, metaPath); err != nil {
				return err
			}
			lastCheckpointBest = best
			lastCheckpointEpoch = epoch
			log.Printf("[train] checkpointed best model (loss=%.6f) to %s", best, ckptPath)
		}
		if latestDue(epoch, latestEvery) {
			latestLCB := lastCheckpointBest
			if math.IsInf(float64(latestLCB), 1) {
				latestLCB = best
			}
			latestMeta := ckptMeta{
				Epoch:              epoch,
				Best:               float64(best),
				LastCheckpointBest: float64(latestLCB),
				LR:                 lr,
				EpochsNoImprove:    epochsNoImprove,
				VocabFP:            curFP,
				TrainFrac:          opts.TrainFrac,
			}
			if err := saveCheckpoint(model, latestMeta, latestPath, latestMetaPath); err != nil {
				return err
			}
		}
		if epochsNoImprove >= 30 {
			log.Printf("[train] early stopping: 30 epochs without improvement")
			break
		}
	}

	adam.RestoreParameters(bestParams)
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil && filepath.Dir(outPath) != "." {
		return err
	}
	if err := saveBrainFile(outPath, model, kind, mergesOf(bpeTok)); err != nil {
		return err
	}
	log.Printf("[train] saved best model (loss=%.6f) to %s", best, outPath)
	for _, p := range []string{ckptPath, metaPath, latestPath, latestMetaPath} {
		if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
			log.Printf("[train] warning: could not remove %s: %v", p, err)
		}
	}

	// Held-out spot check: a few pairs the model never trained
	// on, with the reference beside the prediction.
	br := &Brain{Model: model, tok: tok, bpeTok: bpeTok}
	n := len(heldPairs)
	if n > 5 {
		n = 5
	}
	for i := 0; i < n; i++ {
		ans, err := br.Answer(heldPairs[i].Input)
		if err != nil {
			continue
		}
		log.Printf("[train] held-out Q: %s\n[train] held-out A: %s (reference: %s)", heldPairs[i].Input, ans, heldPairs[i].Output)
	}
	return trainIntents(pairs, outPath)
}

// splitFrac is data.Split with a chosen training fraction:
// same fixed seed, same shuffled order, so frac 0.8 gives
// exactly the default partition and a higher fraction's
// training set is a superset of it (the held-out remainder
// shrinks from the same tail). frac 1.0 holds nothing out.
func splitFrac(pairs []data.Pair, frac float64) (train, held []data.Pair) {
	rng := rand.New(rand.NewSource(20260926))
	order := rng.Perm(len(pairs))
	nTrain := int(frac * float64(len(pairs)))
	train = make([]data.Pair, 0, nTrain)
	held = make([]data.Pair, 0, len(pairs)-nTrain)
	for i, idx := range order {
		if i < nTrain {
			train = append(train, pairs[idx])
		} else {
			held = append(held, pairs[idx])
		}
	}
	return train, held
}

func contains(xs []string, x string) bool {
	for _, s := range xs {
		if s == x {
			return true
		}
	}
	return false
}
