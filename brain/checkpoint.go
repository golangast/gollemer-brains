package brain

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/golangast/gollemer-model/seq2seq"
	"github.com/golangast/gollemer-model/tokenizer"
)

// ckptMeta is the sidecar written next to every checkpoint. It
// records exactly where a killed run stopped so -resume can
// pick up with the same learning rate, best-loss tracking, and
// vocabulary it had.
type ckptMeta struct {
	Epoch              int     `json:"epoch"`
	Best               float64 `json:"best"`
	LastCheckpointBest float64 `json:"last_checkpoint_best"`
	LR                 float32 `json:"lr"`
	EpochsNoImprove    int     `json:"epochs_no_improve"`
	VocabFP            uint64  `json:"vocab_fp"`
	// TrainFrac is the split fraction the run trained
	// with (0 = default 80/20; omitted then, so default
	// sidecars are unchanged). Resume refuses to cross
	// fractions: a different split is a different run,
	// even where the vocabulary happens to match.
	TrainFrac float64 `json:"train_frac,omitempty"`
}

// ckptPathsFor returns the checkpoint paths living next to the
// output model: best (.ckpt) and latest (.latest), each with a
// JSON sidecar.
func ckptPathsFor(out string) (ckptPath, metaPath, latestPath, latestMetaPath string) {
	return out + ".ckpt", out + ".ckpt.json", out + ".latest", out + ".latest.json"
}

// latestDue reports whether the <out>.latest checkpoint is
// written at this epoch under the given cadence (1 = every
// epoch). saveCheckpoint writes
// the weights and the sidecar together, so the pair stays
// consistent at any cadence; a sparser cadence only means a
// resumed run replays a few more epochs.
func latestDue(epoch, every int) bool {
	if every < 1 {
		every = 1
	}
	return epoch%every == 0
}

func saveCheckpoint(model *seq2seq.LayersModel, meta ckptMeta, ckptPath, metaPath string) error {
	if err := os.MkdirAll(filepath.Dir(ckptPath), 0o755); err != nil {
		return err
	}
	tmp := ckptPath + ".tmp"
	if err := model.Save(tmp); err != nil {
		return err
	}
	if err := os.Rename(tmp, ckptPath); err != nil {
		return err
	}
	data, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	return os.WriteFile(metaPath, data, 0o644)
}

func loadCheckpoint(tok *tokenizer.Tokenizer, curFP uint64, trainFrac float64, ckptPath, metaPath string) (*seq2seq.LayersModel, ckptMeta, error) {
	var meta ckptMeta
	raw, err := os.ReadFile(metaPath)
	if err != nil {
		return nil, meta, fmt.Errorf("no checkpoint sidecar: %w", err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		return nil, meta, fmt.Errorf("bad checkpoint sidecar: %w", err)
	}
	if meta.VocabFP != curFP {
		return nil, meta, fmt.Errorf("checkpoint vocab fingerprint %d != current %d; refusing to resume across data changes", meta.VocabFP, curFP)
	}
	if meta.TrainFrac != trainFrac {
		return nil, meta, fmt.Errorf("checkpoint train fraction %v != requested %v; refusing to resume across split changes", meta.TrainFrac, trainFrac)
	}
	model, err := seq2seq.LoadLayers(ckptPath, tok)
	if err != nil {
		return nil, meta, err
	}
	return model, meta, nil
}

// copyWeightsInto copies src's parameter values into dst,
// in place.
func copyWeightsInto(dst, src *seq2seq.LayersModel) error {
	dp := dst.Parameters()
	sp := src.Parameters()
	if len(dp) != len(sp) {
		return fmt.Errorf("parameter count mismatch on resume (%d vs %d)", len(dp), len(sp))
	}
	for i := range dp {
		if len(dp[i].Data) != len(sp[i].Data) {
			return fmt.Errorf("parameter %d size mismatch on resume", i)
		}
		copy(dp[i].Data, sp[i].Data)
	}
	return nil
}
