package brain

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/golangast/gollemer-model/bpe"
	"github.com/golangast/gollemer-model/data"
	"github.com/golangast/gollemer-model/vocab"
)

// buildBPEVocab learns BPE merges from the training split's
// own word stream (inputs and outputs, duplicates kept:
// frequency is the signal) and builds the vocabulary from
// the pieces it can produce — each in a bare and a "##"
// continuation form. Train and WrapCheckpoint share this
// exact code path: a checkpoint wrapped with merges learned
// any other way would load fine and silently garble, because
// the piece indices would not mean what the weights think
// they mean.
func buildBPEVocab(trainPairs []data.Pair, merges int) (*vocab.Vocabulary, *bpe.Tokenizer) {
	if merges == 0 {
		merges = 700
	}
	var words []string
	for _, p := range trainPairs {
		words = append(words, TokenizeLower(p.Input)...)
		words = append(words, TokenizeLower(p.Output)...)
	}
	bpeTok := bpe.Train(words, merges)
	v := vocab.NewVocabulary()
	for _, piece := range bpeTok.Pieces() {
		v.AddToken(piece)
		v.AddToken("##" + piece)
	}
	return v, bpeTok
}

// trainingSplit applies Train's exact pair selection to a
// full dataset: label-only rows (an intent, no output) stay
// out, then the deterministic split — data.Split for the
// default 80/20, splitFrac for a chosen fraction.
func trainingSplit(pairs []data.Pair, trainFrac float64) (train, held []data.Pair, err error) {
	chatPairs := make([]data.Pair, 0, len(pairs))
	for _, p := range pairs {
		if strings.TrimSpace(p.Output) != "" {
			chatPairs = append(chatPairs, p)
		}
	}
	if trainFrac == 0 {
		train, held = data.Split(chatPairs)
		return train, held, nil
	}
	train, held = splitFrac(chatPairs, trainFrac)
	if len(train) == 0 {
		return nil, nil, fmt.Errorf("train fraction %v of %d pairs leaves nothing to train on", trainFrac, len(chatPairs))
	}
	return train, held, nil
}

// WrapResult reports what WrapCheckpoint regenerated and
// checked, so the caller can print it for the record.
type WrapResult struct {
	TrainPairs     int
	HeldPairs      int
	Merges         int
	Pieces         int
	VocabSize      int
	Fingerprint    uint64
	SidecarChecked bool // a .ckpt.json sidecar was present and matched
	SidecarEpoch   int  // epoch recorded in that sidecar (0 if none)
}

// WrapCheckpoint turns a bare checkpoint gob (the .ckpt /
// .latest weights file, which carries no tokenizer) into a
// loadable brain file by regenerating the BPE merges the
// training run learned and prepending the brain-file header
// (see brainfile.go).
//
// The merges are deterministic given the corpus, the split
// fraction, and the merge cap — same seed, same split, same
// word stream — so pairs must be the exact dataset the run
// trained on, with the same trainFrac and bpeMerges it used
// (trainFrac 0 = the default 80/20 split; bpeMerges 0 =
// 700). When the checkpoint's JSON sidecar (<ckpt>.json) is
// present, the regenerated vocabulary fingerprint and train
// fraction are checked against it and any mismatch is a
// loud error with nothing written: wrapping with another
// corpus's header produces a brain that loads and garbles,
// which is exactly the failure this tool exists to prevent.
// Without a sidecar there is nothing to check against, so
// the wrap proceeds and SidecarChecked reports false.
func WrapCheckpoint(pairs []data.Pair, ckptPath, outPath string, trainFrac float64, bpeMerges int) (WrapResult, error) {
	var res WrapResult
	if trainFrac < 0 || trainFrac > 1 {
		return res, fmt.Errorf("train fraction %v is outside [0, 1] (0 keeps the default 80/20 split)", trainFrac)
	}
	if bpeMerges < 0 {
		return res, fmt.Errorf("bpe merges %d is negative", bpeMerges)
	}
	if ckptPath == outPath {
		return res, fmt.Errorf("refusing to wrap %s onto itself", ckptPath)
	}
	trainPairs, heldPairs, err := trainingSplit(pairs, trainFrac)
	if err != nil {
		return res, err
	}
	v, bpeTok := buildBPEVocab(trainPairs, bpeMerges)
	res.TrainPairs = len(trainPairs)
	res.HeldPairs = len(heldPairs)
	res.Merges = len(bpeTok.Merges())
	res.Pieces = len(bpeTok.Pieces())
	res.VocabSize = v.Size()
	res.Fingerprint = VocabFingerprint(v)

	if raw, err := os.ReadFile(ckptPath + ".json"); err == nil {
		var meta ckptMeta
		if err := json.Unmarshal(raw, &meta); err != nil {
			return res, fmt.Errorf("bad checkpoint sidecar %s.json: %w", ckptPath, err)
		}
		if meta.VocabFP != res.Fingerprint {
			return res, fmt.Errorf("regenerated vocab fingerprint %d != sidecar %d (%s.json); wrong corpus, split, or merge count — refusing to wrap", res.Fingerprint, meta.VocabFP, ckptPath)
		}
		if meta.TrainFrac != trainFrac {
			return res, fmt.Errorf("sidecar train fraction %v != requested %v; refusing to wrap across split changes", meta.TrainFrac, trainFrac)
		}
		res.SidecarChecked = true
		res.SidecarEpoch = meta.Epoch
	} else if !os.IsNotExist(err) {
		return res, err
	}

	gobBytes, err := os.ReadFile(ckptPath)
	if err != nil {
		return res, err
	}
	if bytes.HasPrefix(gobBytes, []byte(brainFileMagic+"\n")) {
		return res, fmt.Errorf("%s already carries a brain-file header; refusing to wrap it twice", ckptPath)
	}
	hdr, err := json.Marshal(brainFileHeader{Kind: "bpe", Merges: bpeTok.Merges()})
	if err != nil {
		return res, err
	}
	if dir := filepath.Dir(outPath); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return res, err
		}
	}
	tmp := outPath + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return res, err
	}
	if _, err := fmt.Fprintf(f, "%s\n%s\n", brainFileMagic, hdr); err != nil {
		f.Close()
		os.Remove(tmp)
		return res, err
	}
	if _, err := f.Write(gobBytes); err != nil {
		f.Close()
		os.Remove(tmp)
		return res, err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return res, err
	}
	if err := os.Rename(tmp, outPath); err != nil {
		os.Remove(tmp)
		return res, err
	}
	return res, nil
}
