package brain

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/golangast/gollemer-model/data"
)

func wrapTestPairs() []data.Pair {
	var pairs []data.Pair
	for i := 0; i < 60; i++ {
		pairs = append(pairs, data.Pair{
			Input:  fmt.Sprintf("make a file named notes%d.txt please", i),
			Output: fmt.Sprintf("created notes%d.txt", i),
		})
	}
	// Label-only rows must stay out of the split, exactly as
	// in Train, or the regenerated merges would drift.
	pairs = append(pairs, data.Pair{Input: "label only row", Output: ""})
	return pairs
}

// A wrapped checkpoint unwraps to the checkpoint bytes with
// the merges the trainer's own code path learns from the
// same split, and wrapping twice is byte-identical
// (deterministic regeneration).
func TestWrapCheckpointRoundTrip(t *testing.T) {
	dir := t.TempDir()
	ckpt := filepath.Join(dir, "brain.gob.ckpt")
	gobBytes := []byte("fake model gob bytes")
	if err := os.WriteFile(ckpt, gobBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	pairs := wrapTestPairs()

	out1 := filepath.Join(dir, "test1.gob")
	res, err := WrapCheckpoint(pairs, ckpt, out1, 0.95, 700)
	if err != nil {
		t.Fatal(err)
	}
	if res.TrainPairs != 57 || res.HeldPairs != 3 {
		t.Errorf("split %d/%d, want 57/3 (label-only row excluded)", res.TrainPairs, res.HeldPairs)
	}
	if res.SidecarChecked {
		t.Error("SidecarChecked with no sidecar present")
	}

	modelPath, kind, merges, cleanup, err := unwrapBrainFile(out1)
	if err != nil {
		t.Fatal(err)
	}
	defer cleanup()
	if kind != "bpe" || len(merges) != res.Merges || res.Merges == 0 {
		t.Errorf("unwrapped kind %q merges %d, want bpe/%d", kind, len(merges), res.Merges)
	}
	inner, err := os.ReadFile(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(inner, gobBytes) {
		t.Errorf("inner gob %q, want checkpoint bytes %q", inner, gobBytes)
	}

	// The header merges are exactly buildBPEVocab's over the
	// training split — the trainer's code path, not a copy.
	trainPairs, _, err := trainingSplit(pairs, 0.95)
	if err != nil {
		t.Fatal(err)
	}
	v, bpeTok := buildBPEVocab(trainPairs, 700)
	if VocabFingerprint(v) != res.Fingerprint {
		t.Errorf("fingerprint %d, want %d", res.Fingerprint, VocabFingerprint(v))
	}
	wantHdr, _ := json.Marshal(brainFileHeader{Kind: "bpe", Merges: bpeTok.Merges()})
	wrapped, err := os.ReadFile(out1)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasPrefix(wrapped, []byte(brainFileMagic+"\n"+string(wantHdr)+"\n")) {
		t.Error("wrapped header differs from trainer-path header")
	}

	out2 := filepath.Join(dir, "test2.gob")
	if _, err := WrapCheckpoint(pairs, ckpt, out2, 0.95, 700); err != nil {
		t.Fatal(err)
	}
	wrapped2, err := os.ReadFile(out2)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(wrapped, wrapped2) {
		t.Error("wrapping the same checkpoint twice is not byte-identical")
	}
}

// The sidecar check is the guard against the wrong-corpus
// header: a matching fingerprint wraps, a mismatched one
// fails loudly and writes nothing.
func TestWrapCheckpointSidecarGuard(t *testing.T) {
	dir := t.TempDir()
	ckpt := filepath.Join(dir, "brain.gob.ckpt")
	if err := os.WriteFile(ckpt, []byte("fake model gob bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	pairs := wrapTestPairs()
	trainPairs, _, err := trainingSplit(pairs, 0.95)
	if err != nil {
		t.Fatal(err)
	}
	v, _ := buildBPEVocab(trainPairs, 700)
	good := ckptMeta{Epoch: 8, VocabFP: VocabFingerprint(v), TrainFrac: 0.95}
	raw, _ := json.Marshal(good)
	if err := os.WriteFile(ckpt+".json", raw, 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "test.gob")
	res, err := WrapCheckpoint(pairs, ckpt, out, 0.95, 700)
	if err != nil {
		t.Fatal(err)
	}
	if !res.SidecarChecked || res.SidecarEpoch != 8 {
		t.Errorf("sidecar checked=%v epoch=%d, want true/8", res.SidecarChecked, res.SidecarEpoch)
	}

	bad := good
	bad.VocabFP++
	raw, _ = json.Marshal(bad)
	if err := os.WriteFile(ckpt+".json", raw, 0o644); err != nil {
		t.Fatal(err)
	}
	outBad := filepath.Join(dir, "test-bad.gob")
	if _, err := WrapCheckpoint(pairs, ckpt, outBad, 0.95, 700); err == nil {
		t.Fatal("mismatched sidecar fingerprint wrapped without error")
	} else if !strings.Contains(err.Error(), "refusing to wrap") {
		t.Errorf("mismatch error %q, want a refusal", err)
	}
	if _, err := os.Stat(outBad); !os.IsNotExist(err) {
		t.Error("mismatched wrap left an output file behind")
	}

	// Wrong split fraction against a good sidecar also refuses.
	raw, _ = json.Marshal(good)
	if err := os.WriteFile(ckpt+".json", raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := WrapCheckpoint(pairs, ckpt, outBad, 0, 700); err == nil {
		t.Fatal("wrong train fraction wrapped without error")
	}
}

// An already-wrapped brain file is refused, so the tool can
// never stack a second header on a finished brain.
func TestWrapCheckpointRefusesWrapped(t *testing.T) {
	dir := t.TempDir()
	ckpt := filepath.Join(dir, "brain.gob.ckpt")
	if err := os.WriteFile(ckpt, []byte(brainFileMagic+"\n{}\ngob"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := WrapCheckpoint(wrapTestPairs(), ckpt, filepath.Join(dir, "out.gob"), 0.95, 700); err == nil {
		t.Fatal("already-wrapped file wrapped without error")
	}
}
