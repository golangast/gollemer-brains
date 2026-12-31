// Command wrapckpt makes a bare training checkpoint
// loadable: checkpoints (<out>.ckpt / <out>.latest) are raw
// model gobs with no tokenizer, so judging one means
// prepending the brain-file header with the BPE merges its
// run learned. Those merges are deterministic given the
// corpus, split fraction, and merge cap, so this tool
// regenerates them from the training data — the same code
// path the trainer used — checks the vocabulary fingerprint
// against the checkpoint's JSON sidecar when one is present,
// and writes header + checkpoint to -out.
//
//	go run ./cmd/wrapckpt -data examples/mergedcommands13.jsonl -ckpt commandbrain13.gob.ckpt -out testbrain13.gob -train-frac 0.95 -bpe-merges 700
//
// -data, -train-frac, and -bpe-merges must match the run
// that produced the checkpoint. Never borrow the header
// from another corpus's brain file (head -2 other.gob):
// merges differ per corpus, and a wrong header loads fine
// and silently garbles every answer.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/golangast/gollemer-brains/brain"
	"github.com/golangast/gollemer-model/data"
)

func main() {
	dataFlag := flag.String("data", "", "path to the JSONL pairs file the run trained on (required)")
	ckptFlag := flag.String("ckpt", "", "path to the bare checkpoint gob to wrap, e.g. commandbrain2.gob.ckpt (required)")
	outFlag := flag.String("out", "testbrain.gob", "where to write the wrapped, loadable brain file")
	trainFracFlag := flag.Float64("train-frac", 0, "split fraction the run trained with (0 = default 80/20; must match the run)")
	bpeMergesFlag := flag.Int("bpe-merges", 700, "merge cap the run trained with (must match the run)")
	flag.Parse()

	if *dataFlag == "" || *ckptFlag == "" {
		fmt.Fprintln(os.Stderr, "wrapckpt: -data and -ckpt are required")
		flag.Usage()
		os.Exit(2)
	}
	pairs, err := data.LoadPairs(*dataFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, "wrapckpt:", err)
		os.Exit(1)
	}
	res, err := brain.WrapCheckpoint(pairs, *ckptFlag, *outFlag, *trainFracFlag, *bpeMergesFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, "wrapckpt:", err)
		os.Exit(1)
	}
	fmt.Printf("wrapckpt: %d train / %d held out, %d merges, %d pieces, vocab %d\n",
		res.TrainPairs, res.HeldPairs, res.Merges, res.Pieces, res.VocabSize)
	fmt.Printf("wrapckpt: vocab fingerprint %d\n", res.Fingerprint)
	if res.SidecarChecked {
		fmt.Printf("wrapckpt: sidecar %s.json matched (epoch %d) — header is this checkpoint's own\n", *ckptFlag, res.SidecarEpoch)
	} else {
		fmt.Printf("wrapckpt: WARNING no sidecar %s.json to check against — header correctness rests on -data/-train-frac/-bpe-merges matching the run\n", *ckptFlag)
	}
	fmt.Printf("wrapckpt: wrote %s\n", *outFlag)
}
