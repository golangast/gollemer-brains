# Brain merge: file + extractor in one 1024/1024 model

One trained reader doing two jobs, told which job by a declared
tag at the head of the line (`filetask` / `slotstask`,
brain/jobtag.go). The router prepends the tag; the user never
types or sees it. Design and reasoning:
`ledger-verify/merge-design.md` (2026-12-12).

**Superseded plan, at John's direction (2026-12-12 night):**
"Do the 1024/1024 but update the data where you think it will
work best." The design's staged small-first runs (1a at shipped
size, 1b at 256/512) are skipped; size and data change
together, so a win or a moved fence cannot be attributed to
one alone. Nothing is wired into
the shipped program: without `-commandbrain`, customcmd uses
the separate filebrain and extractor exactly as before.

## The corpus

`examples/mergedcommands.jsonl` — 28,208 rows, 27,995 seq2seq:

- originals verbatim, tagged: file 1,677 rows (1,464 seq2seq +
  213 label-only for the classifier sidecar), extractor 2,531;
- generated in the same declared shapes (templates extracted
  from the originals, refilled from widened invented
  name/value pools, compound/hyphenated/digit-tailed stems,
  plus extra declared phrasing templates incl. quoted and
  extra-value shapes): file 9,000, extractor 15,000 — about
  7x the original seq2seq rows, because at this width
  anti-memorization is the whole game. Generated
  rows carry no intent/kind, so the classifier sidecar trains
  on exactly the original 1,677 labeled rows, unchanged, and
  filePredict cannot drift. The trainer strips the tag before
  fitting the sidecar.
- Generated inputs are deduplicated against all originals and
  each other; the invented pools exclude the merge-probe names,
  so no probe line appears verbatim in training (verified
  against the fence line sets at prep time: the only verbatim
  overlap is a pre-existing original chat row).

Seq2seq proportions stay near the originals': file 37% /
extractor 63%. Regenerate after either source corpus changes:

`python3 examples/gen_mergedcommands.py`

## Train (1024/1024, more data)

`GOGC=200 go run ./cmd/train -data examples/mergedcommands.jsonl -out commandbrain.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0002 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1`

Synonyms stay off. The output is a new file (roughly
90–110 MB: CharDim follows EmbedDim in this engine, so the
char vectors are 1024-wide too — handled in brain/train.go,
not a free choice); the shipped `filebrain.gob` and
`custombrain.gob` are never overwritten. First log lines
should show 26,595 train / 1,400 held out.

Recipe reasoning: lr 0.0002 is gentler than the proven
512/1024 recipe (0.00025) because the embedding doubled;
clip 0.5 and warmup 3 carry over. BPE merges stay at the
shipped 700: a smoke attempt at 1,500 merges made vocab 3,092
and the epoch did not finish inside 2 hours on the VM (twice;
restarts killed it before the first checkpoint) — the wider
softmax is a real cost at 1024 wide, and 700 merges already
spell invented names piece by piece.

Why 12 epochs: the pointread evidence is that discipline
arrives late — 6 epochs invented wants, 12 over 46k streams
fixed it (~550k pair-passes). Here rows are short (1–3 output
tokens), so 12 epochs over ~26.6k train pairs (~320k
pair-passes) is the comparable dose without drilling the
corpus into memorization; checkpointing every epoch means an
interrupted run resumes, and best-by-training-loss still picks
the saved gob. Wall time, measured the hard way: full-corpus smoke epochs on
the VM (1.5 CPU) did not finish inside 2 hours (twice; restarts
and an OOM killed them before the first checkpoint — memory
peaked near the VM's limit, so watch RAM on the desktop too,
16 GB should hold it). A 5%-subset smoke epoch (1,399 pairs,
same recipe) took 12.5 min on the VM, loss 4.32 → 2.65 over
2 epochs, no divergence. Scaling that subset epoch to the
full 26,595 train pairs and by the pointread VM→desktop
throughput ratio (~4.75x): roughly 50 min/epoch on the
desktop, about 10 hours for 12 — an overnight run. The first
epoch line replaces the estimate; if it lands far above that,
fewer epochs is the declared lever, not a smaller corpus.

## Judge

Probes (cross-talk, unseen-name copy, extra values):

`MERGE_GOB=../../commandbrain.gob go test ./examples/customcmd/ -run TestMergeProbes -v`

Full program with the merged brain seated:

`go run ./examples/customcmd -commandbrain commandbrain.gob`

Then the standing fences, same as any round: router exam,
breadth, T1, T5, cousin, false-fire, sibling holdout, triage,
speaking, degradation, determinism, full suite.

## Ship bar (declared before training)

The merged gob replaces the two separate gobs only if every
fence holds at round-15 baseline or better — breadth file
answers 12, T1 28/0/4, T5 21/0/0, cousin 12/0/0, false-fire
claims 0 / teach offers 0, sibling 21/0/1, triage 32/0/2,
exam 49/50, speaking 44/45, degradation 0 wrong-gist,
determinism 100/100 — and the probes show no clean
wrong-shape answers, unseen-name verbatim copy no worse than
the shipped brains, and extra values still reported. Any
moved fence is John's call. Declared retry levers, one at a
time: fewer epochs, file×2 balancing, more generated data.
Two failed retries → measured negative, brains stay separate.

## 12-epoch verdict (2026-12-13) and continuing training

John trained the recipe above on his desktop: 12 epochs,
loss 1.366 → 0.112629, ~45 min/epoch, held-out spot check
correct. Probes against the ship bar: **cross-talk 8/12
clean wrong-shape (bar 0) — fail; extra-value fail**
("podcasts" heard as "podas"); **unseen-name verbatim
5/10 vs shipped brains' 0/10 — pass**. The model answers
by content and largely ignores the job tag, with mangled
spellings. Read: undertraining, same shape as pointread's
6-epoch want gap. Dose math: the shipped brains got 300
epochs over ~4k combined rows (~1.2M row-passes); the
merge got 12 over 26,595 train pairs (~319k). Matching
the shipped dose is ~45 epochs total. John: "just do all
epochs" — continue in +12 stages, judging probes after
each, rather than one blind run to 45 (best-by-training-
loss picks the saved gob; only the probes say whether
more epochs helped).

A completed run deletes its checkpoints, so `-resume`
alone restarts fresh. Reconstruction from the finished
gob works, with one trap: `commandbrain.gob` is a
BPE-wrapped brain file (magic line + JSON header + model
gob, brain/brainfile.go), while checkpoints are the bare
model gob (brain/checkpoint.go loads them with
LoadLayers directly). A plain `cp` to `.latest` does not
load; resume silently falls back to fresh epoch 1 (and
the log blames the missing `.ckpt.json`, masking the real
failure). Strip the two header lines instead. Verified
end-to-end on a small BPE model 2026-12-13: plain copy →
fresh restart; stripped copy + sidecar → RESUMED at the
right epoch, full LR, no re-warmup.

Continuation, stage by stage (back up each stage's gob
first; the run overwrites `commandbrain.gob` at the end):

`cp commandbrain.gob commandbrain-12ep.gob`

`tail -n +3 commandbrain.gob > commandbrain.gob.latest`

`printf '{"epoch":12,"best":0.112629,"last_checkpoint_best":0.112629,"lr":0.0002,"epochs_no_improve":0,"vocab_fp":15294858242864842924,"train_frac":0.95}' > commandbrain.gob.latest.json`

`GOGC=200 go run ./cmd/train -data examples/mergedcommands.jsonl -out commandbrain.gob -epochs 24 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0002 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1 -resume`

Semantics, verified in brain/train.go: `-epochs` is the
total to reach, not additional (24 = 12 more); the
sidecar's epoch/best/lr are restored, warmup is computed
from the absolute epoch so epoch 13 runs at full lr (no
re-warmup), and the 40-epoch LR halving lands at epoch
41. Adam moments are not checkpointed, so the optimizer
restarts fresh around the restored weights — clip 0.5
bounds the first steps. If no epoch beats the sidecar
best, the saved gob is the restored weights, so a stage
cannot regress by training loss. `vocab_fp` is
brain.VocabFingerprint over the vocab this corpus +
train-frac 0.95 + 700 merges builds (26,595 train /
1,400 held out, vocab 1,492 — matches the training log);
it changes if the corpus or split changes, and resume
refuses a mismatch. First log lines must show RESUMED
completed epoch=12 continuing at epoch 13; "starting
fresh" means reconstruction failed — stop and fix, do
not let it retrain from scratch. After each stage, judge
with the probe line above, back the gob up
(`commandbrain-24ep.gob`, …), and repeat reconstruction
with the new epoch and best (from the final "saved best
model" line) for the next +12. Epochs 13–24 ≈ 9 hours
at the measured pace; reaching ~45 total is ~25 more
hours across stages.
