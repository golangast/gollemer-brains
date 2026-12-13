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
