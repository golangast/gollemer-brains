# Brain merge: file + extractor in one 1024/1024 model

> Note (2026-12-31): the old merged corpora named below
> (mergedcommands*.jsonl up to 12) were removed at John's
> word; corpus 13 (`examples/mergedcommands13.jsonl`, see
> MULTITURN.md) is the one big-brain training file. Old
> corpora are recoverable from git history. This document
> stays as the historical record.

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

## Pointtask: knowing the point of the conversation (2026-12-13)

John's direction, same day: "i just want the bigger model to
know the point of multiconversation like nora ai does", then
"run it your self and give me the command for me to run it" —
so this prep did not wait for epoch-24 merge judging.
Design: `ledger-verify/multiturn-design.md` (revised).

A third job tag, `pointtask` (brain/jobtag.go): input is the
last up-to-8 user lines, talk and commands mixed, joined by
the declared separator `nextline`; output is the point in
pointread's format, `topic <label> want <label|none> tone
<label|none>`, so it judges head-to-head against the
pointread champion (primary 22/42, topic 34, want 38, tone
28) and the tally ledger (16/42). Nothing is wired into the
`topic` answer; the ledger still answers it until John rules
on wiring after judging.

Corpus `examples/mergedcommands2.jsonl` — 40,208 rows: the
28,208 merged rows verbatim plus 12,000 generated pointtask
conversations (talk-run 2,400, anchor 1,800, shift 1,800,
digression 1,500, command-run 1,800, talk+command 1,500,
correction 600, tone-arc 600; want-none 34%, tone-none 51%).
Scenarios declare the point; lines are sampled only from the
train halves of pairs.jsonl (per-intent split) and merged
command shapes. Every line in any pointread judging set
(primary 42, holdout62, copy/synthetic holdouts, dev sets),
every merge-probe line, and fence lines found in the pools
are excluded — verified programmatically in the generator,
along with zero overlap against the fresh holdout's lines.
Generated rows carry no intent/kind, so the sidecar is
unchanged. Regenerate: `python3 examples/gen_mergedcommands2.py`
(also rewrites the holdout below; both are committed).

Fresh sentence holdout `examples/pointtask-holdout.json`:
150 conversations written before training — 120 from the
reserved halves of pairs.jsonl (disjoint lines by
construction) plus 30 novel-topic conversations whose
subjects have no declared label. The novel subset measures
the unseen-label wall; it is reported, not gated. If the
wall is where pointtask loses, copied topic words are the
declared next experiment.

Trainer changes, both declared-token discipline: mutation
augmentation never mangles job tags or the `nextline`
separator (brain/mutate.go), and pointtask rows train at
augment 0 — per-task rate in rerollEncoded
(brain/synonyms.go), because sequence rows' few load-bearing
tone/want words must survive (pointread's augment-off
lesson). Command rows keep augment 0.5. Default behavior
without `-commandbrain` is byte-identical (19-line diff and
frozen battery at prep).

Train (fresh run — new tag, separator, and talk vocabulary
change the vocab, so resume from commandbrain.gob rightly
refuses; new gob name, incumbent and shipped brains
untouched). Stop-judge point is epoch 12; continuing to 24
uses the reconstruction procedure above with the new epoch
and best:

`GOGC=200 go run ./cmd/train -data examples/mergedcommands2.jsonl -out commandbrain2.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0002 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1`

First log lines should show about 38k train pairs.

Smoke (2026-12-13, VM, subset train-frac 0.02 = 799 pairs,
2 epochs): the bug hunt found a real one — flat batches of
32 long pointtask rows OOM-killed the VM twice (activation
memory grows with rows x input length at 1024 wide; it
would threaten a 16 GB desktop too). Fix in brain/encode.go:
length-aware batching caps one batch at 384 padded input
cells, so long rows batch 3–6 at a time and short command
rows batch exactly as before. With the cap the smoke
trained clean: loss 5.742 -> 4.113, no divergence,
checkpoint written epoch 1 (110 MB), resume from it after a
VM restart verified, spot check shows the pointtask shape,
sidecar 4 labels / 1,677 rows unchanged, judging harness
runs against the smoke gob (scores 0/42 primary, as
expected after 2 subset epochs). Smoke gob not committed.

Wall time, revised from the smoke: a subset epoch (799
pairs) took about 16 min on the VM. Scaling to the full
~38k train pairs and by the merge VM->desktop ratio
(~4.75x) gives roughly 2.5 hours/epoch on the desktop —
far above the design's 70–85 min estimate; long rows cost
more than the design allowed for. Epoch 12 is therefore
about 30 hours. The first epoch line replaces the
estimate; stopping at epoch 6 to judge (then reconstruct
and continue to 12) is the declared lever if that is too
long, not a smaller corpus. Watch RAM the first epoch.

Judge:

`MERGE_GOB=../../commandbrain2.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTask' -v`

Ship bar, declared before training: primary all-three
>= 22/42 with tone >= 28 (champion 22/42, tally 16/42),
holdout62 and fresh holdout reported, every round-15 fence
at baseline or better, and merge probes no worse than the
incumbent gob's judged numbers. Any moved fence is John's
call. Retry levers, one at a time: point-row share, epochs,
merges, augment. Two failed retries -> measured negative,
recorded.

## Pointtask epoch-8 verdict and corpus 3 (2026-12-16)

John stopped corpus 2 at epoch 8 (loss 0.078) and judged the
checkpoint. First judging was void: the checkpoint was wrapped
with `commandbrain.gob`'s BPE header, but merges are learned
per corpus (1/700 shared at the same position), so every input
was garbled. `cmd/wrapckpt` (384375a) regenerates a checkpoint's
own header deterministically and refuses on sidecar fingerprint
mismatch; never borrow a header across corpora again.

Correctly wrapped epoch 8: **primary 2/42 all-three (topic 14,
want 18, tone 18; bar 22/28)**, holdout62 25/62, fresh 84/120
(topic 103, want 106, tone 105), novel 0/30, cross-talk 8/12,
unseen verbatim 3/10, extra-value fail. Read: the model learned
corpus 2's generator templates, not the point. Diagnosis:
corpus 2 topic evidence was 3-5 same-topic pool lines, tone-none
51% with tone at the end, want-none 34%; thin-pool topics
starved (explain_module/queue/algorithm 1 usable pool line,
explain_parameter 0, comment/stack/deadlock/gc 2 each after
judging-line exclusion; 0-34 rows vs explain_file_io's 906).
John chose harder data over resuming epochs 9-12.

Corpus `examples/mergedcommands3.jsonl` — 42,208 rows: the
28,208 merged rows verbatim plus 14,000 pointtask rows
(`examples/gen_mergedcommands3.py`): 10,000 hard conversations
(~2 topic lines, challengers, compete/gray/wantchange/
correction/tonearc/short/long shapes, want and tone at varied
positions, newly written subject lines in many sentence shapes
so every topic gets 87+ rows, thin topics included:
module 106, queue 113, parameter 96, algorithm 111) plus 4,000
corpus-2-style rows for distribution retention. Tone-none 36%
(feelings/thanks ~21% each), want-none 28%, unique lines
11,187 vs corpus 2's 2,591. Leak discipline stricter than
corpus 2: every generated line rejected on exact match, shared
5-word run, or word-set Jaccard >= 0.7 against all
judging/probe/fence/holdout lines (31,999 candidate lines
rejected; 0 exact, 0 shared 5-grams in the shipped corpus).
Cross-talk and extra-value are merge-job tag-steering problems;
this data does not claim to fix them. Pointtask share rises
12k/40k -> 14k/42k; command rows unchanged verbatim.

Train (fresh run, new gob; first lines should show 39,895
train / 2,100 held out, vocab 1,494; ~5% more rows than
corpus 2, so roughly 3 hours/epoch at the measured pace —
judge the epoch-6 checkpoint with wrapckpt before committing
to 12):

`GOGC=200 go run ./cmd/train -data examples/mergedcommands3.jsonl -out commandbrain3.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0002 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1`

Judge a mid-run checkpoint (training stopped or in a second
terminal):

`go run ./cmd/wrapckpt -data examples/mergedcommands3.jsonl -ckpt commandbrain3.gob.ckpt -out testbrain3.gob -train-frac 0.95 -bpe-merges 700`

`MERGE_GOB=../../testbrain3.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTask' -v`

Ship bar unchanged: primary all-three >= 22/42, tone >= 28.

## Pointtask corpus-3 final verdict and corpus 4 (2026-12-19)

Corpus 3 finished 12 epochs on John's desktop 2026-12-19
(~3h20m/epoch). Losses: epoch 4 = 0.257, 6 = 0.117,
8 = 0.074, 9 = 0.0736 (best, saved), 10 = 0.079,
11 = 0.101, 12 = 0.096 — peaked at epoch 9, loss rose
after, so more epochs on that recipe would not help.
Judged along the way: epoch 4 primary 9/42, epoch 8
17/42 (topic 27, want 30, tone 37), epoch-9 best
**primary 18/42 all-three, tone 36** (bar 22/28; champion
22, tally 16), fresh 56/120 (91/90/99), novel 0/30,
cross-talk 6/12, unseen verbatim 3/10, extra-value still
failing ("cloud" at least heard). The direction proved
out (2 -> 9 -> 17 -> 18) but four short, and cross-talk /
unseen regressed as pointtask improved — shared-notebook
crowding. John chose harder data + lower LR over wiring
the pointread champion into `topic`.

Diagnosis: topic is the weak slot (27/42 at epoch 8),
misses are near-neighbor labels; want errors split
none-vs-action and near-neighbor wants; novel topics
remain the unseen-label wall (0/30, not chased by
leaking novel subjects).

Corpus `examples/mergedcommands4.jsonl` — 42,208 rows:
the 28,208 merged rows verbatim (byte-identical prefix)
plus 14,000 pointtask rows (`examples/gen_mergedcommands4.py`,
deterministic seed 20261219): 12,000 hard + 2,000
corpus-2-style (was 10,000 + 4,000). New shapes anchor1
(thinnest topic evidence vs a confusable challenger),
nearduel (equal evidence, declared confusable pair,
topic closes), wantnone (talk only, no action requested),
wantduel (confusable want pair, second want wins);
challengers in the new shapes and in comparison
templates come from declared confusable topic pairs
(slice/struct, queue/stack, exported/parameter, ...).
More sentence shapes, subject synonyms, and context
openers/closers: **31,930 unique lines** (corpus 3:
11,187). Every topic >= 105 rows (thin explain_* topics
112-138; explain_file_io 278). Want-none 30.9%,
tone-none 37.0% (feelings 20.5%, thanks 20.3%, apology
11.0%, compliment 11.3%). Leak discipline identical to
corpus 3: 20,256 candidate lines rejected (111 exact,
12,669 shared 5-gram, 7,476 Jaccard >= 0.7); shipped
corpus verified 0 exact, 0 shared 5-grams against all
judging/probe/fence/fresh+novel lines. Command rows
unchanged verbatim and pointtask share unchanged, so
crowding is not claimed fixed by data alone.

Train (fresh run, new gob; lower LR because corpus 3
peaked at epoch 9 and destabilized after at lr 0.0002 —
halving to 0.0001 with the same warmup trades slower
early climb for a later, cleaner peak; judge at epochs
4/8/12 with wrapckpt so the peak is measured, not
assumed). Same row count as corpus 3, so ~3h45m/epoch (3,366 batches vs corpus 3's 2,999 — longer rows)
on the desktop, ~45 hours for 12 around work pauses:

`GOGC=200 go run ./cmd/train -data examples/mergedcommands4.jsonl -out commandbrain4.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1`

Judge a mid-run checkpoint (training stopped or in a
second terminal; never borrow a BPE header):

`go run ./cmd/wrapckpt -data examples/mergedcommands4.jsonl -ckpt commandbrain4.gob.ckpt -out testbrain4.gob -train-frac 0.95 -bpe-merges 700`

`MERGE_GOB=../../testbrain4.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTask' -v`

Honest expectation: harder data + gentler LR should
push primary past 18 toward the 22 bar and hold the peak
later; it does not promise cross-talk (bar 0, last 6/12)
or novel topics. Ship bar unchanged: primary all-three
>= 22/42, tone >= 28, fences at baseline, probes no
worse. If corpus 4 also peaks below 22, the measured
read is that the shared notebook is the ceiling and the
separate pointread champion is the topic reader.

Corpus 4 start (2026-12-19/20): first start killed seconds
in (OOM, before epoch 1) at GOGC=200 — longest rows 635
chars vs corpus 3's 495, worst batches need ~65% more
attention memory. Retry with GOGC=50 GOMEMLIMIT=12GiB
survived; epoch 1 banked 2026-12-20 09:34, loss 1.362,
~4h05m/epoch measured (3,366 batches).

Fast-corpus experiment (John, 2026-12-20: "cant we just
have less data and try it so its not 4 hours a epoch" —
failure may not be data volume). `examples/mergedcommands4fast.jsonl`
(`examples/gen_fastcorpus4.py`, seed 20261220): all 14,000
corpus-4 pointtask rows byte-identical + a stratified third
of the command rows (9,403 of 28,208, by task/intent) =
23,403 rows. Honest cost: pointtask rows are the long ones
(72% of corpus characters), so batches only drop 3,366 ->
2,625 and desktop epoch time only ~4h05m -> ~3h10m, not a
third. Optional lever emitted alongside:
`examples/pointtaskonly4.jsonl` (14,000 pointtask rows
only, one job, no crowding) — measured first lines
13,300 train / 700 held out, vocab 1,490, 2,240
batches/epoch, so ~2h43m/epoch at corpus 4's pace, not
the hoped-for under-2h. Read: fast corpus peaks near
corpus 3's 18/42 => structure/crowding is the limit, not
volume; peaks much lower => volume was doing real work.

Train fast (same recipe, tighter GC from the corpus-4 OOM):

`GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands4fast.jsonl -out commandbrain4fast.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1`

Expected first lines: 22,165 train / 1,167 held out,
vocab 1,494, 2,625 batches/epoch, lr=0.000100. Judge at
epochs 4/8/12 via wrapckpt (never borrow a BPE header):

`go run ./cmd/wrapckpt -data examples/mergedcommands4fast.jsonl -ckpt commandbrain4fast.gob.ckpt -out testbrain4fast.gob -train-frac 0.95 -bpe-merges 700`

`MERGE_GOB=../../testbrain4fast.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTask' -v`

Bar unchanged: primary >= 22/42, tone >= 28; comparison
point is corpus 3's peak 18/42 (tone 36).

True-third experiment (John's choice, 2026-12-20, after
stopping the full corpus-4 run at epoch 1 banked, loss
1.362): `examples/mergedcommands4third.jsonl`
(`examples/gen_thirdcorpus4.py`, seed 20261221) — a
stratified third of EVERYTHING in corpus 4, pointtask
rows included, same ratio: 14,069 rows (pointtask 4,667,
filetask 3,559, slotstask 5,843), command rows stratified
by (job tag, intent), pointtask rows by (topic, tone),
largest-remainder allocation, rows byte-identical to
corpus 4. All 96 topics represented (min 34 rows, max 93);
tone mix and want-none share preserved proportionally.
Measured first lines: 13,298 train / 700 held out, vocab
1,494, 1,128 batches/epoch — at corpus 4's pace (3,366
batches = ~4h05m) about 1h20m/epoch on the desktop.

Dose caveat, declared before training: 12 epochs here
sees only ~4 full-data epochs' worth of pointtask rows.
This tests trajectory / speed / structure, not the full
dose. Climbing per-epoch like corpus 3/4 did means data
volume was not the wall; stalling early means dose
matters and the full corpus-4 run (resumable from its
epoch-1 checkpoint, `-resume` at the end) is the road.

Train (same recipe, tighter GC from the corpus-4 OOM):

`GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands4third.jsonl -out commandbrain4third.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1`

Expected first lines: 13,298 train / 700 held out, vocab
1,494, 1,128 batches/epoch, lr=0.000100. Judge at epochs
4/8/12 via wrapckpt (never borrow a BPE header):

`go run ./cmd/wrapckpt -data examples/mergedcommands4third.jsonl -ckpt commandbrain4third.gob.ckpt -out testbrain4third.gob -train-frac 0.95 -bpe-merges 700`

`MERGE_GOB=../../testbrain4third.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTask' -v`

Bar unchanged: primary >= 22/42, tone >= 28; comparison
point is corpus 3's peak 18/42 (tone 36).

## Build the label: corpus 5 (2026-12-21)

John: novel topics are 0/30 in every run because the topic
slot is a memorized label — "why not update it to do the
build the label", "lets do primary as well". Corpus 5
(`examples/mergedcommands5.jsonl`, generator
`examples/gen_mergedcommands5.py`) makes the topic slot
copied subject words (`topic slice`, `topic volcanoes`);
want/tone stay closed-set labels. 42,208 rows: 28,208
command rows verbatim + 10,000 transformed corpus-4
pointtask rows (canonical subject words present in the
conversation) + 4,000 invented-subject rows (100 subjects
disjoint from the novel judging set) teaching the copy
skill. Primary levers: full dose, lr 0.0001, want-change
duels, tone arcs, per-slot judging. Judging is opt-in
(`BUILDLABEL=1`, `TestPointTaskBuildLabel`); old label
scoring untouched. Bar: primary >= 22/42, tone >= 28,
novel all-three > 0. Full design, match rule, risks, and
recipe: `examples/BUILDLABEL.md`.

## Abstract point learning: corpus 6 (2026-12-21)

John approved corpus 5, asked for other abstract ways to
learn the point of a conversation, and said "Do all three":
gist sentence, predict-what-comes-next, and
same-point-different-words, in one model with copied topic
words kept. Corpus 6 (`examples/mergedcommands6.jsonl`,
generator `examples/gen_mergedcommands6.py`) adds learned
job tags `gisttask` / `nexttask` / `sametask` (two
conversations joined by `otherconv`, answer "same point" /
"different point" -- the seq2seq-shaped proxy for
meaning-as-distance; true contrastive distance learning
needs engine work, designed not built). 42,208 rows:
28,208 command rows verbatim + 14,000 conversation rows
derived from corpus 5 (4,000 copied-topic, 4,000 gist,
3,000 next-line, 3,000 same/different), leak-clean, novel
subjects never trained. Judging opt-in (`ABSTRACT=1`,
`TestPointTaskAbstract`); bar: primary >= 22/42 tone >= 28
plus novel gist subject > 0 and novel same/different above
chance. Recommendation: corpus 6 supersedes corpus 5.
Full design, engine assessment, risks, recipe:
`examples/ABSTRACTPOINT.md`.
