# Abstract point learning: all three (2026-12-21)

> Note (2026-12-31): the old merged corpora named below
> (mergedcommands*.jsonl up to 12) were removed at John's
> word; corpus 13 (`examples/mergedcommands13.jsonl`, see
> MULTITURN.md) is the one big-brain training file. Old
> corpora are recoverable from git history. This document
> stays as the historical record.

John's direction: one model, no hardcoding, no declared
meanings handed in as input, no loading a bunch of models
to get the point of a conversation — it must naturally
learn. The point is to naturally guess a subject never
seen; idea right even if not exact; 0/30 novel is the
failure. He approved corpus 5 (copied subject words,
`examples/BUILDLABEL.md`), asked what other abstract ways
there are for it to learn the point of a conversation,
and said "Do all three":

1. **Sentence version** — say the point in one plain
   sentence: "he is asking about volcanoes and wants a
   timer set and sounds grateful."
2. **Predict what comes next** — train with the last line
   hidden; to predict it well the model must internally
   track the point. Understanding as a side effect.
3. **Same point, different words** — pairs of conversations
   about the same thing in different words vs different
   things in similar words; meaning as internal distance,
   novel subjects land near their relatives.

## How all three combine in one model

Job tags already exist (`brain/jobtag.go`); three new
learned tags join `pointtask`, same conversation input
(lines joined by `nextline`), nothing routed by hardcoded
rules — the tag is part of the training data and the model
learns each job's answer shape:

    pointtask  -> topic <subject words> want Y tone Z
    gisttask   -> one plain sentence saying the point
    nexttask   -> the conversation's next line
    sametask   -> same point | different point
                  (two conversations joined by otherconv)

The copied-topic shape from corpus 5 is kept so primary
stays comparable head-to-head. "Same point" means same
subject — what the conversation is about; want and tone
may differ inside a same pair. That definition is declared
here and judging pairs are built the same way.

New tags/separator are declared tokens: augmentation never
mangles them, conversation rows train clean (augment 0,
generalized from pointtask to all conversation tags in
`brain/mutate.go` / `brain/synonyms.go`), and the
classifier sidecar strips tags exactly as before. Shipped
brains are byte-identical when the new tags are unused —
the only behavior change anywhere is that a line literally
starting with `gisttask `/`nexttask `/`sametask ` now has
that word treated as a job tag, same as `pointtask ` since
corpus 2.

## Engine assessment, honest

What the current engine (gollemer-model seq2seq + copy
layer, wrapped by `brain/train.go`) can do today:

- Gist sentence: yes, plain seq2seq generation. This is
  the shape generation models are best at.
- Next-line prediction: yes, plain seq2seq; the hidden
  last line is just the target text.
- Same/different judgment: yes as a generated answer —
  and that is a **proxy**, named plainly. True
  meaning-as-distance (a conversation vector, contrastive
  loss pulling same-point pairs together and pushing
  different-point pairs apart, nearest-neighbor readout)
  does **not** fit the current engine: training is
  input->output text with cross-entropy only, and no
  conversation embedding is exposed to read distances
  from. The proxy teaches the judgment inside the
  notebook; it does not by itself create a reusable
  distance the rest of the program can query. What it
  proves if it works: the notebook internally separates
  same-subject from different-subject, including novel
  subjects. What it does not prove: that a vector exists
  worth reading out.

Minimal engine work for true distance learning, designed
not built: (a) expose the encoder's pooled conversation
state from gollemer-model as a vector; (b) a contrastive
training mode in the trainer (pairs in, margin/triplet
loss on pooled states, seq2seq loss optionally joint);
(c) checkpoint format carrying the pooled-state config so
shipped brains load byte-identical when unused. That is
an engine round of its own, after the proxy says whether
the notebook separates subjects at all. Building it
before the proxy verdict would spend engine days on an
unmeasured premise.

## Corpus 6

`examples/mergedcommands6.jsonl` — 42,208 rows, same size
as corpus 4/5 (`examples/gen_mergedcommands6.py`, seed
20261222, deterministic, rerun md5 identical):

- 28,208 merged file/slots rows verbatim (byte-identical
  prefix, verified with `cmp`).
- 14,000 conversation rows derived from corpus 5's
  pointtask conversations (same inputs, already
  leak-verified): 4,000 copied-topic (unchanged), 4,000
  gist sentences, 3,000 next-line, 3,000 same/different
  pairs (1,500 same subject; 1,500 different, half of
  those hard: same want and tone, different subject).
  Each shape samples 70% known topics / 30% invented
  subjects (corpus 5's ratio), stratified by topic, so
  known-topic dose does not drop and every skill is
  learned on subjects with no memorized label. Invented
  rows by shape: copied 1,200, gist 1,200, next 900,
  same 1,247. Novel judging subjects and aliases never
  train — inherited from corpus 5's asserted disjointness.
- Gist sentences are generated from each source
  conversation's declared point (subject words, want,
  tone) in six sentence templates with varied want/tone
  phrasing. The want/tone phrase tables live only in the
  generator and mirrored as judging gist words; nothing
  at run time reads a declaration.
- Next-line rows hide the last line (context capped at 7
  lines); same/different inputs cap each conversation at
  5 lines to bound length.
- Leak discipline identical to corpus 3/4/5: shipped
  corpus verified 0 exact, 0 shared 5-grams against all
  judging/probe/fence/fresh+novel lines. 18,752 unique
  input lines.

Dose honesty: conversation rows are now split four ways,
so each shape sees 3,000-4,000 rows where corpus 5's one
shape saw 14,000. The bet is transfer — four views of the
same point teach the notebook more than one view drilled
— and it is a hypothesis, not proven. If copied-topic
primary regresses against corpus 5's trajectory, shape
share is the declared lever.

## Judging

Old tests untouched. Abstract judging is opt-in
(`examples/customcmd/pointtask_abstract_test.go`):

    ABSTRACT=1 MERGE_GOB=../../commandbrain6.gob go test \
      ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskAbstract' -v

Scoring declared before training, per shape plus combined
logging so the weak shape stays visible:

- Copied topic: build-label accept sets, primary/fresh/
  novel (as corpus 5).
- Gist: subject by the same accept sets over the
  sentence's words; want/tone by gist-word presence;
  want/tone "none" correct when no want/tone gist words
  appear (or the sentence says not asking). Subject,
  want, tone, all-three logged for primary/fresh/novel.
- Next: subject word in the predicted line, and
  content-word overlap with the actual last line,
  reported separately (overlap is the perplexity proxy
  available without engine hooks into token scores).
- Same: accuracy on held-out pairs built from the
  fresh+novel holdout conversations (same-topic pairs vs
  different-topic pairs, deterministic), novel-involved
  subset reported on its own.

Bar proposal: copied-topic primary all-three >= 22/42
with tone >= 28 (unchanged; champion 22/42, tally 16/42),
**plus novel gist subject > 0/30 and novel same/different
accuracy above chance** — the two signals that say a
never-seen subject was naturally guessed and landed near
its relatives. Cross-talk bar 0 and round-15 fences
unchanged; this corpus does not claim to fix crowding.

## Proven vs hypothesis

Proven (measured): copied subject words are learnable in
principle (unseen filenames 5/10 verbatim); dose matters
(true-third epoch 4 = 0/42 vs corpus 3 epoch 4 = 9/42);
lr 0.0001 over 0.0002 (corpus 3 peak-and-rise); novel
labels are impossible under memorized-label scoring
(0/30 every run).

Hypotheses (this corpus tests them): gist sentences are
an easier, more natural point shape than slots; next-line
prediction builds transferable point-tracking rather than
template completion; same/different judgment separates
subjects internally including novel ones; four shapes
transfer instead of crowding. Each has a per-shape number
above, so a failure names its shape.

Risks: gist templates are six sentence shapes — the model
may learn template-filling, not point-saying (novel gist
subject is the check); next-line targets include tone and
digression lines, so overlap scores will look low even
when subject tracking works (subject-word rate is the
cleaner signal); same/different can be gamed by surface
word overlap, which the hard different pairs (same want/
tone, similar templates) and novel pairs are there to
expose; four-way shape split dilutes per-shape dose.

## Recipe and cost

Full first lines measured on the VM: 39,895 train /
2,100 held out, vocab 1,494, 745 pieces, **3,529
batches/epoch** (corpus 5: 3,257 — same/different rows
carry two conversations), lr=0.000100. At corpus 4's
desktop pace (3,366 batches = ~4h05m) that is roughly
4h15m/epoch, ~51 hours for 12 around work pauses. Judge
epochs 4/8/12 via wrapckpt (never borrow a BPE header).
Tighter GC from the corpus-4 OOM: GOGC=50
GOMEMLIMIT=12GiB.

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands6.jsonl -out commandbrain6.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

Judge a checkpoint:

    go run ./cmd/wrapckpt -data examples/mergedcommands6.jsonl -ckpt commandbrain6.gob.ckpt -out testbrain6.gob -train-frac 0.95 -bpe-merges 700
    ABSTRACT=1 MERGE_GOB=../../testbrain6.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskAbstract' -v

## Relationship to corpus 5: supersede, recommended

Corpus 6 contains corpus 5's copied-topic shape and
conversations, so running 5 then 6 spends ~47 + ~51 hours
to learn what 6 alone reports per shape — including
whether copied-topic primary holds when it shares the
notebook with the three abstract shapes, which is itself
part of John's question. Recommendation: **corpus 6
supersedes corpus 5; start 6, judge at epoch 4** (~17
hours of compute) against corpus 3 epoch 4 (9/42) and the
novel signals, and only fall back to corpus 5 if shape
crowding is clearly eating primary. Corpus 5 stays
pushed and runnable either way. John's call.

## Would MoLT / looping help? (John, 2026-12-21)

MoLT (Mixture-of-Loops Transformer, hustvl/MoLT) reuses
shared layers across loops; its MoLA attention uses KV as
memory across depths/loops. Variants: MoLT-R (residual
stream + local KV across loops, max expressivity), MoLT-KV
(embedding restart + preceding-loop memory KV, efficiency),
U-MoLT (encoder memory construction / decoder readout
split, balanced). Evidence: 700M-3B models, 400B tokens,
1.7x validation-CE token efficiency at 700M, +2.1 points
10-task accuracy at 3B MoE; inference latency matched only
via their MoL-Hybrid decoding tricks.

Honest assessment for our tiny pure-Go 1024/1024 seq2seq
(~27M params, 42k rows, CPU training at ~4h/epoch):

- Looping buys effective depth/compute per parameter. That
  is plausibly real for gist/reasoning shapes, where the
  model must integrate a whole conversation before
  answering, and it adds no parameters (MoLT-R: zero).
- It multiplies epoch time. Two loops over the encoder is
  roughly 2x encoder compute; our epoch is already ~4h15m
  and desktop days are the scarce resource. Their latency
  parity comes from MoL-Hybrid single-traversal decoding,
  which does not reduce *training* cost -- and training is
  our bottleneck, not inference.
- The evidence is at vastly larger scale and data (700M+
  params, 400B tokens vs our 27M and ~14k conversation
  rows). Token efficiency at 400B tokens says little about
  sample efficiency at 14k rows; our failures so far were
  dose, template memorization, and label structure, not
  measured depth starvation.
- It does not fix label memorization or the novel-topic
  wall by itself. A looped model answering memorized
  `explain_*` labels still cannot say `explain_beekeeping`.
  Corpus 5/6's copied words fix that structurally; looping
  would only make the same job deeper.
- Engine cost is real: gollemer-model is a separate repo
  pinned at v0.1.0; looped encoder with cross-loop KV
  memory is new attention plumbing plus checkpoint-format
  care to keep shipped brains byte-identical, and every
  fence re-verified after. Not trivially safe, so not
  implemented here.

Hybrid options, cheapest first:

1. **Loop encoder only, 2 loops, conversation jobs only**
   (pointtask/gist/next/same inputs are the long ones;
   command rows stay single-pass). Bounds the epoch-time
   hit to the rows that plausibly benefit; decoder and
   copy layer untouched. Still engine work.
2. **Loop everything, MoLT-R style** -- max expressivity,
   ~2x epoch, hardest to attribute.
3. **U-MoLT split** -- closest to our encoder/decoder
   shape already, but the most new machinery (memory KV,
   loop forcing, hybrid decoding we do not need).

Recommendation: **defer, test cheap later.** Corpus 6
first -- it attacks the measured failures (novel 0/30,
slot precision) at known cost. Looping becomes the next
experiment only if corpus 6 shows the notebook
understands subjects (novel gist/same signals move) but
primary/gist precision stalls, which is the signature
depth could plausibly fix. Cheap test when that day
comes: encoder-loop-2 on conversation rows only, subset
corpus, judge epoch 4 per-shape against corpus 6 epoch 4;
adopt only if primary or gist all-three improves by
>= 4/42 at equal epochs with fences held -- otherwise the
2x epoch time is not buying anything measurable here.

## Smoke (2026-12-21, VM)

Full first lines measured: 39,895 train / 2,100 held out,
vocab 1,494, 745 pieces, 3,529 batches/epoch,
lr=0.000100. Subset train at full 1024/1024
(train-frac 0.005, 209 pairs, GOGC=20 GOMEMLIMIT=5GiB):
loss 6.450 -> 5.663 -> 5.937 over 3 epochs, checkpoint
banked each epoch, saved gob loads and answers every
shape. wrapckpt on the epoch-1 checkpoint: sidecar
fingerprint matched, header regenerated. Spot check at
this dose is gibberish with shape hints only (sametask
answers "point"; no novel-subject copy yet) -- 209 pairs
is far below the dose where corpus 5's smoke showed
format emerging, so this proves the pipeline, not the
learning. A 419-pair subset (train-frac 0.01) OOM-killed
on the 8 GB VM before epoch 1 (same/different rows carry
two conversations; desktop recipe keeps
GOMEMLIMIT=12GiB on 16 GB). `go vet` clean; abstract
scoring helpers and job-tag tests green;
`go test ./brain/` has one pre-existing flake
(TestTrainSaveLoadGenerate, also fails on the clean tree).
Generator deterministic (rerun md5 identical).

## Corpus 6 epoch ~5 verdict and corpus 7 (2026-12-22)

Corpus 6 started 2026-12-21 19:05 CST on engine v0.1.1
(speed-only; measured ~1h52m/epoch, epoch 1 loss 1.805,
epoch 5 loss 0.601). Judged at epoch ~5: **primary 0/42,
tone 13/42, gist novel subject 0/30, next subject-word 0,
cross-talk 5/12, unseen verbatim 0/10, extra-value
failing.** The model answered bare "same point" to gist,
next, filetask, and extra-value lines; same accuracy
0.646 / novel 0.967 was an always-same artifact, not
separation. Diagnosis: a two-word answer right half the
time on 3,000 rows is the cheapest loss in the corpus, so
it ate the notebook where the job tag did not steer.
Copied topics were often right (`topic goroutine`,
`topic json`); want was garbled (`update_mir...`,
`compress_files` everywhere). A judge panic in
buildSamePairs (slice past end) was fixed in ddd3308.

John chose "Build corpus 7 with sametask fixed."
`examples/mergedcommands7.jsonl`
(`examples/gen_mergedcommands7.py`, seed 20261223,
deterministic, rerun md5 identical), 42,208 rows:

- 28,208 merged rows verbatim (byte-identical prefix).
- 14,000 conversation rows: pointtask 5,200 (extra 1,200
  all want-bearing; want-none 1,308/5,200), gist 4,500,
  next 3,300, sametask 1,000 (500 same / 500 different,
  375 of the different hard: same want and tone).
- Sametask answer carries copied subject words:
  `same point <subject>` /
  `different point <subject> <subject>` — it cannot answer
  without reading both conversations, and the answer
  teaches subject-copying instead of a free two words.
  Invented-subject rows: copied 1,560, gist 1,350, next
  990, same 420. Novel judging subjects/aliases excluded
  (inherited). Leak check 0 exact, 0 shared 5-grams;
  18,398 unique input lines.
- Judge parses subject-carrying and bare verdicts and
  reports sametask subject-hit (same: shared subject
  named; different: both named), overall and novel.
- First lines measured: 39,895 train / 2,100 held out,
  vocab 1,494, 745 pieces, 3,295 batches/epoch,
  lr=0.000100. At corpus 6's measured pace scaled by
  batches (3,295/3,529), ~1h45m/epoch desktop estimate.
- Bar unchanged: primary >= 22/42, tone >= 28, novel gist
  subject > 0/30, novel same/different above chance with
  subject-hit reported (accuracy alone no longer trusted
  after the always-same artifact).

Run (John's call; corpus 6 still training when built):

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands7.jsonl -out commandbrain7.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

Judge in a second terminal without stopping training:

    cd ~/a/gollemer-brains
    go run ./cmd/wrapckpt -data examples/mergedcommands7.jsonl -ckpt commandbrain7.gob.ckpt -out testbrain7.gob -train-frac 0.95 -bpe-merges 700
    ABSTRACT=1 MERGE_GOB=../../testbrain7.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskAbstract' -v
- Smoke: subset train at full 1024/1024 (train-frac
  0.005, 2 epochs, GOGC=20 GOMEMLIMIT=5GiB) completed and
  saved a loadable-size gob (~110 MB); pipeline proof
  only, no learning claim at that dose. `go vet` clean;
  abstract scoring helpers pass (incl. subject-carrying
  and bare verdict parsing).

## Corpus 7 epoch 12 verdict and corpus 8 (2026-12-24)

Corpus 7 finished epoch 12 (loss 0.267, still falling;
held-out pointtask exact on untrained "blacksmithing").
Judged: **primary 8/42, tone 38/42** (tone clears bar;
epoch 2->8->12 primary 0->1->8, tone 14->18->38),
fresh all-three 39/120 (topic 70, want 71, tone 90),
gist novel subject 6/30 at epoch 8 (first above 0 in
any run: clay, sparrow, stitch, moon, sailboat),
cross-talk 4/12, unseen verbatim 7/10, extra-value
hears "owen"/"cloud". Sametask inverted: novel
accuracy 0.133 -- novel same pairs got "different
point", fresh different pairs "same point". Diagnosis:
hard different pairs shared want/tone while same pairs
mismatched, so want/tone matching was learned backwards;
subject was never the cue.

John clarified the goal: Nora-AI-style
multi-conversation -- after describing multiple things,
respond with a sentence/question tying them together as
the point; generic idea of the point, not just
same/different.

Corpus 8 (`examples/mergedcommands8.jsonl`,
`examples/gen_mergedcommands8.py`, seed 20261224,
deterministic, rerun md5 identical), 42,208 rows:

- 28,208 merged rows verbatim.
- 14,000 conversation: gist 6,000 (50% invented
  subjects, 3,008 rows; 32 varied plain/conversational
  templates (acknowledgments naming the point);
  2,000 conversations repeated with a different gist
  wording), pointtask 4,500 (extra 1,000 want-bearing),
  next 2,500 (half tying-together sentence/question
  summing prior lines, half real last line), sametask
  1,000 balanced (want+tone match in exactly 250/500
  same and 250/500 different pairs; subject-carrying
  answers kept).
- Invented-subject rows: gist 3,008, copied 1,350,
  next 750, same 440. Conversational openers on ~25%
  of gist/next inputs (intent emerges across chatter +
  content lines); next tying answers include follow-up
  questions and acknowledgments. Novel judging subjects/aliases
  excluded (inherited). Leak check 0 exact, 0 shared
  5-grams; 16,479 unique input lines.
- Bar: primary >= 22/42, tone >= 28, novel gist
  subject > 0/30 and growing past corpus 7's 6,
  sametask novel above chance with subject-hit.

Run fresh (never resume corpus 7):

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands8.jsonl -out commandbrain8.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

First lines measured: 39,895 train / 2,100 held out,
vocab 1,494, 745 pieces, ~3,281 batches/epoch (pre-opener measure),
lr=0.000100. Smoke subset (209 pairs, 2 epochs,
1024/1024): loss 6.410 -> 5.931, saved 106 MB gob;
pipeline proof only.

Judge in a second terminal without stopping training:

    cd ~/a/gollemer-brains
    go run ./cmd/wrapckpt -data examples/mergedcommands8.jsonl -ckpt commandbrain8.gob.ckpt -out testbrain8.gob -train-frac 0.95 -bpe-merges 700
    ABSTRACT=1 MERGE_GOB=../../testbrain8.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskAbstract' -v
