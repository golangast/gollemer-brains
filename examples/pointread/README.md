# pointread — can a trained read name the point better than the tally?

A measured prototype, not a feature. Nothing here is wired
into any answer path: the `topic` command still speaks for
the shipped ledger, and this folder is the experiment that
asks whether it should ever speak for a model instead.

## The question

The session ledger (examples/customcmd/ledger.go) tallies
each line's winning read into topic / want / tone with
hand-set arithmetic: decay 0.9 per line, buckets from the
read's declared kind, strongest label wins. This prototype
trains a small seq2seq brain on the same stream of reads
and scores both against declared points on held-out
conversations.

## The point schema

A conversation's point is three slots:

    topic <label>   want <label|none>   tone <label|none>

The trained read's input is the stream of noted reads the
ledger received — labels only, in order. Confidences are
left out: as word tokens they would flood the vocabulary
with one-off numbers, and the tally's confidence weighting
is exactly one of the things being tested, so the model
gets the harder, cleaner input. (Documented choice, not
an oversight.)

## The data — and its honesty rules

gen_conversations.py declares ~20 scenarios (subject ×
want × tone × shape: single-topic, topic-shift,
tone-aside, statement-led). The point of every
conversation is declared BY THE SCENARIO, never derived
from the labels and never computed by the ledger's rules —
deriving it from the stream would grade the model against
the tally's own answer key.

Lines are sampled from ../pairs.jsonl by intent label
(disjoint per-label train/holdout halves, so no sampled
line crosses the split), plus hand-written pools for the
shapes pairs lacks (claiming the dev server, statement
openers, vague follow-ups) — train and holdout hand lines
are different phrasings, written separately.

The streams the model trains and is judged on are NOT
assumed from the lines: the harness drives every
conversation through the real customcmd pipeline and
records the reads the shipped system actually produced,
misreads and abstentions included.

Corpus: 160 train conversations, 62 holdout — including
John's arc (the ledger demo's lines, point declared:
topic explain_http_server, want start-dev-server, tone
feelings) and the demo-2 shift conversation (declared
topic explain_map: the second pile has no dominant label,
so the topic is the subject the conversation lands on —
a judgment call, disclosed).

## The harness

examples/customcmd/pointread_test.go, gated on an env var
so the ordinary suite never pays for it:

    POINTREAD_MODE=emit  go test ./examples/customcmd/ -run TestPointRead -v
    go run ./cmd/train -data examples/pointread/pointpairs.jsonl \
        -out examples/pointread/pointbrain.gob \
        -epochs 60 -layers copy -augment 0.3 -synonyms 0.3 -ckpt-every 10
    POINTREAD_MODE=score go test ./examples/customcmd/ -run TestPointRead -v

emit writes pointpairs.jsonl (train streams → point
strings); score writes holdout-results.json with both
systems' answers per conversation. The one shared-file
change the prototype needed is the ledger's notedReads
accessor — the tally itself is untouched.

## Round 2 — can training learn the anchor?

The shipped ledger later gained a declared topic anchor
(topicAnchor = 1.4 on the first topic note; see
ledger.go), because the tally's topic misses were one
late challenger read stealing the subject the
conversation opened on. Round 2 asks whether training
can learn that boundary if the data teaches it on
purpose, judged against the ANCHORED ledger.

gen_anchor_conversations.py declares 208 new training
conversations — 88 anchor (subject A, one late
challenger, topic stays A), 88 shift (opens on A, a
pile of B reads moves the point to B), 32 gray (two
challengers; still-A returns to A afterward, moved-to-B
ends on the challengers) — plus a new 42-conversation
fresh holdout (14/14/6/8 anchor/shift/gray/plain),
generated and frozen (md5 50eabf425ff3ea8ca7bcce7520153d02)
before any training, zero lines overlapping any prior
corpus. Points are declared by scenario intent, never
by simulating the anchor arithmetic. Training data is
the original 160 plus the 208 (pointpairs-anchor.jsonl,
368 pairs); same recipe as round 1, plus one documented
retry at 120 epochs after the 60-epoch run's tone slot
collapsed into over-predicting feelings.

    POINTREAD_MODE=anchor2-emit  go test ./examples/customcmd/ -run TestPointRead -v
    go run ./cmd/train -data examples/pointread/pointpairs-anchor.jsonl \
        -out examples/pointread/pointbrain-anchor.gob \
        -epochs 120 -layers copy -augment 0.3 -synonyms 0.3 -ckpt-every 10
    POINTREAD_MODE=anchor2-score go test ./examples/customcmd/ -run TestPointRead -v

Measured (trained vs anchored ledger, all-three):
fresh-new 19/42 vs 25/42 (60 epochs: 18/42), holdout
59/62 vs 60/62 (60 epochs: 54/62), anchor-round fresh
37/42 vs 35/42 (60 epochs: 33/42). The trained read
did learn the anchor's direction — John's arc topic is
now right, and on the fresh anchor subset it holds the
opener 9/14 against the anchored ledger's 5/14 — but
it over-anchors on shifts (9/14 vs 11/14), loses the
gray zone (2/6 vs 3/6), and pays in tone/want noise.
It approximates the rule; it does not beat declaring
it. Per-conversation detail: anchor2-results.json
(120-epoch run).

## Improvement round — levers, measured one at a time

Dev is round 2's fresh-new 42. Keep rule, declared before
tuning: keep a lever if dev all-three improves, or dev
tone improves by at least 2 with all-three not regressing.
A new 42-conversation fresh holdout (14 anchor / 14 shift /
6 gray / 8 plain; tone 14 none / 14 feelings / 14 thanks)
was generated and frozen before tuning (canonical md5
8215ae8b7a35437617f9dfb922ccff12), with zero line overlap
against training, dev, and prior holdouts.

Dev, trained topic/want/tone/all-three:

- step 0, round-2 recipe: 28/39/34/19; invalid slots 3.
- A, augmentation and synonyms off: 31/40/37/26;
  invalid slots 0. **Kept.**
- B, balanced data on top of A: 30/41/36/25;
  invalid slots 0. **Dropped** — all-three and tone both
  regressed from A.
- C, confidence-bucketed tokens on top of A:
  23/27/31/14; invalid slots 0. **Dropped.**
- D, slot discipline: **skipped.** A already eliminated
  invented-want/invalid-slot errors on dev; its two want
  misses were `none` for a declared want.

Lever B added 192 conversations (48 anchor, 64 shift with
16 each at B-pile sizes 2–5, 64 gray split 32 still-A /
32 moved-to-B, 16 plain; tones 24 none / 72 feelings /
96 thanks) and omitted 96 majority-tone originals. The
balanced selection was 464 conversations with tones
180 none / 161 feelings / 123 thanks. Subject/want lines
came from unused pairs lines; feelings/thanks pools were
exhausted, so tone lines are hand-written templates, with
different phrasing families in fresh and training data.
Points were declared by scenario intent.

Lever C rendered reads as `label@low|med|high`. Cuts were
tertiles of the 1,789 noted-read confidences in the
round-2 training selection: low < 0.8019, med < 0.9271,
high >= 0.9271 (min 0.0769, max 1.5000). Tripling the
stream vocabulary made the read much worse, not better.

Final model is step 0 + A only
(pointbrain-improve-a.gob, best loss 0.019845).
Trained vs anchored ledger:

- new fresh 42: topic 14 vs 33, want 26 vs 42,
  tone 18 vs 19, all-three 4 vs 15; invalid slots 23.
  Subset all-three: anchor 1 vs 6, shift 0 vs 5,
  gray 1 vs 1, plain 2 vs 3.
- dev 42: topic 31 vs 27, want 40 vs 41,
  tone 37 vs 41, all-three 26 vs 25; invalid slots 0.
- holdout62: topic 62 vs 61, want 62 vs 61,
  tone 60 vs 62, all-three 60 vs 60.

The fresh set is a warning about distribution, not just a
score: 24 of its 71 stream labels never appeared in the
training pairs, 9 declared topics were unseen labels, and
23 of 28 conversations with declared non-none tone had no
feelings/thanks read in the stream at all. The ledger's
tone score fell to 19/42 for the same reason. But the
comparison still stands: the tally copies unseen labels
by construction, while the trained read often cannot,
including five raw outputs of just `topic`. Augmentation
off closed and slightly reversed the six-conversation dev
gap; it did not close the gap on genuinely fresh labels.
Declaring the rule remains the better form.

John's arc raw output:
`topic explain_http_server want start-dev-server tone feelings`
Demo2 raw output:
`topic explain_map want none tone none`

## Copy round — teaching the read to copy unseen labels

The improvement round's wall, precisely: `-layers copy` is the
pointer-generator (gollemer-model seq2seq/ptrgen.go) — a learned
mixture of vocabulary generation and attention over encoder
positions, scattered onto input token ids. It was trained all
along. But the vocabulary is built from the training split only,
so a label training never saw encodes to the UNK id, the copy
mass lands on UNK, and the LayersModel render loop
(seq2seq/predict_render.go) breaks on UNK — the raw output
truncates to `topic`. The engine's verbatim/indexed-UNK decoders
(seq2seq/ptrgen_verbatim*.go) exist on the base Seq2Seq only;
brains answer through PredictLayers, which has no substitution.

The data-side path is the engine's own indexed-UNK discipline,
applied as the read's input/output encoding in the harness
(copy-score mode): each distinct stream label outside the
model's vocabulary becomes unk1..unk8 by first appearance, the
model emits the placeholder, the harness substitutes the surface
label back. Training makes emitting unk<k> a practiced act:
gen_copy_conversations.py generates 3,600 synthetic label
streams (anchor/shift/gray/plain 1200/1200/600/600; novel
subject in 62% of conversations, any novel label in 88%),
rendered with placeholders, mixed with the improvement round's
368 real streams x2 — 4,336 pairs. Augmentation/synonyms off
(the kept lever), 24 epochs (compute-bound: ~2.5 min/epoch at
this corpus size), best loss 0.051507.

Judged against the anchored ledger and the improvement model
(control), on holdouts frozen before training (primary 42 real
conversations, every declared topic a label absent from all
pointread training, md5 7d4440878a2efcce0e90cd9e89b6181f;
synthetic 120 all-novel streams, md5
d931a1f0c1f10b78561edd69d098fbeb), all-three:

- primary: anchored 25/42, copy 18/42, control 0/42.
  Topic: anchored 35, copy 35, control 0 — the wall is broken.
  Want: anchored 38, copy 31, control 8. Tone 32/32/21.
- synthetic: anchored 117/120, copy 74/120, control 0/120.
  Topic copy 118/120; want copy only 76/120.
- fresh-new2 (the 4/42 set): anchored 15, copy 10, control 4.
- dev: anchored 25, copy 25, control 26. holdout62: anchored
  60, copy 58, control 60 (copy topic/want 62/62, tone 58).

The want gap is an encoding flaw, measured: a bare placeholder
erases the label's KIND, and kind is what tells a want from a
challenger — both are singletons in an anchor stream. The model
picked the challenger as want, or a known want label over the
novel one. Round 4b carries the kind in the placeholder
(unk1_find, unk2_make — the read's declared kind, the same data
the ledger buckets by), retrained identically (best loss
0.035421; one VM-restart kill, resumed from checkpoint), judged
on NEW frozen holdouts (primary md5
346d0429c021d5299c3a91292aaec638, synthetic md5
8f12d2c59a9910df547efdcc636042b1):

- synthetic: anchored 118/120, copy 118/120, control 0/120;
  want 120/120. The kind placeholder closes the want gap
  where the stream is clean.
- primary: anchored 11/42, copy 11/42, control 0/42; topic
  13/13/0, want 39/35/8, tone 30/29/13. This primary's lines
  read far worse than round 4's (declared topic present in
  the stream 17/42 vs 40/42 — the unseen labels' line pools
  are depleted to their weakest phrasings); both systems face
  the same stream and tie.
- fresh-new2: anchored 15, copy 14, control 4. dev: 25/25/26.
  holdout62: anchored 60, copy 58, control 60.

John's arc and demo2 are fully correct under both copy models.
Verdict: copy + novel-label training breaks the unseen-label
wall — topic matches the anchored ledger on unseen labels
where the control scores zero — and kind-carrying placeholders
make the synthetic copy skill exact. On real streams the
trained read now ties the anchored ledger rather than losing
to it; it does not beat it. The remaining real-stream gap is
want reads that are absent or ambiguous in the stream itself,
which no encoding repairs.

    POINTREAD_MODE=copy-score go test ./examples/customcmd/ -run TestPointRead -v
    POINTREAD_MODE=copy-score POINTREAD_COPY_SUFFIX=2 go test ./examples/customcmd/ -run TestPointRead -v

## Expanded round — noise, harder shapes, scale

The copy round tied the anchored ledger. This round asks
whether scale plus the two things synthetic streams lacked
— reader noise and harder conversation shapes — break
the tie. gen_expand_conversations.py generates 10,800
synthetic streams (anchor/shift/gray/plain 1600/1600/800/
800, compete 1200, digression 1000, wantchange 1000,
correction 700, tonearc 700, long 1400 at 15-30 reads;
novel topic 65%, any novel label 91%) mixed with the
improvement round's 368 real streams x4 — 12,272 pairs.
~55% of synthetic streams are noise-corrupted at rates
measured from prior rounds' result files (stream/line
~0.91; declared topic present 95-98% normal, want
86-100%, tone 57-64% on fresh sets): per-read drop 0.08,
same-family substitution 0.07, spurious insertion 0.35
(+0.10), tone reads lost at 0.30 total, declared topic/
want keeping a surviving read in 95% of noisy streams.
Harder-shape conventions, declared by scenario: compete
point topic is the subject the want is tied to;
digression returns to A; wantchange point want is the
later want; correction is later-supersedes (no marker in
the stream — the same signal as shift); tonearc point
tone is the final tone. Augmentation/synonyms off,
kind-carrying placeholders, 20 epochs (a first 12-epoch
run's loss was still falling, 0.093; the 20-epoch rerun
was decided before any scoring, was killed once by a VM
restart at epoch 6 and resumed from checkpoint), best
loss 0.063021.

Judged on holdouts frozen before training: primary 42
real conversations, every declared topic absent from all
pointread training (md5 3cf87e93e8f7667f113a68a865ecb4b7).
Pairs pools for unseen find labels are depleted (0-6
unused lines each), so subject lines are hand-written
fresh phrasings, never checked against the reader; want
lines from unused pairs pools, tone hand-written, zero
line overlap with prior corpora. Synthetic 150 all-novel
streams incl. harder shapes/long, half noisy (md5
2b6ccbc8d7f86020f6d9f82cdf381f3f). All-three, anchored /
expand / copy2:

- primary: 16/42, **19/42**, 14/42. Topic 27/30/22,
  want 38/38/35, tone 28/29/27. The tie breaks on the
  primary judge. Stream quality: declared topic present
  35/42, want 30/32, tone only 14/28 (hand tone lines
  read poorly, as in prior rounds).
- synthetic: 116/150, **126/150**, 91/150; clean half
  64/70/52, noisy half 52/56/39. Compete 11/17/9 and
  long 14/18/7 are where training pulls ahead;
  digression 14/12/14, wantchange 12/11/3 and
  correction 8/7/6 still favor the tally slightly.
- copy1-fresh: 25/26/26. copy2-fresh: 11/14/11
  (topic 13/17/13 — reads through the depleted streams
  better; want 39/31/35 pays for it).
- dev: 25/26/25. fresh-new2: 15/10/14 and holdout62:
  60/55/58 — known-label sets regress; tone on
  holdout62 62/58/62 is the clearest cost.

Primary subsets (all-three anchored/expand/copy2):
anchor 3/1/1 of 8 — the weak spot: a known-label
challenger singleton (explain_struct three times) steals
the topic from a novel pile; shift 4/5/4, gray 0/1/1,
plain 4/4/4, compete 1/2/1, digression 2/2/2,
wantchange 1/2/1, correction 0/1/0, tonearc 1/1/0.
John's arc and demo2 fully correct under expand (and
copy2); the anchored ledger misses demo2's topic.

Verdict: noise training + harder shapes + scale break
the tie where the stream is the problem — primary,
synthetic clean and noisy, both copy primaries — and
the trained read now beats the anchored ledger on the
primary judge. It does not dominate: known-label
regression sets (fresh-new2, holdout62) still favor the
tally, and the anchor shape against a known challenger
is a named weakness. The remaining gap lives in tone
reads absent from the stream (14/28 present on primary)
and known-vs-novel label asymmetry.

    POINTREAD_MODE=expand-score go test ./examples/customcmd/ -run TestPointRead -v

## Bigger round — does width help, gently trained?

October's 256/512 seq2seq diverged to NaN at epoch 24
where 128/256 trained fine; the recorded diagnosis was
LR/clip tuned for the smaller model being too aggressive
at that width, and the gentler retry never ran. This
round runs it on the point-read. cmd/train exposed no
size or recipe knobs — embed 128 / hidden 256 / lr 1e-3 /
clip 1.0 / no warmup were hardcoded in brain/train.go —
so TrainOptions gained EmbedDim/HiddenDim/LR/GradClip/
WarmupEpochs (0 keeps every shipped default; the
19-line diff and frozen battery prove the default path
unchanged) and cmd/train gained matching flags.

Bigger config: embed 256 / hidden 512 (the October
size; gob 18.4 MB vs the expand model's 4.7 MB), lr
5e-4 (half), clip 0.5 (half), 2-epoch linear warmup.
Same corpus (pointpairs-expand.jsonl, 12,272 pairs),
same pinned gollemer-model v0.1.0, augmentation off,
-layers copy, 20 epochs. No divergence, no rollback:
loss 0.920 -> 0.301 -> 0.163 -> ... -> 0.072, still
falling at epoch 20 and above the expand model's
0.063 — half the LR buys stability with slower
convergence, so at matched epochs the bigger model is
the less-trained one. ~13-18 min/epoch (expand: ~3.9);
three VM kills, all resumed from checkpoint.

Judged on the expand round's frozen sets (relative
deltas are the measurement), all-three anchored /
bigger / expand:

- primary: 16/42, 18/42, 19/42. Topic 27/30/30,
  want 38/39/38, tone 28/28/29.
- synthetic: 116/150, 126/150, 126/150; clean
  64/70/70, noisy 52/56/56.
- fresh-new2: 15/42, 12/42, 10/42. dev: 25/26/26.
  holdout62: 60/62, 57/62, 55/62 (topic 61/62/61,
  want 61/58/59, tone 62/61/58).
- copy1-fresh: 25/42, 27/42, 26/42. copy2-fresh:
  11/42, 15/42, 14/42.

John's arc and demo2 fully correct under bigger (raw
outputs identical to expand's).

Verdict: the gentler recipe keeps 256/512 stable —
October's divergence was the recipe, not the size —
but width buys no clear win on the point-read at
matched epochs: a wash on the primary and synthetic
judges, small gains on the known-label regression sets
where expand had regressed. Capacity was not the
bottleneck; the remaining gaps are still stream-absent
tone and known-vs-novel asymmetry. The optional
fixed-engine rerun was skipped: at ~13-18 min/epoch it
is another ~5 hours to preview re-pinning, and the
size question is answered without it.

    go run ./cmd/train -data examples/pointread/pointpairs-expand.jsonl \
        -out examples/pointread/pointbrain-bigger.gob \
        -epochs 20 -layers copy -embed-dim 256 -hidden-dim 512 \
        -lr 0.0005 -grad-clip 0.5 -warmup-epochs 2
    POINTREAD_MODE=bigger-score go test ./examples/customcmd/ -run TestPointRead -v

## Huge round — 512/1024 fed properly, trained on John's desktop

John's direction (2026-12-11): make it bigger, then
"give it more data", then train the 48k himself on his
desktop. Two VM runs were started and stopped for the
redirects; their partial curves are data: on the expand
corpus (12,272 pairs, lr 2.5e-4, clip 0.5, warmup 3)
512/1024 ran 44-45 min/epoch, loss 0.962 -> 0.539 ->
0.195 over epochs 1-3, no divergence; on a doubled
corpus (24,544 pairs, warmup 2) epoch 1 finished at
0.585 in ~89 minutes. Checkpoint files are ~70 MB.

The corpus is pointpairs-expand48k.jsonl
(gen_expand48k_conversations.py): 43,200 synthetic
streams — every expand shape count x4 (anchor/shift
6400, gray/plain 3200, compete 4800,
digression/wantchange 4000, correction/tonearc 2800,
long 5600 at ~21 reads), same proportions, same
measured noise model (~55% corrupted), novel topic
65.4%, any novel label 90.2%, kind-carrying
placeholders — plus the improvement round's 368 real
streams x16 (the same 12% real fraction as expand):
49,088 pairs. Novel labels are nonce names from a 10^9
space rendering to unk<k>_<kind> placeholders (max
unk4 in this corpus), so variety scales combinatorially.
Known-label pools are unchanged and an assertion guards
it: no primary-holdout declared topic appears as a
training token, and no frozen synthetic-holdout stream
appears verbatim. The judges stay the expand round's
frozen sets.

Desktop training command (from the repo root; add
-resume to continue a killed run):

    GOGC=200 go run ./cmd/train -data examples/pointread/pointpairs-expand48k.jsonl -out examples/pointread/pointbrain-huge.gob -epochs 6 -layers copy -augment 0 -synonyms 0 -embed-dim 512 -hidden-dim 1024 -lr 0.00025 -grad-clip 0.5 -warmup-epochs 3 -ckpt-every 1

Judge it against the bigger model (256/512) as control
on the same frozen sets:

    POINTREAD_MODE=huge-score go test ./examples/customcmd/ -run TestPointRead -v

Attribution: this measures "512/1024 fed properly"
against the ladder, not size alone — data and epochs
changed with size.

### Results (John's desktop, 2026-12-12)

John trained it himself from a fresh clone: i5 desktop,
Linux Mint, ~37 min/epoch. The 6-epoch model: loss
0.440 -> 0.165 -> 0.138 -> 0.129 -> 0.116 -> 0.112,
still falling when it stopped. Judged on the expand
round's frozen sets (huge vs anchored ledger,
all-three):

- primary: 17/42 vs 16/42. Topic 30/42 (anchored 27,
  best measured), want 30/42 (anchored 38), tone
  28/42 (anchored 28). The want misses are invented
  wants where the declared want is none.
- synthetic: 108/150 vs 116/150; long streams 19/20
  vs 14/20.
- fresh-new2: 12/42 vs 15/42. dev: 19/42 vs 25/42.
  holdout62: 35/62 vs 60/62 (want 38/62 vs 61/62).
- copy1-fresh: 17/42 vs 25/42. copy2-fresh: 11/42
  vs 11/42 (want 26/42 vs 39/42).

Data and width bought topic, especially long/contested
streams; want discipline was the whole gap. Two
candidate causes were checked. Corpus mix ruled out:
the 48k corpus is 35.7% want-none vs the 12k corpus's
36.1% — the mix is not teaching "a want is usually
present" any more than the corpus the smaller models
learned discipline on. (dev is 67% want-none and
holdout62 50%, far above the training mix, which is
why those sets punished invented wants hardest.) That
left undertraining: half the 6-epoch run was warmup,
so full learning rate only applied to epochs 4-6.

Two trainer lessons recorded from the attempt to
resume. First, a completed run deletes its
checkpoints, so `-resume` after completion silently
restarts from epoch 1 (it logs "starting fresh"); it
only continues a killed run. John's resume did exactly
that, and he let the fresh continuous run finish.
Second, held-out pairs are never scored during
training — checkpoint selection is training avg_loss
only, with five held-out pairs printed at the end as a
spot check — so the held-back 20% currently buys
almost nothing; training on a bigger share is a future
lever.

The continuous 12-epoch model: loss 0.413 -> 0.161 ->
0.137 -> 0.125 -> 0.112 -> 0.107 -> 0.100 -> 0.097 ->
0.092 -> 0.091 -> 0.087 -> 0.0848 best. Judged
(all-three, anchored / huge; expand and bigger where
they differ):

- primary: 16/42, **22/42** (expand 19/42, bigger
  18/42) — best measured on the primary judge. Topic
  27/34, want 38/38 (recovered from 30), tone 28/28.
- holdout62: 60/62, 60/62 (was 35/62 at 6 epochs) —
  topic 61/61, want 61/61, tone 62/62.
- copy1-fresh: 25/42, 26/42. copy2-fresh: 11/42,
  13/42 (want 39/35, tone 30/23 — a tone dip).
- synthetic, fresh-new2 and dev for the 12-epoch
  model were not captured in John's screenshots and
  are not recorded here rather than reconstructed.

John's arc and demo2 are fully correct under the
12-epoch model; demo2's invented want from the
6-epoch model is gone.

Verdict: undertraining was the want-discipline cause.
Data + width + enough epochs and the trained read
ties or beats the anchored tally on every captured
set — primary, holdout62, both copy primaries — where
every smaller or shorter-trained model traded wins
with it. Tone is the remaining weak slot (28/42 on
primary, level with the tally; the copy2 dip), and
part of that is still signal the stream never carries.
Nothing is wired into any live answer path; whether
the `topic` command should ever speak for this model
is John's pending decision. Per-conversation detail
(huge-results.json) was written on John's desktop by
the harness and is not in this repo.

### Full-data run (queued 2026-12-12, John's word)

The held-out 20% is never scored during training
(checkpoint selection is training loss; five held-out
pairs print at the end as a spot check), so for a model
judged on these frozen sets that fifth of the corpus is
wasted data. The trainer now takes `-train-frac`
(TrainOptions.TrainFrac): 0 keeps the historical 80/20
split byte-identically; a set fraction splits with the
same seed and shuffle, so 0.8 partitions identically to
the default and 0.95 trains on a superset of it,
holding back only the tail for the spot check. The
fraction is recorded in checkpoint sidecars and resume
refuses to cross fractions. John's fresh run, same
recipe as the 12-epoch champion, separate output so
the champion gob is not overwritten:

    git pull
    GOGC=200 go run ./cmd/train -data examples/pointread/pointpairs-expand48k.jsonl -out examples/pointread/pointbrain-huge-full.gob -epochs 12 -layers copy -augment 0 -synonyms 0 -embed-dim 512 -hidden-dim 1024 -lr 0.00025 -grad-clip 0.5 -warmup-epochs 3 -ckpt-every 1 -train-frac 0.95

Epochs scale with the training share: ~44 min/epoch at
95% on his desktop (vs ~37 at 80%), ~8.8h for 12.
Judge it without touching the champion file or its
results detail:

    POINTREAD_HUGE_MODEL=pointbrain-huge-full.gob POINTREAD_HUGE_RESULTS=huge-full-results.json POINTREAD_MODE=huge-score go test ./examples/customcmd/ -run TestPointRead -v

The number to beat is the champion's primary 22/42
(topic 34, want 38, tone 28); synthetic/fresh-new2/dev
for the champion were not captured, so this run's
judging also completes that table for the full model.

## Files

- gen_conversations.py — scenario declarations + generator
- conversations.json — the generated corpus (both splits)
- pointpairs.jsonl — train streams rendered as pairs (emit)
- streams-holdout.jsonl — holdout streams + ledger points (emit)
- pointbrain.gob — the trained read (60 epochs, best loss 0.020376)
- holdout-results.json — per-conversation scoring detail
- gen_anchor_conversations.py — round-2 corpus generator
- anchor-conversations.json — round-2 corpus (train_new + fresh)
- pointpairs-anchor.jsonl — round-2 training pairs (emit)
- pointbrain-anchor.gob — the round-2 trained read (gitignored, like pointbrain.gob)
- anchor2-results.json — round-2 scoring detail
- gen_improve_conversations.py — improvement-round generator
- improve-fresh-holdout.json — frozen final fresh holdout
- improve-conversations.json — lever-B additions + omissions
- pointpairs-improve-*.jsonl — improvement training pairs
- pointbrain-improve-*.gob — lever models (gitignored)
- improve-*-dev.json — per-lever dev scoring detail
- improve-final-results.json — final scoring detail
- gen_copy_conversations.py — copy-round generator (argv: suffix, "kind")
- copy-fresh-holdout.json / copy2-fresh-holdout.json — primary judges
- copy-synth-holdout.json / copy2-synth-holdout.json — synthetic judges
- pointpairs-copy.jsonl / pointpairs-copy2.jsonl — training pairs
- pointbrain-copy.gob / pointbrain-copy2.gob — trained reads (gitignored)
- copy-results.json / copy2-results.json — per-conversation scoring detail
- gen_expand_conversations.py — expanded-round generator
- expand-fresh-holdout.json / expand-synth-holdout.json — judges
- pointpairs-expand.jsonl — expanded training pairs
- pointbrain-expand.gob — expanded trained read (gitignored)
- expand-results.json — per-conversation scoring detail
- pointbrain-bigger.gob — 256/512 trained read (gitignored)
- bigger-results.json — per-conversation scoring detail
- gen_huge_conversations.py — doubled-corpus generator (24,544 pairs; the stopped VM run)
- gen_expand48k_conversations.py — 48k corpus generator
- pointpairs-expand48k.jsonl — 49,088 training pairs for the 512/1024 desktop run
- pointbrain-huge.gob — 512/1024 trained read (gitignored, trained on John's desktop)
- huge-results.json — per-conversation scoring detail
  (huge-score; written on John's desktop, not in repo)
- pointbrain-huge-full.gob — 512/1024 on 95% of the 48k
  corpus (gitignored; John's queued full-data run)
