# Multi-turn synthesis, data only (2026-12-24)

John's spec, as corrected by him the same morning: stop
relying only on single-line input/output pairs for
Nora-style multi-turn synthesis, but **keep the existing
schema and do the shift strictly in data**. No loader
change, no new job tag in code, one model naturally
learned, nothing hardcoded, no loading a bunch of models.

## Representation (existing schema, unchanged)

Every row is still `{"input", "output"}` (plus the existing
optional `intent`/`kind` on command rows), so
`data.LoadPairs` and every old corpus load byte-identically.
Multi-turn state is packed into the input string:

    nexttask userturn <line> userturn <line> userturn <line>

- `nexttask` is the existing learned job tag; synthesis is
  its tying-reply shape, so conversation-row augment
  exemption already applies and no code learns a new tag.
- `userturn` is a plain data token marking each packed
  user line (2-3 short lines, <=12 words, filler stripped:
  compact state). The model learns the marker from data.
- Optional intent/domain stay where they already live:
  `intent`/`kind` fields on command rows, ignored by the
  seq2seq trainer, used by the classifier sidecar. No new
  fields were added; synthesis rows carry none, because a
  declared intent handed in would be the hardcoding John
  rejected — the point must be guessed from the lines.

## Brain/router handoff: decided

Synthesis is a **learned job shape inside the one merged
model** (nexttask + packed turns), not a dedicated
conversational/composer brain and not a routing rule
before per-command brains. Reasons: John's one-model
constraint; a second brain is the "load a bunch of models"
shape he rejected 2026-12-20; a hardcoded router deciding
"this is synthesis, not a command" would be meaning
routing by rule and would drag unseen-command intent.
What remains outside the model is only session
bookkeeping: accumulating the user's recent lines and
choosing when to present them packed under `nexttask`
instead of singly — the same kind of tag presentation
every job already uses, carrying no meaning decision.
Intent accuracy is protected by dose (below) and by the
strict gate (below), not by routing.

## Corpus 9 mix (small, surgical; corpus 8 untouched)

42,208 rows = 28,208 command verbatim + 14,000
conversation: gist 5,800, pointtask 4,500 (1,000 extra
want-bearing), next 1,500, **synthesis 1,200** (800 tying
sentence + follow-up question, 200 revision — user
corrects an earlier line, reply names the corrected point,
200 ambiguity — vague lines, reply is a tying clarifying
question), sametask 1,000 balanced. Synthesis dose is
carved from gist/next, never from command or pointtask
dose, so unseen-command intent dose does not drop.
50% of synthesis subjects are invented, so naming a new
point is practiced. 28 tying templates, each capped at
8% of synthesis rows (asserted in the generator; worst
actual share 4.8%) — anti-boilerplate for epochs 8-12.

Negatives: `mergedcommands9-contrast.jsonl` holds 1,200
`{input, chosen, rejected}` pairs, rejected = 1-word /
per-line ping-pong replies. They are **not** in the
training corpus, honestly: plain seq2seq has no penalty
term, so training on a bad output teaches it. The
contrast file is for preference/contrastive/filtering
splits if such a trainer is ever built; in-corpus, the
penalty is implicit — every packed-turn input's only
target is the full tying reply.

Generator: `examples/gen_mergedcommands9.py`, seed
20261225, deterministic, leak check 0 exact / 0 shared
5-grams vs judging sets. Corpus 8 is not overwritten;
John may still train it, and corpus 9 must beat it on the
held-out multi-line slice before promotion.

## Regression eval + judge cadence

`examples/customcmd/multiturn_eval_test.go`, opt-in:

    MULTITURN=1 MERGE_GOB=../../commandbrain9.gob \
      go test ./examples/customcmd/ -run TestMultiTurnEval -v

(a) Tying: 30 held-out multi-line setups (12 novel
subjects), subject-hit >=10/30, full tying sentence
>=20/30. (b) **Strict unseen-intent gate**: hard-fail if
any of primary 8/42, tone 38/42, fresh want 71/120,
unseen-name 7/10, cross-talk 4/12 (corpus 7 epoch 12)
drops — corpus 9 cannot ship on a regression. (c)
Template collapse: gist boilerplate share <=0.5 over the
42 primary conversations, distinct-template count logged.

Judge cadence, early and often: wrapckpt + run ABSTRACT
and MULTITURN suites at **epochs 2, 4, 8, 12**. At each:
tying diversity (template share) and unseen intent
(gate). If boilerplate climbs or intent slides at any
checkpoint, stop and re-weight (cut synthesis share /
raise template variety) before template lock-in — do not
let epochs 8-12 bake a collapse that epoch 4 announced.

## Train line (fresh, never resume corpus 7/8)

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands9.jsonl -out commandbrain9.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

Mid-run judge (second terminal, epochs 2/4/8):

    go run ./cmd/wrapckpt -data examples/mergedcommands9.jsonl -ckpt commandbrain9.gob.ckpt -out testbrain9.gob -train-frac 0.95 -bpe-merges 700
    ABSTRACT=1 MERGE_GOB=../../testbrain9.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskAbstract' -v
    MULTITURN=1 MERGE_GOB=../../testbrain9.gob go test ./examples/customcmd/ -run TestMultiTurnEval -v

## Corpus 10 prep (2026-12-25, train after corpus 9 epoch-24 verdict)

John: more conversational, get the point, reply in a
sentence getting the point. Corpus 9 epoch 14: primary
4/42, tone 36/42, unseen 10/10, extra-value pass, tying
pass. Corpus 10, data-only, same schema/total 42,208,
command 28,208 verbatim: synthesis 2,400 (1,600 tying /
400 revision / 400 ambiguity, 40 templates worst share
4.4% cap 8%, 50% invented), pointtask 5,000 (1,500
want-bearing extra; want is the primary drag), gist
4,600 varied, next 1,000, sametask 1,000 balanced.
Contrast file 2,400 pairs, not trained. Generator
`gen_mergedcommands10.py` seed 20261226 deterministic,
leak 0 exact / 0 shared 5-grams. Gate unchanged vs
corpus 7, plus tying must hold/improve vs corpus 9.

Train fresh (never resume 9):

    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands10.jsonl -out commandbrain10.gob -epochs 24 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

## Corpus 11: EVERYTHING (2026-12-25)

John: "yeah i thought that was what we were doing" --
the merged corpora left social/chat in the shipped chat
brain, so it was never truly one big brain. "add it and
ill pull it down and restart i guess. just make sure its
everything."

Corpus 11 = corpus 10 verbatim (42,208: filetask 10,677,
slotstask 17,531, pointtask 5,000 want-heavy, gisttask
4,600, nexttask 3,400 incl. 2,400 synthesis tying,
sametask 1,000 balanced) + ALL of `examples/pairs.jsonl`
as `chattask` rows (7,866: 6,657 reply-bearing, 1,209
label-only for the intent sidecar). Total **50,074**.
Shares: command 56%, conversation jobs 28%, chat 16% --
chat dilutes command from two-thirds to just over half;
no job eats the notebook. Chat replies keep the shipped
shape: small talk answered, action lines answered as
understanding not acting, code explained never fixed.
`chattask` is a declared job tag (`brain.ChatTaskTag`,
protected from augment, user never sees it); single-line
so augment applies as in the shipped chat recipe.
intent/kind ride along, so the sidecar trains on chat +
command labels together (140 labels). Generator
`gen_mergedcommands11.py` seed 20261227 deterministic.
Leak: conversation rows strict 0 exact / 0 shared
5-grams as corpus 10; no full judging conversation in
training; 1,630 generic chat lines ("thanks a lot") also
appear inside judging conversations -- disclosed, kept,
because a chat reply carries no topic/want/tone/gist
and dropping them would gut social by 29%.

Epoch cost, honest: corpus 9 measured ~1h44m/epoch at
42,208 rows; corpus 11 is +19% rows but chat rows are
short, so estimate **~2h/epoch** on John's desktop;
36 epochs ~3 days uninterrupted. Judge at 8/16/24/36
(ABSTRACT + MULTITURN + merge probes, plus askbrain
`chat <line>` for social); gate vs corpus 9 epoch 22
(primary 9/42, tone 39/42, tying subject 15) -- chat
must not cost the point.

Train fresh, never resume 9/10:

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands11.jsonl -out commandbrain11.gob -epochs 36 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

## Corpus 12: contrast pairs for tag steering (2026-12-29)

Epoch 26 answered a plain first line ("how are you") with a
tying reply instead of social; cross-talk worsened to 7/12.
The social data is in corpus 11 ("chattask how are you"
twice, social answer) and askbrain tags the first plain line
chattask internally, so the job tag is not steering yet --
content shape is. Corpus 12 = corpus 11 verbatim (50,074) +
3,500 contrast rows where the SAME line appears under two
tags with each job's own answer shape, so the tag is the
only cue: 750 social pairs (chattask -> social reply,
nexttask userturn <same line> -> tying sentence), 500
file-line pairs (filetask -> lone dotted filename,
slotstask -> "<name> <ext>" values), 500 slots-line pairs
(slotstask -> "<from> <to>", filetask -> lone "<from>").
Total **53,574**; contrast is 6.5% dose. Probe lines/names
excluded; contrast lines 0 exact / 0 shared 5-grams vs
judging sets. Generator `gen_mergedcommands12.py` seed
20261229, deterministic md5 038e8319...

Gate: epoch 36 of corpus 11 first -- if its first plain
line answers social again and cross-talk recovers, corpus
12 may not be needed. If corpus 12 trains, judge at
8/16/24/36 against corpus 11's best (primary 14/42 epoch
16, tone 40/42, tying subject 17/30, fresh want 97/120)
plus the two steering checks: first plain line social in
askbrain, cross-talk below 7/12 toward the 4/12 floor.
Epoch cost ~7% over corpus 11 (~2h28m at its pace).

Train fresh, never resume 11:

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands12.jsonl -out commandbrain12.gob -epochs 36 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

Mid-run judge (second terminal):

    go run ./cmd/wrapckpt -data examples/mergedcommands12.jsonl -ckpt commandbrain12.gob.ckpt -out testbrain12.gob -train-frac 0.95 -bpe-merges 700
    ABSTRACT=1 MULTITURN=1 MERGE_GOB=../../testbrain12.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskAbstract|TestMultiTurn' -v
    go run ./cmd/askbrain -gob testbrain12.gob

## Corpus 13: the brain picks the job itself (2026-12-31)

John: "Can you make sure nothing is hard coded and that it
is learning by training", then "Build corpus 13 today --
brain picks the job itself", "Add router-only training
rows to corpus 13", and "make sure it just uses one
training file which has all that so it trains to learn
routing, slots, kinds, types, unseen, everything". The
audit: replies were learned, but WHICH job ran was hard
coded in `cmd/askbrain` (first plain line -> chattask tag,
later lines -> nexttask, topic/gist -> pointtask/
gisttask). Corpus 12 teaches obeying a supplied tag, not
choosing it, and its swapped-tag rows would be
contradictory once the tag is gone, so they are excluded;
corpus 11 stopped at epoch 33 (epoch 32 judged: primary
16/42, tone 39/42, tying subject 18/30, fresh want
94/120, unseen-name 5/10, cross-talk 9/12) and that is
the baseline corpus 13 must beat.

Design: no input starts with a job tag. Every full output
starts with the job word the model generates itself, then
the answer ("how are you" -> "chattask <reply>"). All
conversation jobs share one packing, `userturn <line>
userturn <line> ...`: plain packed session -> nexttask
tying; the user's typed `topic`/`gist` word before the
packing -> pointtask/gisttask. Sametask: two packed
conversations joined by `otherconv`. askbrain sends plain
lines as-is (packed once the session has several lines),
never supplies a job, and strips the generated job word
before printing. Conversation rows still train clean
(augment 0) via the packing; single lines augment.

### One file, everything in it: inventory

`examples/mergedcommands13.jsonl`, **54,644 rows**, one
`-data` flag. cmd/train reads intent/kind from this same
file and trains the sidecar from it; no second file.

- Routing: 3,910 router-only rows (input -> only the job
  word; 3,250 derived from corpus 11 inputs, 500 each
  chattask/nexttask/filetask/slotstask/pointtask/gisttask
  + 250 sametask, plus 660 near-miss router rows; 7.2% of
  the corpus) plus every full row teaching choice+reply.
- Near-miss: 300 authored sets (60 each file-vs-slots,
  file-vs-chat, social-vs-tying, slots-vs-chat,
  topic-vs-gist-vs-tying on one session), 660 examples as
  full + router rows; overlapping vocabulary, invented
  names mixed with ordinary words, probe/holdout lines
  and names excluded, 0 identical-input job conflicts.
- By output job word: slotstask 18,271 (slots values),
  filetask 11,417, chattask 8,726 (social/chat),
  pointtask 5,620 (topic word), gisttask 5,220, nexttask
  4,140 (tying), sametask 1,250 (same/different proxy).
  Corpus 11's 50,074 rows are all in, transformed, none
  dropped; additions are the disclosed router/near-miss
  rows only.
- Kinds/types: intent + kind preserved on all 7,001 rows
  that carried them in corpus 11 -- 140 distinct intents,
  9 kinds (communicate, find, make, play, remove,
  schedule, show, talk, travel), identical to corpus 11,
  none dropped. Label-only rows kept: 1,209 chattask +
  213 filetask.
- Unseen practice: invented names/subjects throughout the
  command and conversation rows (3,388 rows carry a digit
  in the input, the invented-name proxy), augmentation on
  single lines, build-the-label copied subject words in
  pointtask (topic is guessed subject words, not a
  memorized label).
- Leak: conversation rows 0 exact / 0 shared 5-grams vs
  judging sets, no full judging conversation in training;
  1,720 generic chat rows also appear inside judging
  conversations (disclosed, as corpus 11; chat replies
  carry no topic/want/tone/gist).

Generator `gen_mergedcommands13.py` seed 20261231,
deterministic md5 ec9b5879... Epoch cost estimate: 54,644
rows is +9% over corpus 11's measured ~2h18m/epoch, so
**~2h31m/epoch estimated** (router rows are short; label
it an estimate until measured), 36 epochs ~3.8 days
uninterrupted. Judge at 8/16/24/36 with the plain judge
(`examples/customcmd/plainjudge_test.go`): plain inputs
exactly as askbrain sends them, job-choice accuracy per
job with confusion pairs, gate vs epoch 32 above;
cross-talk now wrong job/shape on plain lines, baseline
9/12 to beat.

Train fresh, never resume 11/12, one file:

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands13.jsonl -out commandbrain13.gob -epochs 36 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

Mid-run judge (second terminal, note which epoch wrapckpt
matched; if it refuses on fingerprint mismatch, stop and
send the error):

    cd ~/a/gollemer-brains
    go run ./cmd/wrapckpt -data examples/mergedcommands13.jsonl -ckpt commandbrain13.gob.ckpt -out testbrain13.gob -train-frac 0.95 -bpe-merges 700
    PLAIN=1 MERGE_GOB=../../testbrain13.gob go test ./examples/customcmd/ -run TestPlainJudge -v
    go run ./cmd/askbrain -gob testbrain13.gob

Old merged corpora (mergedcommands*.jsonl up to 12, plus
the 9/10 contrast files) were removed 2026-12-31 at
John's word ("Remove old merged corpora only, keep source
+ holdout files"); corpus 13 is the one big-brain training
file. They are recoverable from git history, and
regenerating corpus 13 requires restoring
`examples/mergedcommands11.jsonl` from git history first
(the generator says so if it is missing). Source and
holdout files stay: pairs, filecommands, genericcommands,
commands, pointread, holdouts/probes, and
pointtaskonly4.jsonl (an old pointtask-only corpus, kept
per John's scope).

## Corpus 14 + adaptive job sampling (prepared 2027-01-01, not deployed)

Epoch 9 judge: chat 3/6, next 30/30 recovered under
first-token weighting, but filetask still chose pointtask
12/12 and slotstask 7/10; per-job loss chat 0.873, file
0.537, point 0.284, gist 0.296, slots 0.223. Two
non-hardcoded fixes are built and ready; neither supplies
a job word or a meaning at run time.

1. **Adaptive job sampling** (`-adaptive-job-sampling 1`,
   brain/jobsample.go): each epoch resamples rows by job
   weight; weights move EMA-damped (0.3/epoch) toward
   (jobLoss/meanLoss)^strength, capped [0.5, 2.5],
   renormalized to row-weighted mean 1. Default 0 = off,
   bit-identical. Deployable mid-run at a resume (weights
   start at 1, adapt from the first completed epoch, no
   checkpoint change). It is training-data weighting only:
   hard jobs' rows are shown more often, learned jobs'
   less; the model still learns the choice itself.
   Caveat: epoch avg_loss is then over the sampled mix,
   so best-loss comparisons across the deploy boundary
   are approximate.
2. **Corpus 14** (`gen_mergedcommands14.py`, seed
   20270101, deterministic): corpus 13 verbatim (54,644)
   + 3,000 contrast rows = 57,644. 500 file-vs-point and
   500 slots-vs-point sets where the same ordinary
   vocabulary appears as a plain file/slots line, a
   topic-packed session, and a plain packed session, so
   vocabulary cannot decide the job and only shape can.
   Full rows only (no router duplicates). Probe words
   excluded, session lines leak-checked (exact + 5-gram),
   identical-input conflicts 0. Contrast point sessions
   carry request/tone lines so want-none stays 24.4%
   (corpus 13: 24.2%) and tone-none 43.0% (was 41.7%).

Want audit (corpus 13 full point rows): 5,060 rows, 33
wants, none 24.2%, top non-none order_food 232 /
book_travel 225 / create_file 223 / play_music 223 /
set_reminder 222, rarest clean_downloads 62 /
create_folder 69 / play_game 69. No want is starved;
want weakness is dose/discrimination, not a missing
label. Tone: none 41.7%, feelings 20.1%, thanks 19.5%,
apology 9.9%, compliment 8.8%.

Deploy decision at epoch 12: file/slots recovered ->
change nothing, keep training. Still collapsed ->
resume corpus 13 with `-adaptive-job-sampling 1` added
(cheap, mid-run) and judge epoch 16; if still collapsed
at 16, fresh corpus 14 run with sampler + first-token
weight 5 + batch 64/1024 recipe. Corpus 14 fresh start
before epoch 12 evidence would throw away a run that is
recovering job by job.
