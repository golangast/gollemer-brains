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
