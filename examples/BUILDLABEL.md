# Build the label: copied topic words (2026-12-21)

> Note (2026-12-31): the old merged corpora named below
> (mergedcommands*.jsonl up to 12) were removed at John's
> word; corpus 13 (`examples/mergedcommands13.jsonl`, see
> MULTITURN.md) is the one big-brain training file. Old
> corpora are recoverable from git history. This document
> stays as the historical record.

John's direction: one model, no hardcoding, no declared
meanings handed in as input, no loading a bunch of models
to get the point of a conversation — it must naturally
learn. Then, on novel topics scoring 0/30 in every run:
"why not update it to do the build the label", and "lets
do primary as well" — primary all-three, not just novel.

## Why novel was always 0

The topic slot was a memorized label. `explain_beekeeping`
was never a training answer, so the model could never say
it; it guessed the nearest known label instead. That is
not a learning failure, it is how the job was defined:
pick from a memorized list. The copy layer already proved
the opposite skill exists — unseen filenames come back
verbatim (5/10 at true-third epoch 10, best of any run).
Build-the-label points that skill at the topic slot.

## The change

Output format, one slot changed:

    topic <subject words...> want <label|none> tone <label|none>

`topic slice`, `topic http server`, `topic volcanoes`.
Want and tone stay closed-set labels — small sets,
memorization is fine there. Topic is the open-ended slot,
so topic is built by copying subject words out of the
conversation. Slot order and keyword separators are
unchanged from label scoring, so primary stays comparable
and the parser only widens: topic is every token between
the `topic` and `want` keywords.

Nothing at run time reads a declaration. The canonical
subject-word table lives in the generator (training
targets) and mirrored as judging aliases in the test;
the model itself only ever sees conversations and learns
to find and copy the subject words.

## Corpus 5

`examples/mergedcommands5.jsonl` — 42,208 rows, same size
as corpus 4 (`examples/gen_mergedcommands5.py`, seed
20261221, deterministic):

- 28,208 merged file/slots rows verbatim (byte-identical
  prefix, verified with `cmp`).
- 10,000 transformed corpus-4 pointtask rows: same input,
  topic label replaced by its canonical subject words,
  kept only when those words actually occur in the
  conversation (singular/plural), so every answer is
  copyable from the input. Stratified by topic; all 96
  known topics represented (min 31, max 193 rows — thin
  where the canonical word rarely occurs in that topic's
  lines, which is itself the honest signal).
- 4,000 invented-subject rows: 100 subjects (volcanoes,
  quilting, robotics, ...) in neither the known label set
  nor the novel judging set — beekeeping, telescope,
  sailing, pottery, chess, birdwatching, knitting,
  engine, houseplants, astronomy and their obvious
  aliases (bees, hive, clay, kiln, yarn, ...) are excluded
  and asserted disjoint in the generator. This is what
  teaches the copy skill itself rather than 96 memorized
  answers: find the subject words, say them back.

Topic words present in input: 14,000/14,000 pointtask
rows. Want-none 32.8%. Tone: none 40.8%, feelings 19.7%,
thanks 19.4%, apology 10.7%, compliment 9.4%. Unique
lines 25,955. Leak discipline identical to corpus 3/4:
invented lines rejected on exact match, shared 5-word
run, or Jaccard >= 0.7 against all judging/probe/fence/
fresh+novel lines (2,165 exact + 225 5-gram rejects);
shipped corpus verified 0 exact, 0 shared 5-grams.
Transformed rows inherit corpus 4's verified lines.

## Primary all-three levers

Primary needs topic AND want AND tone right together.
True-third epoch 10: primary 0/42, tone 23/42, fresh
topic 50/120, want 32/120 — want weakest, topic
near-misses, tone mid. Levers, honest status each:

Proven (measured in earlier rounds):
- **Dose.** True-third epoch 4 scored 0/42 where corpus 3
  epoch 4 scored 9/42; a third of the data at half LR
  learned a third as much. Corpus 5 is full-size; there
  is no shortcut epoch. Judge at 4/8/12 so the peak is
  measured (corpus 3 peaked epoch 9, then loss rose).
- **Lower LR.** Corpus 3 at lr 0.0002 peaked and
  destabilized (0.0736 -> 0.101); corpus 4's halving to
  0.0001 is kept. A true decay schedule does not exist in
  the trainer today (only warmup + 40-epoch halving);
  adding cosine/step decay is a named hypothesis, not
  in this prototype, because changing trainer and data
  together muddies attribution.
- **Per-slot judging.** All-three alone hides the weak
  slot; the build-label test always logs topic/want/tone
  separately (as label scoring already did).

Hypotheses (in the data, unproven until judged):
- **Want emphasis.** Want-none held near a third (32.8%,
  not the 51% tone-none / 34% want-none skew of corpus 2);
  invented rows add want-change duels (25%: a first want
  superseded by a second, second wins) on top of corpus
  4's wantduel/wantnone shapes in transformed rows.
- **Tone arcs.** Invented rows add tone arcs (20%: early
  tone superseded by a later tone) and tone sits at
  varied positions, against corpus 2's tone-at-the-end
  template lesson.
- **Copied topic helps all-three, not just novel.**
  Near-neighbor label misses (slice/struct) become
  word-choice misses; whether copying is easier to learn
  jointly with want/tone than label-picking is exactly
  what the primary number will say. It could also be
  harder: multi-word topics lengthen the answer and
  messy copies ("bees" for beekeeping) need the fair
  match rule below.

Cheap ablation if corpus 5 stalls: judge epoch 4 per-slot
against corpus 3 epoch 4 (9/42; topic 15, want 28,
tone 36) and true-third epoch 4 (0/42, tone 16). If topic
climbs but want does not, want share is the next lever,
one at a time.

## Judging

Old label scoring (`TestPointTask`) is untouched.
Build-label scoring is a separate, opt-in test so shipped
behavior and fences do not move:

    BUILDLABEL=1 MERGE_GOB=../../commandbrain5.gob go test \
      ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskBuildLabel' -v

Topic match rule, declared before training: normalize
tokens (lowercase, strip punctuation, singularize
trailing s); topic correct when any emitted topic token
is in the declared label's accept set, or every canonical
subject token was emitted. Accept sets are judging-side
only (canonical word plus the subject words that label's
conversations actually use; for novel subjects, the
subject word or its salient related words — bees/hive
for beekeeping, sailboat for sailing, kiln for pottery).
Emitting the old label verbatim also counts and is
reported separately as label-style, so memorized answers
cannot hide inside the copied-topic score.

Bar proposal: primary all-three >= 22/42 with tone
>= 28/42 (unchanged, champion 22/42, tally 16/42), plus
novel all-three > 0/30 — the signal label scoring could
never produce. Cross-talk bar 0 and round-15 fences
unchanged; this corpus does not claim to fix crowding.

## Risks

- Messy copied topics: "bees" vs "beekeeping", "server"
  vs "http server". The accept-set rule is the declared
  fairness line; widening it after seeing misses would
  be fitting the test, so changes need John's word.
- Downstream exact-label consumers: anything expecting
  `explain_slice` must now handle subject words. Nothing
  is wired into the shipped `topic` answer today (the
  ledger still answers it), so no consumer breaks until
  wiring is decided.
- Broad talk topics (media, hobby, food) have no single
  subject word; canonical answers (movies, hobbies, food)
  only train where that word occurs, so those topics are
  thinner and may score worse than label scoring did.
- Invented-subject templates are simpler than real talk;
  4,000/14,000 rows could teach template-copying instead
  of subject-finding. The novel judging set is the check.

## Recipe and cost

Full first lines measured on the VM: 39,895 train /
2,100 held out, vocab 1,494, 745 pieces, 3,257
batches/epoch, lr=0.000100. At corpus 4's desktop pace
(3,366 batches = ~4h05m) that is roughly 3h55m/epoch,
~47 hours for 12 around work pauses. Judge epochs 4/8/12
via wrapckpt (never borrow a BPE header). Tighter GC
from the corpus-4 OOM: GOGC=50 GOMEMLIMIT=12GiB.

    cd ~/a/gollemer-brains
    git pull
    GOGC=50 GOMEMLIMIT=12GiB go run ./cmd/train -data examples/mergedcommands5.jsonl -out commandbrain5.gob -epochs 12 -layers char,copy -augment 0.5 -tokenizer bpe -bpe-merges 700 -embed-dim 1024 -hidden-dim 1024 -lr 0.0001 -grad-clip 0.5 -warmup-epochs 3 -train-frac 0.95 -ckpt-every 1

Judge a checkpoint:

    go run ./cmd/wrapckpt -data examples/mergedcommands5.jsonl -ckpt commandbrain5.gob.ckpt -out testbrain5.gob -train-frac 0.95 -bpe-merges 700
    BUILDLABEL=1 MERGE_GOB=../../testbrain5.gob go test ./examples/customcmd/ -run 'TestMergeProbes|TestPointTaskBuildLabel' -v

## Interaction with running/stopped runs

True-third (mergedcommands4third) epoch 10 judged
primary 0/42, tone 23, fresh topic 50/120, unseen 5/10;
epoch 12 due ~4:50 AM Dec 21. Its remaining value is
the dose trajectory endpoint; corpus 5 does not need it
to finish, and stopping it loses only epochs 11-12 of a
run whose dose ceiling is already clear. Full corpus 4
stopped at epoch 1 banked (loss 1.362), resumable with
`-resume` at the end; corpus 5 supersedes its pointtask
rows (same command rows, transformed + invented pointtask
rows), so resuming corpus 4 and starting corpus 5 are
alternatives, not a sequence. John's call: finish
true-third epoch 12 first (hours), resume corpus 4
(label topics, ~4h05m/epoch), or start corpus 5
(copied topics + primary levers, ~3h55m/epoch).

## Smoke (2026-12-21, VM)

Subset train (train-frac 0.01, 419 pairs, full 1024/1024,
lr 0.0001): epoch 1 loss 5.936, checkpoint banked, then
the VM OOM-killed the run during save (the known 6 GB VM
pattern; desktop recipe keeps GOMEMLIMIT=12GiB). Resume
verified (RESUMED completed epoch=1); epoch 2 was
OOM-killed on the VM before its epoch line. wrapckpt on
the epoch-1 checkpoint: sidecar fingerprint matched,
header regenerated. Spot check on the epoch-1 gob:
novel-subject conversations already answer in the
`topic want tone` shape (slots still empty), and an
invented-subject line produced copy attempts around
"lava" — format emerging, no novel copy yet after one
subset epoch, as expected. `go vet` clean,
`go test ./brain/` green, parser/matcher unit test green.
Generator deterministic (rerun md5 identical).
