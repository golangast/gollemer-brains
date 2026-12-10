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
