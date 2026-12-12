#!/usr/bin/env python3
"""Expand48k generator: the ~48k scaled corpus for the
512/1024 point-read, trained by John on his desktop
(2026-12-11: "give it more data" / "i wanna do the 48k").

Writes pointpairs-expand48k.jsonl only. The judges stay
the expand round's frozen holdouts; nothing here
regenerates or touches them.

Design: 43,200 synthetic streams — every expand shape
count x4 (anchor/shift 6400, gray/plain 3200, compete
4800, digression/wantchange 4000, correction/tonearc
2800, long 5600), same proportions, same measured noise
model/rates (~55% corrupted), same novel fractions
(topic ~65%, any novel ~91%), kind-carrying placeholders
— plus the improvement round's 368 real streams x16
(same 12% real fraction as expand) = 49,088 pairs.

Novel labels are nonce names from a 10^9 space; they
render to unk<k>_<kind> placeholders, so the variety
that reaches the model is combinatorial — shapes x kinds
x placeholder patterns x noise — which scales with the
stream count. Known-label pools are unchanged: adding
pairs.jsonl labels outside the training tokens would put
the primary holdout's declared topics into training
(guarded by an assertion below).

Desktop training (512/1024, gentler recipe, ~6 epochs):

    GOGC=200 go run ./cmd/train \
        -data examples/pointread/pointpairs-expand48k.jsonl \
        -out examples/pointread/pointbrain-huge.gob \
        -epochs 6 -layers copy -augment 0 -synonyms 0 \
        -embed-dim 512 -hidden-dim 1024 \
        -lr 0.00025 -grad-clip 0.5 -warmup-epochs 3 \
        -ckpt-every 1

Add -resume to continue a killed run. Judge with
POINTREAD_MODE=huge-score (control: pointbrain-bigger.gob).

Attribution: this measures "512/1024 fed properly"
against the ladder, not size alone — data and epochs
changed with size.
"""
import collections
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")

pairs_by_intent = collections.defaultdict(list)
kind_of = {}
for line in open(os.path.join(ROOT, "examples", "pairs.jsonl")):
    r = json.loads(line)
    if r.get("intent"):
        pairs_by_intent[r["intent"]].append(r["input"])
        kind_of[r["intent"]] = r.get("kind")

train_toks = set()
for line in open(os.path.join(HERE, "pointpairs-improve-step0.jsonl")):
    r = json.loads(line)
    train_toks |= set(r["input"].split()) | set(r["output"].split())

WANT_KINDS = {"make", "remove", "schedule", "play", "communicate", "travel", "show"}
TALK_TOPIC = {"work_talk", "hobby_talk", "food_talk", "pet_talk", "media_talk", "weather_talk"}

known_topic = sorted(t for t in train_toks
                     if kind_of.get(t) == "find" or t in TALK_TOPIC)
known_want = sorted(t for t in train_toks
                    if kind_of.get(t) in WANT_KINDS) + ["start-dev-server", "full-backup"]
unseen_topic = sorted(l for l in pairs_by_intent
                      if kind_of.get(l) == "find" and l not in train_toks)
unseen_want = sorted(l for l in pairs_by_intent
                     if kind_of.get(l) in WANT_KINDS and l not in train_toks)

FILLER = ["cancel_stop", "hobby_talk", "food_talk", "media_talk",
          "weather_talk", "work_talk", "pet_talk"]


def synth(rng, shape, force_novel=False):
    nonce = [0]

    def novel(prefix):
        nonce[0] += 1
        return f"{prefix}_nonce{nonce[0]}_{rng.randrange(10**9)}"

    def pick(pool, p, prefix):
        if force_novel or rng.random() < p:
            return novel(prefix)
        return rng.choice(pool)

    def topic_lab():
        return pick(known_topic, 0.65, "explain")

    def want_lab():
        return pick(known_want, 0.6, "want")

    kinds = {}

    def reg(lab, kind):
        kinds.setdefault(lab, kind)
        return lab

    def T(lab):
        return reg(lab, kind_of.get(lab, "find"))

    def W(lab):
        return reg(lab, kind_of.get(lab) or rng.choice(
            ["make", "make", "remove", "schedule", "play",
             "communicate", "travel", "show", "claim"]))

    tone = rng.choice(["none", "feelings", "thanks"])
    want = None
    seq = []

    if shape in ("anchor", "shift", "gray", "plain"):
        a, b = T(topic_lab()), T(topic_lab())
        while b == a:
            b = T(topic_lab())
        if shape == "anchor":
            seq = [a] * rng.choice([2, 3, 4])
            pos = rng.choice([len(seq), len(seq) - 1]) if len(seq) > 2 else len(seq)
            seq.insert(pos, b)
            topic = a
        elif shape == "shift":
            seq = [a] * rng.choice([1, 2]) + [b] * rng.choice([3, 3, 4])
            topic = b
        elif shape == "gray":
            if rng.random() < 0.5:
                seq, topic = [a, a, b, b, a], a
            else:
                seq, topic = [a] * rng.choice([2, 3]) + [b, b], b
        else:
            seq, topic = [a] * rng.choice([2, 3, 4]), a
        if rng.random() < 0.55:
            want = W(want_lab())
    elif shape == "compete":
        a, b = T(topic_lab()), T(topic_lab())
        while b == a:
            b = T(topic_lab())
        tied = a if rng.random() < 0.5 else b
        na, nb = rng.choice([(3, 3), (3, 2), (2, 3), (4, 3), (3, 4)])
        la, lb = [a] * na, [b] * nb
        seq = []
        while la or lb:
            if la and (not lb or rng.random() < 0.5):
                seq.append(la.pop())
            else:
                seq.append(lb.pop())
        want = W(want_lab())
        # want adjacent to a tied-subject read
        positions = [i for i, x in enumerate(seq) if x == tied]
        seq.insert(rng.choice(positions) + 1, want)
        topic = tied
    elif shape == "digression":
        a, b = T(topic_lab()), T(topic_lab())
        while b == a:
            b = T(topic_lab())
        seq = ([a] * rng.choice([2, 3]) + [b] * rng.choice([2, 3])
               + [a] * rng.choice([2, 3]))
        topic = a
        if rng.random() < 0.55:
            want = W(want_lab())
    elif shape == "wantchange":
        a = T(topic_lab())
        w1, w2 = W(want_lab()), W(want_lab())
        while w2 == w1:
            w2 = W(want_lab())
        body = [a] * rng.choice([3, 4])
        seq = [body[0], w1] + body[1:] + [w2]
        if rng.random() < 0.4:
            seq.append(a)
        want, topic = w2, a
    elif shape == "correction":
        a, b = T(topic_lab()), T(topic_lab())
        while b == a:
            b = T(topic_lab())
        if rng.random() < 0.5:  # topic correction: opens B, lands A
            seq = [b] * rng.choice([1, 2]) + [a] * rng.choice([3, 4])
            topic = a
            if rng.random() < 0.55:
                want = W(want_lab())
        else:                   # want correction: w1 superseded by w2
            w1, w2 = W(want_lab()), W(want_lab())
            while w2 == w1:
                w2 = W(want_lab())
            body = [a] * rng.choice([3, 4])
            seq = body[:2] + [w1, w2] + body[2:]
            want, topic = w2, a
    elif shape == "tonearc":
        a = T(topic_lab())
        first, last = rng.choice([("feelings", "thanks"),
                                  ("thanks", "feelings")])
        tone = last
        seq = [first] + [a] * rng.choice([3, 4]) + [last]
        if rng.random() < 0.3:
            seq.insert(2, first)
        topic = a
        if rng.random() < 0.5:
            want = W(want_lab())
    elif shape == "long":
        a, b = T(topic_lab()), T(topic_lab())
        while b == a:
            b = T(topic_lab())
        skeleton = rng.choice(["anchor", "shift", "digression", "compete"])
        na = rng.randrange(9, 15)
        nb = rng.randrange(3, 9)
        if skeleton == "anchor":
            seq, topic = [a] * na, a
            for _ in range(rng.choice([1, 2])):
                seq.insert(rng.randrange(len(seq) // 2, len(seq) + 1), b)
        elif skeleton == "shift":
            seq, topic = [a] * rng.randrange(5, 9) + [b] * rng.randrange(9, 15), b
        elif skeleton == "digression":
            seq = [a] * (na // 2) + [b] * nb + [a] * (na - na // 2)
            topic = a
        else:
            tied = a if rng.random() < 0.5 else b
            la, lb = [a] * na, [b] * nb
            seq = []
            while la or lb:
                if la and (not lb or rng.random() < na / (na + nb)):
                    seq.append(la.pop())
                else:
                    seq.append(lb.pop())
            topic = tied
            want = W(want_lab())
            positions = [i for i, x in enumerate(seq) if x == tied]
            seq.insert(rng.choice(positions) + 1, want)
        # filler talk + occasional third subject singleton
        for _ in range(rng.randrange(2, 6)):
            f = rng.choice(FILLER)
            reg(f, "talk")
            seq.insert(rng.randrange(len(seq) + 1), f)
        if rng.random() < 0.5:
            c = T(topic_lab())
            seq.insert(rng.randrange(len(seq) + 1), c)
        if want is None and rng.random() < 0.6:
            want = W(want_lab())
            seq.insert(rng.randrange(len(seq) + 1), want)
            want = None  # already placed; avoid double-insert below
            placed_want = seq  # marker no-op
            # recover declared want: it is the want-kind label in seq
            want = [x for x in seq if kinds.get(x) in WANT_KINDS
                    or kinds.get(x) == "claim"][-1]
    else:
        raise ValueError(shape)

    # extras: want (if not already placed) and tone
    placed = set(seq)
    extras = []
    if want and want not in placed:
        extras.append(want)
    if shape != "tonearc" and tone != "none":
        extras.append(tone)
        if rng.random() < 0.15:
            extras.append(tone)
    if shape != "long" and rng.random() < 0.2:
        f = rng.choice(FILLER)
        reg(f, "talk")
        extras.append(f)
    for e in extras:
        seq.insert(rng.randrange(len(seq) + 1), e)
    for lab in seq:
        if lab in ("feelings", "thanks"):
            kinds[lab] = "talk"
        elif lab not in kinds:
            kinds[lab] = kind_of.get(lab, "find")
    declared = {"topic": topic, "want": want or "none", "tone": tone}
    return seq, kinds, declared


def add_noise(rng, seq, kinds, declared):
    """Reader-noise corruption; declared point unchanged.
    Returns (seq, kinds) with kinds extended for inserted
    known labels. Substitutions/insertions use known labels
    or existing stream labels only, so the distinct-novel
    count stays inside the unk1..unk8 discipline."""
    out = []
    for lab in seq:
        is_tone = lab in ("feelings", "thanks")
        drop_p = 0.15 if is_tone else 0.08
        sub_p = 0.15 if is_tone else 0.07
        r = rng.random()
        if r < drop_p:
            continue
        if r < drop_p + sub_p:
            if is_tone:
                sub = rng.choice(["hobby_talk", "cancel_stop",
                                  "thanks" if lab == "feelings" else "feelings"])
                kinds.setdefault(sub, "talk")
            elif kinds.get(lab) in WANT_KINDS or kinds.get(lab) == "claim":
                sub = rng.choice(known_want)
                kinds.setdefault(sub, kind_of.get(sub, "claim"))
            elif kinds.get(lab) == "talk":
                sub = rng.choice(FILLER)
                kinds.setdefault(sub, "talk")
            else:
                sub = rng.choice(known_topic)
                kinds.setdefault(sub, kind_of.get(sub, "find"))
            out.append(sub)
        else:
            out.append(lab)
    # spurious insertions
    for p in (0.35, 0.10):
        if rng.random() < p:
            lab = rng.choice(known_topic + FILLER)
            kinds.setdefault(lab, kind_of.get(lab, "talk" if lab in FILLER else "find"))
            out.insert(rng.randrange(len(out) + 1), lab)
    # survivorship guards (measured absence is the exception)
    if declared["topic"] not in out and rng.random() < 0.95:
        out.insert(rng.randrange(len(out) + 1), declared["topic"])
    if (declared["want"] != "none" and declared["want"] not in out
            and rng.random() < 0.95):
        out.insert(rng.randrange(len(out) + 1), declared["want"])
    if not out:
        out = [declared["topic"]]
    return out, kinds


known_set = set(known_topic) | set(known_want) | {"feelings", "thanks"} | set(FILLER)


def render(seq, declared, kinds):
    mapping = {}

    def sub(lab):
        if lab in known_set or lab == "none":
            return lab
        if lab not in mapping:
            assert len(mapping) < 8, (seq, mapping)
            mapping[lab] = f"unk{len(mapping) + 1}_{kinds.get(lab, 'find')}"
        return mapping[lab]

    stream = [sub(l) for l in seq]
    point = {k: sub(v) for k, v in declared.items()}
    return stream, point, mapping



# training corpus: expand shape counts x2, new seed
trng = random.Random(20261213)
tplan = (["anchor"] * 6400 + ["shift"] * 6400 + ["gray"] * 3200
         + ["plain"] * 3200 + ["compete"] * 4800 + ["digression"] * 4000
         + ["wantchange"] * 4000 + ["correction"] * 2800
         + ["tonearc"] * 2800 + ["long"] * 5600)
trng.shuffle(tplan)
rows = []
stats = collections.Counter()
for shape in tplan:
    seq, kinds, declared = synth(trng, shape)
    noisy = trng.random() < 0.55
    if noisy:
        seq, kinds = add_noise(trng, seq, kinds, declared)
        stats["noisy"] += 1
    stream, point, mapping = render(seq, declared, kinds)
    stats["shape_" + shape] += 1
    if point["topic"].startswith("unk"):
        stats["novel_topic"] += 1
    if point["want"].startswith("unk"):
        stats["novel_want"] += 1
    if mapping:
        stats["any_novel"] += 1
    stats["tone_" + declared["tone"]] += 1
    stats["len_sum"] += len(stream)
    if shape == "long":
        stats["long_len_sum"] += len(stream)
    rows.append({
        "input": " ".join(stream),
        "output": f"topic {point['topic']} want {point['want']} tone {point['tone']}",
    })

real = [json.loads(l) for l in open(os.path.join(HERE, "pointpairs-improve-step0.jsonl"))]
rows += real * 16
trng.shuffle(rows)

# contamination guard: no primary-holdout declared topic
# may appear as a surface token in training.
toks = set()
for r in rows:
    toks |= set(r["input"].split()) | set(r["output"].split())
bad = toks & set(unseen_topic)
assert not bad, bad
expand_toks = set()
for l in open(os.path.join(HERE, "pointpairs-expand.jsonl")):
    r = json.loads(l)
    expand_toks |= set(r["input"].split()) | set(r["output"].split())
print("vocab tokens", len(toks), "expand vocab", len(expand_toks),
      "new tokens vs expand", sorted(toks - expand_toks),
      "missing vs expand", sorted(expand_toks - toks))
print("unique rows", len(set((r["input"], r["output"]) for r in rows)),
      "of", len(rows))

with open(os.path.join(HERE, "pointpairs-expand48k.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("training pairs", len(rows), "(synthetic", len(tplan),
      "+ real", len(real) * 16, ")")
print("stats", dict(stats))
print("avg stream len", round(stats["len_sum"] / len(tplan), 2),
      "long avg", round(stats["long_len_sum"] / 5600, 2))
print("novel topic frac", round(stats["novel_topic"] / len(tplan), 3),
      "any novel frac", round(stats["any_novel"] / len(tplan), 3),
      "noisy frac", round(stats["noisy"] / len(tplan), 3))
