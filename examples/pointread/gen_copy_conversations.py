#!/usr/bin/env python3
"""Copy round generator: indexed-UNK novel-label training at scale.

Writes, in this folder:
  copy-fresh-holdout.json   PRIMARY judge: 42 real-line conversations
                            whose declared topic is a label absent
                            from every pointread training corpus
                            (14 anchor / 14 shift / 6 gray / 8 plain,
                            tone 14/14/14). Frozen before training.
  copy-synth-holdout.json   SECONDARY judge: 120 synthetic label
                            streams, every subject/want label novel.
  pointpairs-copy.jsonl     training pairs: synthetic streams (novel
                            labels rendered as unk1..unk8 placeholders
                            by first appearance — the engine's
                            indexed-UNK discipline) mixed with the
                            real pipeline streams of the improvement
                            round (pointpairs-improve-step0.jsonl x2).

Points are declared by construction/scenario, never by simulating
the ledger. Holdout lines have zero overlap with every prior
pointread corpus line.
"""
import collections
import hashlib
import json
import os
import random
import sys

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""
KIND_PH = len(sys.argv) > 2 and sys.argv[2] == "kind"
SEED_OFF = 99991 if SUFFIX else 0

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")

# ---------- inventories ----------

pairs_by_intent = collections.defaultdict(list)
kind_of = {}
for line in open(os.path.join(ROOT, "examples", "pairs.jsonl")):
    r = json.loads(line)
    if r.get("intent"):
        pairs_by_intent[r["intent"]].append(r["input"])
        kind_of[r["intent"]] = r.get("kind")

# "Known" = present in the real streams this round trains on
# (the improvement round's final training file, also the control
# model's training file). Everything else the reader can emit is
# unseen for both trained models.
train_toks = set()
for line in open(os.path.join(HERE, "pointpairs-improve-step0.jsonl")):
    r = json.loads(line)
    train_toks |= set(r["input"].split()) | set(r["output"].split())

prior_lines = set()
for name in os.listdir(HERE):
    if name.endswith(".json"):
        try:
            data = json.load(open(os.path.join(HERE, name)))
        except Exception:
            continue
        stack = [data]
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                if isinstance(x.get("lines"), list):
                    prior_lines |= set(x["lines"])
                stack += list(x.values())
            elif isinstance(x, list):
                stack += x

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

print("known topic pool", len(known_topic), "known want pool", len(known_want))
print("unseen topic labels", unseen_topic)
print("unseen want labels", unseen_want)
print("prior lines excluded", len(prior_lines))

# ---------- primary holdout: real lines, unseen declared topics ----------

FEELINGS = [
    "honestly i am worn out from this week",
    "i feel cheerful for no real reason today",
    "my mood has been all over the place lately",
    "i am a bit anxious about tomorrow",
    "feeling proud of how far i have come",
    "i feel restless and cannot settle",
    "today has me feeling quietly happy",
    "i am frustrated with how slow things move",
    "i feel grateful for small things lately",
    "my spirits are low this evening",
    "i feel hopeful about what comes next",
    "i am nervous but excited at the same time",
    "feeling calm after a long day",
    "i feel lonely when the house is quiet",
]
THANKS = [
    "that clears it up, much appreciated",
    "you have been a huge help, thank you",
    "thanks, that is exactly what i needed",
    "i appreciate you walking me through that",
    "thank you kindly for the explanation",
    "that helps a lot, thanks again",
    "grateful for your patience with me",
    "thanks for making that simple",
    "i owe you thanks for that one",
    "appreciate the quick answer, thank you",
    "that was kind of you, thanks",
    "thank you, i finally get it",
    "many thanks for spelling it out",
    "thanks a bunch, that did the trick",
]


if SUFFIX:
    FEELINGS = [
        "i feel like celebrating a little today",
        "my heart feels heavy this morning",
        "i am buzzing with energy right now",
        "feeling a bit blue for no reason",
        "i feel content just sitting here",
        "i am overwhelmed by everything lately",
        "today i feel unstoppable",
        "i feel shy about asking this",
        "my mood lifted after lunch",
        "i feel tender thinking about family",
        "i am itching to start something new",
        "feeling worn thin by the commute",
        "i feel lucky more often than not",
        "i am a little homesick tonight",
    ]
    THANKS = [
        "thank you, that was beautifully explained",
        "i really appreciate the detail there",
        "thanks, you saved me a headache",
        "that is generous of you, thank you",
        "thank you for not rushing me",
        "appreciated, that landed perfectly",
        "thanks, i can take it from here",
        "you have my thanks for that answer",
        "thank you, that is clearer now",
        "i am thankful you stuck with me",
        "thanks for the example, it helped",
        "that means a lot, thank you",
        "thank you kindly, as always",
        "thanks, that untangled it for me",
    ]

rng = random.Random(20261210 + SEED_OFF)
used_lines = set(prior_lines)


def sample_lines(label, n):
    pool = [l for l in pairs_by_intent[label] if l not in used_lines]
    rng.shuffle(pool)
    take = pool[:n]
    used_lines.update(take)
    return take


def insert_extras(lines, want_label, tone):
    """Insert one want line and/or one tone line at varied spots."""
    extras = []
    if want_label:
        extras += sample_lines(want_label, 1)
    if tone == "feelings":
        extras.append(FEELINGS.pop())
    elif tone == "thanks":
        extras.append(THANKS.pop())
    for e in extras:
        pos = rng.randrange(len(lines) + 1)
        lines.insert(pos, e)
    return lines


shapes = (["anchor"] * 14 + ["shift"] * 14 + ["gray"] * 6 + ["plain"] * 8)
tones = (["none"] * 14 + ["feelings"] * 14 + ["thanks"] * 14)
rng.shuffle(tones)
want_plan = (["none"] * 14 + ["known"] * 14 + ["unseen"] * 14)
rng.shuffle(want_plan)
topic_cycle = unseen_topic[:]
rng.shuffle(topic_cycle)
ti = 0


def next_unseen_topic():
    global ti
    lab = topic_cycle[ti % len(topic_cycle)]
    ti += 1
    return lab


primary = []
for i, shape in enumerate(shapes):
    tone = tones[i]
    wp = want_plan[i]
    want = None
    if wp == "known":
        want = rng.choice(known_want)
        if want not in pairs_by_intent:  # claim names have no pairs lines
            want = rng.choice([w for w in known_want if w in pairs_by_intent])
    elif wp == "unseen":
        want = rng.choice(unseen_want)
    if shape == "anchor":
        a = next_unseen_topic()
        b = rng.choice(known_topic) if i % 2 == 0 else next_unseen_topic()
        lines = sample_lines(a, rng.choice([2, 3])) + sample_lines(b, 1)
        declared_topic = a
    elif shape == "shift":
        b = next_unseen_topic()          # declared topic: the pile landed on
        a = rng.choice(known_topic) if i % 2 == 0 else next_unseen_topic()
        lines = sample_lines(a, rng.choice([1, 2])) + sample_lines(b, 3)
        declared_topic = b
    elif shape == "gray":
        if i % 2 == 0:                   # still-A: returns to A
            a = next_unseen_topic()
            b = rng.choice(known_topic)
            lines = sample_lines(a, 2) + sample_lines(b, 2) + sample_lines(a, 1)
            declared_topic = a
        else:                            # moved-to-B: ends on B
            b = next_unseen_topic()
            a = rng.choice(known_topic)
            lines = sample_lines(a, rng.choice([2, 3])) + sample_lines(b, 2)
            declared_topic = b
    else:                                # plain
        a = next_unseen_topic()
        lines = sample_lines(a, rng.choice([2, 3, 4]))
        declared_topic = a
    lines = insert_extras(lines, want, tone)
    primary.append({
        "id": f"copy{SUFFIX}-fresh-{shape}-{i}",
        "scenario": "copy-fresh",
        "shape": shape,
        "lines": lines,
        "point": {"topic": declared_topic, "want": want or "none", "tone": tone},
    })

assert all(c["point"]["topic"] not in train_toks for c in primary)
overlap = set(l for c in primary for l in c["lines"]) & prior_lines
assert not overlap, overlap

with open(os.path.join(HERE, f"copy{SUFFIX}-fresh-holdout.json"), "w") as f:
    json.dump({"fresh": primary}, f, indent=1)
canon = json.dumps(primary, sort_keys=True).encode()
print("primary holdout", len(primary), "convs, md5", hashlib.md5(canon).hexdigest())

# ---------- synthetic streams ----------

def synth_stream(rng, shape, novel_p_topic=0.65, novel_p_other=0.6,
                 force_novel=False):
    """One synthetic conversation as (stream, declared) with surface
    labels; novel labels are unique nonce names. Kinds ride along
    for the ledger simulation."""
    nonce = [0]

    def novel_label(prefix):
        nonce[0] += 1
        return f"{prefix}_nonce{nonce[0]}_{rng.randrange(10**6)}"

    def pick(pool, novel_p, prefix):
        if force_novel or rng.random() < novel_p:
            return novel_label(prefix), True
        return rng.choice(pool), False

    a, _ = pick(known_topic, novel_p_topic, "explain")
    b, _ = pick(known_topic, novel_p_other, "explain")
    while b == a:
        b, _ = pick(known_topic, novel_p_other, "explain")
    want_present = rng.random() < 0.55
    want, _ = pick(known_want, novel_p_other, "want") if want_present else (None, False)
    tone = rng.choice(["none", "feelings", "thanks"])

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
            seq = [a, a, b, b, a]
            topic = a
        else:
            seq = [a] * rng.choice([2, 3]) + [b, b]
            topic = b
    else:
        seq = [a] * rng.choice([2, 3, 4])
        topic = a

    extras = []
    if want:
        extras.append(want)
    if tone != "none":
        extras.append(tone)
        if rng.random() < 0.15:
            extras.append(tone)
    if rng.random() < 0.2:  # unfiled-talk filler
        extras.append("cancel_stop")
    for e in extras:
        seq.insert(rng.randrange(len(seq) + 1), e)

    kinds = {}
    for lab in seq:
        if lab in ("feelings", "thanks"):
            kinds[lab] = "talk"
        elif lab == want:
            kinds[lab] = kind_of.get(lab) or rng.choice(
                ["make", "make", "remove", "schedule", "play",
                 "communicate", "travel", "show", "claim"])
        elif lab == "cancel_stop":
            kinds[lab] = "talk"
        else:
            kinds[lab] = kind_of.get(lab, "find")
    declared = {"topic": topic, "want": want or "none", "tone": tone}
    return seq, kinds, declared


def render_indexed(seq, declared, known_set, kinds=None):
    """Replace labels outside known_set with unk1..unk8 by first
    appearance (the engine's indexed-UNK discipline), in both the
    stream and the declared point."""
    mapping = {}

    def sub(lab):
        if lab in known_set or lab == "none":
            return lab
        if lab not in mapping:
            if len(mapping) >= 8:
                return lab
            ph = f"unk{len(mapping) + 1}"
            if KIND_PH and kinds and kinds.get(lab):
                ph = f"{ph}_{kinds[lab]}"
            mapping[lab] = ph
        return mapping[lab]

    stream = [sub(l) for l in seq]
    point = {k: sub(v) for k, v in declared.items()}
    return stream, point, mapping


known_set = set(known_topic) | set(known_want) | {"feelings", "thanks", "cancel_stop"}

# synthetic holdout: all subject/want labels novel, frozen first
srng = random.Random(777001 + SEED_OFF)
synth_holdout = []
hshapes = (["anchor"] * 40 + ["shift"] * 40 + ["gray"] * 20 + ["plain"] * 20)
for i, shape in enumerate(hshapes):
    seq, kinds, declared = synth_stream(srng, shape, force_novel=True)
    synth_holdout.append({
        "id": f"copy{SUFFIX}-synth-{shape}-{i}",
        "scenario": "copy-synth",
        "shape": shape,
        "stream": seq,
        "kinds": kinds,
        "point": declared,
    })
with open(os.path.join(HERE, f"copy{SUFFIX}-synth-holdout.json"), "w") as f:
    json.dump({"fresh": synth_holdout}, f, indent=1)
canon = json.dumps(synth_holdout, sort_keys=True).encode()
print("synth holdout", len(synth_holdout), "streams, md5", hashlib.md5(canon).hexdigest())

# synthetic training streams
trng = random.Random(424242 + SEED_OFF)
N_SYNTH = 3600
tshapes = (["anchor"] * 1200 + ["shift"] * 1200 + ["gray"] * 600 + ["plain"] * 600)
trng.shuffle(tshapes)
rows = []
stats = collections.Counter()
for shape in tshapes:
    seq, kinds, declared = synth_stream(trng, shape)
    stream, point, mapping = render_indexed(seq, declared, known_set, kinds)
    if point["topic"].startswith("unk"):
        stats["novel_topic"] += 1
    if point["want"].startswith("unk"):
        stats["novel_want"] += 1
    if mapping:
        stats["any_novel"] += 1
    stats["tone_" + declared["tone"]] += 1
    rows.append({
        "input": " ".join(stream),
        "output": f"topic {point['topic']} want {point['want']} tone {point['tone']}",
    })

real = [json.loads(l) for l in open(os.path.join(HERE, "pointpairs-improve-step0.jsonl"))]
rows += real * 2
trng.shuffle(rows)
with open(os.path.join(HERE, f"pointpairs-copy{SUFFIX}.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("training pairs", len(rows), "(synthetic", N_SYNTH, "+ real", len(real) * 2, ")")
print("synthetic stats", dict(stats))
