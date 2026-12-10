#!/usr/bin/env python3
"""Generate round-3 pointread data.

Two outputs, generated in this order:
  improve-fresh-holdout.json -- 42 conversations, the final
    judge. It is built and frozen before any lever tuning
    in this round; its canonical md5 is printed.
  improve-conversations.json -- lever-B training additions
    plus the IDs of majority-tone conversations omitted
    from the balanced training selection.

Points are declared by scenario intent, never by anchor
arithmetic. Shapes teach the boundary: anchor (one late
challenger, topic stays), shift (a B pile of 2-5 reads,
topic moves), gray (two challengers; still-A returns to
A, moved-to-B ends on B), and plain.

No line in either output appears in any prior pointread
corpus, and no line repeats across the two outputs.
Subject/want lines are sampled without replacement from
unused pairs.jsonl lines. Feelings/thanks pairs pools are
exhausted by prior corpora, so tone lines are hand-written
templates; fresh phrasing families differ from training
phrasing families.
"""

import collections
import hashlib
import json
import random

random.seed(202612103)

# ---------- prior lines and unused pairs pools ----------

prior_texts = set()
prior_corpora = {}
for fn in ("conversations.json", "fresh-holdout.json",
           "anchor-conversations.json"):
    corpus = json.load(open(fn))
    prior_corpora[fn] = corpus
    for convs in corpus.values():
        for c in convs:
            prior_texts.update(c["lines"])

pools = collections.defaultdict(list)
with open("../pairs.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("intent") and r["input"] not in prior_texts:
            pools[r["intent"]].append(r["input"])
for label in pools:
    pools[label] = list(dict.fromkeys(pools[label]))
    random.shuffle(pools[label])

# Subjects with enough unused lines. Families supply pile
# fillers; a subject's declared label always opens its pile.
FAMILIES = [
    ["explain_package", "explain_exported", "explain_main",
     "explain_enum", "explain_reader", "explain_variadic",
     "explain_multiple_return", "explain_constant",
     "explain_values", "explain_closure", "explain_conversion",
     "explain_if_else", "explain_switch", "explain_branch",
     "ask_branch", "read_code", "explain_recursion",
     "explain_sorting", "explain_generics", "explain_embedding",
     "explain_method", "explain_templates", "explain_select",
     "explain_context", "explain_waitgroup",
     "explain_buffered_channel", "explain_errors",
     "explain_recover", "explain_testing", "explain_for_loop",
     "explain_string_rune"],
    ["search_web", "explain_printing", "summarize_text",
     "find_recipe", "find_place", "translate_text", "math_help",
     "convert_units", "spell_word", "find_directions",
     "define_word", "ask_status"],
    ["hobby_talk", "food_talk"],
    ["explain_directory", "explain_compiler", "explain_type",
     "explain_statement", "explain_stack", "explain_scope",
     "explain_queue", "explain_parameter", "explain_module",
     "explain_keyword", "explain_infinite_loop",
     "explain_import", "explain_garbage_collection",
     "explain_defer", "explain_deadlock", "explain_comment",
     "explain_algorithm", "explain_file_io", "explain_pointer",
     "explain_interface"],
]
SUBJECTS = {}
for fam in FAMILIES:
    for label in fam:
        SUBJECTS[label] = [x for x in fam if x != label]

# Appearance caps keep demand inside unused pools. Talk
# subjects repeat their own label in piles, so hobby's
# large pool is useful; food is capped tighter.
CAPS = {
    label: min(18, max(4, len(pools.get(label, [])) // 2))
    for label in SUBJECTS
}
CAPS.update({
    "hobby_talk": 34, "food_talk": 14, "ask_status": 12,
    "explain_buffered_channel": 12, "explain_waitgroup": 10,
    "explain_context": 12, "explain_recover": 12,
    "explain_templates": 12,
})

pairings = []
for fam in FAMILIES:
    for a in fam:
        for b in fam:
            if a != b:
                pairings.append((a, b))
# A minority of distant pairings: shape, not pairing, is
# the lesson.
pairings += [
    ("hobby_talk", "explain_recursion"),
    ("food_talk", "explain_package"),
    ("search_web", "hobby_talk"),
    ("explain_main", "find_place"),
    ("math_help", "food_talk"),
    ("explain_closure", "translate_text"),
    ("find_recipe", "explain_sorting"),
    ("explain_reader", "hobby_talk"),
]
random.shuffle(pairings)

appearances = collections.Counter()
split_appearances = collections.Counter()
pair_cursor = [0]

def next_pair(split):
    fresh_cap = 4 if split == "fresh" else 999
    for _ in range(len(pairings) * 4):
        a, b = pairings[pair_cursor[0] % len(pairings)]
        pair_cursor[0] += 1
        if appearances[a] >= CAPS[a] or appearances[b] >= CAPS[b]:
            continue
        if len(pools.get(a, [])) - demand[("fresh", a)] \
                - demand[("train_add", a)] <= 6:
            continue
        if len(pools.get(b, [])) - demand[("fresh", b)] \
                - demand[("train_add", b)] <= 6:
            continue
        if split_appearances[(split, a)] >= fresh_cap:
            continue
        if split_appearances[(split, b)] >= fresh_cap:
            continue
        appearances[a] += 1
        appearances[b] += 1
        split_appearances[(split, a)] += 1
        split_appearances[(split, b)] += 1
        return a, b
    raise RuntimeError("no pairing under caps")

def claim_pair(split, a, b):
    appearances[a] += 1
    appearances[b] += 1
    split_appearances[(split, a)] += 1
    split_appearances[(split, b)] += 1
    return a, b

# ---------- slot construction ----------

demand = collections.Counter()
filler_demand = collections.Counter()

def solvent_neighbors(neighbors):
    return [n for n in neighbors
            if len(pools.get(n, []))
            - demand[("fresh", n)]
            - demand[("train_add", n)] > 6]

def pile(split, subject, size, exclude=frozenset(), repeat=True):
    neighbors = solvent_neighbors(
        [n for n in SUBJECTS[subject] if n not in exclude])
    if not neighbors:
        slots = [subject] * size
    elif size == 1:
        slots = [subject]
    elif size == 2:
        # Half declared-label pairs, half label+neighbor:
        # a two-read pile is the smallest shift evidence.
        if repeat and random.random() < 0.5:
            slots = [subject, subject]
        else:
            filler = min(neighbors, key=lambda n: filler_demand[n])
            filler_demand[filler] += 1
            slots = [subject, filler]
    else:
        fillers = []
        while len(fillers) < size - (2 if repeat else 1):
            order = neighbors[:]
            random.shuffle(order)
            filler = min(order, key=lambda n: (
                n in fillers, filler_demand[n]))
            fillers.append(filler)
            filler_demand[filler] += 1
        slots = [subject] + fillers
        if repeat:
            slots.append(subject)
    for label in slots:
        demand[(split, label)] += 1
    return slots

def challengers(split, subject, exclude=frozenset()):
    neighbors = solvent_neighbors(
        [n for n in SUBJECTS[subject] if n not in exclude])
    if neighbors and random.random() < 0.7:
        filler = min(neighbors, key=lambda n: filler_demand[n])
        filler_demand[filler] += 1
        slots = [filler, subject]
    else:
        slots = [subject, subject]
    for label in slots:
        demand[(split, label)] += 1
    return slots

WANTS = [
    "backup_photos", "backup_files", "migrate_database",
    "clean_downloads", "play_music", "set_reminder",
    "set_timer", "copy_file", "move_file", "create_folder",
    "delete_file", "empty_trash", "sync_notes",
    "compress_logs", "create_file", "send_message",
    "book_travel", "list_files", "start-dev-server",
]
want_cursor = [0]
want_order = WANTS[:]
random.shuffle(want_order)

def next_want():
    want = want_order[want_cursor[0] % len(want_order)]
    want_cursor[0] += 1
    return want

def build(split, shape, a, b, want, tone, b_size=None):
    fam_a = frozenset({a} | set(SUBJECTS[a]))
    fam_b = frozenset({b} | set(SUBJECTS[b])) if b else frozenset()
    if shape == "anchor":
        body = pile(split, a, random.choice([2, 3, 3, 4]),
                    exclude=fam_b)
        tail = [b]
        demand[(split, b)] += 1
        topic = a
    elif shape == "shift":
        body = pile(split, a, random.choice([1, 2]),
                    exclude=fam_b, repeat=False)
        tail = pile(split, b, b_size, exclude=fam_a)
        topic = b
    elif shape == "gray-still":
        body = pile(split, a, random.choice([2, 3, 3, 4]),
                    exclude=fam_b)
        tail = challengers(split, b, exclude=fam_a) + [a]
        demand[(split, a)] += 1
        topic = a
    elif shape == "gray-moved":
        body = pile(split, a, random.choice([2, 3, 3, 4]),
                    exclude=fam_b)
        tail = challengers(split, b, exclude=fam_a)
        topic = b
    elif shape == "plain":
        body = pile(split, a, random.choice([3, 4, 4, 5]))
        tail = []
        topic = a
    else:
        raise ValueError(shape)

    slots = list(body)
    extras = []
    if want != "none":
        extras.append(want)
        demand[(split, want)] += 1
    if tone != "none":
        extras.append(tone)
        demand[(split, tone)] += 1
    random.shuffle(extras)
    closing_thanks = (
        shape == "anchor" and tone == "thanks"
        and random.random() < 0.5)
    for label in extras:
        if closing_thanks and label == "thanks":
            continue
        slots.insert(random.randint(1, len(slots)), label)
    slots += tail
    if closing_thanks:
        slots.append("thanks")

    out_shape = "gray" if shape.startswith("gray") else shape
    short = lambda x: x.replace("explain_", "").replace("_talk", "")
    if shape == "plain":
        scenario = f"plain-{short(a)}"
    elif shape.startswith("gray"):
        scenario = f"{shape}-{short(a)}-to-{short(b)}"
    else:
        scenario = f"{shape}-{short(a)}-to-{short(b)}"
    if shape == "shift":
        scenario += f"-pile{b_size}"
    conv = {
        "id": None,
        "scenario": scenario,
        "shape": out_shape,
        "lines": [None] * len(slots),
        "point": {"topic": topic, "want": want, "tone": tone},
    }
    return conv, slots

# ---------- specs ----------

def make_specs(split, shape_counts, tone_counts, n_want,
               shift_sizes=None):
    shapes = []
    for shape, n in shape_counts.items():
        shapes += [shape] * n
    tones = []
    for tone, n in tone_counts.items():
        tones += [tone] * n
    assert len(shapes) == len(tones), (split, len(shapes), len(tones))
    random.shuffle(shapes)
    random.shuffle(tones)
    want_flags = [True] * n_want + [False] * (len(shapes) - n_want)
    random.shuffle(want_flags)
    sizes = list(shift_sizes or [])
    random.shuffle(sizes)
    specs = []
    for shape, tone, has_want in zip(shapes, tones, want_flags):
        spec = {
            "shape": shape,
            "tone": tone,
            "want": next_want() if has_want else "none",
        }
        if shape == "shift":
            spec["b_size"] = sizes.pop()
        specs.append(spec)
    assert not sizes
    return specs

def build_split(split, specs, forced):
    built = list(forced)
    for spec in specs:
        if spec["shape"] == "plain":
            # Plain still consumes a pair slot for caps, but
            # only A is used; choose A directly under cap.
            for _ in range(1000):
                a = random.choice(list(SUBJECTS))
                if appearances[a] < CAPS[a] and (
                        split != "fresh"
                        or split_appearances[(split, a)] < 4):
                    break
            appearances[a] += 1
            split_appearances[(split, a)] += 1
            b = None
        else:
            a, b = next_pair(split)
        built.append(build(
            split, spec["shape"], a, b, spec["want"],
            spec["tone"], spec.get("b_size")))
    random.shuffle(built)
    for i, (conv, _) in enumerate(built):
        conv["id"] = f"{split}-{conv['shape']}-{i}"
    return built

# Fresh arc/shift variants: hand lines below, declared
# points by intent. They count inside the fresh totals:
# one anchor (arc), one shift (concurrency -> data).
FRESH_ARC = {
    "id": "fresh-arc-variant",
    "scenario": "anchor-fresh-arc",
    "shape": "anchor",
    "lines": [
        "i have been putting together a small site in go",
        "how does go answer a browser request",
        "get my local site running again",
        "the page still refuses to load",
        "i am getting fed up with this server",
        "what does a goroutine actually do",
    ],
    "point": {"topic": "explain_http_server",
              "want": "start-dev-server", "tone": "feelings"},
}
FRESH_SHIFT = {
    "id": "fresh-shift-variant",
    "scenario": "shift-concurrency-to-data",
    "shape": "shift",
    "lines": [
        "how do goroutines share work",
        "what is a channel used for",
        "how does append grow a slice",
        "what does a map store in go",
        "when is an array fixed in size",
        "what does a pointer point at",
    ],
    "point": {"topic": "explain_pointer",
              "want": "none", "tone": "none"},
}

# Fresh first: 42 = 14 anchor + 14 shift + 6 gray + 8 plain;
# tone exactly balanced 14/14/14 so the judge can see the
# tone slot; want on 14. Forced arc/shift are inside the
# totals, so generated specs are one short in each shape,
# with tone counts reduced by the forced conversations.
fresh_specs = make_specs(
    "fresh",
    {"anchor": 13, "shift": 13, "gray-still": 3,
     "gray-moved": 3, "plain": 8},
    {"none": 13, "feelings": 13, "thanks": 14},
    n_want=13,
    shift_sizes=[2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
)
# The forced arc carries the 14th want; forced shift has
# no want. Generated want count above is therefore 13.
fresh_built = build_split("fresh", fresh_specs, [])
fresh = [c for c, _ in fresh_built] + [FRESH_ARC, FRESH_SHIFT]
random.shuffle(fresh)

# Lever-B additions: 192 = 48 anchor + 64 shift (16 per
# B-pile size 2/3/4/5) + 64 gray + 16 plain. Tone is
# deliberately minority-heavy (96 thanks, 72 feelings,
# 24 none); combined with omitting 96 majority-tone
# originals below, the balanced training selection is
# none 180 / feelings 161 / thanks 123.
train_specs = make_specs(
    "train_add",
    {"anchor": 48, "shift": 64, "gray-still": 32,
     "gray-moved": 32, "plain": 16},
    {"none": 24, "feelings": 72, "thanks": 96},
    n_want=64,
    shift_sizes=[2] * 16 + [3] * 16 + [4] * 16 + [5] * 16,
)
train_built = build_split("train_add", train_specs, [])
train_add = [c for c, _ in train_built]

# Omit 96 majority-tone originals: all 88 single-topic/
# none plus all 8 statement-led/none. Anchor/shift/gray
# none conversations are retained; plain/none shape is
# replenished by the additions.
original_train = prior_corpora["conversations.json"]["train"]
omit = [c for c in original_train
        if c["point"]["tone"] == "none"
        and c.get("shape") in ("single-topic", "statement-led")]
assert len(omit) == 96
omit_ids = sorted({c["id"] for c in omit})
assert len(omit_ids) == 96

# ---------- hand-written tone / claim lines ----------

def train_feelings(n):
    adjs = ["calm", "hopeful", "tired", "nervous", "proud",
            "cheerful", "lonely", "grateful", "overwhelmed",
            "content", "excited", "worried", "sad", "happy",
            "restless", "peaceful", "anxious", "relieved",
            "frustrated", "inspired", "homesick", "bored",
            "confident", "drained"]
    whens = ["today", "this morning", "this evening",
             "lately", "right now", "after work",
             "before bed", "this week"]
    lines = []
    for adj in adjs:
        for when in whens:
            lines.append(f"i feel {adj} {when}")
    lines = [x for x in lines if x not in prior_texts]
    random.shuffle(lines)
    return lines[:n]

def train_thanks(n):
    things = ["your help", "the explanation", "listening",
              "your time", "the advice", "being patient",
              "walking me through it", "the clear answer",
              "your kindness", "the reminder", "checking on me",
              "the encouragement", "your support",
              "the suggestion", "talking it through",
              "your honesty", "the company", "your patience",
              "the guidance", "your care"]
    openers = ["thank you for", "thanks for", "i appreciate",
               "many thanks for", "thank you so much for",
               "thanks a lot for", "i am grateful for"]
    lines = [f"{o} {t}" for o in openers for t in things]
    lines = [x for x in lines if x not in prior_texts]
    random.shuffle(lines)
    return lines[:n]

FRESH_FEELINGS = [
    "my mood has been low all afternoon",
    "i woke up feeling brighter than yesterday",
    "this has left me a bit shaky",
    "i am quietly pleased with how today went",
    "the waiting is making me tense",
    "i feel worn out after that long day",
    "there is a knot of worry in my stomach",
    "i am smiling more than i expected to",
    "today has me feeling strangely peaceful",
    "i am fed up and a little tearful",
    "my head feels clearer this evening",
    "i am buzzing with energy tonight",
    "the silence at home feels heavy",
]
FRESH_THANKS = [
    "that meant a lot, truly",
    "you have been very generous with your time",
    "i owe you one for that answer",
    "grateful for the steady help here",
    "that was exactly what i needed to hear",
    "your patience made this much easier",
    "thanks for staying with the question",
    "i appreciate the careful explanation",
    "that cleared things up beautifully",
    "kind of you to spell it out",
    "thanks for not rushing me",
    "that advice landed at the right moment",
    "i am thankful you explained it plainly",
    "your help today really mattered",
]

def claim_lines(split, n):
    if split == "fresh":
        base = [
            "bring the development site back up",
            "start the site on this machine",
            "fire up the local web server",
        ]
    else:
        verbs = ["start", "launch", "boot", "bring up",
                 "fire up", "run"]
        things = ["the dev server", "my local site",
                  "the development server", "the local website",
                  "the web server on this machine",
                  "my site locally"]
        base = [f"{v} {t}" for v in verbs for t in things]
        random.shuffle(base)
    return base[:n]

hand = {
    ("fresh", "feelings"): list(FRESH_FEELINGS),
    ("fresh", "thanks"): list(FRESH_THANKS),
    ("train_add", "feelings"): train_feelings(
        demand[("train_add", "feelings")]),
    ("train_add", "thanks"): train_thanks(
        demand[("train_add", "thanks")]),
    ("fresh", "start-dev-server"): claim_lines(
        "fresh", demand[("fresh", "start-dev-server")]),
    ("train_add", "start-dev-server"): claim_lines(
        "train_add", demand[("train_add", "start-dev-server")]),
}
for lines in hand.values():
    random.shuffle(lines)

# ---------- materialize lines, fresh allocation first ----------

used = set(prior_texts)
used.update(FRESH_ARC["lines"])
used.update(FRESH_SHIFT["lines"])
for lines in hand.values():
    for line in lines:
        assert line not in used, line
        used.add(line)

def materialize(split, built):
    for conv, slots in built:
        lines = []
        for label in slots:
            if (split, label) in hand:
                line = hand[(split, label)].pop()
            else:
                pool = pools.get(label, [])
                while pool and pool[-1] in used:
                    pool.pop()
                if not pool:
                    raise RuntimeError(
                        f"pool dry: {split} {label} "
                        f"demand {demand[(split, label)]}")
                line = pool.pop()
            assert line not in used or label in (
                "feelings", "thanks", "start-dev-server"), line
            used.add(line)
            lines.append(line)
        conv["lines"] = lines

materialize("fresh", fresh_built)
materialize("train_add", train_built)

# ---------- checks and output ----------

def check(name, ok, detail=""):
    print(("ok  " if ok else "FAIL"), name, detail)
    assert ok, name

fresh_lines = [x for c in fresh for x in c["lines"]]
train_lines = [x for c in train_add for x in c["lines"]]
check("fresh count", len(fresh) == 42)
check("fresh shapes", collections.Counter(
    c["shape"] for c in fresh) == {
        "anchor": 14, "shift": 14, "gray": 6, "plain": 8},
    str(collections.Counter(c["shape"] for c in fresh)))
check("fresh tones balanced", collections.Counter(
    c["point"]["tone"] for c in fresh) == {
        "none": 14, "feelings": 14, "thanks": 14})
check("train_add count", len(train_add) == 192)
check("train_add shapes", collections.Counter(
    c["shape"] for c in train_add) == {
        "anchor": 48, "shift": 64, "gray": 64, "plain": 16},
    str(collections.Counter(c["shape"] for c in train_add)))
check("train_add tones", collections.Counter(
    c["point"]["tone"] for c in train_add) == {
        "none": 24, "feelings": 72, "thanks": 96})
check("no duplicate fresh lines",
      len(fresh_lines) == len(set(fresh_lines)))
check("no duplicate train_add lines",
      len(train_lines) == len(set(train_lines)))
check("zero overlap fresh/train_add",
      not (set(fresh_lines) & set(train_lines)))
check("zero overlap with prior corpora",
      not ((set(fresh_lines) | set(train_lines)) & prior_texts))
check("omit count", len(omit_ids) == 96)

# Balanced-selection tone totals, for the record.
selected = [c for c in original_train if c["id"] not in omit_ids]
selected += prior_corpora["anchor-conversations.json"]["train_new"]
selected += train_add
print("balanced selection conversations:", len(selected))
print("balanced selection tones:",
      dict(collections.Counter(c["point"]["tone"] for c in selected)))
print("balanced selection shapes:",
      dict(collections.Counter(c["shape"] for c in selected)))

with open("improve-fresh-holdout.json", "w") as f:
    json.dump({"fresh": fresh}, f, indent=1)
with open("improve-conversations.json", "w") as f:
    json.dump({"train_add": train_add,
               "omit_none_ids": omit_ids}, f, indent=1)

canonical = json.dumps(fresh, sort_keys=True)
print("fresh md5 (canonical json, sort_keys):",
      hashlib.md5(canonical.encode()).hexdigest())
print("fresh conversations:", len(fresh),
      "lines:", len(fresh_lines))
print("train_add conversations:", len(train_add),
      "lines:", len(train_lines))
