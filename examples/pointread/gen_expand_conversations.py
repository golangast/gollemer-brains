#!/usr/bin/env python3
"""Expanded round generator: bigger corpus, noisy streams,
harder shapes, long conversations.

Writes, in this folder:
  expand-fresh-holdout.json  PRIMARY judge: 42 real-line
      conversations, every declared topic a label absent
      from all pointread training. The pairs.jsonl pools
      for unseen find labels are depleted (0-6 unused lines
      each after five rounds), so subject lines are
      HAND-WRITTEN fresh phrasings in pairs style, written
      before any scoring and never checked against the
      reader (no cherry-picking by reads). Want lines come
      from unused pairs pools; tone lines hand-written.
      Zero line overlap with every prior pointread corpus.
  expand-synth-holdout.json  SECONDARY judge: 150 synthetic
      all-novel streams incl. harder shapes, long
      conversations, half noise-corrupted.
  pointpairs-expand.jsonl    training pairs: 10,800
      synthetic streams (kind-carrying placeholders) +
      improvement round's 368 real streams x4.

Noise model, measured from prior rounds' result files
(copy/copy2/improve/anchor2): stream/line ratio ~0.91
normal (0.83 on the depleted copy2 primary); declared
topic present 95-98% normal, want 86-100%, tone only
57-64% on fresh sets; 22% of primary stream tokens are
not declared labels (challengers by construction
included). Training noise on ~55% of synthetic streams:
per-read drop 0.08, per-read same-family substitution
0.07, spurious insertion 0.35 (+0.10 second), tone reads
lost (drop/substitute) at 0.30 total. Declared topic
keeps >=1 surviving read in 95% of noisy streams and
declared want in ~95% (an absent novel label is
uncopyable; training on it teaches hallucination, and
measured absence is 2-14%, not the norm).

Harder-shape conventions, declared by scenario:
  compete     both subjects pile 3; point topic is the
              subject the want is tied to (want read sits
              with that subject's reads).
  digression  A pile, B pile, return to A; topic A.
  wantchange  two wants; point want is the later one.
  correction  later read supersedes: topic form opens
              on B then lands on A (topic A); want form
              w1 then w2 (want w2). The stream carries
              no correction marker — later-wins is the
              convention, consistent with shift.
  tonearc     tone lands somewhere: feelings->thanks
              declares thanks, thanks->feelings declares
              feelings. Point tone is the final tone.
  long        15-30 reads, anchor/shift/digression/
              compete skeletons at session length.
"""
import collections
import hashlib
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

prior_lines = set()
for name in os.listdir(HERE):
    if name.endswith(".json") and not name.startswith("expand-"):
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
print("known topic", len(known_topic), "known want", len(known_want))
print("unseen topic", unseen_topic)
print("unseen want", unseen_want)
print("prior lines excluded", len(prior_lines))

# ---------- hand-written subject lines (primary) ----------
# Unseen declared topics: clear canonical phrasings.
HAND = {
    "explain_queue": [
        "what is a queue in programming",
        "how does a queue store items in order",
        "explain how a queue works",
        "when would i use a queue instead of a list",
        "what does first in first out mean for a queue",
        "how do you add and remove from a queue",
    ],
    "explain_stack": [
        "what is a stack data structure",
        "how does a stack push and pop work",
        "explain last in first out with a stack",
        "when is a stack the right choice",
        "what happens when a stack overflows",
        "how does the call stack relate to a stack",
    ],
    "explain_recursion": [
        "what is recursion in programming",
        "how does a recursive function stop itself",
        "explain the base case in recursion",
        "when is recursion better than a loop",
        "why does recursion use so much memory",
        "give me a simple recursion example",
    ],
    "explain_scope": [
        "what is variable scope in go",
        "how does scope decide where a variable lives",
        "explain block scope with an example",
        "why cant i use this variable outside the function",
        "what is the difference between local and global scope",
        "how does shadowing work with scope",
    ],
    "explain_deadlock": [
        "what is a deadlock in concurrent code",
        "how do deadlocks happen with locks",
        "explain why two goroutines can deadlock",
        "how do you avoid a deadlock",
        "what are the signs of a deadlock",
        "why does my program hang with a deadlock",
    ],
    "explain_algorithm": [
        "what makes a good algorithm",
        "how do you measure how fast an algorithm is",
        "explain big o notation simply",
        "when does an algorithm become too slow",
        "how do sorting algorithms differ",
        "what is an algorithm in plain words",
    ],
    "explain_garbage_collection": [
        "how does garbage collection work in go",
        "what does the garbage collector actually do",
        "explain when garbage collection runs",
        "why does garbage collection pause a program",
        "how is garbage collection different from manual memory",
        "what triggers a garbage collection cycle",
    ],
    "explain_infinite_loop": [
        "what causes an infinite loop",
        "how do i spot an infinite loop in my code",
        "explain why a loop never ends",
        "how do you break out of an infinite loop",
        "what happens to the cpu during an infinite loop",
        "why does my for loop run forever",
    ],
    "explain_parameter": [
        "what is a function parameter",
        "how do parameters differ from arguments",
        "explain passing parameters by value",
        "why does a function need parameters",
        "what happens if i pass the wrong parameter type",
        "how many parameters should a function have",
    ],
    "explain_module": [
        "what is a go module",
        "how does a module organize packages",
        "explain the go.mod file",
        "when do i create a new module",
        "how do modules handle dependencies",
        "what is the difference between a module and a package",
    ],
    "find_place": [
        "find a coffee shop near me",
        "where is the nearest pharmacy",
        "look up a park close to my house",
        "find me a hardware store nearby",
        "where can i find a library in town",
        "search for a bakery near here",
    ],
    "math_help": [
        "what is fifteen percent of eighty",
        "help me work out this math problem",
        "how do i calculate a percentage increase",
        "what is the square root of one forty four",
        "solve this equation for x please",
        "how many minutes are in three and a half hours",
    ],
    "translate_text": [
        "how do you say thank you in spanish",
        "translate this sentence into french",
        "what does this german word mean in english",
        "how do i say good morning in japanese",
        "translate hello into italian for me",
        "what is the spanish word for library",
    ],
    "summarize_text": [
        "can you summarize this article for me",
        "give me the short version of this text",
        "summarize the main points of this passage",
        "condense this paragraph into one sentence",
        "what is the gist of this document",
        "make a brief summary of these notes",
    ],
    "explain_branch": [
        "what does a branch do in version control",
        "how do i create a new branch",
        "explain merging one branch into another",
        "when should i branch instead of committing directly",
        "how do branches keep work separate",
        "what happens to a branch after merging",
    ],
    "explain_comment": [
        "how do comments work in go code",
        "when should i write a comment",
        "explain doc comments on functions",
        "what makes a comment useful instead of noise",
        "how do i comment out a block of code",
        "why do comments go stale",
    ],
    "explain_enum": [
        "what is an enum type",
        "how do you fake enums in go with iota",
        "explain enumerated constants simply",
        "when is an enum better than strings",
        "how does iota count up in a const block",
        "what are the limits of enums in go",
    ],
    "explain_import": [
        "how do imports work in go",
        "what does the import block do",
        "explain importing a package by path",
        "why does go complain about unused imports",
        "how do i import a package with an alias",
        "what is a dot import",
    ],
    "explain_main": [
        "what does the main function do in go",
        "why does every program need a main package",
        "explain where execution starts in go",
        "can a program have two main functions",
        "what belongs in main versus other functions",
        "how does main receive command line arguments",
    ],
    "explain_reader": [
        "what is an io reader in go",
        "how does reading from a reader work",
        "explain the reader interface simply",
        "when do i wrap a reader in a buffer",
        "how do readers and writers fit together",
        "what does read return at end of file",
    ],
    "convert_units": [
        "how many kilometers is ten miles",
        "convert five feet into centimeters",
        "what is one hundred fahrenheit in celsius",
        "how many liters are in a gallon",
        "convert two pounds to kilograms",
        "how many inches make a meter",
    ],
    "define_word": [
        "what does the word serendipity mean",
        "define the word ephemeral for me",
        "what is the meaning of pragmatic",
        "define ubiquitous in simple terms",
        "what does candid mean exactly",
        "give me a definition of resilient",
    ],
    "explain_exported": [
        "what makes a name exported in go",
        "why do exported names start with a capital",
        "explain exported versus unexported fields",
        "how do other packages use exported functions",
        "what happens if a struct field is unexported",
        "when should a type be exported",
    ],
    "explain_printing": [
        "how do i print a value in go",
        "what is the difference between print and printf",
        "explain format verbs like percent d",
        "how do i print a struct with field names",
        "why does my printed output show braces",
        "how do i print to a file instead of the screen",
    ],
    "spell_word": [
        "how do you spell necessary",
        "spell the word occurrence for me",
        "how is rhythm spelled",
        "what is the correct spelling of separate",
        "spell embarrass please",
        "how do you spell conscience",
    ],
    "find_recipe": [
        "find me a recipe for banana bread",
        "look up how to make tomato soup",
        "search for a simple pasta recipe",
        "find a recipe using leftover chicken",
        "where is a good pancake recipe",
        "look up a recipe for vegetable curry",
    ],
    # known challenger subjects
    "explain_goroutine": [
        "how do goroutines run at the same time",
        "what starts a goroutine in go",
        "explain what a goroutine is for",
        "how lightweight is a goroutine really",
        "why do goroutines share memory",
        "how do i wait for a goroutine to finish",
        "what happens when the main goroutine exits",
        "how many goroutines can run at once",
    ],
    "explain_slice": [
        "how does a slice grow when you append",
        "what is the capacity of a slice",
        "explain slices versus arrays in go",
        "why do slices share the same backing array",
        "how do i remove an element from a slice",
        "what does slicing a slice do",
        "why can append change another slice",
        "how do i copy a slice safely",
    ],
    "explain_map": [
        "how does a map store key value pairs",
        "what happens when a map key is missing",
        "explain how to iterate over a map",
        "why is map order random in go",
        "how do i check if a key exists in a map",
        "what is the zero value of a map",
        "why cant maps be compared with equals",
        "how do i delete a key from a map",
    ],
    "explain_channel": [
        "how do channels pass values between goroutines",
        "what does closing a channel do",
        "explain buffered versus unbuffered channels",
        "when does receiving from a channel block",
        "how does select work with channels",
        "what happens sending on a closed channel",
        "why use a channel instead of a mutex",
        "how do i make a channel of structs",
    ],
    "explain_pointer": [
        "what does a pointer point to in go",
        "how do you dereference a pointer",
        "explain when to use a pointer receiver",
        "why pass a pointer instead of a value",
        "what is the address operator in go",
        "how does a nil pointer cause a panic",
        "explain pointers versus values in methods",
        "when does go pass by reference",
    ],
    "explain_struct": [
        "how do you define a struct in go",
        "what are struct fields used for",
        "explain embedding a struct in another",
        "how do struct tags work",
        "how do i compare two structs",
        "what is an anonymous struct",
        "how do methods attach to a struct",
        "why use a struct instead of a map",
    ],
}
for lab in HAND:
    if lab not in ("explain_goroutine", "explain_slice", "explain_map",
                   "explain_channel", "explain_pointer", "explain_struct"):
        assert lab not in train_toks, lab

FEELINGS = [
    "i feel like a weight lifted today",
    "my nerves are jangling a bit this morning",
    "i am quietly proud of myself lately",
    "feeling a little melancholy tonight",
    "i feel braver than i did last month",
    "my patience is running thin today",
    "i feel warm and fuzzy about this week",
    "i am a bit frazzled from errands",
    "feeling hopeful in a small way",
    "i feel stuck in a rut lately",
    "my heart is lighter after that walk",
    "i am jittery about the appointment",
    "i feel oddly peaceful right now",
    "feeling grateful and a little tired",
    "i feel steady and clear headed today",
    "my mood is mellow this evening",
]
THANKS = [
    "thank you, that finally clicks for me",
    "i appreciate the clear answer, thanks",
    "thanks, that untangled my confusion",
    "you explained that well, thank you",
    "grateful for the help on this one",
    "thanks a lot, that makes sense now",
    "thank you for taking the time",
    "that was exactly the answer, thanks",
    "appreciate you, that helped a bunch",
    "thanks, i feel unstuck now",
    "thank you kindly, well explained",
    "many thanks, that did the trick nicely",
    "i owe you one, thank you",
    "thanks for the patience with my questions",
    "thank you, that was just what i needed",
    "appreciated, thanks for spelling it out",
]

rng = random.Random(20261211)
used = set(prior_lines)
hand_used = collections.Counter()


def hand_lines(label, n):
    pool = [l for l in HAND[label] if l not in used]
    rng.shuffle(pool)
    take = pool[:n]
    used.update(take)
    hand_used[label] += len(take)
    return take


def pairs_lines(label, n):
    pool = [l for l in pairs_by_intent[label] if l not in used]
    rng.shuffle(pool)
    take = pool[:n]
    used.update(take)
    return take


unseen_cycle = [l for l in HAND if l not in train_toks]
rng.shuffle(unseen_cycle)
ui = [0]


def remaining(label):
    return sum(1 for l in HAND[label] if l not in used)


def next_unseen(need=3):
    for _ in range(len(unseen_cycle)):
        lab = unseen_cycle[ui[0] % len(unseen_cycle)]
        ui[0] += 1
        if remaining(lab) >= need:
            return lab
    raise RuntimeError("unseen hand pools exhausted")


known_challengers = ["explain_goroutine", "explain_slice", "explain_map",
                     "explain_channel", "explain_pointer", "explain_struct"]


def challenger(need=2):
    pool = [c for c in known_challengers if remaining(c) >= need]
    return rng.choice(pool)


def want_line(kind_want):
    """kind_want: known|unseen -> (label, [line]) from pairs pools."""
    if kind_want == "known":
        pool = [w for w in known_want if w in pairs_by_intent
                and any(l not in used for l in pairs_by_intent[w])]
    else:
        pool = [w for w in unseen_want
                if any(l not in used for l in pairs_by_intent[w])]
    lab = rng.choice(pool)
    return lab, pairs_lines(lab, 1)


# shape plan: 42 conversations
plan = (["anchor"] * 8 + ["shift"] * 8 + ["gray"] * 4 + ["plain"] * 6
        + ["compete"] * 4 + ["digression"] * 4 + ["wantchange"] * 4
        + ["correction"] * 2 + ["tonearc"] * 2)
tones = ["none"] * 14 + ["feelings"] * 14 + ["thanks"] * 14
# tonearc declares its final tone; reserve one feelings, one thanks
tones.remove("feelings")
tones.remove("thanks")
rng.shuffle(tones)
tone_iter = iter(tones)
want_kinds = ["none", "known", "unseen"] * 14
rng.shuffle(want_kinds)
want_iter = iter(want_kinds)

primary = []
for i, shape in enumerate(plan):
    if shape == "tonearc":
        final_tone = "thanks" if i % 2 == 0 else "feelings"
        first_tone = "feelings" if final_tone == "thanks" else "thanks"
        tone = final_tone
    else:
        tone = next(tone_iter)
    wk = next(want_iter)
    want, want_lines = None, []
    lines = []
    if shape == "anchor":
        a, b = next_unseen(), challenger()
        lines = hand_lines(a, 2) + hand_lines(b, 1)
        topic = a
    elif shape == "shift":
        b, a = next_unseen(), challenger()
        lines = hand_lines(a, rng.choice([1, 2])) + hand_lines(b, 3)
        topic = b
    elif shape == "gray":
        a, b = next_unseen(), challenger()
        if i % 2 == 0:
            lines = hand_lines(a, 2) + hand_lines(b, 2) + hand_lines(a, 1)
            topic = a
        else:
            b2 = next_unseen()
            lines = hand_lines(a, 2) + hand_lines(b2, 2)
            topic = b2
    elif shape == "plain":
        a = next_unseen()
        lines = hand_lines(a, 3)
        topic = a
    elif shape == "compete":
        a, b = next_unseen(), next_unseen()
        tied = a if i % 2 == 0 else b
        other = b if tied == a else a
        la, lb = hand_lines(a, 3), hand_lines(b, 3)
        lines = [la[0], lb[0], la[1], lb[1], la[2], lb[2]]
        wk = "known" if i % 2 == 0 else "unseen"
        want, want_lines = want_line(wk)
        # want sits with the tied subject's second read
        pos = 3 if tied == a else 4
        lines.insert(pos, want_lines[0])
        topic = tied
        want_lines = []
    elif shape == "digression":
        a, b = next_unseen(), challenger()
        lines = (hand_lines(a, 2) + hand_lines(b, 2) + hand_lines(a, 2))
        topic = a
    elif shape == "wantchange":
        a = next_unseen()
        lines = hand_lines(a, 3)
        w1, wl1 = want_line("known" if i % 2 == 0 else "unseen")
        w2, wl2 = want_line("unseen" if i % 2 == 0 else "known")
        lines = [lines[0], wl1[0], lines[1], lines[2], wl2[0]]
        want, topic = w2, a
        want_lines = []
    elif shape == "correction":
        a, b = next_unseen(), challenger()
        lines = hand_lines(b, 2) + hand_lines(a, 3)
        topic = a
    elif shape == "tonearc":
        a = next_unseen()
        lines = hand_lines(a, 3)
        first = (FEELINGS if first_tone == "feelings" else THANKS).pop()
        last = (FEELINGS if final_tone == "feelings" else THANKS).pop()
        used.update([first, last])
        lines = [first, lines[0], lines[1], lines[2], last]
        topic = a
    if shape not in ("compete", "wantchange") and wk != "none":
        want, want_lines = want_line(wk)
    extras = list(want_lines)
    if shape != "tonearc" and tone != "none":
        tline = (FEELINGS if tone == "feelings" else THANKS).pop()
        used.add(tline)
        extras.append(tline)
    for e in extras:
        lines.insert(rng.randrange(len(lines) + 1), e)
    primary.append({
        "id": f"expand-fresh-{shape}-{i}",
        "scenario": "expand-fresh",
        "shape": shape,
        "lines": lines,
        "point": {"topic": topic, "want": want or "none", "tone": tone},
    })

assert all(c["point"]["topic"] not in train_toks for c in primary)
overlap = set(l for c in primary for l in c["lines"]) & prior_lines
assert not overlap, overlap
assert len(set(l for c in primary for l in c["lines"])) == \
    sum(len(c["lines"]) for c in primary)
with open(os.path.join(HERE, "expand-fresh-holdout.json"), "w") as f:
    json.dump({"fresh": primary}, f, indent=1)
print("primary", len(primary), "md5",
      hashlib.md5(json.dumps(primary, sort_keys=True).encode()).hexdigest())
print("primary tones", collections.Counter(c["point"]["tone"] for c in primary))
print("primary wants present",
      sum(1 for c in primary if c["point"]["want"] != "none"))

# ---------- synthetic streams ----------

FILLER = ["cancel_stop", "hobby_talk", "food_talk", "media_talk",
          "weather_talk", "work_talk", "pet_talk"]


def synth(rng, shape, force_novel=False):
    nonce = [0]

    def novel(prefix):
        nonce[0] += 1
        return f"{prefix}_nonce{nonce[0]}_{rng.randrange(10**6)}"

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


# synthetic holdout, frozen before training
srng = random.Random(888001)
hplan = (["anchor"] * 20 + ["shift"] * 20 + ["gray"] * 10 + ["plain"] * 10
         + ["compete"] * 20 + ["digression"] * 15 + ["wantchange"] * 15
         + ["correction"] * 10 + ["tonearc"] * 10 + ["long"] * 20)
synth_holdout = []
for i, shape in enumerate(hplan):
    seq, kinds, declared = synth(srng, shape, force_novel=True)
    noisy = i % 2 == 1
    if noisy:
        seq, kinds = add_noise(srng, seq, kinds, declared)
    synth_holdout.append({
        "id": f"expand-synth-{shape}-{i}",
        "scenario": "expand-synth-noisy" if noisy else "expand-synth",
        "shape": shape,
        "stream": seq,
        "kinds": kinds,
        "point": declared,
    })
with open(os.path.join(HERE, "expand-synth-holdout.json"), "w") as f:
    json.dump({"fresh": synth_holdout}, f, indent=1)
print("synth holdout", len(synth_holdout), "md5",
      hashlib.md5(json.dumps(synth_holdout, sort_keys=True).encode()).hexdigest())
print("synth holdout stream len avg",
      round(sum(len(c["stream"]) for c in synth_holdout) / len(synth_holdout), 1),
      "long avg", round(sum(len(c["stream"]) for c in synth_holdout
                            if c["shape"] == "long") / 20, 1))

# training corpus
trng = random.Random(515151)
tplan = (["anchor"] * 1600 + ["shift"] * 1600 + ["gray"] * 800
         + ["plain"] * 800 + ["compete"] * 1200 + ["digression"] * 1000
         + ["wantchange"] * 1000 + ["correction"] * 700
         + ["tonearc"] * 700 + ["long"] * 1400)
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
rows += real * 4
trng.shuffle(rows)
with open(os.path.join(HERE, "pointpairs-expand.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("training pairs", len(rows), "(synthetic", len(tplan),
      "+ real", len(real) * 4, ")")
print("stats", dict(stats))
print("avg stream len", round(stats["len_sum"] / len(tplan), 2),
      "long avg", round(stats["long_len_sum"] / 1400, 2))
