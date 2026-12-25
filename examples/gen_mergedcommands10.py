#!/usr/bin/env python3
"""Generate mergedcommands10.jsonl: more conversational point replies.

John (2026-12-24, correcting the schema proposal): KEEP the
existing schema, do the Nora shift strictly in data. No
loader change, no new job tag in code. Multi-line rows pack
2-4 related user lines into one input with `userturn` turn
markers as plain data tokens, riding the existing nexttask
tag (so conversation-row augment exemption already applies),
paired with ONE tying-sentence output naming the point plus
a follow-up question. Contrastive/negative rows (same
multi-line input, bad 1-word / per-line ping-pong output)
go to mergedcommands10-contrast.jsonl as {input, chosen,
rejected} preference pairs for filtering/preference splits
if ever used -- they are NOT in the training corpus: plain
seq2seq has no penalty term, so training on a bad output
would teach it, not penalize it. The contrast file is the
honest form of "negatives" for this engine.

Corpus 10 (John 2026-12-25: more conversational, get
the point, reply in a sentence getting the point; prep
only, train after corpus 9 epoch-24 verdict; epoch 14 was
primary 4 tone 36 unseen 10/10 tying pass). Mix vs 9:
synthesis 1,200 -> 2,400 (1,600 tying / 400 revision /
400 ambiguity, 36 templates capped 8%), pointtask
4,500 -> 5,000 with 1,500 want-bearing extra (want is
the primary drag), gist 5,800 -> 4,600 varied, next
1,500 -> 1,000, sametask 1,000 balanced small. Command
28,208 verbatim; total 42,208. Leak 0 exact / 0 shared
5-grams. Deterministic, seed 20261226. Regenerate:
python3 examples/gen_mergedcommands10.py
"""
import collections
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "gen8", os.path.join(HERE, "gen_mergedcommands8.py"))
gen8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen8)
gen5, gen3, gen2 = gen8.gen5, gen8.gen3, gen8.gen2

SEED = 20261226
SEP = gen2.SEP
N_GIST, N_COPIED, N_NEXT, N_SYNTH, N_SAME = \
    4600, 5000, 1000, 2400, 1000
N_COPIED_WANT_EXTRA = 1500
N_GIST_DUP = 1200
TEMPLATE_CAP = 0.08

# Tying reply: name the point + follow-up question. {wp} is
# the want verb phrase; want-none rows use the second list.
TYING_WANT = [
    "so the point is {topic}, want me to {wp}?",
    "sounds like {topic} ties all of this together, should we {wp}?",
    "put together, this is about {topic} and you want to {wp}, right?",
    "all of that adds up to {topic}, shall i {wp}?",
    "got it, {topic} is the point, want me to {wp} now?",
    "makes sense, shall we {wp} and keep going with {topic}?",
    "okay, so {topic} is the thread here, do you want to {wp} first?",
    "right, everything you described points at {topic}, want to {wp}?",
    "i see, {topic} is what this is really about, shall we {wp}?",
    "that all hangs together as {topic}, want me to {wp} or talk it through first?",
    "so we are circling {topic}, is the next step to {wp}?",
    "understood, {topic} is the main thing, should i {wp}?",
    "ah okay, so {topic} is what you are getting at, want me to {wp}?",
    "yeah, that all points to {topic}, shall we {wp}?",
    "i hear you, {topic} is the heart of it, do you want to {wp}?",
    "so if i am following, {topic}, and the ask is to {wp}, right?",
    "that makes sense now, {topic} plus {wp}, want to start there?",
    "okay i am with you, {topic} is the thing, should we {wp} together?",
]
TYING_NONE = [
    "so it all comes back to {topic}, right?",
    "sounds like {topic} is the point of all this, what part is bugging you?",
    "put together, this is about {topic}, is that right?",
    "the thread through all of that is {topic}, where do you want to start?",
    "got it, {topic} is the main thing, what are you stuck on?",
    "okay, so {topic}, where do you want to start?",
    "right, everything you described points at {topic}, what is next for you?",
    "i see, {topic} is what this is really about, want to dig into it?",
    "that all hangs together as {topic}, shall we keep going?",
    "so we are circling {topic}, what would help most?",
    "understood, {topic} is the focus here, what is on your mind about it?",
    "makes sense, {topic} ties this together, what part first?",
    "ah okay, so {topic} is what you are getting at, tell me more?",
    "yeah, that all points to {topic}, what is the hard part?",
    "i hear you, {topic} is the heart of it, how is it going?",
    "so if i am following, it is really about {topic}, right?",
    "that makes sense now, {topic} is the thread, what next?",
    "okay i am with you, {topic}, where should we dig in?",
]

# Bad replies for the contrast file only: 1-word and
# per-line ping-pong shapes the tying reply must beat.
def bad_reply(rng, lines, topic):
    return rng.choice([
        "ok", "sure", topic.split()[0],
        "done. done. done.",
        " ".join("ok." for _ in lines),
        "yes, and yes, and yes",
        lines[0].split()[0] + "?",
    ])


def synth_input(lines):
    return "nexttask " + " ".join(
        "userturn " + l for l in lines)


def main():
    rng = random.Random(SEED)
    command, point = gen8.parse_point5()
    invented = gen8.INVENTED_SUBJECTS
    rows, contrast = [], []

    want_point = [r for r in point if r["want"] != "none"]
    copied = (gen8.stratified(rng, point,
                              N_COPIED - N_COPIED_WANT_EXTRA)
              + gen8.stratified(rng, want_point,
                                N_COPIED_WANT_EXTRA))
    for r in copied:
        rows.append({"input": r["input"], "output": r["output"],
                     "_shape": "copied", "_topic": r["topic"]})

    gist_base = gen8.stratified(rng, point, N_GIST - N_GIST_DUP,
                                inv_frac=0.5)
    gist_first = {}
    for r in gist_base:
        out = gen8.gist_sentence(rng, r["topic"], r["want"],
                                 r["tone"])
        gist_first[id(r)] = out
        rows.append({
            "input": gen8.conv_input(
                "gisttask", gen8.maybe_opener(rng, r["lines"])),
            "output": out,
            "_shape": "gist", "_topic": r["topic"]})
    for r in rng.sample(gist_base, N_GIST_DUP):
        for _ in range(20):
            out = gen8.gist_sentence(rng, r["topic"],
                                     r["want"], r["tone"])
            if out != gist_first[id(r)]:
                break
        rows.append({
            "input": gen8.conv_input("gisttask", r["lines"]),
            "output": out,
            "_shape": "gist", "_topic": r["topic"]})

    eligible = [r for r in point if len(r["lines"]) >= 3]
    for r in gen8.stratified(rng, eligible, N_NEXT):
        rows.append({
            "input": gen8.conv_input(
                "nexttask",
                gen8.maybe_opener(rng, r["lines"][:-1][-7:])),
            "output": r["lines"][-1],
            "_shape": "next", "_topic": r["topic"]})

    # Synthesis: 2-3 SHORT related user lines, filler
    # stripped, one tying reply. 800 tying / 200 revision /
    # 200 ambiguity. Template cap asserted below.
    synth_pool = [r for r in point if len(r["lines"]) >= 2]
    template_use = collections.Counter()
    synth_rows = gen8.stratified(rng, synth_pool, N_SYNTH,
                                 inv_frac=0.5)
    for i, r in enumerate(synth_rows):
        short = [l for l in r["lines"]
                 if len(l.split()) <= 12] or r["lines"]
        n = rng.choice([2, 3, 3])
        lines = short[-n:]
        kind = ("tying" if i < 1600 else
                "revision" if i < 2000 else "ambiguity")
        if kind == "revision":
            lines = lines + [rng.choice([
                f"actually, it is about {r['topic']}, not the other thing",
                f"wait, i mean {r['topic']} specifically",
                f"sorry, correction, the point is {r['topic']}",
            ])][:3]
            tmpl = rng.choice(TYING_NONE)
            out = tmpl.format(topic=r["topic"])
        elif kind == "ambiguity":
            lines = [rng.choice([
                "it keeps doing that thing again",
                "same problem as before, you know the one",
                "that part still does not make sense to me",
            ])] + lines[-2:]
            tmpl = "ambiguity:" + rng.choice([
                "do you mean {topic}, or something else?",
                "is this about {topic} again, or a new thing?",
                "sounds like it might be {topic}, is that the one?",
                "when you say that, do you mean {topic}?",
            ])
            out = tmpl.split(":", 1)[1].format(topic=r["topic"])
        elif r["want"] == "none":
            tmpl = rng.choice(TYING_NONE)
            out = tmpl.format(topic=r["topic"])
        else:
            tmpl = rng.choice(TYING_WANT)
            out = tmpl.format(topic=r["topic"],
                              wp=gen8.WANT_PHRASE[r["want"]])
        template_use[tmpl] += 1
        inp = synth_input(lines)
        rows.append({"input": inp, "output": out,
                     "_shape": "synthesis",
                     "_topic": r["topic"]})
        contrast.append({
            "input": inp, "chosen": out,
            "rejected": bad_reply(rng, lines, r["topic"])})
    worst = max(template_use.values()) / N_SYNTH
    assert worst <= TEMPLATE_CAP, worst
    assert len(template_use) >= 24, len(template_use)

    # Sametask balanced, as corpus 8 (subject only cue).
    by_topic = collections.defaultdict(list)
    for r in point:
        by_topic[r["topic"]].append(r)
    topics = [t for t in sorted(by_topic)
              if len(by_topic[t]) >= 2]
    def match(a, b):
        return a["want"] == b["want"] and a["tone"] == b["tone"]
    pairs, seen = [], set()
    for same in (True, False):
        for want_match in (True, False):
            got, guard = 0, 0
            while got < N_SAME // 4:
                guard += 1
                assert guard < N_SAME * 400
                if same:
                    a, b = rng.sample(
                        by_topic[rng.choice(topics)], 2)
                else:
                    a, b = rng.choice(point), rng.choice(point)
                    if a["topic"] == b["topic"]:
                        continue
                if match(a, b) != want_match:
                    continue
                if (id(a), id(b)) in seen or \
                        a["lines"] == b["lines"]:
                    continue
                seen.add((id(a), id(b)))
                verdict = (f"same point {a['topic']}" if same
                           else f"different point {a['topic']} "
                                f"{b['topic']}")
                pairs.append((a, b, verdict))
                got += 1
    for a, b, verdict in pairs:
        rows.append({
            "input": ("sametask " + f" {SEP} ".join(a["lines"][-5:])
                      + " otherconv "
                      + f" {SEP} ".join(b["lines"][-5:])),
            "output": verdict,
            "_shape": "same", "_topic": a["topic"]})

    assert len(rows) == 14000, len(rows)
    rng.shuffle(rows)
    shapes = [r.pop("_shape") for r in rows]
    row_topics = [r.pop("_topic") for r in rows]

    with open("examples/mergedcommands10.jsonl", "w") as f:
        f.writelines(command)
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open("examples/mergedcommands10-contrast.jsonl",
              "w") as f:
        for r in contrast:
            f.write(json.dumps(r) + "\n")

    bad = gen2.forbidden_lines()
    holdout = json.load(
        open("examples/pointtask-holdout.json"))["fresh"]
    bad |= {l.strip().lower() for h in holdout
            for l in h["lines"]}
    bad -= set(gen3.CORRECTIONS)
    guard = gen3.LeakGuard(bad)
    train_lines = set()
    for r in rows:
        body = r["input"].split(" ", 1)[1]
        for part in body.split(" otherconv "):
            for s in part.split(SEP):
                for t in s.split("userturn "):
                    if t.strip():
                        train_lines.add(t.strip())
    exact = train_lines & bad
    gram_bad = [l for l in train_lines
                if gen3.ngrams(l.split()) & guard.grams]
    assert not exact, f"judging lines in training: {exact}"
    assert not gram_bad, f"5-gram leak: {gram_bad[:5]}"

    sc = collections.Counter(shapes)
    inv = collections.Counter(
        s for s, t in zip(shapes, row_topics)
        if t in invented)
    print(f"command rows verbatim: {len(command)}")
    print(f"conversation rows: {len(rows)} shapes {dict(sc)}")
    print(f"invented-subject rows by shape: {dict(inv)}")
    print(f"synthesis templates used: {len(template_use)}, "
          f"worst share {worst:.3f} (cap {TEMPLATE_CAP})")
    print(f"contrast pairs (not trained): {len(contrast)}")
    print(f"unique input lines {len(train_lines)}")
    print("leak check: 0 exact, 0 shared 5-grams")
    for shape in ("gist", "synthesis", "same"):
        ex = next(r for r, s in zip(rows, shapes)
                  if s == shape)
        print(f"example {shape}: in={ex['input'][:130]!r} "
              f"out={ex['output']!r}")


if __name__ == "__main__":
    main()
