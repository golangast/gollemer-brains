#!/usr/bin/env python3
"""Generate mergedcommands13.jsonl: the brain picks the job.

John (2026-12-31): "make sure nothing is hard coded and
that it is learning by training", then chose "Build corpus
13 today -- brain picks the job itself". The audit behind
it: replies were learned, but WHICH job ran was hard coded
in cmd/askbrain (first plain line -> chattask tag, later
lines -> nexttask tag, topic/gist -> pointtask/gisttask).
Corpus 12's contrast pairs teach obeying a supplied tag;
they cannot teach choosing it, and once the tag is gone
their identical plain inputs would carry contradictory
jobs, so corpus 12's swapped-tag rows are NOT included.

Corpus 13 = corpus 11's 50,074 rows transformed, plus
router-only and near-miss rows John chose 2026-12-31
("Add router-only training rows to corpus 13"):

- No input starts with a job tag. Every reply-bearing
  output starts with the job word the model must learn to
  choose itself, then the answer: "how are you" ->
  "chattask <social reply>", a file line ->
  "filetask <filename>", a copy line ->
  "slotstask <values>". Code strips the generated job
  word before printing; it never supplies one.
- Conversation jobs share one packing so format alone
  does not pick the job: session lines as
  "userturn <line> userturn <line> ...". Plain packed
  lines -> "nexttask <tying sentence>". The point read
  happens only when the USER types the word: input
  "topic userturn ... userturn ..." -> output
  "pointtask topic <subject> want <w> tone <t>"; gist
  likewise with "gist userturn ...". Pointtask/gisttask
  rows (nextline-joined) and the older nextline-joined
  nexttask rows are normalized to userturn packing.
- Sametask stays a training proxy: two packed
  conversations joined by otherconv -> "sametask same
  point ..." / "sametask different point ...".
- Label-only rows (1,209 chattask + 213 filetask, no
  output) keep intent/kind with the tag stripped from the
  input, so the classifier sidecar trains on the same
  plain lines as before.

Router-only rows: plain input -> ONLY the job word,
teaching the choice itself while full rows teach
choice+reply. 3,250 derived from corpus 11 inputs (500
each chattask/nexttask/filetask/slotstask/pointtask/
gisttask, 250 sametask, sampled deterministically) plus
660 near-miss router rows = 3,910 router rows, about
7.2% of the corpus -- a minority share, so full replies
dominate generation; a reply that is only a job word
strips to empty in askbrain and counts job-correct /
shape-failed in the judge. Near-miss pairs: 300 authored
sets (60 each file-vs-slots, file-vs-chat, social-vs-
tying, slots-vs-chat, topic-vs-gist-vs-tying on one
session) where vocabulary overlaps but the job differs,
invented names mixed with ordinary words so noun->job
memorization cannot work; each near-miss example appears
as a full row and a router row (1,320 rows). Probe/
holdout lines and names excluded, same leak discipline.

Counts by output job word are corpus 11's tag counts plus
the disclosed router/near-miss additions. Identical plain inputs
mapping to different job words are counted and asserted
zero (measured 0 on corpus 11 -- no conflict class, no
rows dropped). Leak discipline as corpus 11: conversation
rows 0 exact / 0 shared 5-grams vs judging sets, no full
judging conversation in training, generic chat-line
overlap disclosed. Deterministic, seed 20261231.
Regenerate: python3 examples/gen_mergedcommands13.py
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
gen3, gen2 = gen8.gen3, gen8.gen2

SEED = 20261231
JOBS = ("filetask", "slotstask", "pointtask", "gisttask",
        "nexttask", "sametask", "chattask")
CONVERSATION_JOBS = ("pointtask", "gisttask", "nexttask",
                     "sametask")


def pack(body):
    """nextline-joined lines -> userturn packing."""
    lines = [s.strip() for s in body.split(" nextline ")]
    return " ".join("userturn " + line
                    for line in lines if line)


def transform(row):
    tag, _, body = row["input"].partition(" ")
    assert tag in JOBS, f"unknown job tag: {row['input'][:60]}"
    if tag in ("chattask", "filetask", "slotstask"):
        inp = body
    elif tag == "nexttask":
        inp = body if body.startswith("userturn ") else pack(body)
    elif tag == "pointtask":
        inp = "topic " + pack(body)
    elif tag == "gisttask":
        inp = "gist " + pack(body)
    else:  # sametask
        left, sep, right = body.partition(" otherconv ")
        assert sep, f"sametask row without otherconv: {body[:60]}"
        inp = pack(left) + " otherconv " + pack(right)
    out = {"input": inp}
    if row.get("output"):
        out["output"] = tag + " " + row["output"]
    if row.get("intent"):
        out["intent"] = row["intent"]
    if row.get("kind"):
        out["kind"] = row["kind"]
    return tag, out


def packed_lines(inp):
    """Session lines inside a packed conversation input."""
    body = inp
    for prefix in ("topic ", "gist "):
        if body.startswith(prefix):
            body = body[len(prefix):]
            break
    lines = []
    for part in body.split(" otherconv "):
        for seg in part.split("userturn "):
            if seg.strip():
                lines.append(seg.strip().lower())
    return lines


# --- router-only + near-miss rows (John, 2026-12-31) -------
ROUTER_PER_JOB = {"chattask": 500, "nexttask": 500,
                  "filetask": 500, "slotstask": 500,
                  "pointtask": 500, "gisttask": 500,
                  "sametask": 250}
NEAR_MISS_SETS = 60  # per family, 5 families
# Merge-probe words/names: never train on the probe itself.
PROBE_WORDS = {"cooking", "health", "draft", "notes", "report",
               "shopping", "adam", "winter", "downloads", "music",
               "camera", "backup", "anna", "marcus", "inbox",
               "archive", "phone", "laptop", "zqxwvut", "plorvane",
               "quibnax", "trellune", "vexoril", "snarpwick"}
SYL = ["zor", "vel", "quin", "tar", "mip", "sol", "bran", "kel",
       "dru", "fen", "gal", "hor", "isk", "jor", "lum", "nor",
       "pel", "rin", "sav", "tul", "var", "wen", "yal", "ost"]
END = ["a", "en", "ick", "ora", "une", "esh", "alt", "imir", "ova"]
REAL_NAMES = ["maria", "kitchen", "garage", "garden", "office",
              "pantry", "attic", "porch", "studio", "market",
              "library", "harbor", "meadow", "workshop", "cellar",
              "balcony", "orchard", "bakery", "depot", "cabin"]
OBJECTS = ["letter", "photo", "song", "package", "notebook",
           "album", "folder", "blanket", "lantern", "basket",
           "envelope", "toolkit", "parcel", "bundle", "crate"]
MOODS = ["tired", "happy", "calm", "restless", "hopeful",
         "gloomy", "cheerful", "sleepy", "relaxed", "proud"]
SUBJECTS = ["origami", "painting", "cinema", "vineyards",
            "biology", "printmaking", "astronomy", "pottery",
            "knitting", "sailing", "chess", "beekeeping"]
CHAT_REPLIES = ["I hear you. Want to talk about it?",
                "That sounds frustrating. Tell me more?",
                "Thanks for telling me. What would help?",
                "I get that. How are you holding up?"]
TYING_REPLIES = ["okay, so {s} is the thread here, want to talk it through?",
                 "sounds like {s} ties this together, what part first?",
                 "got it, {s} is the main thing, what are you stuck on?",
                 "i hear you, {s} is the heart of it, where do you want to start?"]


def invented(rng):
    return rng.choice(SYL) + rng.choice(SYL) + rng.choice(END)


def near_miss_examples(rng, clean):
    """Authored (input, job, answer) triples where the
    vocabulary overlaps but the job differs. Each set is
    added whole or not at all, so families stay balanced."""
    examples, seen = [], set()

    def add_set(triples):
        inputs = [t[0] for t in triples]
        if len(set(inputs)) != len(inputs):
            return False
        if any(i in seen or not clean(i) for i in inputs):
            return False
        seen.update(inputs)
        examples.extend(triples)
        return True

    def name():
        return (rng.choice(REAL_NAMES) if rng.random() < 0.5
                else invented(rng))

    def fill(made_fn):
        made, attempts = 0, 0
        while made < NEAR_MISS_SETS:
            attempts += 1
            if attempts > 100000:
                raise RuntimeError("near-miss family starved")
            if add_set(made_fn()):
                made += 1

    def file_slots():
        a, b, obj = name(), name(), rng.choice(OBJECTS)
        ext = rng.choice(["md", "txt", "json", "csv", "log"])
        return [(f"delete the file called {a}.{ext}",
                 "filetask", f"{a}.{ext}"),
                (f"send the {obj} from {a} to {b}",
                 "slotstask", f"{a} {b}")]

    def file_chat():
        a, obj = name(), rng.choice(OBJECTS)
        ext = rng.choice(["md", "txt", "json", "csv", "log"])
        chat = rng.choice([
            f"i lost my {obj} and i am annoyed about it",
            f"my {obj} went missing and it bugs me",
            f"i keep meaning to organize my {obj}s someday",
            f"that {obj} of mine is a mess, honestly",
            f"i misplaced the {obj} again, ugh"])
        return [(f"create a file called {a}.{ext}",
                 "filetask", f"{a}.{ext}"),
                (chat, "chattask", rng.choice(CHAT_REPLIES))]

    def social_tying():
        mood = rng.choice(MOODS)
        line = rng.choice([f"i feel {mood} today",
                           f"i am feeling {mood} right now",
                           f"feeling {mood} this morning",
                           f"i have been {mood} all day"])
        second = rng.choice([
            "it has been building up all week",
            "sleep has not been helping much",
            "work keeps piling on top of it",
            "a walk usually settles it a little",
            "the mornings are the hardest part",
            "talking it out tends to help me",
            "it comes and goes without warning",
            "quiet evenings make it easier"])
        return [(rng.choice(["", "hey, ", "so, ", "well, ",
                             "oh, ", "hi, "]) + line,
                 "chattask", rng.choice(CHAT_REPLIES)),
                (f"userturn {line} userturn {second}",
                 "nexttask",
                 rng.choice(TYING_REPLIES).format(s="mood"))]

    def slots_chat():
        a, b, obj = name(), name(), rng.choice(OBJECTS)
        chat = rng.choice([
            f"i moved my {obj} yesterday and now i cannot find it",
            f"we shifted the {obj} around and lost track of it",
            f"i sent my {obj} off and i miss having it here",
            f"that {obj} got moved and nobody told me where",
            f"i carried the {obj} over and my arms are sore"])
        return [(f"move the {obj} from {a} to {b}",
                 "slotstask", f"{a} {b}"),
                (chat, "chattask", rng.choice(CHAT_REPLIES))]

    def topic_gist_tying():
        subj = rng.choice(SUBJECTS)
        lines = [f"i keep reading about {subj} lately",
                 f"how does {subj} work exactly",
                 f"what gear do i need for {subj}"]
        rng.shuffle(lines)
        packed = " ".join("userturn " + l for l in lines)
        return [(packed, "nexttask",
                 rng.choice(TYING_REPLIES).format(s=subj)),
                ("topic " + packed, "pointtask",
                 f"topic {subj} want none tone none"),
                ("gist " + packed, "gisttask",
                 f"this is really about {subj} and is not "
                 f"asking for anything")]

    for fn in (file_slots, file_chat, social_tying,
               slots_chat, topic_gist_tying):
        fill(fn)
    return examples

def main():
    rng = random.Random(SEED)
    base_path = os.path.join(HERE, "mergedcommands11.jsonl")
    if not os.path.exists(base_path):
        raise SystemExit(
            "mergedcommands11.jsonl is missing: old merged "
            "corpora were removed 2026-12-31 at John's word, "
            "and corpus 13 is built from corpus 11. Restore "
            "it from git history first, e.g. "
            "`git show <pre-removal-commit>:examples/"
            "mergedcommands11.jsonl > examples/"
            "mergedcommands11.jsonl`, then rerun.")
    base = [json.loads(l) for l in open(base_path)]

    rows, jobs = [], []
    for r in base:
        tag, out = transform(r)
        jobs.append(tag)
        rows.append(out)
    base_counts = collections.Counter(jobs)
    assert len(rows) == 50074

    # Leak guard, same judging sets and discipline as
    # corpus 11: conversation rows strict, chat overlap
    # disclosed, no full judging conversation anywhere.
    bad = gen2.forbidden_lines()
    holdout = json.load(
        open(os.path.join(HERE, "pointtask-holdout.json")))["fresh"]
    bad |= {l.strip().lower() for h in holdout
            for l in h["lines"]}
    bad -= set(gen3.CORRECTIONS)
    guard = gen3.LeakGuard(bad)

    def clean(inp):
        # Near-miss inputs: no probe words, no judging line,
        # no shared 5-gram with judging lines.
        if set(inp.lower().split()) & PROBE_WORDS:
            return False
        for line in packed_lines(inp) or [inp.lower()]:
            if line in bad:
                return False
            if gen3.ngrams(line.split()) & guard.grams:
                return False
        return True

    # Router-only rows derived from corpus 11 inputs:
    # same plain input, output only the job word.
    router_rows = 0
    for job, want in ROUTER_PER_JOB.items():
        pool = [r for tag, r in zip(jobs, rows)
                if tag == job and r.get("output")]
        for r in rng.sample(pool, want):
            rows.append({"input": r["input"], "output": job})
            jobs.append(job)
            router_rows += 1

    # Near-miss examples: full row + router row each.
    near = near_miss_examples(rng, clean)
    near_counts = collections.Counter(job for _, job, _ in near)
    for inp, job, answer in near:
        rows.append({"input": inp, "output": job + " " + answer})
        jobs.append(job)
        rows.append({"input": inp, "output": job})
        jobs.append(job)
        router_rows += 1

    # Shape asserts: no tagged input, every reply carries
    # its job word, counts are base + disclosed additions.
    expected = base_counts.copy()
    for job, want in ROUTER_PER_JOB.items():
        expected[job] += want
    for job, n in near_counts.items():
        expected[job] += 2 * n
    out_counts = collections.Counter(jobs)
    assert out_counts == expected, (out_counts, expected)
    for tag, r in zip(jobs, rows):
        assert r["input"].split()[0] not in JOBS, r["input"][:80]
        if r.get("output"):
            assert r["output"].split()[0] == tag, r["output"][:80]
    label_only = collections.Counter(
        tag for tag, r in zip(jobs, rows) if not r.get("output"))
    assert label_only == {"chattask": 1209, "filetask": 213}, \
        label_only
    router_share = router_rows / len(rows)
    assert 0.05 <= router_share <= 0.08, router_share

    # Identical plain input -> different job word would be
    # a contradictory lesson now that no tag separates
    # them. (Same input + same job, full vs router-only
    # output, is the disclosed router design.)
    by_input = collections.defaultdict(set)
    for tag, r in zip(jobs, rows):
        if r.get("output"):
            by_input[r["input"]].add(tag)
    conflicts = {k: v for k, v in by_input.items() if len(v) > 1}
    assert not conflicts, \
        f"identical-input job conflicts: {list(conflicts)[:5]}"

    train_lines = set()
    for tag, r in zip(jobs, rows):
        if tag in CONVERSATION_JOBS:
            train_lines.update(packed_lines(r["input"]))
    exact = train_lines & bad
    gram_bad = [l for l in train_lines
                if gen3.ngrams(l.split()) & guard.grams]
    assert not exact, f"judging lines in training: {exact}"
    assert not gram_bad, f"5-gram leak: {gram_bad[:5]}"
    inputs = {r["input"].lower() for r in rows}
    for h in holdout:
        packed = " ".join("userturn " + l.strip().lower()
                           for l in h["lines"])
        for form in (packed, "topic " + packed, "gist " + packed):
            assert form not in inputs, \
                "judging conversation in training"
    overlap = sum(1 for tag, r in zip(jobs, rows)
                  if tag == "chattask"
                  and r["input"].strip().lower() in bad)

    reply = collections.Counter(
        tag for tag, r in zip(jobs, rows) if r.get("output"))
    labels = {r["intent"] for r in rows if r.get("intent")}
    rng.shuffle(rows)
    with open(os.path.join(HERE, "mergedcommands13.jsonl"),
              "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"total rows: {len(rows)} (corpus 11 transformed "
          f"50074 + router-only {router_rows} + near-miss full "
          f"{len(near)})")
    print(f"by output job word: {dict(sorted(out_counts.items()))}")
    print(f"reply-bearing by job: {dict(sorted(reply.items()))}")
    print(f"label-only by job: {dict(sorted(label_only.items()))}")
    print(f"router-only rows: {router_rows} "
          f"({router_share:.1%} of corpus; derived "
          f"{sum(ROUTER_PER_JOB.values())} + near-miss {len(near)})")
    print(f"near-miss examples: {len(near)} "
          f"({NEAR_MISS_SETS} sets x 5 families; by job "
          f"{dict(sorted(near_counts.items()))})")
    print(f"identical-input job conflicts: {len(conflicts)}")
    print(f"intent labels for sidecar: {len(labels)}")
    print(f"{overlap} generic chat lines also appear inside "
          f"judging conversations (disclosed, as corpus 11)")
    print("leak check: conversation rows 0 exact / 0 shared "
          "5-grams; no full judging conversation in training")


if __name__ == "__main__":
    main()
