#!/usr/bin/env python3
"""Generate mergedcommands12.jsonl: contrast pairs for tag steering.

John (2026-12-29): epoch 26 answered a plain first line
("how are you") with a tying reply instead of social, and
cross-talk worsened to 7/12. Checking corpus 11 showed the
social data is present ("chattask how are you" twice, social
answer) and askbrain tags the first plain line chattask
internally -- so the job tag is not steering yet; content
shape is. Doubling social share would mostly duplicate rows
already present. Corpus 12 instead adds CONTRAST pairs: the
same line under two tags with each job's own answer shape,
so the tag is the only cue that can separate them. Same
trick that fixed sametask's inversion (balance the confound
away), applied to job tags. Data only, no code change, one
model naturally learned, tags stay internal training labels
the user never types.

Mix: corpus 11 VERBATIM (50,074) + 3,500 contrast rows:

- Social vs tying, 750 pairs (1,500 rows): one short social
  line; chattask -> social reply, nexttask userturn <same
  line> -> tying sentence naming the subject. Teaches
  chattask=social / nexttask=tying on identical content.
- File line under both tags, 500 pairs (1,000 rows):
  create/delete-file line; filetask -> lone dotted filename
  (its shape), slotstask -> "<name> <ext>" two values (the
  slots shape, never a lone dotted filename passing the
  file guard cleanly).
- Slots line under both tags, 500 pairs (1,000 rows):
  copy/move/send line; slotstask -> "<from> <to>" values,
  filetask -> lone "<from>" token (the file job's one-token
  shape, never a clean multi-value list).

The host normally presents the correct tag; the swapped-tag
rows exist so a mismatched tag fails its own job's shape
instead of cleanly producing the other job's. Contrast dose
is 6.5% of the corpus -- enough to steer, small enough not
to dilute corpus 11's mix. Half the command values are
invented names (copy practice), half ordinary words (the
cross-talk probes use ordinary words); probe lines and
probe names are excluded. Deterministic, seed 20261229.
Leak discipline as corpus 11: corpus-11 rows verbatim keep
their checks; contrast lines assert 0 exact overlap with
judging lines and no shared 5-grams.
Regenerate: python3 examples/gen_mergedcommands12.py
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

SEED = 20261229
SOCIAL_PAIRS = 750
FILE_PAIRS = 500
SLOT_PAIRS = 500

# --- social vs tying -------------------------------------------------
# Each family: (line templates, social replies, tying subject).
# Templates take {w} = a filler word from the family's list.
SOCIAL = [
    (["how is your {w} going", "how has your {w} been",
      "how is the {w} treating you", "hows your {w} so far"],
     ["Going well, thanks for asking. How is yours?",
      "Pretty good so far. How about you?",
      "Not bad at all. How is yours going?"],
     "day", ["morning", "afternoon", "evening", "week", "day"]),
    (["i feel {w} today", "i am feeling {w} right now",
      "feeling {w} this morning", "i have been {w} all day"],
     ["I hear you. Want to talk about it?",
      "Thanks for telling me. What would help?",
      "That matters. I am here to listen."],
     "mood", ["tired", "happy", "calm", "restless", "hopeful",
              "gloomy", "cheerful", "sleepy", "relaxed", "proud"]),
    (["thanks for {w}", "thank you for {w}",
      "appreciate you {w}", "thanks a bunch for {w}"],
     ["Any time. Glad it helped.",
      "You are welcome, happy to help.",
      "Of course. That is what I am here for."],
     "thanks", ["listening", "helping out", "checking in",
                "the kind words", "being patient", "sticking around"]),
    (["did you sleep {w}", "how did you sleep {w}",
      "sleep {w} last night", "were you up {w}"],
     ["Slept fine, thanks. How about you?",
      "Well enough. Did you get some rest?",
      "Pretty well. How was your night?"],
     "sleep", ["well", "okay", "much", "late", "early", "enough"]),
    (["what are you up to {w}", "whats going on {w}",
      "anything fun happening {w}", "what have you been doing {w}"],
     ["Not much, just here with you. What about you?",
      "Keeping it simple today. What are you up to?",
      "A quiet one on my end. How about yours?"],
     "plans", ["today", "tonight", "lately", "this weekend",
               "right now", "these days"]),
    (["i could use some {w}", "a cup of {w} sounds good",
      "time for {w} i think", "maybe some {w} would help"],
     ["That sounds like a good idea.",
      "Go for it, you have earned a break.",
      "Sounds good to me. Enjoy it."],
     "break", ["coffee", "tea", "water", "fresh air", "quiet",
               "sunshine", "rest", "music"]),
    (["the weather feels {w} out", "it is so {w} outside",
      "pretty {w} out there today", "weather turned {w} again"],
     ["Sounds like a day to dress for it.",
      "Hope it treats you well out there.",
      "That kind of day has its own mood."],
     "weather", ["chilly", "warm", "windy", "grey", "bright",
                 "damp", "crisp", "muggy"]),
    (["i had a {w} weekend", "my weekend was {w}",
      "weekend turned out {w}", "that was a {w} couple of days"],
     ["Glad to hear it. What stood out?",
      "Sounds memorable. Tell me more?",
      "Nice. Hope the week keeps that going."],
     "weekend", ["quiet", "busy", "fun", "lazy", "good",
                 "long", "easy", "full"]),
    (["good to see you {w}", "nice running into you {w}",
      "glad you stopped by {w}", "hey there {w}"],
     ["Good to see you too. How have you been?",
      "Always nice to catch up. What is new?",
      "Glad you are here. How is life?"],
     "hello", ["today", "again", "friend", "neighbor",
               "this morning", "tonight"]),
    (["i am looking forward to {w}", "cant wait for {w}",
      "excited about {w} coming up", "counting down to {w}"],
     ["That gives the week something to aim at.",
      "Sounds worth looking forward to.",
      "Hope it turns out even better than hoped."],
     "plans", ["the weekend", "a day off", "dinner out",
               "the trip", "seeing family", "a quiet evening",
               "the game", "some time outside"]),
    (["work was {w} today", "long shift felt {w}",
      "the job kept me {w}", "busy day at work felt {w}"],
     ["Hope you can unwind now.",
      "Sounds like you earned some rest.",
      "Long days take it out of a person."],
     "work", ["busy", "slow", "rough", "steady", "long",
              "quiet", "hectic", "smooth"]),
    (["i miss {w}", "been thinking about {w} lately",
      "wish i could see {w} soon", "thinking of {w} today"],
     ["That says a lot about what matters to you.",
      "Hope you get to connect soon.",
      "Thinking of someone is its own kind of closeness."],
     "family", ["my sister", "my brother", "old friends",
                "my parents", "the cousins", "grandma"]),
]

TYING = [
    "okay, so {s} is the thread here, want to talk it through?",
    "sounds like {s} ties this together, what part first?",
    "got it, {s} is the main thing, what are you stuck on?",
    "that all hangs together as {s}, should we start there?",
    "i hear you, {s} is the heart of it, where do you want to start?",
    "put together, this is about {s}, is that right?",
    "so it all comes back to {s}, right?",
    "makes sense, {s} is the point here, what next?",
]

# --- file vs slots ---------------------------------------------------
SYL = ["zor", "vel", "quin", "tar", "mip", "sol", "bran", "kel",
       "dru", "fen", "gal", "hor", "isk", "jor", "lum", "nor",
       "pel", "rin", "sav", "tul", "var", "wen", "yal", "ost"]
END = ["a", "en", "ick", "ora", "une", "esh", "alt", "imir", "ova"]
REAL_NAMES = ["maria", "kitchen", "garage", "garden", "office",
              "pantry", "attic", "porch", "studio", "market",
              "library", "harbor", "meadow", "workshop", "cellar",
              "balcony", "orchard", "bakery", "depot", "cabin"]
FILE_WORDS = ["garden", "budget", "recipes", "travel", "poems",
              "sketches", "journal", "letters", "photos", "songs",
              "ideas", "workout", "groceries", "holiday", "fishing",
              "camping", "baking", "quilting", "birding", "trains"]
EXTS = ["md", "txt", "json", "csv", "log", "yaml"]
FILE_TEMPLATES = [
    "create a file called {f}", "make a new file named {f}",
    "delete the file named {f}", "remove the file {f}",
    "i want to delete {f}", "start a new document called {f}",
    "please create {f} for me", "save this as {f}",
    "make me a file called {f}", "get rid of the file {f}",
]
SLOT_TEMPLATES = [
    "copy the {o} from {a} to {b}",
    "move the {o} from {a} to {b}",
    "send the {o} from {a} to {b}",
    "can you copy the {o} from {a} to {b}",
    "please move the {o} from {a} to {b}",
    "forward the {o} from {a} to {b}",
    "transfer the {o} from {a} to {b}",
    "shift the {o} from {a} to {b}",
]
OBJECTS = ["photo", "song", "letter", "package", "box", "folder",
           "notebook", "parcel", "bundle", "crate", "basket",
           "envelope", "album", "toolkit", "blanket", "lantern"]

# Merge-probe lines/names: never train on the probe itself.
PROBE_WORDS = {"cooking", "health", "draft", "notes", "report",
               "shopping", "adam", "winter", "downloads", "music",
               "camera", "backup", "anna", "marcus", "inbox",
               "archive", "phone", "laptop", "zqxwvut", "plorvane",
               "quibnax", "trellune", "vexoril", "snarpwick"}


def invented(rng):
    return rng.choice(SYL) + rng.choice(SYL) + rng.choice(END)


def main():
    rng = random.Random(SEED)
    base = [json.loads(l) for l in
            open(os.path.join(HERE, "mergedcommands11.jsonl"))]

    bad = gen2.forbidden_lines()
    holdout = json.load(
        open(os.path.join(HERE, "pointtask-holdout.json")))["fresh"]
    bad |= {l.strip().lower() for h in holdout for l in h["lines"]}
    bad -= set(gen3.CORRECTIONS)
    guard = gen3.LeakGuard(bad)

    def clean(line):
        if line in bad:
            return False
        if set(line.split()) & PROBE_WORDS:
            return False
        return not (gen3.ngrams(line.split()) & guard.grams)

    contrast = []
    seen = set()

    # Social vs tying: identical line, tag is the only cue.
    prefixes = ["", "hey, ", "hi, ", "so, ", "well, ", "oh, "]
    made = 0
    while made < SOCIAL_PAIRS:
        templates, replies, subject, words = rng.choice(SOCIAL)
        line = (rng.choice(prefixes)
                + rng.choice(templates).format(w=rng.choice(words)))
        if line in seen or not clean(line):
            continue
        seen.add(line)
        contrast.append({"input": "chattask " + line,
                         "output": rng.choice(replies)})
        contrast.append({
            "input": "nexttask userturn " + line,
            "output": rng.choice(TYING).format(s=subject)})
        made += 1

    # File line under both tags.
    made = 0
    while made < FILE_PAIRS:
        name = (rng.choice(FILE_WORDS) if rng.random() < 0.5
                else invented(rng))
        ext = rng.choice(EXTS)
        fname = f"{name}.{ext}"
        line = rng.choice(FILE_TEMPLATES).format(f=fname)
        if line in seen or not clean(line):
            continue
        seen.add(line)
        contrast.append({"input": "filetask " + line,
                         "output": fname})
        contrast.append({"input": "slotstask " + line,
                         "output": f"{name} {ext}"})
        made += 1

    # Slots line under both tags.
    made = 0
    while made < SLOT_PAIRS:
        if rng.random() < 0.5:
            a, b = rng.sample(REAL_NAMES, 2)
        else:
            a, b = invented(rng), invented(rng)
            if a == b:
                continue
        line = rng.choice(SLOT_TEMPLATES).format(
            o=rng.choice(OBJECTS), a=a, b=b)
        if line in seen or not clean(line):
            continue
        seen.add(line)
        contrast.append({"input": "slotstask " + line,
                         "output": f"{a} {b}"})
        contrast.append({"input": "filetask " + line,
                         "output": a})
        made += 1

    rows = base + contrast
    rng.shuffle(rows)
    with open(os.path.join(HERE, "mergedcommands12.jsonl"),
              "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Verify corpus 11 is verbatim inside corpus 12.
    base_keys = collections.Counter(
        json.dumps(r, sort_keys=True) for r in base)
    row_keys = collections.Counter(
        json.dumps(r, sort_keys=True) for r in rows)
    for k, n in base_keys.items():
        assert row_keys[k] >= n, "corpus 11 row missing"
    # Contrast pairs really are same-line/different-tag.
    by_line = collections.defaultdict(set)
    for r in contrast:
        tag, body = r["input"].split(" ", 1)
        by_line[body.removeprefix("userturn ")].add(tag)
    assert all(len(v) == 2 for v in by_line.values())
    assert len(by_line) == SOCIAL_PAIRS + FILE_PAIRS + SLOT_PAIRS

    shapes = collections.Counter(r["input"].split()[0] for r in rows)
    cshapes = collections.Counter(
        r["input"].split()[0] for r in contrast)
    print(f"total rows: {len(rows)} "
          f"(corpus 11 verbatim {len(base)} + contrast {len(contrast)})")
    print(f"contrast pairs: social/next {SOCIAL_PAIRS}, "
          f"file-line {FILE_PAIRS}, slots-line {SLOT_PAIRS}")
    print(f"contrast by tag: {dict(sorted(cshapes.items()))}")
    print(f"by job tag: {dict(sorted(shapes.items()))}")
    print("leak check: contrast lines 0 exact / 0 shared 5-grams "
          "vs judging sets; probe lines/names excluded")


if __name__ == "__main__":
    main()
