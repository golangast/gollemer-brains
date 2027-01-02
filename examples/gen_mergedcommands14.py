#!/usr/bin/env python3
"""Generate mergedcommands14.jsonl: corpus 13 + contrast
rows aimed at the file/slots -> pointtask confusion.

Epoch 9 judge (2027-01-01): chat 3/6 and next 30/30
recovered under first-token weighting, but filetask still
chose pointtask 12/12 and slotstask 7/10. The judge's file
and slots lines use ORDINARY words (a file named after an
everyday noun, copy between everyday places); much of
corpus 13's file/slots training uses invented names, while
ordinary nouns dominate pointtask sessions. A model can
learn the shortcut "ordinary words -> pointtask" instead
of the real cue: one plain command line is file/slots,
"topic" + packed session is point.

Corpus 14 = corpus 13's 54,644 rows verbatim, plus
contrast sets where the SAME ordinary vocabulary appears
under both jobs, so vocabulary cannot decide and only the
shape can:

- file-vs-point sets: one plain file line naming an
  ordinary/invented stem ("delete the file called
  garden.md" -> filetask garden.md) paired with a
  topic-packed session about that same stem as a subject
  (-> pointtask topic garden want <w> tone <t>).
- slots-vs-point sets: one plain copy/move/send line
  between ordinary places/names (-> slotstask a b) paired
  with a topic-packed session mentioning those same
  places around an object (-> pointtask topic <object>
  want <w> tone <t>).
- Each set also carries the packed session WITHOUT the
  topic word -> nexttask tying sentence, so the three
  shapes (plain line / topic session / plain session)
  contrast on shared vocabulary.

Full rows only, no router-only duplicates: corpus 13's
router share is already 7.2% and first-token weighting
emphasizes the job word; more job-word-only replies would
teach empty answers. Nothing here hardcodes a meaning:
these are training examples with answers, learned from
like every other row; no rule fires at run time.

Probe/holdout discipline as corpus 13: probe words and
names excluded entirely, session lines checked against
judging lines (exact + shared 5-grams), identical-input
job conflicts asserted zero across the whole corpus.
Deterministic, seed 20270101. Corpus 13 rows keep their
order; contrast rows are appended shuffled, so the diff
against corpus 13 is exactly the addition.
Regenerate: python3 examples/gen_mergedcommands14.py
"""
import collections
import importlib.util
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def load_gen(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen13 = load_gen("gen_mergedcommands13")
gen8, gen3, gen2 = gen13.gen8, gen13.gen3, gen13.gen2

SEED = 20270101
SETS_PER_FAMILY = 500
PROBE_WORDS = gen13.PROBE_WORDS

# Ordinary stems/places/objects. Probe words deliberately
# absent (asserted below): the judge's exact vocabulary is
# never trained on, only the same KIND of vocabulary.
STEMS = [
    "garden", "kitchen", "garage", "office", "pantry",
    "attic", "porch", "studio", "market", "library",
    "harbor", "meadow", "workshop", "cellar", "balcony",
    "orchard", "bakery", "depot", "cabin", "fishing",
    "lesson", "puzzle", "journal", "songs", "ideas",
    "travel", "budget", "recipes", "letters", "photos",
    "winter", "summer", "harvest", "garden", "bicycle",
    "guitar", "violin", "pottery", "knitting", "sailing",
    "astronomy", "biology", "chess", "origami", "painting",
    "cinema", "vineyard", "beekeeping", "roofing", "plumbing",
]
# (winter is a probe word; removed by the assert-filter
# below rather than trusted to this list.)
PLACES = [
    "maria", "kitchen", "garage", "garden", "office",
    "pantry", "attic", "porch", "studio", "market",
    "library", "harbor", "meadow", "workshop", "cellar",
    "balcony", "orchard", "bakery", "depot", "cabin",
    "lena", "tom", "emma", "owen", "wade", "family",
    "trips", "birthdays", "village", "station", "school",
    "clinic", "theater", "museum", "harbor", "island",
]
OBJECTS = [
    "letter", "photo", "song", "package", "notebook",
    "album", "folder", "blanket", "lantern", "basket",
    "envelope", "toolkit", "parcel", "bundle", "crate",
    "journal", "sketchbook", "recording", "manuscript",
    "collection",
]
FILE_LINES = [
    "delete the file called {s}.{e}",
    "delete the file named {s}.{e}",
    "make me a new file named {s}.{e}",
    "make a new file called {s}.{e}",
    "create a file called {s}.{e}",
    "create a file named {s}.{e}",
    "i want to delete {s}.{e}",
    "remove the file {s}.{e}",
    "remove the file called {s}.{e}",
    "i need a file named {s}.{e}",
    "could you delete the file {s}.{e}",
    "please make a file named {s}.{e}",
]
SLOTS_LINES = [
    "can you copy the {o} from {a} to {b}",
    "copy the {o} from {a} to {b}",
    "move the {o} from {a} to {b}",
    "send the {o} from {a} to {b}",
    "please copy the {o} from {a} over to {b}",
    "could you move the {o} from {a} to {b}",
    "haul the {o} from {a} over to {b}",
    "carry the {o} from {a} to {b}",
]
SUBJECT_LINES = [
    "i keep reading about {s} lately",
    "how does {s} work exactly",
    "what should a beginner know about {s}",
    "where does someone start with {s}",
    "is {s} expensive to get into",
    "what gear do i need for {s}",
    "why does {s} matter so much",
    "how much time does {s} take each week",
    "what mistakes do beginners make with {s}",
    "i was reading about {s} yesterday",
]
PLACE_LINES = [
    "the {o} is still over at {a}",
    "i keep meaning to bring the {o} to {b}",
    "we talked about the {o} at {a} last week",
    "does {b} have room for the {o}",
    "the {o} belongs with the rest at {b}",
    "i left the {o} near {a} again",
    "everyone keeps asking about the {o}",
    "the {o} has been at {a} for ages",
]
# Request lines with their want labels, so contrast point
# rows do not all teach want-none (none is already 24% of
# full point rows; 1,000 more would make it 37% and drag
# the weak want slot). About 3/4 of sets carry one.
WANT_LINES = [
    ("order a pizza for dinner please", "order_food"),
    ("can you order sushi for tonight", "order_food"),
    ("book a hotel for the weekend", "book_travel"),
    ("find me a flight to denver", "book_travel"),
    ("play some jazz in the kitchen", "play_music"),
    ("put on that playlist i like", "play_music"),
    ("remind me to call the dentist tomorrow", "set_reminder"),
    ("set a reminder for the meeting", "set_reminder"),
    ("add milk and eggs to the grocery list", "grocery_list"),
    ("we need bread and cheese from the store", "grocery_list"),
    ("text maria that i am running late", "send_message"),
    ("message tom about the schedule", "send_message"),
    ("set a timer for twenty minutes", "set_timer"),
    ("start a timer for the oven", "set_timer"),
    ("book a table for four at six", "reserve_table"),
    ("reserve a table for two tonight", "reserve_table"),
    ("show me what is here", "ask_files_here"),
    ("what files are in this folder", "list_files"),
    ("back up my photos tonight", "backup_photos"),
    ("empty the trash please", "empty_trash"),
]
TONE_LINES = [
    ("thanks for listening", "thanks"),
    ("thank you for that", "thanks"),
    ("thanks for sticking around", "thanks"),
    ("sorry about the detour", "apology"),
    ("my bad for the detour", "apology"),
    ("sorry, that was my fault", "apology"),
    ("i feel hopeful today", "feelings"),
    ("feeling restless this morning", "feelings"),
]
TYING = [
    "okay, so {s} is the thread here, want to talk it through?",
    "sounds like {s} ties this together, what part first?",
    "got it, {s} is the main thing, what are you stuck on?",
    "i hear you, {s} is the heart of it, where do you want to start?",
]


def main():
    rng = random.Random(SEED)
    stems = sorted({s for s in STEMS if s not in PROBE_WORDS})
    places = sorted({p for p in PLACES if p not in PROBE_WORDS})
    assert not (set(stems) | set(places)) & PROBE_WORDS

    base_path = os.path.join(HERE, "mergedcommands13.jsonl")
    rows = [json.loads(l) for l in open(base_path)]
    assert len(rows) == 54644, len(rows)

    # Leak guard, same sets as corpus 13.
    bad = gen2.forbidden_lines()
    holdout = json.load(
        open(os.path.join(HERE, "pointtask-holdout.json")))["fresh"]
    bad |= {l.strip().lower() for h in holdout
            for l in h["lines"]}
    bad -= set(gen3.CORRECTIONS)
    guard = gen3.LeakGuard(bad)

    def clean(inp):
        if set(re.split(r"[^a-z0-9]+", inp.lower())) & PROBE_WORDS:
            return False
        for line in gen13.packed_lines(inp) or [inp.lower()]:
            if line in bad:
                return False
            if gen3.ngrams(line.split()) & guard.grams:
                return False
        return True

    existing_inputs = {r["input"] for r in rows}
    added, seen = [], set()

    def add_set(triples):
        inputs = [t[0] for t in triples]
        if len(set(inputs)) != len(inputs):
            return False
        if any(i in seen or i in existing_inputs
               or not clean(i) for i in inputs):
            return False
        seen.update(inputs)
        for inp, job, answer in triples:
            added.append({"input": inp,
                          "output": job + " " + answer})
        return True

    def stem():
        # Mostly ordinary stems (the shortcut being broken),
        # some invented so copy-the-name still generalizes.
        if rng.random() < 0.75:
            return rng.choice(stems)
        return gen13.invented(rng)

    def session(lines):
        rng.shuffle(lines)
        return " ".join("userturn " + l for l in lines)

    def with_want(lines):
        """Session lines plus, 3/4 of the time, a request
        line, and often a tone line, so contrast point
        rows do not all teach want-none/tone-none (tone
        none is already 42% of corpus 13 point rows).
        Returns (lines, want, tone)."""
        want, tone = "none", "none"
        if rng.random() < 0.75:
            line, want = rng.choice(WANT_LINES)
            lines = lines + [line]
        if rng.random() < 0.5:
            line, tone = rng.choice(TONE_LINES)
            lines = lines + [line]
        return lines, want, tone

    def file_set():
        s = stem()
        ext = rng.choice(["md", "txt", "json", "csv", "log"])
        line = rng.choice(FILE_LINES).format(s=s, e=ext)
        subj = s
        lines, want, tone = with_want(
            [l.format(s=subj)
             for l in rng.sample(SUBJECT_LINES, 3)])
        packed = session(lines)
        return [(line, "filetask", f"{s}.{ext}"),
                ("topic " + packed, "pointtask",
                 f"topic {subj} want {want} tone {tone}"),
                (packed, "nexttask",
                 rng.choice(TYING).format(s=subj))]

    def slots_set():
        a, b = rng.sample(places, 2)
        obj = rng.choice(OBJECTS)
        line = rng.choice(SLOTS_LINES).format(o=obj, a=a, b=b)
        lines, want, tone = with_want(
            [l.format(o=obj, a=a, b=b)
             for l in rng.sample(PLACE_LINES, 3)])
        packed = session(lines)
        return [(line, "slotstask", f"{a} {b}"),
                ("topic " + packed, "pointtask",
                 f"topic {obj} want {want} tone {tone}"),
                (packed, "nexttask",
                 rng.choice(TYING).format(s=obj))]

    for fn in (file_set, slots_set):
        made, attempts = 0, 0
        while made < SETS_PER_FAMILY:
            attempts += 1
            if attempts > 200000:
                raise RuntimeError("contrast family starved")
            if add_set(fn()):
                made += 1

    rng.shuffle(added)
    all_rows = rows + added

    # Whole-corpus asserts: no tagged input, job word first,
    # no identical input mapping to two jobs.
    by_input = collections.defaultdict(set)
    for r in all_rows:
        assert r["input"].split()[0] not in gen13.JOBS, \
            r["input"][:80]
        if r.get("output"):
            by_input[r["input"]].add(r["output"].split()[0])
    conflicts = {k: v for k, v in by_input.items()
                 if len(v) > 1}
    assert not conflicts, list(conflicts)[:5]

    counts = collections.Counter(
        r["output"].split()[0] for r in all_rows
        if r.get("output"))
    added_counts = collections.Counter(
        r["output"].split()[0] for r in added)

    # Want-label audit over full point rows, printed for
    # the record. Contrast sessions carry a request line
    # 3/4 of the time so want-none share stays near corpus
    # 13's 24% instead of jumping to 37%.
    want = collections.Counter()
    for r in all_rows:
        m = re.match(r"pointtask topic .+? want (\S+) tone \S+$",
                     r.get("output", ""))
        if m:
            want[m.group(1)] += 1

    with open(os.path.join(HERE, "mergedcommands14.jsonl"),
              "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    print(f"total rows: {len(all_rows)} (corpus 13 verbatim "
          f"{len(rows)} + contrast {len(added)})")
    print(f"contrast by job: {dict(sorted(added_counts.items()))}")
    print(f"by output job word: {dict(sorted(counts.items()))}")
    print(f"identical-input job conflicts: {len(conflicts)}")
    print("leak check: contrast inputs carry no probe words, "
          "no judging line, no shared 5-gram")
    print(f"want audit: {sum(want.values())} full point rows, "
          f"{len(want)} wants, top {want.most_common(5)}, "
          f"rarest {want.most_common()[-3:]}")


if __name__ == "__main__":
    main()
