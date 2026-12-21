#!/usr/bin/env python3
"""Generate mergedcommands5.jsonl: build-the-label pointtask.

John's direction (2026-12-21): one model, no hardcoding, no
declared meanings handed in as input, naturally learned.
Novel topics scored 0/30 in every run because the topic slot
was a memorized label (explain_beekeeping was never a
training answer, so it could never be said). Corpus 5 makes
the topic slot copied subject words from the conversation
(`topic slice`, `topic http server`, `topic volcanoes`);
want and tone stay closed-set labels.

Composition (42,208 rows, same size as corpus 4):
- 28,208 merged file/slots rows verbatim (byte-identical
  prefix of mergedcommands4.jsonl).
- 10,000 transformed corpus-4 pointtask rows: same input,
  output topic label replaced by its canonical subject
  words, kept only when those words actually occur in the
  conversation (singular/plural), so the answer is copyable
  from the input rather than memorized. Stratified by topic.
- 4,000 invented-subject rows: subjects that are in neither
  the known label set nor the novel judging set
  (beekeeping/telescope/sailing/pottery/chess/birdwatching/
  knitting/engine/houseplants/astronomy and their obvious
  aliases are excluded), so the copy skill itself -- find
  the subject words, say them back -- is what training
  teaches. Lines mix subject words, related words, an
  occasional challenger subject, want and tone lines.

Leak discipline identical to corpus 3/4: every invented
line rejected on exact match, shared 5-word run, or
word-set Jaccard >= 0.7 against all judging/probe/fence/
fresh+novel holdout lines; transformed rows inherit corpus
4's already-verified lines. Final shipped corpus verified
0 exact, 0 shared 5-grams. Deterministic, seed 20261221.
Regenerate: python3 examples/gen_mergedcommands5.py
"""
import collections
import importlib.util
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "gen3", os.path.join(HERE, "gen_mergedcommands3.py"))
gen3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen3)
gen2 = gen3.gen2

SEED = 20261221
TAG, SEP = gen2.TAG, gen2.SEP
N_TRANSFORMED, N_INVENTED = 10000, 4000

# Canonical subject words per known topic label: the words
# the model is trained to say. This table lives only in the
# generator (training targets) and mirrored as judging
# aliases in pointtask_buildlabel_test.go; nothing at run
# time reads it. Broad labels map to the copyable word that
# actually occurs in their conversations.
CANONICAL = {
    "explain_file_io": "file",
    "find_file_location": "files",
    "ask_files_here": "folder",
    "media_talk": "movies",
    "hobby_talk": "hobbies",
    "food_talk": "food",
    "math_help": "math",
    "read_code": "code",
    "convert_units": "convert",
    "summarize_text": "summaries",
    "translate_text": "translate",
    "define_word": "word",
    "spell_word": "spell",
    "search_web": "search",
    "find_recipe": "recipe",
    "find_place": "place",
    "find_directions": "directions",
    "pet_talk": "dog",
    "weather_talk": "weather",
    "work_talk": "work",
}


def canonical(label):
    if label in CANONICAL:
        return CANONICAL[label]
    base = label
    for p in ("explain_", "find_", "ask_"):
        if base.startswith(p):
            base = base[len(p):]
    base = base.removesuffix("_talk").removesuffix("_help")
    return base.replace("_", " ")


def present(words, text):
    toks = set(re.findall(r"[a-z0-9]+", text.lower()))
    for w in words.split():
        if w in toks or w + "s" in toks or \
                (w.endswith("s") and w[:-1] in toks):
            continue
        return False
    return True


# Invented training subjects: (subject, related, related).
# Disjoint from the novel judging subjects and their aliases
# (asserted in main) and from the known topic labels.
INVENTED = [
    ("volcanoes", "lava", "eruptions"),
    ("glaciers", "ice sheets", "meltwater"),
    ("earthquakes", "fault lines", "tremors"),
    ("tides", "shoreline", "high water"),
    ("eclipses", "shadow", "corona"),
    ("fossils", "sediment", "ancient bones"),
    ("coral reefs", "polyps", "lagoon"),
    ("rainforests", "canopy", "orchids"),
    ("deserts", "dunes", "cactus"),
    ("wetlands", "marsh", "reeds"),
    ("waterfalls", "gorge", "rapids"),
    ("caves", "stalactites", "caverns"),
    ("mountains", "altitude", "summit"),
    ("rivers", "tributaries", "delta"),
    ("oceans", "currents", "waves"),
    ("forests", "pines", "undergrowth"),
    ("meadows", "wildflowers", "grasses"),
    ("orchards", "apple trees", "pruning"),
    ("vineyards", "grapes", "barrels"),
    ("bakeries", "sourdough", "ovens"),
    ("coffee", "espresso", "beans"),
    ("tea", "leaves", "steeping"),
    ("chocolate", "cacao", "truffles"),
    ("cheese", "curds", "aging"),
    ("pickling", "brine", "jars"),
    ("fermenting", "kombucha", "cultures"),
    ("grilling", "charcoal", "marinade"),
    ("pasta", "noodles", "sauce"),
    ("sushi", "rice", "seaweed"),
    ("barbecue", "smokers", "ribs"),
    ("camping", "tents", "campfire"),
    ("hiking", "trails", "boots"),
    ("fishing", "lures", "tackle"),
    ("kayaking", "paddles", "whitewater"),
    ("canoeing", "portage", "lakes"),
    ("climbing", "ropes", "belay"),
    ("cycling", "gears", "pedals"),
    ("running", "marathons", "pacing"),
    ("swimming", "laps", "strokes"),
    ("yoga", "poses", "breathing"),
    ("meditation", "mindfulness", "stillness"),
    ("weightlifting", "barbells", "squats"),
    ("boxing", "gloves", "rounds"),
    ("fencing", "foils", "parry"),
    ("archery", "arrows", "targets"),
    ("golf", "fairways", "putts"),
    ("tennis", "rackets", "serves"),
    ("soccer", "strikers", "goalkeepers"),
    ("basketball", "hoops", "dribbling"),
    ("baseball", "innings", "pitchers"),
    ("hockey", "skates", "puck"),
    ("skiing", "slopes", "lifts"),
    ("snowboarding", "bindings", "powder"),
    ("surfing", "breakers", "boards"),
    ("skateboarding", "ramps", "tricks"),
    ("photography", "lenses", "aperture"),
    ("painting", "brushes", "canvas"),
    ("drawing", "sketches", "pencils"),
    ("sculpture", "marble", "chisels"),
    ("printmaking", "ink", "presses"),
    ("calligraphy", "nibs", "lettering"),
    ("sewing", "needles", "fabric"),
    ("quilting", "patches", "batting"),
    ("embroidery", "stitches", "hoops"),
    ("woodworking", "joinery", "lumber"),
    ("carpentry", "joints", "framing"),
    ("blacksmithing", "forge", "anvils"),
    ("glassblowing", "furnace", "molten glass"),
    ("jewelry", "gemstones", "settings"),
    ("leatherwork", "saddles", "stitching"),
    ("bookbinding", "covers", "spines"),
    ("origami", "folds", "paper cranes"),
    ("piano", "keys", "scales"),
    ("guitar", "chords", "frets"),
    ("violin", "strings", "bows"),
    ("drums", "rhythm", "sticks"),
    ("trumpet", "valves", "brass"),
    ("flute", "embouchure", "breath control"),
    ("singing", "harmonies", "chorus"),
    ("dancing", "choreography", "footwork"),
    ("theater", "stages", "actors"),
    ("cinema", "directors", "scenes"),
    ("poetry", "verses", "rhyme"),
    ("novels", "chapters", "characters"),
    ("history", "archives", "empires"),
    ("geography", "maps", "borders"),
    ("economics", "markets", "inflation"),
    ("psychology", "habits", "memory"),
    ("biology", "cells", "evolution"),
    ("chemistry", "molecules", "reactions"),
    ("physics", "gravity", "momentum"),
    ("geology", "rocks", "minerals"),
    ("ecology", "habitats", "species"),
    ("climate", "emissions", "warming"),
    ("robotics", "sensors", "actuators"),
    ("electronics", "circuits", "voltage"),
    ("plumbing", "pipes", "valves"),
    ("roofing", "shingles", "gutters"),
    ("gardening", "soil", "seedlings"),
    ("composting", "scraps", "worms"),
]

NOVEL_JUDGING = {
    "beekeeping", "bees", "bee", "hive", "honey",
    "telescope", "sailing", "sailboat", "sails", "tacking",
    "pottery", "clay", "kiln", "chess", "birdwatching",
    "birds", "knitting", "yarn", "engine", "houseplants",
    "plants", "astronomy", "stars",
}

SUBJECT_TEMPLATES = [
    "how does {s} work",
    "what should a beginner know about {s}",
    "i keep reading about {s} lately",
    "why do people get into {s}",
    "what is the hardest part of {s}",
    "how did you learn {s}",
    "tell me something surprising about {s}",
    "where does someone start with {s}",
    "what mistakes do beginners make in {s}",
    "how much time does {s} take each week",
    "is {s} expensive to get into",
    "what gear do i need for {s}",
]
RELATED_TEMPLATES = [
    "how does {r} fit into all this",
    "i was reading about {r} yesterday",
    "what role does {r} play here",
    "why does {r} matter so much",
    "my notes on {r} are a mess",
    "can you explain {r} in plain words",
]
FOLLOWUPS = [
    "where does that leave me",
    "how do i practice that today",
    "what should i watch out for",
    "does that apply everywhere",
    "still fuzzy on that honestly",
    "step by step if you can",
]
WANT_LINES = {
    "backup_photos": ["can you back up all my photos",
                      "please save copies of my pictures"],
    "set_timer": ["set a timer for twenty minutes",
                  "start a timer for ten minutes please"],
    "set_reminder": ["remind me to clean the downloads",
                     "set a reminder for tomorrow morning"],
    "play_music": ["please play some jazz",
                   "put on some piano music"],
    "create_file": ["make a new file called notes.md",
                    "create a file named ideas.txt"],
    "list_files": ["show me the files in this folder",
                   "list what is in my documents"],
    "order_food": ["can we order curry tonight",
                   "order a pizza for dinner please"],
    "grocery_list": ["add coffee to the grocery list",
                     "write eggs on the shopping list"],
    "book_travel": ["book a hotel for the weekend",
                    "find flights for next month"],
    "send_message": ["send a message to anna please",
                     "text marcus that i am running late"],
}
TONE_LINES = {
    "thanks": ["many thanks", "thank you for that",
               "grateful for the clear answer"],
    "feelings": ["i feel jittery about tomorrow",
                 "my mood is mellow this evening",
                 "feeling stuck in my head a little"],
    "apology": ["sorry, my mistake", "my bad for the detour",
                "i did not mean that"],
    "compliment": ["you are very helpful",
                   "sharp catch, well done",
                   "i am impressed"],
}
TONE_WEIGHTS = [("none", 0.37), ("feelings", 0.205),
                ("thanks", 0.203), ("compliment", 0.113),
                ("apology", 0.109)]


def invented_conv(rng, guard):
    subj, r1, r2 = rng.choice(INVENTED)
    lines = []
    n_subj = rng.choice([1, 2, 2, 3])
    for _ in range(n_subj):
        lines.append(rng.choice(SUBJECT_TEMPLATES).format(s=subj))
    for r in rng.sample([r1, r2], rng.choice([0, 1, 1, 2])):
        lines.insert(rng.randrange(len(lines) + 1),
                     rng.choice(RELATED_TEMPLATES).format(r=r))
    if rng.random() < 0.3:  # challenger subject, one line
        other = rng.choice(INVENTED)[0]
        if other != subj:
            lines.insert(
                rng.randrange(len(lines)),
                rng.choice(SUBJECT_TEMPLATES).format(s=other))
    if rng.random() < 0.35:
        lines.append(rng.choice(FOLLOWUPS))
    # Primary all-three levers (John, 2026-12-21): want was
    # the weakest slot at true-third epoch 10 (32/120 fresh),
    # so invented rows carry want-change duels (first want
    # superseded by a confusable second want, second wins)
    # and tone arcs (early tone superseded by a later tone).
    want = "none"
    if rng.random() < 0.69:
        want = rng.choice(sorted(WANT_LINES))
        if rng.random() < 0.25:  # want duel, second wins
            first = rng.choice(
                [w for w in sorted(WANT_LINES) if w != want])
            pos = rng.randrange(len(lines) + 1)
            lines.insert(pos, rng.choice(WANT_LINES[first]))
            lines.insert(pos + 1, rng.choice(WANT_LINES[want]))
        else:
            lines.insert(rng.randrange(len(lines) + 1),
                         rng.choice(WANT_LINES[want]))
    tone, acc = "none", 0.0
    roll = rng.random()
    for name, p in TONE_WEIGHTS:
        acc += p
        if roll < acc:
            tone = name
            break
    if tone != "none":
        if rng.random() < 0.2:  # tone arc, later tone wins
            early = rng.choice(
                [t for t in TONE_LINES if t != tone])
            pos = rng.randrange(len(lines) + 1)
            lines.insert(pos, rng.choice(TONE_LINES[early]))
            lines.insert(pos + 1, rng.choice(TONE_LINES[tone]))
        else:
            lines.insert(rng.randrange(len(lines) + 1),
                         rng.choice(TONE_LINES[tone]))
    if any(not guard.clean(l) for l in lines):
        return None
    return lines, subj, want, tone


def main():
    rng = random.Random(SEED)
    # Novel judging subjects/aliases never train.
    for subj, r1, r2 in INVENTED:
        for w in (subj + " " + r1 + " " + r2).split():
            assert w not in NOVEL_JUDGING, (subj, w)

    bad = gen2.forbidden_lines()
    holdout = json.load(
        open("examples/pointtask-holdout.json"))["fresh"]
    bad |= {l.strip().lower() for h in holdout
            for l in h["lines"]}
    bad -= set(gen3.CORRECTIONS)
    guard = gen3.LeakGuard(bad)

    raw = open("examples/mergedcommands4.jsonl").read()
    lines_all = raw.splitlines(keepends=True)
    command = [l for l in lines_all
               if not json.loads(l)["input"].startswith(TAG + " ")]
    point4 = [json.loads(l) for l in lines_all
              if json.loads(l)["input"].startswith(TAG + " ")]
    assert len(command) == 28208, len(command)
    assert len(point4) == 14000, len(point4)

    # Transformed rows: canonical subject words present.
    pool = collections.defaultdict(list)
    for r in point4:
        f = r["output"].split()
        label, want, tone = f[1], f[3], f[5]
        words = canonical(label)
        if present(words, r["input"][len(TAG) + 1:]):
            pool[label].append({
                "input": r["input"],
                "output": f"topic {words} want {want} tone {tone}",
                "_label": label,
            })
    topics = sorted(pool)
    quota = {t: N_TRANSFORMED // len(topics) for t in topics}
    for t in topics[:N_TRANSFORMED % len(topics)]:
        quota[t] += 1
    transformed, shortfall, taken = [], 0, set()
    for t in topics:
        rows = pool[t][:]
        rng.shuffle(rows)
        take = rows[:quota[t]]
        shortfall += quota[t] - len(take)
        transformed.extend(take)
        taken.update(id(r) for r in take)
    if shortfall:  # fill from topics with surplus
        rest = [r for t in topics for r in pool[t]
                if id(r) not in taken]
        rng.shuffle(rest)
        transformed.extend(rest[:shortfall])
    assert len(transformed) == N_TRANSFORMED, len(transformed)

    invented, seen = [], set()
    guard_n = 0
    while len(invented) < N_INVENTED:
        guard_n += 1
        if guard_n > N_INVENTED * 60:
            raise SystemExit("cannot fill invented rows")
        got = invented_conv(rng, guard)
        if not got:
            continue
        lines, subj, want, tone = got
        key = tuple(lines)
        if key in seen:
            continue
        seen.add(key)
        invented.append({
            "input": TAG + " " + f" {SEP} ".join(lines),
            "output": f"topic {subj} want {want} tone {tone}",
            "_label": "invented:" + subj,
        })

    point_rows = transformed + invented
    rng.shuffle(point_rows)
    labels = [r.pop("_label") for r in point_rows]

    with open("examples/mergedcommands5.jsonl", "w") as f:
        f.writelines(command)
        for r in point_rows:
            f.write(json.dumps(r) + "\n")

    # Final leak verification over shipped pointtask lines.
    train_lines = set()
    for r in point_rows:
        body = r["input"][len(TAG) + 1:]
        train_lines.update(s.strip() for s in body.split(SEP))
    exact = train_lines & bad
    gram_bad = [l for l in train_lines
                if gen3.ngrams(l.split()) & guard.grams]
    assert not exact, f"judging lines in training: {exact}"
    assert not gram_bad, f"5-gram leak: {gram_bad[:5]}"

    tc = collections.Counter(labels)
    known = {t: c for t, c in tc.items()
             if not t.startswith("invented:")}
    inv = {t: c for t, c in tc.items()
           if t.startswith("invented:")}
    wc = collections.Counter(
        r["output"].split(" want ")[1].split()[0]
        for r in point_rows)
    toc = collections.Counter(
        r["output"].rsplit(" tone ", 1)[1] for r in point_rows)
    copyable = sum(
        1 for r in point_rows
        if present(r["output"].split(" want ")[0][6:],
                   r["input"][len(TAG) + 1:]))
    print(f"command rows verbatim: {len(command)}")
    print(f"point rows: {len(point_rows)} "
          f"(transformed {len(transformed)}, "
          f"invented {len(invented)})")
    print(f"known topics {len(known)} min {min(known.values())} "
          f"max {max(known.values())}; invented subjects "
          f"{len(inv)} min {min(inv.values())} "
          f"max {max(inv.values())}")
    print(f"topic words present in input: {copyable}/"
          f"{len(point_rows)}")
    print(f"want-none {wc['none']} "
          f"({wc['none']/len(point_rows):.1%})")
    print(f"tone {dict(toc)}")
    print(f"unique lines {len(train_lines)} "
          f"leak rejects {dict(guard.rejected)}")
    print("leak check: 0 exact, 0 shared 5-grams vs all "
          "judging/probe/fence/fresh+novel lines")


if __name__ == "__main__":
    main()
