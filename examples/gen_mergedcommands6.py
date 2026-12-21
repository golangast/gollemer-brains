#!/usr/bin/env python3
"""Generate mergedcommands6.jsonl: abstract point learning.

John's direction (2026-12-21): one model, no hardcoding, no
declared meanings handed in as input, naturally learned; the
point is to naturally guess a subject never seen -- idea
right even if not exact, 0/30 novel is the failure. He
approved corpus 5 (copied subject words, BUILDLABEL.md),
asked for other abstract ways to learn the point of a
conversation, and said "Do all three":

1. gisttask -- say the point in one plain sentence ("he is
   asking about volcanoes and wants a timer set and sounds
   grateful").
2. nexttask -- predict the conversation's next line, so
   tracking the point is a side effect of the training.
3. sametask -- two conversations, answer "same point" or
   "different point". This is the seq2seq-shaped proxy for
   same-point-different-words / meaning-as-distance: the
   current engine trains input->output text only, there is
   no contrastive loss and no exposed conversation vector,
   so true distance learning needs engine work (designed in
   ABSTRACTPOINT.md, not built here). The proxy teaches the
   judgment; it does not by itself create a reusable
   distance the rest of the program can read.

Plus the corpus-5 copied-topic shape (pointtask) kept, so
primary stays comparable. Composition (42,208 rows, same
size as corpus 4/5):
- 28,208 merged file/slots rows verbatim (byte-identical
  prefix of mergedcommands5.jsonl).
- 14,000 conversation rows derived from corpus 5's pointtask
  conversations (same inputs, already leak-verified):
  4,000 copied-topic (pointtask, unchanged), 4,000 gist
  sentences, 3,000 next-line, 3,000 same/different pairs
  (half same subject, half different; half the different
  pairs are hard: same want and tone, different subject).
  Invented subjects from corpus 5 appear in every shape, so
  each skill is learned on subjects with no memorized label;
  novel judging subjects/aliases never train (asserted via
  corpus 5's own disjointness, inherited by construction).

"Same point" means same subject -- what the conversation is
about. Want and tone may differ inside a same pair; that is
declared here so judging pairs are built the same way.

Leak discipline identical to corpus 3/4/5: final shipped
corpus verified 0 exact, 0 shared 5-grams against all
judging/probe/fence/fresh+novel lines. Gist sentences are
outputs, generated from the declared point of each source
conversation; nothing at run time reads a declaration.
Deterministic, seed 20261222.
Regenerate: python3 examples/gen_mergedcommands6.py
"""
import collections
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "gen5", os.path.join(HERE, "gen_mergedcommands5.py"))
gen5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen5)
gen3 = gen5.gen3
gen2 = gen5.gen2

SEED = 20261222
SEP = gen2.SEP
N_COPIED, N_GIST, N_NEXT, N_SAME = 4000, 4000, 3000, 3000

# Want -> verb phrase for gist sentences. Judging mirrors
# these as gist words (pointtask_abstract_test.go); the
# table lives only in generator + test, never at run time.
WANT_PHRASE = {
    "backup_photos": "back up the photos",
    "backup_files": "back up the files",
    "set_timer": "set a timer",
    "set_reminder": "set a reminder",
    "play_music": "play some music",
    "play_game": "play a game",
    "create_file": "create a file",
    "create_folder": "create a folder",
    "delete_file": "delete a file",
    "list_files": "list the files",
    "copy_file": "copy a file",
    "move_file": "move a file",
    "rename_photos": "rename the photos",
    "download_file": "download a file",
    "compress_files": "compress the files",
    "compress_logs": "compress the logs",
    "clean_files": "clean up the files",
    "clean_downloads": "clean the downloads",
    "empty_trash": "empty the trash",
    "sync_data": "sync the data",
    "sync_notes": "sync the notes",
    "update_mirrors": "update the mirrors",
    "seed_test_data": "seed the test data",
    "migrate_database": "migrate the database",
    "build_server": "build a server",
    "deploy_site": "deploy the site",
    "ask_files_here": "see the files in this folder",
    "order_food": "order food",
    "grocery_list": "add to the grocery list",
    "book_travel": "book travel",
    "reserve_table": "reserve a table",
    "send_message": "send a message",
}
TONE_PHRASE = {
    "feelings": ["talks about how he feels",
                 "sounds in his feelings",
                 "keeps mentioning his mood"],
    "thanks": ["sounds grateful", "keeps thanking",
               "is thankful for the help"],
    "apology": ["is apologizing", "keeps saying sorry",
                "sounds sorry about the detour"],
    "compliment": ["is giving a compliment",
                   "sounds impressed",
                   "keeps praising the help"],
}
GIST_TEMPLATES = [
    "{who} is asking about {topic}{want}{tone}",
    "the conversation is about {topic}{want}{tone}",
    "{who} keeps coming back to {topic}{want}{tone}",
    "the point is {topic}{want}{tone}",
    "{who} wants to understand {topic}{want}{tone}",
    "it is mostly about {topic}{want}{tone}",
]


def gist_sentence(rng, topic, want, tone):
    who = rng.choice(["he", "he", "she"])
    if want == "none":
        want_clause = rng.choice([
            "", ", not asking for anything to be done",
            " and is not asking for anything"])
    else:
        want_clause = rng.choice([
            f" and wants to {WANT_PHRASE[want]}",
            f", asking to {WANT_PHRASE[want]}",
            f" and wants {WANT_PHRASE[want]} done"])
    tone_clause = ""
    if tone != "none":
        tone_clause = " and " + rng.choice(TONE_PHRASE[tone])
        if who == "she":
            tone_clause = tone_clause.replace("his", "her")
    return rng.choice(GIST_TEMPLATES).format(
        who=who, topic=topic, want=want_clause,
        tone=tone_clause)


def parse_point5():
    raw = open("examples/mergedcommands5.jsonl").read()
    lines_all = raw.splitlines(keepends=True)
    command, point = [], []
    for l in lines_all:
        r = json.loads(l)
        if r["input"].startswith("pointtask "):
            body = r["input"][len("pointtask "):]
            conv = [s.strip() for s in body.split(SEP)]
            topic = r["output"].split(" want ")[0][len("topic "):]
            want = r["output"].split(" want ")[1].split()[0]
            tone = r["output"].rsplit(" tone ", 1)[1]
            point.append({"lines": conv, "topic": topic,
                          "want": want, "tone": tone,
                          "input": r["input"],
                          "output": r["output"]})
        else:
            command.append(l)
    assert len(command) == 28208, len(command)
    assert len(point) == 14000, len(point)
    return command, point


INVENTED_SUBJECTS = {s for s, _, _ in gen5.INVENTED}


def stratified(rng, point, n):
    """70% known topics / 30% invented subjects (corpus 5's
    ratio), each stratified by topic words, so known-topic
    dose for primary does not drop while every shape still
    learns its skill on label-free subjects."""
    known = [r for r in point
             if r["topic"] not in INVENTED_SUBJECTS]
    invented = [r for r in point
                if r["topic"] in INVENTED_SUBJECTS]
    n_inv = round(n * 0.3)
    return (_stratified(rng, known, n - n_inv)
            + _stratified(rng, invented, n_inv))


def _stratified(rng, point, n):
    """Sample n conversations stratified by topic words."""
    pool = collections.defaultdict(list)
    for r in point:
        pool[r["topic"]].append(r)
    topics = sorted(pool)
    quota = {t: n // len(topics) for t in topics}
    for t in topics[:n % len(topics)]:
        quota[t] += 1
    out, shortfall, taken = [], 0, set()
    for t in topics:
        rows = pool[t][:]
        rng.shuffle(rows)
        take = rows[:quota[t]]
        shortfall += quota[t] - len(take)
        out.extend(take)
        taken.update(id(r) for r in take)
    if shortfall:
        rest = [r for r in point if id(r) not in taken]
        rng.shuffle(rest)
        out.extend(rest[:shortfall])
    assert len(out) == n, len(out)
    return out


def conv_input(tag, lines):
    return tag + " " + f" {SEP} ".join(lines)


def main():
    rng = random.Random(SEED)
    command, point = parse_point5()
    invented_subjects = {s for s, _, _ in gen5.INVENTED}
    for r in point:
        assert r["want"] == "none" or r["want"] in WANT_PHRASE, r

    rows = []

    # Copied topic: corpus-5 rows unchanged.
    for r in stratified(rng, point, N_COPIED):
        rows.append({"input": r["input"], "output": r["output"],
                     "_shape": "copied", "_topic": r["topic"]})

    # Gist sentence.
    for r in stratified(rng, point, N_GIST):
        rows.append({
            "input": conv_input("gisttask", r["lines"]),
            "output": gist_sentence(rng, r["topic"],
                                    r["want"], r["tone"]),
            "_shape": "gist", "_topic": r["topic"]})

    # Next line: last line hidden, predict it.
    eligible = [r for r in point if len(r["lines"]) >= 3]
    for r in stratified(rng, eligible, N_NEXT):
        rows.append({
            "input": conv_input("nexttask", r["lines"][:-1][-7:]),
            "output": r["lines"][-1],
            "_shape": "next", "_topic": r["topic"]})

    # Same/different pairs. Same = same subject (want/tone
    # may differ). Different: half hard (same want+tone),
    # half any different subject.
    by_topic = collections.defaultdict(list)
    for r in point:
        by_topic[r["topic"]].append(r)
    topics = [t for t in sorted(by_topic) if len(by_topic[t]) >= 2]
    same_rows, seen_pairs = [], set()
    guard_n = 0
    while len(same_rows) < N_SAME // 2:
        guard_n += 1
        assert guard_n < N_SAME * 100
        t = rng.choice(topics)
        a, b = rng.sample(by_topic[t], 2)
        key = (id(a), id(b))
        if key in seen_pairs or a["lines"] == b["lines"]:
            continue
        seen_pairs.add(key)
        same_rows.append((a, b, "same point"))
    diff_rows = []
    guard_n = 0
    while len(diff_rows) < N_SAME - N_SAME // 2:
        guard_n += 1
        assert guard_n < N_SAME * 200
        a = rng.choice(point)
        b = rng.choice(point)
        if a["topic"] == b["topic"]:
            continue
        hard = len(diff_rows) < (N_SAME - N_SAME // 2) // 2
        if hard and (a["want"] != b["want"]
                     or a["tone"] != b["tone"]):
            continue
        key = (id(a), id(b))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        diff_rows.append((a, b, "different point"))
    for a, b, verdict in same_rows + diff_rows:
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

    with open("examples/mergedcommands6.jsonl", "w") as f:
        f.writelines(command)
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Final leak verification over shipped conversation lines.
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
            train_lines.update(
                s.strip() for s in part.split(SEP))
    exact = train_lines & bad
    gram_bad = [l for l in train_lines
                if gen3.ngrams(l.split()) & guard.grams]
    assert not exact, f"judging lines in training: {exact}"
    assert not gram_bad, f"5-gram leak: {gram_bad[:5]}"

    sc = collections.Counter(shapes)
    inv = collections.Counter(
        s for s, t in zip(shapes, row_topics)
        if t in invented_subjects)
    print(f"command rows verbatim: {len(command)}")
    print(f"conversation rows: {len(rows)} shapes {dict(sc)}")
    print(f"invented-subject rows by shape: {dict(inv)}")
    print(f"same pairs {len(same_rows)} different pairs "
          f"{len(diff_rows)}")
    print(f"unique input lines {len(train_lines)}")
    print("leak check: 0 exact, 0 shared 5-grams vs all "
          "judging/probe/fence/fresh+novel lines")
    for shape in ("copied", "gist", "next", "same"):
        ex = next(r for r, s in zip(rows, shapes)
                  if s == shape)
        print(f"example {shape}: in={ex['input'][:110]!r} "
              f"out={ex['output']!r}")


if __name__ == "__main__":
    main()
