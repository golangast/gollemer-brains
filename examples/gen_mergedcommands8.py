#!/usr/bin/env python3
"""Generate mergedcommands8.jsonl: gist-heavy, Nora-style point.

John (2026-12-24): wants Nora-AI-style multi-conversation --
after describing multiple things, model responds with a
sentence/question tying them together as the point; generic
idea of the point, not just same/different.

Corpus 7 epoch 12 verdict: primary 8/42, tone 38/42,
gist novel subject 6/30 at epoch 8 (first above 0),
cross-talk 4/12, unseen 7/10, sametask inverted (novel
accuracy 0.133): hard different pairs shared want/tone
while same pairs mismatched, so want/tone matching was
learned backwards.

Corpus 8: 42,208 rows = 28,208 merged verbatim + 14,000
conversation. Gist 6,000 (50% invented subjects, ~24
varied plain templates, 2,000 conversations repeated
with a different gist wording so meaning not template
is carried). Pointtask 4,500 (extra 1,000 want-bearing).
Next 2,500, half tying-together sentence/question
summing the prior lines, half real last line. Sametask
1,000 balanced: want+tone match in exactly half of same
pairs and half of different pairs, so subject is the
only cue; subject-carrying answers kept. Novel judging
subjects/aliases excluded (inherited). Leak check 0
exact / 0 shared 5-grams. Deterministic, seed 20261224.
Regenerate: python3 examples/gen_mergedcommands8.py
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

SEED = 20261224
SEP = gen2.SEP
N_COPIED, N_GIST, N_NEXT, N_SAME = 4500, 6000, 2500, 1000
N_COPIED_WANT_EXTRA = 1000  # of N_COPIED, want-bearing
N_GIST_DUP = 2000  # gist convs repeated, different wording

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
    "sounds like {topic} is the thread running through this{want}{tone}",
    "all of this adds up to {topic}{want}{tone}",
    "{who} is circling around {topic}{want}{tone}",
    "the thing tying these lines together is {topic}{want}{tone}",
    "put together, it is a conversation about {topic}{want}{tone}",
    "{who} keeps describing {topic} from different sides{want}{tone}",
    "the general idea here is {topic}{want}{tone}",
    "everything mentioned points back to {topic}{want}{tone}",
    "{who} has been talking through {topic}{want}{tone}",
    "this is really about {topic}{want}{tone}",
    "the common thread is {topic}{want}{tone}",
    "{who} is working through {topic} out loud{want}{tone}",
    "taken together, these lines are about {topic}{want}{tone}",
    "the heart of it is {topic}{want}{tone}",
    "{who} keeps returning to the subject of {topic}{want}{tone}",
    "it boils down to {topic}{want}{tone}",
    "the overall point being made is about {topic}{want}{tone}",
    "{who} is piecing together how {topic} works{want}{tone}",
    "got it, sounds like {topic} is what this is about{want}{tone}",
    "okay, so {topic} is the main thing here{want}{tone}",
    "right, this keeps coming back to {topic}{want}{tone}",
    "i see, {topic} is the point you are making{want}{tone}",
    "makes sense, it is {topic} tying this together{want}{tone}",
    "ah, so we are really talking about {topic}{want}{tone}",
    "understood, the focus here is {topic}{want}{tone}",
    "yeah, {topic} seems to be the heart of this{want}{tone}",
]

# Conversational openers prepended to some gist/next inputs:
# intent emerges across chatter + content lines.
OPENERS = ["hey", "so i was thinking", "quick one",
           "been meaning to ask", "okay so", "hmm",
           "random thought first", "before i forget"]
def maybe_opener(rng, lines):
    if rng.random() < 0.25:
        return [rng.choice(OPENERS)] + lines
    return lines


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


def stratified(rng, point, n, inv_frac=0.3):
    """70% known topics / 30% invented subjects (corpus 5's
    ratio), each stratified by topic words, so known-topic
    dose for primary does not drop while every shape still
    learns its skill on label-free subjects."""
    known = [r for r in point
             if r["topic"] not in INVENTED_SUBJECTS]
    invented = [r for r in point
                if r["topic"] in INVENTED_SUBJECTS]
    n_inv = round(n * inv_frac)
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

    # Copied topic: corpus-5 rows unchanged. Extra rows are
    # all want-bearing (want slot drag in corpus 6 judging).
    want_point = [r for r in point if r["want"] != "none"]
    copied = (stratified(rng, point, N_COPIED - N_COPIED_WANT_EXTRA)
              + stratified(rng, want_point, N_COPIED_WANT_EXTRA))
    for r in copied:
        rows.append({"input": r["input"], "output": r["output"],
                     "_shape": "copied", "_topic": r["topic"]})

    # Gist sentence: heavy, 50% invented, varied wording;
    # N_GIST_DUP conversations repeated with different wording.
    gist_base = stratified(rng, point, N_GIST - N_GIST_DUP,
                           inv_frac=0.5)
    gist_first = {}
    gist_input = {}
    for r in gist_base:
        out = gist_sentence(rng, r["topic"], r["want"], r["tone"])
        gist_first[id(r)] = out
        gist_input[id(r)] = conv_input(
            "gisttask", maybe_opener(rng, r["lines"]))
        rows.append({
            "input": gist_input[id(r)],
            "output": out,
            "_shape": "gist", "_topic": r["topic"]})
    for r in rng.sample(gist_base, N_GIST_DUP):
        for _ in range(20):
            out = gist_sentence(rng, r["topic"], r["want"],
                                r["tone"])
            if out != gist_first[id(r)]:
                break
        rows.append({
            "input": conv_input("gisttask", r["lines"]),
            "output": out,
            "_shape": "gist", "_topic": r["topic"]})

    # Next line: half real last line, half tying-together
    # sentence/question summing the prior lines (Nora-style).
    eligible = [r for r in point if len(r["lines"]) >= 3]
    for i, r in enumerate(stratified(rng, eligible, N_NEXT)):
        if i % 2 == 0:
            out = r["lines"][-1]
            inp = r["lines"][:-1][-7:]
        else:
            inp = r["lines"][-7:]
            if r["want"] == "none":
                out = rng.choice([
                    f"so it all comes back to {r['topic']}, right?",
                    f"sounds like {r['topic']} is the point of all this",
                    f"put together, this is about {r['topic']}, is that right?",
                    f"the thread through all of that is {r['topic']}",
                    f"got it, {r['topic']} is the main thing, what part is bugging you?",
                    f"okay, so {r['topic']}, where do you want to start?",
                ])
            else:
                wp = WANT_PHRASE[r["want"]]
                out = rng.choice([
                    f"so the point is {r['topic']}, want me to {wp}?",
                    f"sounds like {r['topic']} ties this together, should we {wp}?",
                    f"put together, this is about {r['topic']} and you want to {wp}, right?",
                    f"all of that adds up to {r['topic']}, shall i {wp}?",
                    f"got it, {r['topic']} is the point, want me to {wp} now?",
                    f"makes sense, shall we {wp} and keep going with {r['topic']}?",
                ])
        rows.append({
            "input": conv_input("nexttask",
                                maybe_opener(rng, inp)),
            "output": out,
            "_shape": "next", "_topic": r["topic"]})

    # Same/different, balanced: want+tone match in exactly
    # half of same pairs and half of different pairs, so
    # subject is the only cue (corpus 7 inverted otherwise).
    by_topic = collections.defaultdict(list)
    for r in point:
        by_topic[r["topic"]].append(r)
    topics = [t for t in sorted(by_topic) if len(by_topic[t]) >= 2]
    same_rows, diff_rows, seen_pairs = [], [], set()
    def match(a, b):
        return a["want"] == b["want"] and a["tone"] == b["tone"]
    for want_match in (True, False):
        guard_n = 0
        target = N_SAME // 4
        got = 0
        while got < target:
            guard_n += 1
            assert guard_n < N_SAME * 200
            t = rng.choice(topics)
            a, b = rng.sample(by_topic[t], 2)
            if match(a, b) != want_match:
                continue
            key = (id(a), id(b))
            if key in seen_pairs or a["lines"] == b["lines"]:
                continue
            seen_pairs.add(key)
            same_rows.append((a, b, f"same point {a['topic']}"))
            got += 1
    for want_match in (True, False):
        guard_n = 0
        target = N_SAME // 4
        got = 0
        while got < target:
            guard_n += 1
            assert guard_n < N_SAME * 400
            a, b = rng.choice(point), rng.choice(point)
            if a["topic"] == b["topic"]:
                continue
            if match(a, b) != want_match:
                continue
            key = (id(a), id(b))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            diff_rows.append((a, b, f"different point {a['topic']} {b['topic']}"))
            got += 1
    same_match = sum(match(a, b) for a, b, _ in same_rows)
    diff_match = sum(match(a, b) for a, b, _ in diff_rows)
    assert same_match == len(same_rows) // 2, same_match
    assert diff_match == len(diff_rows) // 2, diff_match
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

    with open("examples/mergedcommands8.jsonl", "w") as f:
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
    print(f"same pairs {len(same_rows)} (want+tone match "
          f"{same_match}) different pairs {len(diff_rows)} "
          f"(want+tone match {diff_match})")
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
