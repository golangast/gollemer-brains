#!/usr/bin/env python3
"""Generate mergedcommands2.jsonl: mergedcommands.jsonl verbatim
(28,208 file+extractor rows) + ~12,000 pointtask conversation
rows, and pointtask-holdout.json (fresh sentence holdout).

Pointtask teaches the merged 1024/1024 brain a third job:
read the last several lines of a real conversation (talk and
commands mixed, joined by the declared separator `nextline`)
and answer with the point, in pointread's format:

    pointtask <line> nextline <line> ...
    -> topic <label> want <label|none> tone <label|none>

Design: ledger-verify/multiturn-design.md (revised 2026-12-13,
point-of-conversation primary at John's direction).

Discipline, same as the pointread rounds:
- scenarios declare the point; lines are sampled from declared
  pools; the point is never derived from label arithmetic.
- talk/command lines come only from the TRAIN halves of
  pairs.jsonl (per-intent deterministic split); the reserved
  halves feed only the fresh holdout, so holdout lines are
  disjoint from training lines by construction.
- every line appearing in any pointread judging set
  (examples/pointread/*.json) and every merge-probe line is
  excluded from all pools: primary 42, holdout62, synthetic
  and copy holdouts stay clean.
- want-none lands near 36% (the pointread want-gap lesson:
  do not starve the none case).
- generated rows carry no intent/kind, so the classifier
  sidecar trains on exactly the original labeled rows.
- pointtask rows train at augment 0 (trainer-side per-task
  exemption in brain/synonyms.go rerollEncoded).

Regenerate: python3 examples/gen_mergedcommands2.py
"""
import collections
import glob
import json
import random
import re

SEED = 20261213
TAG = "pointtask"
SEP = "nextline"
N_POINT = 12000

TALK_TOPIC = {"work_talk", "hobby_talk", "food_talk",
              "pet_talk", "media_talk", "weather_talk"}
TONE = {"feelings", "apology", "compliment", "thanks"}
WANT_KINDS = {"make", "remove", "schedule", "play",
              "communicate", "travel", "show"}

# Merge-probe lines (examples/customcmd/mergeprobe_test.go):
# never in any pool, verbatim.
PROBE_LINES = {
    "delete the file named cooking.md",
    "make me a new file named health.txt",
    "i want to delete draft.md",
    "create a file called notes.md",
    "remove the file report.txt",
    "make a new file named shopping.md",
    "can you copy the archive from adam to winter",
    "copy the song from downloads to music",
    "move the photo from camera to backup",
    "send the report from anna to marcus",
    "copy the file from inbox to archive",
    "move the video from phone to laptop",
    "delete the file named zqxwvut.md",
    "make me a new file named plorvane.txt",
    "i want to delete quibnax.md",
    "create a file called trellune.md",
    "remove the file named vexoril.txt",
    "make a new file named snarpwick.md",
    "can you copy the archive from zqxwvut to plorvane",
    "copy the song from trellune to vexoril",
    "move the photo from snarpwick to quibnax",
    "send the report from vexoril to trellune",
    "can you copy the archive from adam to winter and owen",
    "copy the song from downloads to music and podcasts",
    "move the photo from camera to backup and cloud",
}

# Fence lines found verbatim in pairs.jsonl pools at prep
# time (checked against the round-14 fence line sets):
# excluded like probe lines.
FENCE_LINES = {
    "is a map like a dictionary",
    "what is the main function for",
}

# A want's natural subject, for command-run / talk+command
# shapes: the conversation is about the work, the want is the
# command kind. Unlisted wants pair with a random topic.
RELATED_TOPIC = {
    "backup_files": "find_file_location",
    "backup_photos": "find_file_location",
    "copy_file": "explain_file_io",
    "move_file": "explain_file_io",
    "create_file": "explain_file_io",
    "delete_file": "explain_file_io",
    "create_folder": "explain_directory",
    "list_files": "ask_files_here",
    "ask_files_here": "ask_directory",
    "build_server": "explain_http_server",
    "deploy_site": "explain_http_server",
    "play_music": "media_talk",
    "play_game": "hobby_talk",
    "grocery_list": "food_talk",
    "order_food": "food_talk",
    "reserve_table": "find_place",
    "book_travel": "find_directions",
    "set_reminder": "ask_time",
    "set_timer": "ask_time",
    "clean_downloads": "ask_files_here",
    "empty_trash": "ask_files_here",
    "rename_photos": "find_file_location",
    "sync_notes": "explain_file_io",
    "sync_data": "explain_file_io",
    "migrate_database": "explain_file_io",
    "seed_test_data": "explain_testing",
    "compress_logs": "explain_file_io",
    "compress_files": "explain_file_io",
    "clean_files": "ask_files_here",
    "download_file": "explain_file_io",
    "update_mirrors": "ask_status",
    "send_message": "work_talk",
}

CORRECTIONS = [
    "no not that one",
    "no i meant the other one",
    "sorry not that, the other thing",
    "wait, that is not what i meant",
    "no, forget that one",
]


def forbidden_lines():
    bad = set(PROBE_LINES) | FENCE_LINES
    # Judging sets only: fresh/holdout keys wherever they
    # live, plus the dev lists. Pointread TRAIN conversations
    # are not judging data and stay usable as pool lines.
    for path in glob.glob("examples/pointread/*.json"):
        try:
            data = json.load(open(path))
        except Exception:
            continue
        roots = []
        if isinstance(data, dict):
            for key in ("fresh", "holdout"):
                if key in data:
                    roots.append(data[key])
        elif "-dev" in path:
            roots.append(data)
        stack = list(roots)
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                if isinstance(x.get("lines"), list):
                    bad.update(s.strip().lower() for s in x["lines"])
                stack.extend(x.values())
            elif isinstance(x, list):
                stack.extend(x)
    return bad


def load_pools(bad):
    """Per-intent line pools split train/reserved, plus bucket
    label lists. Lines in any judging set are excluded."""
    rows = [json.loads(l) for l in open("examples/pairs.jsonl")]
    by_intent = collections.defaultdict(set)
    kind_of = {}
    for r in rows:
        if not r.get("intent"):
            continue
        line = r["input"].strip().lower()
        if line in bad or SEP in line or TAG in line:
            continue
        by_intent[r["intent"]].add(line)
        kind_of[r["intent"]] = r["kind"]
    rng = random.Random(SEED)
    train, reserved = {}, {}
    for intent in sorted(by_intent):
        lines = sorted(by_intent[intent])
        rng.shuffle(lines)
        half = (len(lines) + 1) // 2
        train[intent] = lines[:half]
        reserved[intent] = lines[half:]
    topic_labels = sorted(
        i for i, k in kind_of.items()
        if k == "find" or i in TALK_TOPIC)
    want_labels = sorted(
        i for i, k in kind_of.items() if k in WANT_KINDS)
    tone_labels = sorted(TONE & set(kind_of))
    return train, reserved, topic_labels, want_labels, tone_labels


def merged_command_pool(bad):
    """Command lines from the merged corpus (tag stripped),
    declared want by leading verb shape."""
    pool = collections.defaultdict(set)
    verb_want = [
        (re.compile(r"^(delete|remove)\b.*\bfile\b"), "delete_file"),
        (re.compile(r"^(make|create)\b.*\bfile\b"), "create_file"),
        (re.compile(r"^copy\b"), "copy_file"),
        (re.compile(r"^move\b"), "move_file"),
        (re.compile(r"^send\b"), "send_message"),
    ]
    for line in open("examples/mergedcommands.jsonl"):
        inp = json.loads(line)["input"]
        for tag in ("filetask ", "slotstask "):
            if inp.startswith(tag):
                inp = inp[len(tag):]
                break
        inp = inp.strip().lower()
        if inp in bad:
            continue
        for pat, want in verb_want:
            if pat.search(inp):
                pool[want].add(inp)
                break
    return {k: sorted(v) for k, v in pool.items()}


class Conv:
    """One generated conversation: lines + declared point."""

    def __init__(self, rng, pools, topics, wants, tones, cmd_pool):
        self.rng = rng
        self.pools = pools
        self.topics = topics
        self.wants = wants
        self.tones = tones
        self.cmd_pool = cmd_pool
        self.lines = []
        self.used = set()

    def sample(self, label, n=1):
        pool = [l for l in self.pools.get(label, [])
                if l not in self.used]
        if len(pool) < n:
            return []
        picked = self.rng.sample(pool, n)
        self.used.update(picked)
        return picked

    def add(self, label, n=1):
        got = self.sample(label, n)
        self.lines.extend(got)
        return len(got)

    def add_command(self, want, n=1):
        """A want line: half the time a merged-corpus command
        shape, half a pairs.jsonl want line."""
        for _ in range(n):
            merged = [l for l in self.cmd_pool.get(want, [])
                      if l not in self.used]
            if merged and self.rng.random() < 0.5:
                line = self.rng.choice(merged)
                self.used.add(line)
                self.lines.append(line)
            else:
                self.add(want, 1)

    def maybe_want(self, p, related_topic=None):
        if self.rng.random() >= p:
            return "none"
        want = self.rng.choice(self.wants)
        self.add_command(want, 1)
        return want

    def maybe_tone(self, p):
        if self.rng.random() >= p:
            return "none"
        tone = self.rng.choice(self.tones)
        self.add(tone, 1)
        return tone


def make_conv(rng, pools, topics, wants, tones, cmd_pool, shape):
    c = Conv(rng, pools, topics, wants, tones, cmd_pool)
    topic = rng.choice(topics)
    want, tone = "none", "none"
    if shape == "talk-run":
        c.add(topic, rng.randint(3, 5))
        want = c.maybe_want(0.40)
        tone = c.maybe_tone(0.50)
    elif shape == "anchor":
        # Opening pile anchors the topic; one late challenger
        # (another topic, or a want) does not move it.
        c.add(topic, 3)
        if rng.random() < 0.55:
            want = c.maybe_want(1.0)
        else:
            other = rng.choice([t for t in topics if t != topic])
            c.add(other, 1)
            want = c.maybe_want(0.35)
        tone = c.maybe_tone(0.55)
    elif shape == "shift":
        other = rng.choice([t for t in topics if t != topic])
        c.add(other, 2)
        c.add(topic, rng.randint(3, 4))
        want = c.maybe_want(0.60)
        tone = c.maybe_tone(0.45)
    elif shape == "digression":
        other = rng.choice([t for t in topics if t != topic])
        c.add(topic, 2)
        c.add(other, rng.randint(1, 2))
        c.add(topic, 2)
        want = c.maybe_want(0.50)
        tone = c.maybe_tone(0.45)
    elif shape == "command-run":
        want = rng.choice(wants)
        topic = RELATED_TOPIC.get(want) or topic
        c.add(topic, rng.randint(1, 2))
        c.add_command(want, rng.randint(2, 3))
        tone = c.maybe_tone(0.35)
    elif shape == "talk-command":
        want = rng.choice(wants)
        topic = RELATED_TOPIC.get(want) or topic
        if rng.random() < 0.5:
            topic = rng.choice(topics)
        c.add(topic, rng.randint(2, 3))
        c.add_command(want, rng.randint(1, 2))
        tone = c.maybe_tone(0.45)
    elif shape == "correction":
        other = rng.choice([t for t in topics if t != topic])
        c.add(other, 1)
        c.lines.append(rng.choice(CORRECTIONS))
        c.add(topic, 3)
        want = c.maybe_want(0.50)
        tone = c.maybe_tone(0.40)
    elif shape == "tone-arc":
        c.add(topic, 3)
        first, second = rng.sample(tones, 2)
        # First tone lands mid-conversation, second at the
        # end: the declared tone is where it lands.
        first_lines = c.sample(first, 1)
        if first_lines:
            c.lines.insert(rng.randint(1, 2), first_lines[0])
        c.add(second, 1)
        tone = second
        want = c.maybe_want(0.30)
        # A want after the closing tone would muddy the arc;
        # move it before the last line.
        if want != "none" and len(c.lines) > 2:
            c.lines.insert(len(c.lines) - 1, c.lines.pop())
    else:
        raise ValueError(shape)
    c.lines = c.lines[:8]
    if len(c.lines) < 2:
        return None
    # The declared point must be evidenced in the lines: a
    # small pool running dry must retry, never ship a
    # conversation whose topic/want/tone is not in it.
    line_set = set(c.lines)
    topic_evidence = len(line_set & set(pools.get(topic, [])))
    if topic_evidence < (1 if shape == "command-run" else 2):
        return None
    if want != "none":
        want_evidence = len(line_set & set(pools.get(want, [])))
        want_evidence += len(line_set & set(cmd_pool.get(want, [])))
        if want_evidence < 1:
            return None
    if tone != "none" and not (line_set & set(pools.get(tone, []))):
        return None
    point = {"topic": topic, "want": want, "tone": tone}
    return c.lines, point


SHAPES = [
    ("talk-run", 2400),
    ("anchor", 1800),
    ("shift", 1800),
    ("digression", 1500),
    ("command-run", 1800),
    ("talk-command", 1500),
    ("correction", 600),
    ("tone-arc", 600),
]

# Novel-topic holdout: subjects with no declared label. The
# declared topic is the label that does not exist yet — the
# wall, measured. Lines are written here, in no corpus.
NOVEL = [
    ("explain_beekeeping", "how do bees make honey in a hive",
     "when should i check the frames in my hive",
     "what does a queen bee do all day"),
    ("explain_telescope", "how does a telescope gather light",
     "what magnification do i need to see saturn",
     "why do stars twinkle through my telescope"),
    ("explain_sailing", "how do i tie a bowline knot",
     "what does tacking mean on a sailboat",
     "how do sails push a boat into the wind"),
    ("explain_pottery", "how long should clay dry before firing",
     "what temperature does a kiln reach for stoneware",
     "why did my glaze crackle on the mug"),
    ("explain_chess", "what is a good opening for white in chess",
     "how does castling work in chess",
     "when is a pawn endgame winning"),
    ("explain_birdwatching", "how do i tell a finch from a sparrow",
     "what birds visit feeders in winter",
     "why do robins hop on the lawn"),
    ("explain_knitting", "how do i cast on stitches for a scarf",
     "what does purl mean in knitting",
     "how do i fix a dropped stitch"),
    ("explain_engine", "how does a car engine burn fuel",
     "what does the alternator do in a car",
     "why does my engine knock when it is cold"),
    ("explain_houseplants", "how often should i water a fern",
     "why are the leaves on my plant turning yellow",
     "how much light does a snake plant need"),
    ("explain_astronomy", "why does the moon change shape",
     "what causes a solar eclipse",
     "how far away is the nearest star"),
]


def novel_holdout(rng, tones_pool, wants_pool, want_labels):
    out = []
    for i in range(30):
        label, a, b, c_ = NOVEL[i % len(NOVEL)]
        lines = [a, b, c_][:rng.randint(2, 3)]
        want, tone = "none", "none"
        if i % 3 == 0:
            want = rng.choice(want_labels)
            pool = wants_pool.get(want, [])
            if pool:
                lines.append(rng.choice(pool))
            else:
                want = "none"
        if i % 2 == 0:
            tone = rng.choice(sorted(tones_pool))
            pool = tones_pool[tone]
            if pool:
                lines.append(rng.choice(pool))
            else:
                tone = "none"
        out.append({
            "id": f"pointtask-novel-{i}",
            "shape": "novel-topic",
            "lines": lines,
            "point": {"topic": label, "want": want, "tone": tone},
        })
    return out


def main():
    bad = forbidden_lines()
    train, reserved, topics, wants, tones = load_pools(bad)
    cmd_pool = merged_command_pool(bad)
    rng = random.Random(SEED + 1)

    # Fresh holdout first, from reserved halves only, before
    # any training row exists.
    holdout = []
    per_shape = {s: max(4, round(120 * n / N_POINT))
                 for s, n in SHAPES}
    seen = set()
    for shape, count in per_shape.items():
        made = 0
        while made < count:
            got = make_conv(rng, reserved, topics, wants, tones,
                            {}, shape)
            if not got:
                continue
            lines, point = got
            key = tuple(lines)
            if key in seen:
                continue
            seen.add(key)
            holdout.append({
                "id": f"pointtask-fresh-{shape}-{made}",
                "shape": shape,
                "lines": lines,
                "point": point,
            })
            made += 1
    tone_pool = {t: reserved.get(t, []) for t in tones}
    want_pool = {w: reserved.get(w, []) for w in wants}
    holdout.extend(novel_holdout(rng, tone_pool, want_pool, wants))
    with open("examples/pointtask-holdout.json", "w") as f:
        json.dump({"fresh": holdout}, f, indent=1)
        f.write("\n")

    # Training conversations from train halves.
    point_rows = []
    shape_counts = collections.Counter()
    for shape, count in SHAPES:
        made = 0
        guard = 0
        while made < count:
            guard += 1
            if guard > count * 50:
                raise SystemExit(f"cannot fill shape {shape}")
            got = make_conv(rng, train, topics, wants, tones,
                            cmd_pool, shape)
            if not got:
                continue
            lines, point = got
            key = tuple(lines)
            if key in seen:
                continue
            seen.add(key)
            inp = TAG + " " + f" {SEP} ".join(lines)
            out = (f"topic {point['topic']} want {point['want']} "
                   f"tone {point['tone']}")
            point_rows.append({"input": inp, "output": out})
            shape_counts[shape] += 1
            made += 1
    rng.shuffle(point_rows)

    merged = open("examples/mergedcommands.jsonl").read()
    assert merged.endswith("\n")
    with open("examples/mergedcommands2.jsonl", "w") as f:
        f.write(merged)
        for r in point_rows:
            f.write(json.dumps(r) + "\n")

    # Leak verification, programmatic: no training
    # conversation line is a judging/probe line, and no
    # holdout line appears in a training conversation.
    holdout_lines = {l for h in holdout for l in h["lines"]}
    train_lines = set()
    for r in point_rows:
        body = r["input"][len(TAG) + 1:]
        train_lines.update(body.split(f" {SEP} "))
    leaked = train_lines & bad
    assert not leaked, f"judging lines in training: {leaked}"
    # Correction templates are declared generator lines, shared
    # by design; pool lines must be disjoint.
    overlap = (train_lines & holdout_lines) - set(CORRECTIONS)
    assert not overlap, f"holdout lines in training: {overlap}"

    want_none = sum(1 for r in point_rows
                    if " want none " in r["output"])
    tone_none = sum(1 for r in point_rows
                    if r["output"].endswith("tone none"))
    print(f"merged rows verbatim: {merged.count(chr(10))}")
    print(f"point rows: {len(point_rows)} shapes={dict(shape_counts)}")
    print(f"want-none {want_none} ({want_none/len(point_rows):.1%}) "
          f"tone-none {tone_none} ({tone_none/len(point_rows):.1%})")
    print(f"holdout: {len(holdout)} "
          f"({sum(1 for h in holdout if h['shape']=='novel-topic')} novel)")
    print(f"leak check: 0 judging/probe lines, "
          f"0 holdout lines in training conversations")
    print(f"topics {len(topics)} wants {len(wants)} tones {tones}")


if __name__ == "__main__":
    main()
