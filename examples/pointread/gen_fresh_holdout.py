#!/usr/bin/env python3
"""Generate the FRESH holdout for the topic-anchor re-score.

Written 2026-12-10, BEFORE the anchor was implemented or
scored, and frozen the moment it ran. The anchor's
constant (1.4) came from a simulation fitted on the
pointread holdout, so that holdout can no longer prove
anything about it; this set is the unfitted test.

Same 20 scenario families as gen_conversations.py (the
slot scripts and declared points are copied unchanged —
the families are the design, the lines are the draw),
with a new seed and lines the original corpus never
used:

  - sampled lines come from pairs.jsonl lines that appear
    NOWHERE in conversations.json (train or holdout);
  - explain_http_server is the one label whose unused
    pool is nearly empty (1 line left of 36 — the corpus
    nearly exhausted it), so its slots draw from a
    hand-written pool of fresh phrasings below;
  - the hand pools (opener / claim / vague) are new
    phrasings, written for this set, not reused from
    gen_conversations.py's train or holdout pools;
  - two fresh arc variants in John's arc's shape, declared
    point identical to his arc's, written before scoring.
    They are reported separately when scored: they are
    the anchor's motivating shape, and folding them into
    the headline number without saying so would flatter it.

If any other label's unused pool runs dry mid-generation,
the fallback is a pairs line for that label (possibly one
the corpus used) and the fallback is counted and printed
— stated, never silent.

Output: fresh-holdout.json — {fresh: [...]} in the same
conversation shape as conversations.json.
"""

import json
import random
import collections

random.seed(20261210)

# ---------- load pairs, remove every line the corpus used ----------

pools = collections.defaultdict(list)
with open("../pairs.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("intent"):
            pools[r["intent"]].append(r["input"])
for label in pools:
    pools[label] = list(dict.fromkeys(pools[label]))

corpus = json.load(open("conversations.json"))
used_texts = set()
for split in ("train", "holdout"):
    for c in corpus[split]:
        used_texts.update(c["lines"])

fresh_pool = {label: [x for x in lines if x not in used_texts]
              for label, lines in pools.items()}

fallbacks = collections.Counter()

def sample(label, avoid):
    choices = [x for x in fresh_pool.get(label, []) if x not in avoid]
    if choices:
        pick = random.choice(choices)
        fresh_pool[label].remove(pick)  # a fresh line is spent once, corpus-wide
        avoid.add(pick)
        return pick
    if label == "explain_http_server":
        return hand("explain_http_server", avoid)
    # Unused pool dry: fall back to any pairs line for the
    # label, counted so the limitation is on the record.
    fallbacks[label] += 1
    choices = [x for x in pools[label] if x not in avoid] or pools[label]
    pick = random.choice(choices)
    avoid.add(pick)
    return pick

# ---------- hand-written fresh phrasings ----------
# Written for this set only. None of these lines appear
# in gen_conversations.py's pools.

HAND = {
    "opener_building": [
        "i've been working on a go server for my site",
        "my current project is a web server written in go",
        "i'm writing the backend for my website in go",
        "been building a little http server in go lately",
    ],
    "claim_start": [
        "could you get the dev server going",
        "the local server refuses to start",
        "start the server for my website",
        "my dev server is not coming up",
    ],
    "vague_broken": [
        "no luck, still dead",
        "tried again, same thing",
        "it just sits there and won't start",
        "still nothing when i try to start it",
    ],
    # explain_http_server's unused pairs pool has one line
    # left; these fresh question phrasings carry its slots.
    "explain_http_server": [
        "how does a go http server work under the hood",
        "what does net/http actually do",
        "explain how a go web server handles requests",
        "what does a web server in go actually do",
        "what is the http package for",
        "how do handlers work in a go server",
        "tell me how http serving works in go",
        "what happens when a request hits a go server",
    ],
}

def hand(pool_name, avoid):
    pool = HAND[pool_name]
    choices = [x for x in pool if x not in avoid] or pool
    pick = random.choice(choices)
    avoid.add(pick)
    return pick

# ---------- scenarios: the same 20 families ----------
# Copied from gen_conversations.py unchanged (slot scripts
# and declared points) so the fresh set is a new draw from
# the same design, not a new design.

S = []

def sc(name, shape, topic, want, tone, slots):
    S.append((name, shape, topic, want, tone, slots))

L = lambda label: ("L", label)
H = lambda pool: ("H", pool)

sc("dev-server-build", "statement-led", "explain_http_server", "start-dev-server", "none",
   [H("opener_building"), L("explain_http_server"), L("build_server"),
    L("explain_http_server"), H("claim_start"), L("explain_http_server")])

sc("dev-server-frustrated", "statement-led", "explain_http_server", "start-dev-server", "feelings",
   [H("opener_building"), L("explain_http_server"), H("claim_start"),
    L("feelings"), H("vague_broken"), L("explain_http_server")])

sc("go-concurrency-qa", "single-topic", "explain_goroutine", "none", "none",
   [L("explain_goroutine"), L("explain_channel"), L("explain_goroutine"),
    L("explain_mutex"), L("explain_goroutine"), L("explain_waitgroup")])

sc("go-datastructures-qa", "single-topic", "explain_slice", "none", "none",
   [L("explain_slice"), L("explain_array"), L("explain_slice"),
    L("explain_map"), L("explain_pointer"), L("explain_slice")])

sc("go-errors-frustrated", "single-topic", "explain_error", "none", "feelings",
   [L("explain_error"), L("feelings"), L("explain_panic"),
    L("explain_error"), L("explain_bug"), L("explain_error")])

sc("file-cleanup", "single-topic", "find_file_location", "clean_downloads", "none",
   [L("find_file_location"), L("clean_downloads"), L("find_file_location"),
    L("clean_downloads"), L("find_file_location")])

sc("photo-backup", "single-topic", "find_file_location", "backup_photos", "none",
   [L("find_file_location"), L("backup_photos"), L("rename_photos"),
    L("find_file_location"), L("backup_photos")])

sc("file-backup", "single-topic", "find_file_location", "backup_files", "none",
   [L("backup_files"), L("find_file_location"), L("backup_files"),
    L("find_file_location")])

sc("weather-chat", "single-topic", "weather_talk", "none", "none",
   [L("weather_talk")] * 5)

sc("weather-thanks", "tone-aside", "weather_talk", "none", "thanks",
   [L("weather_talk"), L("weather_talk"), L("weather_talk"), L("thanks")])

sc("work-feelings", "tone-aside", "work_talk", "none", "feelings",
   [L("work_talk"), L("feelings"), L("work_talk"), L("feelings"), L("work_talk")])

sc("music-play", "single-topic", "media_talk", "play_music", "none",
   [L("media_talk"), L("play_music"), L("media_talk"), L("play_music"), L("media_talk")])

sc("reminder-flow", "single-topic", "ask_time", "set_reminder", "none",
   [L("ask_time"), L("set_reminder"), L("ask_time"), L("set_reminder")])

sc("db-migration", "single-topic", "ask_directory", "migrate_database", "none",
   [L("ask_directory"), L("migrate_database"), L("ask_directory"),
    L("migrate_database"), L("find_file_location")])

sc("shift-server-to-files", "topic-shift", "find_file_location", "clean_downloads", "none",
   [L("explain_http_server"), L("build_server"), L("explain_http_server"),
    L("find_file_location"), L("clean_downloads"), L("find_file_location"),
    L("clean_downloads")])

sc("shift-weather-to-work", "topic-shift", "work_talk", "none", "feelings",
   [L("weather_talk"), L("weather_talk"), L("weather_talk"),
    L("work_talk"), L("feelings"), L("work_talk"), L("work_talk")])

sc("shift-concurrency-to-datastructures", "topic-shift", "explain_slice", "none", "none",
   [L("explain_goroutine"), L("explain_channel"), L("explain_goroutine"),
    L("explain_slice"), L("explain_array"), L("explain_slice"),
    L("explain_map"), L("explain_slice")])

sc("coding-general-qa", "single-topic", "explain_code", "none", "none",
   [L("explain_code"), L("explain_variable"), L("explain_code"),
    L("explain_function"), L("explain_code")])

sc("deploy-site", "single-topic", "explain_http_server", "deploy_site", "none",
   [L("explain_http_server"), L("deploy_site"), L("explain_http_server"),
    L("deploy_site"), L("explain_http_server")])

sc("frustrated-coding", "statement-led", "explain_code", "none", "feelings",
   [L("feelings"), L("explain_code"), L("explain_error"),
    L("feelings"), L("explain_code")])

def build(scenario, idx):
    name, shape, topic, want, tone, slots = scenario
    avoid = set()
    lines = []
    for kind, key in slots:
        if kind == "L":
            lines.append(sample(key, avoid))
        else:
            lines.append(hand(key, avoid))
    return {
        "id": f"fresh-{name}-{idx}",
        "scenario": name,
        "shape": shape,
        "lines": lines,
        "point": {"topic": topic, "want": want, "tone": tone},
    }

FRESH_PER = 2
fresh = [build(scn, i) for scn in S for i in range(FRESH_PER)]

# Two fresh variants of John's arc: same shape, new
# phrasings, declared point identical to his arc's.
# Written before any anchor scoring; reported separately.
fresh.append({
    "id": "fresh-arc-a",
    "scenario": "fresh-arc",
    "shape": "statement-led",
    "lines": [
        "i've been coding in go all morning",
        "i'm putting a web server together in go",
        "the dev server won't come up",
        "what does a port do exactly",
        "how does a go http server work under the hood",
        "honestly coding has me worn down today",
        "tried again, same thing",
        "what is a goroutine for",
    ],
    "point": {"topic": "explain_http_server", "want": "start-dev-server", "tone": "feelings"},
})
fresh.append({
    "id": "fresh-arc-b",
    "scenario": "fresh-arc",
    "shape": "statement-led",
    "lines": [
        "working on my go project again",
        "my current project is a web server written in go",
        "could you get the dev server going",
        "what is an http handler",
        "what does a web server in go actually do",
        "i feel stuck and frustrated with this code",
        "still nothing when i try to start it",
        "remind me what a channel is",
    ],
    "point": {"topic": "explain_http_server", "want": "start-dev-server", "tone": "feelings"},
})

with open("fresh-holdout.json", "w") as f:
    json.dump({"fresh": fresh}, f, indent=1)

print(f"scenarios: {len(S)}")
print(f"fresh conversations: {len(fresh)}")
print(f"fallbacks to corpus-used lines: {dict(fallbacks) if fallbacks else 'none'}")
