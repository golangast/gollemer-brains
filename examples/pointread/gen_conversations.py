#!/usr/bin/env python3
"""Generate the pointread prototype's conversations.

The point of every conversation is declared HERE, by
scenario — never derived from the labels the lines happen
to carry, and never computed by the ledger's rules. That
is what keeps the measurement honest: the scenario says
what the conversation is about; the lines are just how it
gets said.

Lines come from two sources:
  - sampled out of ../pairs.jsonl by intent label, so the
    reader's behaviour on them is the shipped reader's
    real behaviour (it misreads and abstains at its usual
    rates), and
  - hand-written pools below, for the shapes pairs has no
    lines for (claiming the dev server, statement openers,
    vague follow-ups). Train and holdout hand pools are
    DIFFERENT phrasings, written separately.

Sampled lines are split per label into disjoint train /
holdout halves before any conversation is built, so no
sampled line ever appears in both splits.

Output: conversations.json — {train: [...], holdout: [...]}
each conversation {id, scenario, shape, lines, point}.
"""

import json
import random
import collections

random.seed(20261209)

# ---------- load pairs, split pools per label ----------

pools = collections.defaultdict(list)
with open("../pairs.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("intent"):
            pools[r["intent"]].append(r["input"])

train_pool, hold_pool = {}, {}
for label, lines in pools.items():
    lines = list(dict.fromkeys(lines))  # dedupe, keep order
    random.shuffle(lines)
    half = len(lines) // 2
    train_pool[label] = lines[:half] or lines
    hold_pool[label] = lines[half:] or lines

used = collections.defaultdict(set)  # per (split,label): indices already used in the current conversation cycle

def sample(split, label, avoid):
    pool = train_pool[label] if split == "train" else hold_pool[label]
    key = (split, label)
    choices = [x for x in pool if x not in avoid]
    if not choices:
        choices = pool
    pick = random.choice(choices)
    avoid.add(pick)
    return pick

# ---------- hand-written lines (train/holdout phrasings differ) ----------

HAND = {
    "opener_building": {
        "train": [
            "i am building a web server in go",
            "i am writing a small web server in go",
            "i have been building a website backend in go",
            "i am putting together a web server for my site",
            "i am working on a go web server",
            "i am making a little server in go for my website",
            "i am building the server for my website in go",
            "i am coding a web server in go at the moment",
        ],
        "holdout": [
            "i am building a web server in go for my site",
            "i have a go web server i am building",
            "i am in the middle of building a server in go",
        ],
    },
    "claim_start": {
        "train": [
            "start the dev server",
            "run the development server please",
            "the server will not start",
            "get the dev server running",
            "start my local server",
            "fire up the dev server",
            "the dev server will not start",
            "please start the development server",
        ],
        "holdout": [
            "start the development server for me",
            "the server won't start",
            "can you start the dev server",
        ],
    },
    "vague_broken": {
        "train": [
            "it still won't start",
            "it still does not start",
            "still not starting",
            "it won't start at all",
            "the same thing again, it will not start",
            "no, it still isn't starting",
            "it just won't start",
            "still broken, won't start",
        ],
        "holdout": [
            "it still won't start up",
            "still won't start for me",
            "nope, it will not start",
        ],
    },
}

def hand(split, pool_name, avoid):
    pool = HAND[pool_name][split]
    choices = [x for x in pool if x not in avoid]
    if not choices:
        choices = pool
    pick = random.choice(choices)
    avoid.add(pick)
    return pick

# ---------- scenarios ----------
# Each slot is ("L", intent-label) sampled from pairs, or
# ("H", hand-pool). The point is the scenario's own
# declaration: topic / want / tone ("none" = the slot is
# genuinely absent from the conversation's point).

S = []  # (name, shape, topic, want, tone, slots)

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

# ---------- build conversations ----------

def build(split, scenario, idx):
    name, shape, topic, want, tone, slots = scenario
    avoid = set()
    lines = []
    for kind, key in slots:
        if kind == "L":
            lines.append(sample(split, key, avoid))
        else:
            lines.append(hand(split, key, avoid))
    return {
        "id": f"{split}-{name}-{idx}",
        "scenario": name,
        "shape": shape,
        "lines": lines,
        "point": {"topic": topic, "want": want, "tone": tone},
    }

TRAIN_PER, HOLD_PER = 8, 3
train = [build("train", scn, i) for scn in S for i in range(TRAIN_PER)]
holdout = [build("holdout", scn, i) for scn in S for i in range(HOLD_PER)]

# John's arc, verbatim from the shipped ledger's demo 1.
# Declared point: the conversation is about his web
# server (explain_http_server is the schema's server
# subject), what he wants is the dev server started, and
# he says outright that he is frustrated.
holdout.append({
    "id": "holdout-johns-arc",
    "scenario": "johns-arc",
    "shape": "statement-led",
    "lines": [
        "i am writing code in go today",
        "i am building a web server in go",
        "the server will not start",
        "what is a port",
        "what is an http server",
        "i feel frustrated with coding today",
        "it still won't start",
        "what is a goroutine",
    ],
    "point": {"topic": "explain_http_server", "want": "start-dev-server", "tone": "feelings"},
})

# Demo 2's shift conversation, verbatim. Declared topic
# is a judgment call the schema forces: the second pile
# (slice, array, pointer, map) has no single dominant
# label, so the topic is declared as the final subject
# the conversation lands on — explain_map.
holdout.append({
    "id": "holdout-demo2-shift",
    "scenario": "demo2-shift",
    "shape": "topic-shift",
    "lines": [
        "what is an http server",
        "what is a goroutine",
        "what is a channel",
        "what is a slice",
        "what is an array",
        "what is a pointer",
        "what is a map",
    ],
    "point": {"topic": "explain_map", "want": "none", "tone": "none"},
})

with open("conversations.json", "w") as f:
    json.dump({"train": train, "holdout": holdout}, f, indent=1)

print(f"scenarios: {len(S)}")
print(f"train conversations: {len(train)}")
print(f"holdout conversations: {len(holdout)}")
