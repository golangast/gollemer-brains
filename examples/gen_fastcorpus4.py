#!/usr/bin/env python3
"""Fast ~1/3-size experiment corpus from corpus 4.

John's question (2026-12-20): failure may not be data volume,
so try less data instead of ~4h/epoch. Keep ALL 14,000
corpus-4 pointtask rows (the job under test) and a stratified
third of the 28,208 file/slots rows, so the command jobs are
still present but cheaper. If structure/crowding is the limit,
this peaks near corpus 3's 18/42 far faster; if it peaks much
lower, data volume was doing real work.

Also emits pointtaskonly4.jsonl (just the 14,000 pointtask
rows) as the optional faster lever: one job, no crowding.

Deterministic seed 20261220. Pointtask rows are copied
byte-identical from mergedcommands4.jsonl.
"""
import collections
import json
import random

SEED = 20261220
SRC = "examples/mergedcommands4.jsonl"
FAST = "examples/mergedcommands4fast.jsonl"
ONLY = "examples/pointtaskonly4.jsonl"


def tag_of(line):
    return json.loads(line)["input"].split(" ", 1)[0]


def stratum_of(line):
    r = json.loads(line)
    return (r["input"].split(" ", 1)[0], str(r.get("intent")))


def main():
    rng = random.Random(SEED)
    lines = open(SRC).read().splitlines()
    point = [l for l in lines if tag_of(l) == "pointtask"]
    command = [l for l in lines if tag_of(l) != "pointtask"]
    assert len(point) == 14000, len(point)
    assert len(command) == 28208, len(command)

    strata = collections.defaultdict(list)
    for l in command:
        strata[stratum_of(l)].append(l)

    kept = []
    for key in sorted(strata):
        rows = strata[key][:]
        rng.shuffle(rows)
        take = round(len(rows) / 3)
        kept.extend(rows[:take])
        print(f"{key}: {len(rows)} -> {take}")

    fast = point + kept
    rng.shuffle(fast)
    with open(FAST, "w") as f:
        f.write("\n".join(fast) + "\n")
    with open(ONLY, "w") as f:
        f.write("\n".join(point) + "\n")

    # Verify: pointtask byte-identical, no duplicates introduced
    # beyond what corpus 4 itself contains.
    src_counts = collections.Counter(lines)
    fast_counts = collections.Counter(fast)
    assert all(fast_counts[l] <= src_counts[l] for l in fast_counts)
    assert collections.Counter(point) == collections.Counter(
        l for l in fast if tag_of(l) == "pointtask")
    print(f"pointtask {len(point)}, command kept {len(kept)}, "
          f"fast total {len(fast)}")
    print(f"wrote {FAST} and {ONLY}")


if __name__ == "__main__":
    main()
