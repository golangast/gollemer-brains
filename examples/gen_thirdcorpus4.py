#!/usr/bin/env python3
"""True-third experiment corpus from corpus 4.

John's choice (2026-12-20): a true third of EVERYTHING in
corpus 4, pointtask rows included, same ratio — the
fast-merged corpus only reached ~3h10m/epoch because the
long pointtask rows dominate, and pointtask-only measured
2,240 batches (~2h43m/epoch), not the hoped-for <2h.
This corpus targets ~1,130 batches/epoch (~1h20m).

Caveat, stated before training: 12 epochs here sees only
~4 full-data epochs' worth of pointtask rows. It tests
trajectory / speed / structure, not the full dose. If it
climbs like corpus 3/4 did per epoch, structure is not
the wall; if it stalls early, dose matters.

Stratified sample: command rows by (job tag, intent),
pointtask rows by (topic, tone), largest-remainder
allocation to exactly round(42208/3) rows, so topic
coverage and shape/tone mix are preserved proportionally.
Rows are copied byte-identical from mergedcommands4.jsonl.
Deterministic seed 20261221.
"""
import collections
import json
import random

SEED = 20261221
SRC = "examples/mergedcommands4.jsonl"
OUT = "examples/mergedcommands4third.jsonl"


def stratum_of(line):
    r = json.loads(line)
    tag = r["input"].split(" ", 1)[0]
    if tag == "pointtask":
        parts = r["output"].split()
        # output: topic <label> want <label|none> tone <label|none>
        return (tag, parts[1], parts[5])
    return (tag, str(r.get("intent")))


def main():
    rng = random.Random(SEED)
    lines = open(SRC).read().splitlines()
    assert len(lines) == 42208, len(lines)
    target = round(len(lines) / 3)

    strata = collections.defaultdict(list)
    for l in lines:
        strata[stratum_of(l)].append(l)

    # Largest-remainder allocation: every stratum gets
    # floor(n/3), leftover seats go to largest remainders
    # (ties broken by stratum key for determinism).
    alloc = {}
    remainders = []
    for key in sorted(strata):
        n = len(strata[key])
        alloc[key] = n // 3
        remainders.append((-(n % 3), key))
    leftover = target - sum(alloc.values())
    for _, key in sorted(remainders)[:leftover]:
        alloc[key] += 1

    kept = []
    for key in sorted(strata):
        rows = strata[key][:]
        rng.shuffle(rows)
        kept.extend(rows[:alloc[key]])

    assert len(kept) == target, (len(kept), target)
    rng.shuffle(kept)
    with open(OUT, "w") as f:
        f.write("\n".join(kept) + "\n")

    # Verify: byte-identical source rows, no duplicates
    # beyond what corpus 4 itself contains.
    src_counts = collections.Counter(lines)
    kept_counts = collections.Counter(kept)
    assert all(kept_counts[l] <= src_counts[l] for l in kept_counts)

    tags = collections.Counter(
        json.loads(l)["input"].split(" ", 1)[0] for l in kept)
    topics = collections.Counter(
        json.loads(l)["output"].split()[1]
        for l in kept
        if json.loads(l)["input"].startswith("pointtask "))
    tones = collections.Counter(
        json.loads(l)["output"].split()[5]
        for l in kept
        if json.loads(l)["input"].startswith("pointtask "))
    wants_none = sum(
        1 for l in kept
        if json.loads(l)["input"].startswith("pointtask ")
        and json.loads(l)["output"].split()[3] == "none")
    print(f"total {len(kept)} of {len(lines)}")
    print(f"tags {dict(sorted(tags.items()))}")
    print(f"topics {len(topics)}, min topic rows {min(topics.values())}, "
          f"max {max(topics.values())}")
    print(f"tones {dict(sorted(tones.items()))}")
    print(f"want-none {wants_none}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
