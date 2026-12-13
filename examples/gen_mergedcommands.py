#!/usr/bin/env python3
"""Build examples/mergedcommands.jsonl for the brain merge.

One corpus for the file + extractor brains, at John's direction
(2026-12-12 night): 512/1024 with more data, superseding the
design's staged small-first plan (stage 1a/1b). Size and data
change together; that is the attribution note.

Rows:
  - every original filecommands row, tagged `filetask`, intent
    and kind carried unchanged (1,677 rows; 1,464 seq2seq, 213
    label-only riding along for the classifier sidecar);
  - every original genericcommands row, tagged `slotstask`
    (2,531 seq2seq rows);
  - generated rows in the same declared shapes: templates are
    extracted from the originals (output values replaced by
    slots) and refilled from widened invented name/value pools,
    so variety scales instead of the same names being drilled.
    Generated rows carry NO intent/kind: the classifier sidecar
    must train on exactly the original labeled rows, unchanged.

Generated inputs are deduplicated against every original input
and against each other, and the invented pools exclude the
probe names used by the merge probes (mergeprobe_test.go), so
no probe line can appear verbatim in training.

Run from the repo root:  python3 examples/gen_mergedcommands.py
Deterministic (fixed seed).
"""
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "mergedcommands.jsonl"
TAGS = {"filetask", "slotstask"}

# Generated-row targets. Original seq2seq split is file 37% /
# extractor 63%; generated rows keep roughly that proportion.
GEN_FILE = 9000
GEN_SLOTS = 15000

# Probe names (mergeprobe_test.go) must never be generated.
PROBE_NAMES = {
    "zqxwvut", "plorvane", "quibnax", "trellune", "vexoril",
    "snarpwick",
}

# Invented-name pool: syllable-built stems, wide enough that
# repeats are rare at this corpus size. Extensions match the
# original file corpus's mix.
ONSETS = ["br", "cl", "dr", "fl", "gr", "kr", "pl", "pr", "sk",
          "sl", "sn", "st", "tr", "tw", "vr", "zr", "b", "d",
          "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t",
          "v", "w", "z", "sh", "th", "qu", "x"]
CORES = ["a", "e", "i", "o", "u", "ae", "ia", "io", "ou", "ei"]
CODAS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s",
         "t", "v", "x", "z", "nd", "nt", "rk", "lm", "st", "th",
         "sh", "ck", "ff", "ll", "nn", "rr", "ss"]
EXTS = ["txt"] * 5 + ["md"] * 4 + ["csv", "json", "log"]


def invented_stem(rng):
    parts = [rng.choice(ONSETS), rng.choice(CORES), rng.choice(CODAS)]
    if rng.random() < 0.55:
        parts += [rng.choice(CORES), rng.choice(CODAS)]
    stem = "".join(parts)
    r = rng.random()
    if r < 0.12:  # compound names: hyphen / underscore / digit tail
        stem += rng.choice(["-", "_"]) + "".join(
            [rng.choice(ONSETS), rng.choice(CORES), rng.choice(CODAS)])
    elif r < 0.2:
        stem += str(rng.randrange(2, 99))
    return stem


# Additional declared phrasing templates, same output formats
# as the originals. File templates yield one dotted filename;
# slot templates yield 1-3 bare values (quoted and extra-value
# shapes included, so the host's extra-value reporting has
# training support). No fence or probe line is used as a
# template.
EXTRA_FILE_SHAPES = [
    "please create <V> for me", "could you make <V>", "start a new file <V>",
    "i need a file named <V>", "add a file called <V>", "new file: <V>",
    "get rid of <V>", "erase <V> please", "please remove <V>",
    "delete <V> from my files", "trash the file <V>", "remove the document <V>",
    "make <V> please", "create the file <V>", "write this to <V>",
    "save it as <V> please", "could you delete the file <V>",
    "i want to create <V>", "please throw away <V>", "drop the file <V>",
]
EXTRA_SLOT_SHAPES = [
    'copy the archive from "<V>" to "<V>"', "move <V> into <V> please",
    "please send <V> to <V>", "put the songs from <V> in <V>",
    "copy everything from <V> to <V> and <V>",
    "move the photos from <V> to <V> and <V>",
    "send the report to <V> and <V>", "back up <V> to <V> and <V>",
    "find the file called <V>", "open the project named <V>",
    "load the playlist <V>", "tag the photos in <V>",
    "sort the documents in <V>", "archive the folder <V>",
    "rename <V> to <V>", "share <V> with <V>",
]


def templates(rows):
    """(shape, n_slots) from rows with outputs; shape has <V> slots."""
    seen = {}
    for r in rows:
        if not r.get("output"):
            continue
        shape = r["input"]
        for tok in r["output"].split():
            shape = shape.replace(tok, "<V>", 1)
        n = shape.count("<V>")
        if n == len(r["output"].split()) and n >= 1:
            seen[shape] = n
    return sorted(seen.items())


def generate(rng, shapes, count, make_value, seen_inputs):
    out = []
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > count * 50:
            raise SystemExit("generation starved: pools too narrow")
        shape, n = shapes[rng.randrange(len(shapes))]
        values = []
        while len(values) < n:
            v = make_value(rng)
            if v.split(".")[0] in PROBE_NAMES:
                continue
            if v not in values:
                values.append(v)
        line = shape
        for v in values:
            line = line.replace("<V>", v, 1)
        if line in seen_inputs:
            continue
        seen_inputs.add(line)
        out.append({"input": line, "output": " ".join(values)})
    return out


def main() -> int:
    rng = random.Random(20261212)
    sources = [
        ("filetask", ROOT / "examples" / "filecommands.jsonl"),
        ("slotstask", ROOT / "examples" / "genericcommands.jsonl"),
    ]
    originals = {}
    seen_inputs = set()
    rows = []
    for tag, path in sources:
        src = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        originals[tag] = src
        for row in src:
            if row["input"].split(" ", 1)[0] in TAGS:
                print(f"{path}: input already tagged: {row['input']!r}", file=sys.stderr)
                return 1
            seen_inputs.add(row["input"])
            tagged = dict(row)
            tagged["input"] = f"{tag} {row['input']}"
            rows.append(tagged)
        seq = sum(1 for r in src if r.get("output"))
        print(f"{tag}: {len(src)} original rows ({seq} seq2seq) from {path.name}")

    gen_file = generate(
        rng, templates(originals["filetask"]) + [(s, 1) for s in EXTRA_FILE_SHAPES], GEN_FILE,
        lambda r: f"{invented_stem(r)}.{r.choice(EXTS)}", seen_inputs)
    gen_slots = generate(
        rng, templates(originals["slotstask"]) + [(s, s.count("<V>")) for s in EXTRA_SLOT_SHAPES], GEN_SLOTS,
        invented_stem, seen_inputs)
    for tag, gen in [("filetask", gen_file), ("slotstask", gen_slots)]:
        for row in gen:
            rows.append({"input": f"{tag} {row['input']}", "output": row["output"]})
        print(f"{tag}: {len(gen)} generated rows")

    # No shuffle: originals keep their order (the sidecar's
    # labeled rows stay byte-identical, order included); the
    # trainer's split shuffles seq2seq rows itself.
    with OUT.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    seq_total = sum(1 for r in rows if r.get("output"))
    labeled = sum(1 for r in rows if r.get("intent"))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows, "
          f"{seq_total} seq2seq, {labeled} labeled (sidecar rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
