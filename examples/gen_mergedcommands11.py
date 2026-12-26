#!/usr/bin/env python3
"""Generate mergedcommands11.jsonl: EVERYTHING in one brain.

John (2026-12-25): "yeah i thought that was what we were
doing" / "add it and ill pull it down and restart i guess.
just make sure its everything". The merged corpora 6-10
left social/chat out: commandbrain did commands, point,
gist, tying, but conversation still lived in the shipped
chat brain -- two models, not the one big brain he asked
for. Corpus 11 fixes that, data-only plus one declared
job tag (brain.ChatTaskTag, same discipline as the other
tags; the user never types or sees it).

Mix: corpus 10 VERBATIM (42,208: command filetask/
slotstask 28,208, pointtask 5,000 want-heavy, gisttask
4,600, nexttask 3,400 incl. 2,400 synthesis tying,
sametask 1,000 balanced) + ALL of examples/pairs.jsonl
as chattask rows (7,866: 6,657 with a reply, 1,209
label-only intent rows that train the classifier sidecar
only, exactly as in the shipped chat corpus). Total
50,074. Shares: command 56%, conversation jobs 28%,
chat 16% -- adding chat dilutes command from two-thirds
to just over half, and no single job is a majority of
the reply-bearing rows except command taken together.
Chat replies keep the shipped brain's shape: social/
small talk answered directly, action lines answered as
understanding ("that's asking me to copy a file. I
follow you." -- understanding, not acting; acting stays
in filecmd/assistant/customcmd), code lines explained,
never fixed or written. intent/kind fields ride along
unchanged, so the intent sidecar now trains on chat +
command labels together (139 chat labels + command
labels) -- everything, classifier included.

Chat rows are NOT conversation-tag rows: single line,
augment applies (the shipped chat recipe augments too),
declared chattask token itself is protected. Leak
discipline differs for chat, honestly: pairs.jsonl is
the shipped social corpus and the judging conversations
were built from its template family, so generic lines
("thanks a lot", "what time is it") appear in both.
Dropping them would gut social (2,300 rows, 29%) to
protect a leak that does not exist: a chat reply gives
away neither a judging conversation's topic/want/tone
nor its gist. So chat is kept whole, the exact-overlap
count is printed, and the generator asserts no full
judging conversation (joined lines) appears in training
and the corpus-10 conversation rows still pass the
strict 0-exact / 0-5-gram check. Deterministic, seed
20261227.
Regenerate: python3 examples/gen_mergedcommands11.py
"""
import collections
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "gen8", os.path.join(HERE, "gen_mergedcommands8.py"))
gen8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen8)
gen3, gen2 = gen8.gen3, gen8.gen2

SEED = 20261227


def main():
    rng = random.Random(SEED)
    base = [json.loads(l) for l in
            open(os.path.join(HERE, "mergedcommands10.jsonl"))]
    pairs = [json.loads(l) for l in
             open(os.path.join(HERE, "pairs.jsonl"))]

    # Leak guard, same judging sets as corpus 10.
    bad = gen2.forbidden_lines()
    holdout = json.load(
        open(os.path.join(HERE, "pointtask-holdout.json")))["fresh"]
    bad |= {l.strip().lower() for h in holdout
            for l in h["lines"]}
    bad -= set(gen3.CORRECTIONS)
    guard = gen3.LeakGuard(bad)

    chat = []
    overlap = sum(1 for r in pairs
                  if r["input"].strip().lower() in bad)
    for r in pairs:
        row = {"input": "chattask " + r["input"]}
        if r.get("output"):
            row["output"] = r["output"]
        if r.get("intent"):
            row["intent"] = r["intent"]
        if r.get("kind"):
            row["kind"] = r["kind"]
        chat.append(row)

    rows = base + chat
    rng.shuffle(rows)
    with open(os.path.join(HERE, "mergedcommands11.jsonl"),
              "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Verify: corpus-10 conversation rows still pass the
    # strict check (command rows excluded, as in corpus
    # 10: merge probes reuse command lines by design),
    # and no full judging conversation appears anywhere.
    train_lines = set()
    for r in base:
        if r["input"].split()[0] in ("filetask", "slotstask"):
            continue
        body = r["input"].split(" ", 1)[1]
        for part in body.split(" otherconv "):
            for s in part.split(gen2.SEP):
                for t in s.split("userturn "):
                    if t.strip():
                        train_lines.add(t.strip().lower())
    exact = train_lines & bad
    gram_bad = [l for l in train_lines
                if gen3.ngrams(l.split()) & guard.grams]
    assert not exact, f"judging lines in training: {exact}"
    assert not gram_bad, f"5-gram leak: {gram_bad[:5]}"
    bodies = {r["input"].split(" ", 1)[1].lower() for r in rows}
    for h in holdout:
        joined = f" {gen2.SEP} ".join(
            l.strip().lower() for l in h["lines"])
        assert joined not in bodies, "judging conversation in training"

    shapes = collections.Counter(
        r["input"].split()[0] for r in rows)
    reply = collections.Counter(
        r["input"].split()[0] for r in rows if r.get("output"))
    labels = {r["intent"] for r in rows if r.get("intent")}
    print(f"total rows: {len(rows)}")
    print(f"by job tag: {dict(sorted(shapes.items()))}")
    print(f"reply-bearing by tag: {dict(sorted(reply.items()))}")
    print(f"chat rows kept {len(chat)} "
          f"({sum(1 for r in chat if r.get('output'))} reply, "
          f"{sum(1 for r in chat if not r.get('output'))} label-only); "
          f"{overlap} generic chat lines also appear inside "
          f"judging conversations (disclosed, not a leak: "
          f"chat replies carry no topic/want/tone/gist)")
    print(f"intent labels for sidecar: {len(labels)}")
    print("leak check: conversation rows 0 exact / 0 shared "
          "5-grams; no full judging conversation in training")


if __name__ == "__main__":
    main()
