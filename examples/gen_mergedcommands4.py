#!/usr/bin/env python3
"""Generate mergedcommands4.jsonl: mergedcommands.jsonl verbatim
(28,208 file+extractor rows) + 14,000 pointtask rows, harder
than corpus 3.

Why (corpus-3 final verdict, 2026-12-19): 12 epochs, loss
epoch 8=0.074, 9=0.0736 (best, saved), 10=0.079, 11=0.101,
12=0.096 — peaked at epoch 9, loss rose after. Epoch-9 best
judged: primary 18/42 all-three, tone 36 (bar 22/28;
champion 22, tally 16; epoch 4 was 9, epoch 8 was 17 with
topic 27 / want 30 / tone 37), fresh 56/120, novel 0/30,
cross-talk 6/12, unseen verbatim 3/10, extra-value failing.
John chose harder data + lower LR over wiring the champion.

Diagnosis driving corpus 4:
- Topic is the weak slot (27/42 at epoch 8): misses are
  near-neighbor labels (slice/struct, exported/parameter,
  queue/stack style confusions), so challengers are now
  drawn from declared confusable pairs most of the time,
  and several shapes carry thinner topic evidence
  (anchor1: one topic line against a challenger).
- Want errors split none-vs-action and near-neighbor
  wants; want-none share rises toward ~35% and wantchange
  pairs are drawn from confusable want pairs.
- Novel topics stay 0 — the unseen-label wall; not chased
  by leaking novel subjects into training.
- Cross-talk/unseen regressed as pointtask improved
  (shared-notebook crowding); command rows stay verbatim
  and pointtask share stays 14k/42k, so this corpus does
  not claim to fix crowding — lower LR is the other lever.

Diversity: corpus 3 had 11,187 unique lines. Corpus 4 adds
more sentence shapes plus optional context openers/closers
and more subject synonyms, so unique lines grow well past
that at the same row count. Old corpus-2-style rows drop
4,000 -> 2,000; hard rows rise 10,000 -> 12,000.

Leak discipline identical to corpus 3: exact / shared
5-word run / Jaccard >= 0.7 against all judging, probe,
fence, fresh+novel holdout lines rejected; final shipped
corpus verified 0 exact, 0 shared 5-grams. Regenerate:
python3 examples/gen_mergedcommands4.py
"""
import collections
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "gen3", os.path.join(HERE, "gen_mergedcommands3.py"))
gen3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen3)
gen2 = gen3.gen2

SEED = 20261219
TAG, SEP = gen2.TAG, gen2.SEP
N_HARD, N_OLD = 12000, 2000

# Declared confusable topic pairs: the near-neighbor misses.
CONFUSABLE = [
    ("explain_slice", "explain_array"),
    ("explain_slice", "explain_struct"),
    ("explain_struct", "explain_embedding"),
    ("explain_map", "explain_struct"),
    ("explain_queue", "explain_stack"),
    ("explain_goroutine", "explain_channel"),
    ("explain_channel", "explain_buffered_channel"),
    ("explain_channel", "explain_select"),
    ("explain_mutex", "explain_waitgroup"),
    ("explain_deadlock", "explain_race_condition"),
    ("explain_pointer", "explain_variable"),
    ("explain_parameter", "explain_variable"),
    ("explain_exported", "explain_parameter"),
    ("explain_exported", "explain_package"),
    ("explain_import", "explain_package"),
    ("explain_module", "explain_package"),
    ("explain_error", "explain_errors"),
    ("explain_panic", "explain_recover"),
    ("explain_defer", "explain_panic"),
    ("explain_for_loop", "explain_infinite_loop"),
    ("explain_if_else", "explain_switch"),
    ("explain_function", "explain_method"),
    ("explain_closure", "explain_function"),
    ("explain_interface", "explain_type"),
    ("explain_generics", "explain_type"),
    ("explain_conversion", "explain_type"),
    ("explain_string_rune", "explain_byte"),
    ("explain_make_new", "explain_zero_value"),
    ("explain_testing", "explain_benchmark"),
    ("explain_sorting", "explain_algorithm"),
    ("explain_http_server", "explain_file_io"),
    ("explain_reader", "explain_file_io"),
    ("explain_context", "explain_goroutine"),
    ("explain_scope", "explain_variable"),
    ("explain_constant", "explain_variable"),
    ("explain_enum", "explain_constant"),
    ("explain_main", "explain_package"),
    ("explain_comment", "explain_code"),
    ("explain_memory", "explain_garbage_collection"),
    ("explain_recursion", "explain_stack"),
    ("explain_templates", "explain_json"),
    ("explain_variadic", "explain_parameter"),
    ("explain_multiple_return", "explain_error"),
    ("define_word", "spell_word"),
    ("summarize_text", "translate_text"),
    ("find_recipe", "food_talk"),
    ("ask_files_here", "find_file_location"),
    ("ask_directory", "ask_files_here"),
    ("ask_branch", "ask_status"),
    ("work_talk", "hobby_talk"),
    ("media_talk", "hobby_talk"),
]
CONF = collections.defaultdict(set)
for a, b in CONFUSABLE:
    CONF[a].add(b)
    CONF[b].add(a)

CONFUSABLE_WANTS = [
    ("backup_files", "backup_photos"),
    ("backup_files", "sync_data"),
    ("sync_data", "sync_notes"),
    ("clean_files", "clean_downloads"),
    ("compress_files", "compress_logs"),
    ("copy_file", "move_file"),
    ("create_file", "create_folder"),
    ("delete_file", "empty_trash"),
    ("list_files", "ask_files_here"),
    ("set_reminder", "set_timer"),
    ("play_music", "play_game"),
    ("book_travel", "reserve_table"),
    ("order_food", "grocery_list"),
    ("rename_photos", "backup_photos"),
    ("build_server", "deploy_site"),
    ("download_file", "copy_file"),
    ("send_message", "set_reminder"),
]
CONF_WANT = collections.defaultdict(set)
for a, b in CONFUSABLE_WANTS:
    CONF_WANT[a].add(b)
    CONF_WANT[b].add(a)

# Extra subject synonyms, layered over corpus 3's.
EXTRA_SUBJECTS = {
    "explain_slice": ["slice headers", "appending to slices",
                      "slice capacity"],
    "explain_struct": ["struct fields", "defining a struct"],
    "explain_queue": ["queue order", "waiting in line order"],
    "explain_stack": ["stack order", "pushing and popping"],
    "explain_parameter": ["arguments versus parameters",
                          "what a function receives"],
    "explain_exported": ["public versus private names",
                         "capital letters in go"],
    "explain_channel": ["sending on channels",
                        "receiving from channels"],
    "explain_goroutine": ["lightweight threads",
                          "concurrent functions"],
    "explain_mutex": ["locking shared data", "mutex locks"],
    "explain_pointer": ["memory addresses", "dereferencing"],
    "explain_interface": ["interface satisfaction",
                          "method sets"],
    "explain_error": ["the error type", "nil errors"],
    "explain_module": ["go dot mod", "versioned dependencies"],
    "explain_algorithm": ["big o thinking", "choosing an approach"],
    "explain_deadlock": ["stuck programs", "circular waiting"],
    "explain_scope": ["where names are visible",
                      "inner and outer scope"],
    "explain_import": ["import blocks", "unused imports"],
    "explain_generics": ["type parameters in practice",
                         "generic functions"],
    "explain_testing": ["table tests", "test files"],
    "explain_file_io": ["opening files", "closing files"],
    "explain_http_server": ["handling requests",
                            "routes and handlers"],
    "explain_garbage_collection": ["memory cleanup",
                                   "the collector running"],
    "explain_recursion": ["base cases", "functions calling themselves"],
    "explain_closure": ["captured variables", "functions as values"],
    "explain_defer": ["cleanup calls", "defer order"],
    "explain_panic": ["crashing programs", "stack traces"],
    "explain_map": ["key value lookups", "map entries"],
    "explain_array": ["fixed size arrays", "array lengths"],
    "explain_string_rune": ["unicode characters", "byte versus rune"],
    "explain_context": ["cancellation signals", "deadlines in code"],
    "explain_select": ["waiting on channels", "select cases"],
    "explain_switch": ["case statements", "fallthrough"],
    "explain_json": ["marshaling data", "json tags"],
    "explain_templates": ["rendering templates", "template actions"],
    "explain_benchmark": ["timing code", "performance tests"],
    "explain_sorting": ["ordering items", "comparing values"],
    "explain_conversion": ["casting values", "converting types"],
    "explain_variable": ["declaring variables", "short declarations"],
    "explain_constant": ["const declarations", "fixed values"],
    "explain_function": ["function signatures", "returning values"],
    "explain_method": ["receivers", "methods versus functions"],
    "explain_type": ["named types", "underlying types"],
    "explain_embedding": ["promoted fields", "composition in go"],
    "explain_waitgroup": ["waiting for goroutines", "done counters"],
    "explain_race_condition": ["concurrent access", "race detector"],
    "explain_buffered_channel": ["channel buffers", "blocking sends"],
    "explain_zero_value": ["default values", "empty values"],
    "explain_make_new": ["allocating with make", "new versus make"],
    "explain_multiple_return": ["two return values", "comma ok idiom"],
    "explain_variadic": ["variable arguments", "dot dot dot parameters"],
    "explain_comment": ["comment style", "documenting code"],
    "explain_memory": ["heap allocations", "memory leaks"],
    "explain_compiler": ["build errors", "compile times"],
    "explain_package": ["package names", "organizing packages"],
    "explain_main": ["program entry point", "package main"],
    "explain_enum": ["iota values", "constant groups"],
    "explain_reader": ["reading streams", "reader contracts"],
    "explain_branch": ["conditional paths", "branching logic"],
    "explain_if_else": ["conditions in code", "else chains"],
    "explain_for_loop": ["loop conditions", "range loops"],
    "explain_infinite_loop": ["loops without exits", "hanging loops"],
    "explain_keyword": ["reserved words", "language keywords"],
    "explain_directory": ["folder paths", "nested folders"],
    "explain_bug": ["tracking down bugs", "broken behavior"],
    "explain_statement": ["simple statements", "statement order"],
    "explain_printing": ["fmt verbs", "printing values"],
    "explain_code": ["code structure", "how programs read"],
    "define_word": ["what words mean", "vocabulary"],
    "spell_word": ["correct spelling", "letter order"],
    "convert_units": ["miles and kilometers", "temperature conversion"],
    "math_help": ["adding fractions", "percentages"],
    "summarize_text": ["shortening articles", "main points of text"],
    "translate_text": ["other languages", "word for word translation"],
    "find_recipe": ["dinner ideas", "cooking steps"],
    "find_place": ["nearby shops", "places to go"],
    "find_directions": ["routes somewhere", "which way to drive"],
    "find_file_location": ["lost files", "where things were saved"],
    "ask_time": ["the current time", "time zones"],
    "ask_status": ["progress so far", "where things stand"],
    "ask_branch": ["branch names", "switching branches"],
    "search_web": ["looking things up", "web results"],
    "work_talk": ["the workday", "coworkers and shifts"],
    "hobby_talk": ["weekend hobbies", "free time projects"],
    "food_talk": ["meals and snacks", "eating well"],
    "pet_talk": ["dogs and cats", "pet care"],
    "media_talk": ["songs and shows", "movies lately"],
    "weather_talk": ["rain and snow", "forecasts"],
}

# More sentence shapes than corpus 3, plus optional context
# openers/closers for combinatorial unique-line growth.
TEMPLATES4 = gen3.TEMPLATES + [
    "what part of {s} should i learn first",
    "how do i tell if {s} is my problem",
    "is {s} overkill for a beginner project",
    "what does {s} look like in real code",
    "can you compare {s} with {o} side by side",
    "which one wins, {s} or {o}",
    "i chose {o} but maybe {s} fits better",
    "the docs on {s} confused me more",
    "what would break first, {s} or {o}",
    "how much {s} is too much",
    "does {s} play well with {o}",
    "when people say {s} what do they mean",
    "is my understanding of {s} backwards",
    "what is a sign i need {s}",
    "how would a senior dev use {s}",
    "teach me {s} with a story",
    "what are the rules of {s}",
    "where do i even start with {s}",
    "can {s} be tested easily",
    "what does good {s} look like",
    "how often does {s} come up",
    "is {s} a beginner topic or later",
    "what surprised you about {s}",
    "does {s} have hidden costs",
    "how do i debug {s} problems",
    "what should i practice for {s}",
    "is there a checklist for {s}",
    "why do tutorials skip {s}",
    "what happens if {s} and {o} collide",
    "can i avoid {s} entirely",
    "how does {s} feel to use daily",
    "what is the smallest useful {s}",
    "does {s} need special setup",
    "how would you explain {s} to a kid",
    "what vocabulary goes with {s}",
    "is {s} mostly naming things",
    "when is {s} a code smell",
    "what questions should i ask about {s}",
    "how deep is the {s} rabbit hole",
    "can {s} wait until later",
]
OPENERS = ["", "", "", "ok so ", "quick question, ",
           "thinking out loud, ", "before i forget, ",
           "random thought, ", "hmm, ", "so anyway, ",
           "one thing, ", "curious here, "]
CLOSERS = ["", "", "", " today", " in practice",
           " for beginners", " without jargon",
           " step by step", " in my project"]

FOLLOWUPS4 = gen3.FOLLOWUPS + [
    "and how would i test that",
    "what would you do instead",
    "is that a big deal or minor",
    "how sure are you about that",
    "what else should i know",
    "does size change the answer",
    "what if i am wrong about that",
    "where does that leave me",
]

TONE_LINES4 = {k: list(v) for k, v in gen3.TONE_LINES.items()}
TONE_LINES4["feelings"] += [
    "i feel steadier after a walk",
    "feeling scattered this afternoon",
    "my energy dipped after work",
    "i feel quietly determined tonight",
    "feeling nostalgic for some reason",
    "i am wound up but okay",
    "my focus feels sharper today",
    "i feel tender about this week",
]
TONE_LINES4["thanks"] += [
    "thanks, that unblocked me",
    "thank you for the example",
    "appreciate the quick answer",
    "thanks, much clearer now",
    "grateful you stuck with me",
    "thank you, that landed",
]
TONE_LINES4["apology"] += [
    "sorry, i lost the thread",
    "my bad for the detour",
    "sorry, that came out wrong",
    "apologies for the delay",
]
TONE_LINES4["compliment"] += [
    "that was a clean explanation",
    "you have a gift for examples",
    "brilliant, that clicked",
    "well put, seriously",
]
# Want-none rises: none 0.35, feelings/thanks 0.22 each.
TONE_WEIGHTS4 = [("none", 0.35), ("feelings", 0.22),
                 ("thanks", 0.22), ("apology", 0.105),
                 ("compliment", 0.105)]


def subjects4(topic):
    return gen3.subjects(topic) + EXTRA_SUBJECTS.get(topic, [])


class Hard4(gen3.Hard):
    def challenger(self, topic):
        conf = [t for t in CONF.get(topic, [])
                if t in self.topics]
        if conf and self.rng.random() < 0.65:
            return self.rng.choice(conf)
        return self.rng.choice(
            [t for t in self.topics if t != topic])

    def topic_line(self, topic):
        for _ in range(40):
            pool = [l for l in self.pools.get(topic, [])
                    if l not in self.used]
            if pool and self.rng.random() < 0.35:
                line = self.rng.choice(pool)
            else:
                s = self.rng.choice(subjects4(topic))
                other = self.challenger(topic)
                o = self.rng.choice(subjects4(other))
                line = self.rng.choice(TEMPLATES4).format(
                    s=s, o=o)
                line = (self.rng.choice(OPENERS) + line
                        + self.rng.choice(CLOSERS))
            if line not in self.used and self.guard.clean(line):
                self.used.add(line)
                return line
        return None

    def tone_line(self, tone):
        for _ in range(30):
            if self.rng.random() < 0.65:
                line = self.rng.choice(TONE_LINES4[tone])
            else:
                pool = [l for l in self.pools.get(tone, [])
                        if l not in self.used]
                if not pool:
                    continue
                line = self.rng.choice(pool)
            if line not in self.used and self.guard.clean(line):
                self.used.add(line)
                return line
        return None

    def pick_tone(self):
        r, acc = self.rng.random(), 0.0
        for tone, p in TONE_WEIGHTS4:
            acc += p
            if r < acc:
                return tone
        return "none"

    def add_want_tone(self, lines, want_p=0.78):
        return super().add_want_tone(lines, want_p=want_p)

    def conv(self, shape):
        rng = self.rng
        self.used = set()
        topic = rng.choice(self.topics + ["ask_files_here"] * 2)
        other = self.challenger(topic)
        want = tone = "none"
        if shape == "anchor1":
            # Thinnest evidence: one topic line, a confusable
            # challenger, a neutral follow-up.
            lines = self.topic_lines(topic, 1)
            lines += self.topic_lines(other, 1)
            lines.append(rng.choice(FOLLOWUPS4))
            lines += self.topic_lines(topic, 1)
            rng.shuffle(lines[:2])
            want, tone = self.add_want_tone(lines, want_p=0.72)
        elif shape == "nearduel":
            # Equal evidence, confusable pair, declared topic
            # gets the closing line.
            a = self.topic_lines(topic, 2)
            b = self.topic_lines(other, 2)
            lines = [b[0], a[0], b[1], a[1]] if len(a) == 2 \
                and len(b) == 2 else a + b
            want, tone = self.add_want_tone(lines, want_p=0.78)
        elif shape == "wantnone":
            # Talk only; command-flavored words may appear in
            # topic lines but no action is requested.
            lines = self.topic_lines(topic, rng.randint(2, 3))
            if rng.random() < 0.5:
                lines.append(rng.choice(FOLLOWUPS4))
            tone = self.pick_tone()
            if tone != "none":
                line = self.tone_line(tone)
                if line:
                    lines.insert(
                        rng.randrange(len(lines) + 1), line)
                else:
                    tone = "none"
        elif shape == "wantduel":
            lines = self.topic_lines(topic, rng.randint(2, 3))
            w1 = rng.choice(self.wants)
            conf = [w for w in CONF_WANT.get(w1, [])
                    if w in self.wants]
            w2 = rng.choice(conf) if conf else rng.choice(
                [w for w in self.wants if w != w1])
            l1, l2 = self.want_line(w1), self.want_line(w2)
            if not (l1 and l2):
                return None
            lines.insert(1, l1)
            lines.append(l2)
            want = w2
            tone = self.pick_tone()
            if tone != "none":
                line = self.tone_line(tone)
                if line:
                    lines.insert(
                        rng.randrange(len(lines)), line)
                else:
                    tone = "none"
        else:
            # Corpus-3 shapes, but challenger/want/tone
            # behavior comes from this class via overrides;
            # re-dispatch through a shim: temporarily swap
            # rng.choice target by calling parent conv with
            # shape and accepting its random challenger.
            return super().conv(shape)
        if len(lines) < 2 or len(lines) > 8:
            return None
        return lines, {"topic": topic, "want": want,
                       "tone": tone}


HARD_SHAPES4 = [
    ("anchor1", 1600), ("nearduel", 1600),
    ("wantnone", 1200), ("wantduel", 1000),
    ("anchor2", 1200), ("shift", 1000), ("gray", 900),
    ("plain", 800), ("compete", 700), ("digression", 600),
    ("correction", 600), ("tonearc", 500), ("short", 300),
]
assert sum(n for _, n in HARD_SHAPES4) == N_HARD


def main():
    bad = gen2.forbidden_lines()
    holdout = json.load(
        open("examples/pointtask-holdout.json"))["fresh"]
    bad |= {l.strip().lower() for h in holdout
            for l in h["lines"]}
    bad -= set(gen3.CORRECTIONS)
    train, reserved, topics, wants, tones = gen2.load_pools(bad)
    if "explain_parameter" not in topics:
        topics = sorted(topics + ["explain_parameter"])
    cmd_pool = gen2.merged_command_pool(bad)
    guard = gen3.LeakGuard(bad)
    rng = random.Random(SEED)

    rows, seen = [], set()
    shape_counts = collections.Counter()

    hard = Hard4(rng, train, topics, wants, cmd_pool, guard)
    for shape, count in HARD_SHAPES4:
        made, guard_n = 0, 0
        while made < count:
            guard_n += 1
            if guard_n > count * 60:
                raise SystemExit(f"cannot fill {shape}")
            got = hard.conv(shape)
            if not got:
                continue
            lines, point = got
            key = tuple(lines)
            if key in seen:
                continue
            seen.add(key)
            rows.append((lines, point))
            shape_counts[shape] += 1
            made += 1

    old_total = sum(n for _, n in gen2.SHAPES)
    for shape, count in gen2.SHAPES:
        want_n = round(N_OLD * count / old_total)
        made, guard_n = 0, 0
        while made < want_n:
            guard_n += 1
            if guard_n > want_n * 60:
                raise SystemExit(f"cannot fill old {shape}")
            got = gen2.make_conv(rng, train, topics, wants,
                                 tones, cmd_pool, shape)
            if not got:
                continue
            lines, point = got
            if any(not guard.clean(l) for l in lines
                   if l not in gen2.CORRECTIONS):
                continue
            key = tuple(lines)
            if key in seen:
                continue
            seen.add(key)
            rows.append((lines, point))
            shape_counts["old-" + shape] += 1
            made += 1

    rng.shuffle(rows)
    point_rows = [{
        "input": TAG + " " + f" {SEP} ".join(lines),
        "output": (f"topic {p['topic']} want {p['want']} "
                   f"tone {p['tone']}"),
    } for lines, p in rows]

    merged = open("examples/mergedcommands.jsonl").read()
    assert merged.endswith("\n")
    with open("examples/mergedcommands4.jsonl", "w") as f:
        f.write(merged)
        for r in point_rows:
            f.write(json.dumps(r) + "\n")

    train_lines = set()
    for lines, _ in rows:
        train_lines.update(lines)
    exact = train_lines & bad
    gram_bad = [l for l in train_lines
                if gen3.ngrams(l.split()) & guard.grams]
    assert not exact, f"judging lines in training: {exact}"
    assert not gram_bad, f"5-gram leak: {gram_bad[:5]}"

    tc = collections.Counter(p["topic"] for _, p in rows)
    wc = collections.Counter(p["want"] for _, p in rows)
    toc = collections.Counter(p["tone"] for _, p in rows)
    print(f"merged rows verbatim: {merged.count(chr(10))}")
    print(f"point rows: {len(point_rows)} "
          f"shapes={dict(shape_counts)}")
    print(f"topics {len(tc)}/{len(topics)} "
          f"min {min(tc.values())} max {max(tc.values())} "
          f"thin<80: {sorted(t for t, c in tc.items() if c < 80)}")
    for t in ("explain_module", "explain_queue",
              "explain_parameter", "explain_algorithm",
              "explain_comment", "explain_stack",
              "explain_deadlock", "explain_garbage_collection",
              "explain_file_io", "explain_slice",
              "explain_struct"):
        print(f"  {t}: {tc[t]}")
    print(f"want-none {wc['none']} "
          f"({wc['none']/len(rows):.1%}) wants {len(wc)-1}")
    print(f"tone {dict(toc)}")
    print(f"unique lines {len(train_lines)} "
          f"leak rejects {dict(guard.rejected)}")
    print("leak check: 0 exact, 0 shared 5-grams vs all "
          "judging/probe/fence/holdout lines")


if __name__ == "__main__":
    main()
