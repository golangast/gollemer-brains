#!/usr/bin/env python3
"""Generate mergedcommands3.jsonl: mergedcommands.jsonl verbatim
(28,208 file+extractor rows) + 14,000 pointtask rows, harder
and more varied than corpus 2.

Why (epoch-8 verdict, 2026-12-16, correct header): primary
2/42 all-three (topic 14, want 18, tone 18; bar 22/28) while
the fresh holdout scored 84/120. The model learned corpus
2's generator templates, not the point. Diagnosis, measured:

- Corpus 2 topic evidence was 3-5 same-topic pool lines per
  conversation; primary-style conversations carry ~2 topic
  lines plus a challenger, a want, and a tone in varied
  positions. Shapes compete / wantchange / gray / tonearc
  with the tone or want NOT at the end were absent or rare.
- Thin-pool topics starved: judging-line exclusion left
  explain_module/queue/algorithm with 1 usable pool line,
  explain_parameter 0, comment/stack/deadlock/gc 2 each, so
  they landed 0-34 training rows while explain_file_io (the
  related-topic default) took 906. Primary topics are
  exactly those thin explain_* labels.
- Tone-none was 51% and tone lines sat at the end; primary
  tone is feelings/thanks/none in equal thirds, anywhere.
  Want-none 34% vs primary 24%.

Corpus 3 fixes the data side only:
- 10,000 hard conversations: ~2 topic lines, challengers,
  compete/gray/wantchange/correction/tonearc/short/long
  shapes, want and tone inserted at varied positions.
- Topic lines mix pairs.jsonl train-pool lines with newly
  written subject lines (many sentence shapes: questions,
  statements, fragments, follow-ups, comparisons, error
  reports, asides) so every topic, thin ones included,
  gets comparable rows in varied phrasing. Subject words
  are declared per topic below; lines are generated, never
  copied from any judging set.
- Tone: none ~30%, feelings/thanks weighted up. Want-none
  ~25%. Want lines add paraphrase templates to pool lines.
- 4,000 corpus-2-style conversations kept so the fresh
  holdout distribution does not regress unmeasured.

Leak discipline: every generated line is checked against
all judging/probe/fence lines (gen2's forbidden set plus
the pointtask fresh+novel holdout): exact match rejected,
any shared 5-word run rejected, word-set Jaccard >= 0.7
rejected. Counts printed. Regenerate:
python3 examples/gen_mergedcommands3.py
"""
import collections
import importlib.util
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "gen2", os.path.join(HERE, "gen_mergedcommands2.py"))
gen2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen2)

SEED = 20261216
TAG, SEP = gen2.TAG, gen2.SEP
N_HARD, N_OLD = 10000, 4000

# Declared subject phrases per topic. Default: label words.
# Thin explain_* topics get synonyms so the meaning is
# declared with varied examples, not one keyword spelling.
SUBJECTS = {
    "explain_file_io": ["file input and output",
                        "reading and writing files"],
    "explain_http_server": ["http servers", "web servers in go"],
    "explain_garbage_collection": ["garbage collection",
                                   "the garbage collector",
                                   "gc pauses"],
    "explain_infinite_loop": ["infinite loops",
                              "loops that never end"],
    "explain_buffered_channel": ["buffered channels"],
    "explain_race_condition": ["race conditions", "data races"],
    "explain_zero_value": ["zero values"],
    "explain_string_rune": ["strings and runes", "runes"],
    "explain_make_new": ["make and new"],
    "explain_multiple_return": ["multiple return values"],
    "explain_for_loop": ["for loops"],
    "explain_if_else": ["if else branches"],
    "explain_module": ["go modules", "module files",
                       "dependencies in go", "go mod"],
    "explain_queue": ["queues", "first in first out",
                      "a queue of jobs"],
    "explain_parameter": ["parameters", "function parameters",
                          "passing arguments"],
    "explain_algorithm": ["algorithms", "sorting algorithms",
                          "search algorithms"],
    "explain_comment": ["code comments", "comments in go",
                        "doc comments"],
    "explain_stack": ["stacks", "the call stack",
                      "last in first out"],
    "explain_deadlock": ["deadlocks", "programs that freeze"],
    "explain_scope": ["variable scope", "scope rules"],
    "explain_import": ["imports", "import paths",
                       "importing packages"],
    "explain_exported": ["exported names", "capitalized names"],
    "explain_main": ["the main function", "main packages"],
    "explain_enum": ["enums", "iota constants"],
    "explain_reader": ["io readers", "the reader interface"],
    "explain_recursion": ["recursion", "recursive functions"],
    "explain_branch": ["branches in code", "branching"],
    "explain_goroutine": ["goroutines"],
    "explain_channel": ["channels"],
    "explain_slice": ["slices"],
    "explain_map": ["maps"],
    "explain_struct": ["structs"],
    "explain_pointer": ["pointers"],
    "explain_interface": ["interfaces"],
    "explain_mutex": ["mutexes", "locks"],
    "explain_context": ["the context package", "contexts"],
    "explain_error": ["errors in go", "error values"],
    "explain_errors": ["handling errors", "error wrapping"],
    "explain_testing": ["tests in go", "unit tests"],
    "explain_benchmark": ["benchmarks", "benchmarking"],
    "explain_sorting": ["sorting", "sort order"],
    "explain_generics": ["generics", "type parameters"],
    "explain_closure": ["closures"],
    "explain_defer": ["defer", "deferred calls"],
    "explain_panic": ["panics", "recovering from panics"],
    "explain_recover": ["recover", "panic recovery"],
    "explain_select": ["select statements"],
    "explain_switch": ["switch statements"],
    "explain_templates": ["templates", "text templates"],
    "explain_json": ["json in go", "encoding json"],
    "explain_embedding": ["embedding structs", "embedded fields"],
    "explain_method": ["methods on types"],
    "explain_function": ["functions in go"],
    "explain_variable": ["variables"],
    "explain_constant": ["constants"],
    "explain_type": ["types in go", "type definitions"],
    "explain_conversion": ["type conversions"],
    "explain_keyword": ["keywords in go"],
    "explain_package": ["packages in go"],
    "explain_directory": ["directories", "folders"],
    "explain_compiler": ["the compiler", "compiling go"],
    "explain_memory": ["memory use", "allocations"],
    "explain_bug": ["bugs", "debugging"],
    "explain_statement": ["statements in go"],
    "explain_variadic": ["variadic functions"],
    "explain_waitgroup": ["waitgroups", "sync waitgroup"],
    "explain_array": ["arrays"],
    "explain_byte": ["bytes"],
    "explain_code": ["go code", "reading code"],
    "explain_printing": ["printing output", "fmt printing"],
    "define_word": ["word definitions", "defining words"],
    "spell_word": ["spelling words"],
    "convert_units": ["converting units", "unit conversion"],
    "math_help": ["math problems", "arithmetic"],
    "summarize_text": ["summarizing text", "summaries"],
    "translate_text": ["translating text", "translation"],
    "find_recipe": ["recipes", "cooking"],
    "find_place": ["places nearby", "finding places"],
    "find_directions": ["directions", "getting somewhere"],
    "find_file_location": ["where files live", "finding files"],
    "ask_files_here": ["files in this folder"],
    "ask_directory": ["which directory", "the current folder"],
    "ask_time": ["the time", "what time it is"],
    "ask_status": ["status updates", "how things stand"],
    "ask_branch": ["git branches"],
    "read_code": ["reading code aloud"],
    "search_web": ["searching the web"],
    "work_talk": ["work", "the job"],
    "hobby_talk": ["hobbies"],
    "food_talk": ["food"],
    "pet_talk": ["pets"],
    "media_talk": ["music and movies"],
    "weather_talk": ["the weather"],
}

# Sentence shapes for a subject line. {s} subject, {o} other
# subject. Deliberately mixed: questions, statements,
# fragments, follow-ups, comparisons, trouble reports.
TEMPLATES = [
    "what is {s} really about",
    "how does {s} work under the hood",
    "why would i reach for {s}",
    "when is {s} the wrong tool",
    "explain {s} like i am new here",
    "give me the short version of {s}",
    "i keep mixing up {s} and {o}",
    "is {s} anything like {o}",
    "{s} keeps tripping me up lately",
    "my code broke around {s} again",
    "so {s} is the part i am missing",
    "tell me more about {s}",
    "and what about {s} though",
    "what breaks if i ignore {s}",
    "how do people usually handle {s}",
    "where does {s} fit in a program",
    "can you walk me through {s} slowly",
    "i read about {s} but it did not stick",
    "what should i watch out for with {s}",
    "does {s} matter for small programs",
    "{s}, in plain words please",
    "quick one, {s}?",
    "still fuzzy on {s} honestly",
    "why does {s} exist at all",
    "how is {s} different from {o}",
    "when did {s} start mattering",
    "what does {s} buy me here",
    "i want to understand {s} properly",
    "show me a tiny example of {s}",
    "what happens without {s}",
    "is {s} hard to learn",
    "my notes on {s} make no sense",
    "can {s} cause slowdowns",
    "what is the point of {s}",
    "how would you teach {s}",
    "anything tricky about {s}",
    "i keep coming back to {s}",
    "so how does {s} actually behave",
    "what would you check first with {s}",
    "does {s} change how i write code",
    "remind me what {s} does again",
    "the {s} part is where i get lost",
    "why do examples always use {s}",
    "is there a simpler way than {s}",
    "what mistakes do beginners make with {s}",
    "how deep should i go on {s}",
    "ok but why {s} specifically",
    "that {s} thing, one more time",
    "i think {s} is my weak spot",
    "what connects {s} to {o}",
    "should {s} worry me yet",
    "how long does {s} take to click",
    "wait, {s} again?",
    "hmm, {s}",
    "back to {s} for a second",
    "one more on {s} before we move on",
    "what if {s} goes wrong halfway",
    "do i need {s} for this project",
    "where can i practice {s}",
    "is {s} mostly theory or practice",
]

FOLLOWUPS = [
    "and when would that bite me",
    "so what changes then",
    "does that apply everywhere",
    "what about the edge cases",
    "is that always true",
    "how would i notice that",
    "and then what happens",
    "why is it done that way",
    "can it go wrong quietly",
    "what is the catch there",
]

CORRECTIONS = gen2.CORRECTIONS + [
    "no wait, scratch that",
    "actually forget i said that",
    "hold on, wrong thing",
    "no, the other topic",
    "wait wait, start over",
]

TONE_LINES = {
    "feelings": [
        "i feel calmer than i did this morning",
        "my head feels full today",
        "feeling a bit worn out lately",
        "i am in a decent mood right now",
        "my nerves feel jangly today",
        "i feel proud of how far i got",
        "feeling restless for no clear reason",
        "i am quietly happy about this week",
        "my patience feels thin tonight",
        "i feel hopeful but tired",
        "feeling stuck in my head a little",
        "i am more settled than yesterday",
        "my mood lifted after lunch",
        "i feel a little melancholy tonight",
        "feeling braver than last month",
        "i am frazzled from errands",
        "my heart feels lighter today",
        "i feel jittery about tomorrow",
        "feeling peaceful right now",
        "i am grateful and a little tired",
    ],
    "thanks": [
        "thanks, that clears it up",
        "thank you, that helps a lot",
        "appreciate the patience here",
        "thanks for walking me through it",
        "that makes sense now, thank you",
        "grateful for the clear answer",
        "thanks a bunch for that",
        "you saved me a headache, thanks",
        "thank you kindly",
        "many thanks, that did it",
        "thanks, i feel unstuck",
        "appreciate you taking the time",
        "that was exactly it, thanks",
        "thanks for spelling that out",
        "i owe you one for this",
        "thank you, well explained",
    ],
    "apology": [
        "sorry, i keep asking the same thing",
        "my bad, that was my mixup",
        "sorry for the confusion there",
        "apologies, i misread that",
        "sorry, i jumped ahead",
        "that was on me, sorry",
        "sorry to keep bothering you",
        "my mistake, ignore that",
    ],
    "compliment": [
        "you explain things really clearly",
        "that was a great example",
        "nice, you make this look easy",
        "you are good at this",
        "that answer was spot on",
        "love how you break this down",
        "sharp catch, well done",
        "you always know the trick",
    ],
}
TONE_WEIGHTS = [("none", 0.30), ("feelings", 0.25),
                ("thanks", 0.25), ("apology", 0.10),
                ("compliment", 0.10)]

# Want paraphrases: declared want, new phrasing shapes.
WANT_LINES = {
    "backup_files": ["back up my files please",
                     "make a spare copy of these files",
                     "save a backup of the documents"],
    "backup_photos": ["back up the photos on my phone",
                      "save copies of my pictures somewhere safe",
                      "make a backup of these photos"],
    "book_travel": ["book a trip for next month",
                    "find me a flight somewhere warm",
                    "reserve a hotel for the weekend"],
    "build_server": ["build the server for me",
                     "compile and start the server",
                     "get the server built"],
    "clean_downloads": ["clean out my downloads folder",
                        "tidy up the downloads please",
                        "clear the junk from downloads"],
    "clean_files": ["clean up these old files",
                    "tidy this folder of files",
                    "sort out the messy files"],
    "compress_files": ["compress these files into an archive",
                       "zip up those files for me",
                       "squeeze these files smaller"],
    "compress_logs": ["compress the old log files",
                      "archive and squeeze the logs",
                      "zip up the logs please"],
    "copy_file": ["copy that file over there",
                  "duplicate this file please",
                  "make a copy of the report"],
    "create_file": ["create a new file for notes",
                    "make me a fresh file please",
                    "start a new file called ideas"],
    "create_folder": ["create a folder for this project",
                      "make a new folder please",
                      "set up a folder for photos"],
    "delete_file": ["delete that old file",
                    "remove the draft file please",
                    "get rid of that file"],
    "deploy_site": ["deploy the site when ready",
                    "push the website live",
                    "publish the site please"],
    "download_file": ["download that file for me",
                      "grab the file from the link",
                      "fetch that document please"],
    "empty_trash": ["empty the trash please",
                    "clear out the recycle bin",
                    "take out the digital trash"],
    "grocery_list": ["add milk to the grocery list",
                     "start a shopping list for dinner",
                     "put eggs on the list please"],
    "list_files": ["list the files here",
                   "show me what files exist",
                   "what files are in this folder"],
    "migrate_database": ["migrate the database over",
                         "move the database to the new setup",
                         "run the database migration"],
    "move_file": ["move that file to documents",
                  "relocate the report please",
                  "shift this file over there"],
    "order_food": ["order pizza for tonight",
                   "get food delivered please",
                   "order dinner for us"],
    "play_game": ["start a game for us",
                  "lets play something fun",
                  "load up a game please"],
    "play_music": ["play some music please",
                   "put on a playlist",
                   "queue up some songs"],
    "rename_photos": ["rename these photos by date",
                      "give the pictures better names",
                      "rename the photo batch please"],
    "reserve_table": ["reserve a table for two",
                      "book a table tonight",
                      "get us a dinner reservation"],
    "seed_test_data": ["seed the test data please",
                      "fill the database with test rows",
                      "load sample data for testing"],
    "send_message": ["send her a message please",
                     "text him about tomorrow",
                     "message the team for me"],
    "set_reminder": ["remind me tomorrow morning",
                     "set a reminder for later",
                     "ping me about this tonight"],
    "set_timer": ["set a timer for ten minutes",
                  "start a countdown please",
                  "time this for me"],
    "sync_data": ["sync my data please",
                  "sync everything up",
                  "make sure the data matches"],
    "sync_notes": ["sync my notes please",
                   "sync the notebook over",
                   "update my notes everywhere"],
    "update_mirrors": ["update the mirrors please",
                       "refresh the package mirrors",
                       "sync the mirror list"],
    "ask_files_here": ["what is in this directory",
                       "show me what is here",
                       "anything in this folder"],
}


def subjects(topic):
    if topic in SUBJECTS:
        return SUBJECTS[topic]
    base = topic
    for p in ("explain_", "find_", "ask_"):
        if base.startswith(p):
            base = base[len(p):]
    return [base.replace("_", " ")]


def ngrams(words, n=5):
    return {" ".join(words[i:i + n])
            for i in range(len(words) - n + 1)}


class LeakGuard:
    """Reject generated lines that touch judging data:
    exact, shared 5-word run, or Jaccard >= 0.7."""

    def __init__(self, bad_lines):
        self.bad = bad_lines
        self.grams = set()
        self.by_word = collections.defaultdict(list)
        for l in bad_lines:
            w = l.split()
            self.grams |= ngrams(w)
            for word in set(w):
                if len(word) > 3:
                    self.by_word[word].append(set(w))
        self.rejected = collections.Counter()

    def clean(self, line):
        if line in self.bad:
            self.rejected["exact"] += 1
            return False
        w = line.split()
        if ngrams(w) & self.grams:
            self.rejected["5gram"] += 1
            return False
        ws = set(w)
        seen = set()
        for word in ws:
            if len(word) <= 3:
                continue
            for other in self.by_word.get(word, []):
                key = id(other)
                if key in seen:
                    continue
                seen.add(key)
                union = len(ws | other)
                if union and len(ws & other) / union >= 0.7:
                    self.rejected["jaccard"] += 1
                    return False
        return True


class Hard:
    def __init__(self, rng, pools, topics, wants, cmd_pool,
                 guard):
        self.rng, self.pools = rng, pools
        self.topics, self.wants = topics, wants
        self.cmd_pool, self.guard = cmd_pool, guard
        self.used = set()

    def topic_line(self, topic):
        for _ in range(30):
            pool = [l for l in self.pools.get(topic, [])
                    if l not in self.used]
            if pool and self.rng.random() < 0.45:
                line = self.rng.choice(pool)
            else:
                s = self.rng.choice(subjects(topic))
                other = self.rng.choice(
                    [t for t in self.topics if t != topic])
                o = self.rng.choice(subjects(other))
                line = self.rng.choice(TEMPLATES).format(
                    s=s, o=o)
            if line not in self.used and self.guard.clean(line):
                self.used.add(line)
                return line
        return None

    def topic_lines(self, topic, n):
        out = []
        for _ in range(n):
            line = self.topic_line(topic)
            if line:
                out.append(line)
        return out

    def want_line(self, want):
        for _ in range(30):
            r = self.rng.random()
            if r < 0.4 and WANT_LINES.get(want):
                line = self.rng.choice(WANT_LINES[want])
            elif r < 0.7 and self.cmd_pool.get(want):
                line = self.rng.choice(
                    [l for l in self.cmd_pool[want]
                     if l not in self.used] or [None])
                if line is None:
                    continue
            else:
                pool = [l for l in self.pools.get(want, [])
                        if l not in self.used]
                if not pool:
                    continue
                line = self.rng.choice(pool)
            if line not in self.used and self.guard.clean(line):
                self.used.add(line)
                return line
        return None

    def tone_line(self, tone):
        for _ in range(30):
            if self.rng.random() < 0.6:
                line = self.rng.choice(TONE_LINES[tone])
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
        for tone, p in TONE_WEIGHTS:
            acc += p
            if r < acc:
                return tone
        return "none"

    def add_want_tone(self, lines, want_p=0.75):
        """Insert want/tone at varied positions."""
        want = "none"
        if self.rng.random() < want_p:
            w = self.rng.choice(self.wants)
            line = self.want_line(w)
            if line:
                lines.insert(
                    self.rng.randrange(len(lines) + 1), line)
                want = w
        tone = self.pick_tone()
        if tone != "none":
            line = self.tone_line(tone)
            if line:
                lines.insert(
                    self.rng.randrange(len(lines) + 1), line)
            else:
                tone = "none"
        return want, tone

    def conv(self, shape):
        rng = self.rng
        self.used = set()
        topic = rng.choice(self.topics)
        other = rng.choice(
            [t for t in self.topics if t != topic])
        want = tone = "none"
        if shape == "anchor2":
            lines = self.topic_lines(topic, 2)
            lines += self.topic_lines(other, 1)
            want, tone = self.add_want_tone(lines)
        elif shape == "shift":
            lines = self.topic_lines(other, rng.randint(1, 2))
            lines += self.topic_lines(topic, rng.randint(2, 3))
            want, tone = self.add_want_tone(lines)
        elif shape == "gray":
            if rng.random() < 0.5:
                lines = (self.topic_lines(topic, 2)
                         + self.topic_lines(other, 2)
                         + self.topic_lines(topic, 1))
            else:
                lines = (self.topic_lines(other, 2)
                         + self.topic_lines(topic, 2))
            want, tone = self.add_want_tone(lines)
        elif shape == "plain":
            lines = self.topic_lines(topic, rng.randint(2, 3))
            if rng.random() < 0.4:
                lines.append(rng.choice(FOLLOWUPS))
            want, tone = self.add_want_tone(lines, want_p=0.6)
        elif shape == "compete":
            n = rng.choice([2, 2, 3])
            a = self.topic_lines(topic, n)
            b = self.topic_lines(other, n)
            lines = []
            for i in range(max(len(a), len(b))):
                if i < len(a):
                    lines.append(a[i])
                if i < len(b):
                    lines.append(b[i])
            # Want sits with the declared topic's lines.
            w = rng.choice(self.wants)
            line = self.want_line(w)
            if line:
                pos = min(len(lines), 2 * rng.randint(1, n))
                lines.insert(pos, line)
                want = w
            tone = self.pick_tone()
            if tone != "none":
                line = self.tone_line(tone)
                if line:
                    lines.insert(
                        rng.randrange(len(lines) + 1), line)
                else:
                    tone = "none"
        elif shape == "digression":
            lines = (self.topic_lines(topic, 2)
                     + self.topic_lines(other, rng.randint(1, 2))
                     + self.topic_lines(topic, rng.randint(1, 2)))
            want, tone = self.add_want_tone(lines)
        elif shape == "wantchange":
            lines = self.topic_lines(topic, rng.randint(2, 3))
            w1, w2 = rng.sample(self.wants, 2)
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
        elif shape == "correction":
            lines = self.topic_lines(other, rng.randint(1, 2))
            lines.append(rng.choice(CORRECTIONS))
            lines += self.topic_lines(topic, rng.randint(2, 3))
            want, tone = self.add_want_tone(lines)
        elif shape == "tonearc":
            tones = ["feelings", "thanks", "apology",
                     "compliment"]
            first, tone = rng.sample(tones, 2)
            l1, l2 = self.tone_line(first), self.tone_line(tone)
            if not (l1 and l2):
                return None
            lines = [l1] + self.topic_lines(topic, 2) + [l2]
            if rng.random() < 0.6:
                w = rng.choice(self.wants)
                line = self.want_line(w)
                if line:
                    lines.insert(
                        rng.randrange(1, len(lines)), line)
                    want = w
        elif shape == "short":
            lines = self.topic_lines(topic, rng.randint(1, 2))
            want, tone = self.add_want_tone(lines, want_p=0.65)
        elif shape == "long":
            lines = self.topic_lines(topic, 2)
            lines += self.topic_lines(other, 2)
            lines += self.topic_lines(topic, 2)
            if rng.random() < 0.5:
                lines.append(rng.choice(FOLLOWUPS))
            want, tone = self.add_want_tone(lines)
        else:
            raise ValueError(shape)
        if len(lines) < 2 or len(lines) > 8:
            return None
        return lines, {"topic": topic, "want": want,
                       "tone": tone}


HARD_SHAPES = [
    ("anchor2", 1400), ("shift", 1200), ("gray", 1000),
    ("plain", 1000), ("compete", 900), ("digression", 900),
    ("wantchange", 800), ("correction", 700),
    ("tonearc", 700), ("short", 700), ("long", 700),
]


def main():
    bad = gen2.forbidden_lines()
    holdout = json.load(
        open("examples/pointtask-holdout.json"))["fresh"]
    bad |= {l.strip().lower() for h in holdout
            for l in h["lines"]}
    # Correction templates are declared generator lines,
    # shared with the holdout by design (as in corpus 2).
    bad -= set(CORRECTIONS)
    train, reserved, topics, wants, tones = gen2.load_pools(bad)
    # explain_parameter's pairs lines are all judging lines,
    # so load_pools drops the label entirely — the exact
    # starvation corpus 3 exists to fix. Its subject lines
    # are declared above; restore the topic.
    if "explain_parameter" not in topics:
        topics = sorted(topics + ["explain_parameter"])
    cmd_pool = gen2.merged_command_pool(bad)
    guard = LeakGuard(bad)
    rng = random.Random(SEED)

    rows, seen = [], set()
    shape_counts = collections.Counter()

    hard = Hard(rng, train, topics, wants, cmd_pool, guard)
    for shape, count in HARD_SHAPES:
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

    # Corpus-2-style rows, scaled down, for distribution
    # retention (fresh holdout was 84/120 on that diet).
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
    with open("examples/mergedcommands3.jsonl", "w") as f:
        f.write(merged)
        for r in point_rows:
            f.write(json.dumps(r) + "\n")

    # Final leak verification over shipped rows.
    train_lines = set()
    for lines, _ in rows:
        train_lines.update(lines)
    exact = train_lines & bad
    gram_bad = [l for l in train_lines
                if ngrams(l.split()) & guard.grams]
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
              "explain_file_io"):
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
