#!/usr/bin/env python3
"""Generate the anchor-shaped pointread corpus.

The question this corpus serves: v1 pointread (a seq2seq
read over label streams) tied the ledger tally and missed
John's arc topic by recency — one late goroutine question
crowned itself over the server subject. The shipped fix
is a declared topicAnchor=1.4 on the first topic note.
This corpus trains on anchor-shaped conversations to ask
whether training can learn that boundary itself.

Honesty rules, same as gen_conversations.py: the point of
every conversation is declared HERE, by scenario intent —
never derived from the labels the lines happen to carry,
never computed by simulating the ledger's anchor
arithmetic. Simulating the anchor to label the data would
grade the model against the tally's own answer key and
make the experiment circular. The shapes below are
declared intentions about what a conversation is ABOUT;
the lines are just how it gets said.

Shapes (declared by intent):
  anchor — the conversation is about subject A: an opener
    on A plus supporting A-family topic reads (A pile of
    2-4 topic reads), then exactly ONE late challenger
    topic read on subject B, last or second-to-last.
    Declared topic = A. One sub-question does not move
    the subject.
  shift — opens on A (1-2 A-family topic reads), then
    genuinely moves to B: a pile of 3-4 B-family topic
    reads at the end. Declared topic = B.
  gray — an A pile plus TWO B challenger reads, the
    boundary case. Half are declared still-A: after the
    two challengers the conversation RETURNS to A (a
    final A topic read closes it — intent: two
    sub-questions, still about A). Half are declared
    moved-to-B: the two challengers are consecutive at
    the end with no return to A (intent: it genuinely
    moved). The return-vs-no-return structure is real in
    the lines, so the boundary is learnable in principle
    from the stream shape, not from a hidden label.
  plain (fresh only) — a single-topic conversation, no
    challenger, like the v1 scenarios.

Subjects are topic-bucket labels only (kind find, plus
the ledger's declared talk-topic labels). A pile may
include neighboring labels of the same subject family
(goroutine's pile carries channel/mutex reads, as in
v1), but the declared topic label itself always appears
in its pile, the opener is always a declared-A read, and
a shift's B pile always carries the declared B label.
The challenger B label always differs from A.

Want/tone: roughly a third of conversations carry a want
(start-dev-server via hand-written claim lines, or a
sampled want label), roughly a third carry a tone
(feelings/thanks), the rest neither; the two overlap
independently. Want/tone lines are never counted as
topic pile reads and are placed before the challenger /
B pile (a thanks may close an anchor conversation,
leaving the challenger second-to-last).

Lines: sampled from ../pairs.jsonl by intent label,
EXCLUDING every line that appears in conversations.json
(train+holdout) or fresh-holdout.json. Conversations are
built as slot-label sequences first (fresh first: it is
the judge, generated before any training), demand per
label is counted, and the common unused sampled pool is
then allocated between the splits by need — each split
keeps enough sampled lines to cover what its hand pool
cannot — and spent without replacement, so no sampled
line appears twice anywhere in this corpus and none
crosses the split. If a label's demand exceeds its
sampled pool plus hand top-ups, generation stops with
the numbers rather than reuse a line. Several
named subjects' unused pairs pools are nearly or wholly
exhausted by the prior corpora (explain_http_server 0
unused lines, explain_goroutine 5, explain_slice 3,
explain_code 3, weather_talk 6, ask_time 8,
explain_error 11, explain_map/explain_array 14,
work_talk 16), so those labels draw on the hand-written
pools below once their sampled lines run out — train and
fresh hand phrasings are different, written separately,
as are the claim/opener/vague pools. Hand lines are
removed from the sampled pools so a hand phrasing can
never also be drawn as a sampled line. If any pool runs
dry the generator stops with an error rather than reuse
a line silently.

Fresh is the primary judge: 42 conversations generated
now, before any training on this corpus, including one
fresh variant of John's arc shape (building a Go web
server, it won't start, frustrated, one late goroutine
sub-question; declared topic explain_http_server, want
start-dev-server, tone feelings — new phrasings, not
John's verbatim lines) and one fresh shift variant
(concurrency questions moving to a data-structures
pile). The md5 of the canonical fresh JSON
(json.dumps of the fresh list, sort_keys=True) is
printed so the frozen judge can be verified later.

Seed: 202612102 (2026-12-10, anchor experiment), fixed.

Output: anchor-conversations.json —
{train_new: [...], fresh: [...]} in the same
conversation shape as conversations.json.
"""

import collections
import hashlib
import json
import random

random.seed(202612102)

# ---------- load pairs, exclude prior corpora, split pools ----------

pools = collections.defaultdict(list)
with open("../pairs.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("intent"):
            pools[r["intent"]].append(r["input"])
for label in pools:
    pools[label] = list(dict.fromkeys(pools[label]))

prior_texts = set()
for fn in ("conversations.json", "fresh-holdout.json"):
    corpus = json.load(open(fn))
    for convs in corpus.values():
        for c in convs:
            prior_texts.update(c["lines"])

# ---------- hand-written lines (train/fresh phrasings differ) ----------
# Top-ups for labels whose unused pairs pool is exhausted
# or nearly so, plus the shapes pairs has no lines for
# (claiming the dev server, building-server openers,
# vague follow-ups). Written for this corpus; none of
# these lines appear in the prior corpora (checked below).

HAND = {
    "explain_http_server": {
        "train_new": [
            "what does an http server do in go",
            "how does a go server answer a web request",
            "explain http servers in go to me",
            "what is a handler function in a go server",
            "how do routes work in a go web server",
            "what does listenandserve do",
            "how does go handle incoming http requests",
            "what is the difference between a server and a handler in go",
            "explain how go serves a web page",
            "what port does a go web server listen on",
            "how do i write a handler in go",
            "what does the net http package give me",
            "how does a request reach my go handler",
            "what is http serving in go all about",
            "tell me how a go web server is put together",
            "why does my go server need a handler",
            "how does go route a request to a handler",
            "what does an http handler receive",
            "explain serving web pages with go",
            "how do i start a web server in go",
        ],
        "fresh": [
            "how does a go http server answer requests",
            "what does a port actually do on a server",
            "explain the http server side of go",
            "what happens inside a go server when a browser connects",
            "how do handlers get registered in go",
            "what is a web server in go made of",
            "tell me how go listens for web requests",
            "why does a go server need routes",
        ],
    },
    "explain_goroutine": {
        "train_new": [
            "what is a goroutine in go",
            "how do goroutines run in go",
            "explain goroutines to me",
            "what does putting go before a call do",
            "how is a goroutine different from a thread",
            "when is a goroutine the right tool",
            "what happens when a goroutine finishes",
            "how do i run a function as a goroutine",
            "tell me what goroutines are for",
            "why are goroutines called lightweight",
            "can goroutines run at the same time",
            "what does launching a goroutine mean",
            "how does go schedule goroutines",
            "what is concurrency with goroutines",
            "how many goroutines can go run",
            "what does a goroutine wait on",
            "explain running things at once in go",
            "why start a goroutine at all",
        ],
        "fresh": [
            "what does a goroutine do exactly",
            "explain what a goroutine is in go",
            "how do goroutines share the cpu",
            "when do goroutines stop running",
            "what makes a goroutine cheap to start",
            "tell me how goroutines work in go",
        ],
    },
    "explain_slice": {
        "train_new": [
            "what is a slice in go",
            "explain slices in go to me",
            "what does append do to a slice",
            "what is the length of a slice",
            "how do i add to a slice in go",
            "what does a slice header hold",
            "when does append grow a slice",
            "how do i slice a slice in go",
            "tell me what slices are for",
            "what does cap tell me about a slice",
            "how do slices share their data",
            "why do slices have a capacity",
            "what happens when a slice grows",
            "how do i make an empty slice",
            "what does slicing do to the original",
            "how do i remove an item from a slice",
            "explain slice growth in go",
            "when does a slice share memory",
        ],
        "fresh": [
            "explain what a slice is in go",
            "how does append change a slice",
            "what is slice capacity for",
            "tell me how slices hold values",
            "when should i use a slice in go",
            "how do i copy a slice in go",
        ],
    },
    "explain_code": {
        "train_new": [
            "what is go programming about",
            "explain the go language to me",
            "what kind of programs is go for",
            "how does go code run",
            "what does writing go code involve",
            "tell me about coding in go",
            "why do people write go programs",
            "what parts make up a go program",
            "how do i start writing go code",
            "what does the go tool do with my code",
            "explain go as a language",
            "what makes go code different",
            "how is go code organized",
            "what does compiled go code mean",
            "explain writing programs in go",
            "why is go called a simple language",
        ],
        "fresh": [
            "what is the go language for",
            "explain coding in go to me",
            "how do go programs get run",
            "tell me what go code looks like",
            "why learn go programming",
        ],
    },
    "weather_talk": {
        "train_new": [
            "the sky looks grey this morning",
            "it feels colder out today",
            "the rain is coming down hard",
            "what a bright sunny afternoon",
            "the wind picked up outside",
            "snow could fall tonight",
            "the clouds are clearing up",
            "it is warm for this time of year",
            "the forecast says rain tomorrow",
            "a storm rolled through last night",
            "the sun finally came out",
            "it is freezing outside today",
            "the rain let up this afternoon",
            "it is muggy and warm outside",
            "a cold front is moving in",
            "the sky is clear tonight",
            "it drizzled all morning",
            "the heat is hard to take today",
        ],
        "fresh": [
            "looks like rain later today",
            "the morning is cold and clear",
            "clouds are building up outside",
            "what a windy day it is",
            "the weather turned warm again",
        ],
    },
    "explain_error": {
        "train_new": [
            "what is an error value in go",
            "how do errors work in go",
            "explain error handling in go",
            "what does returning an error mean",
            "how do i check an error in go",
            "tell me how go handles errors",
            "why does go return errors",
            "what is the error type in go",
            "how do i wrap an error in go",
            "what does err mean in go code",
            "how do i make my own error in go",
            "what is error wrapping for",
            "when should a function return an error",
            "explain the err check pattern in go",
        ],
        "fresh": [
            "explain errors in go to me",
            "how should i handle an error in go",
            "what does an error return tell me",
            "tell me about error values in go",
            "why check err after a call",
        ],
    },
    "explain_map": {
        "train_new": [
            "what is a map in go",
            "explain maps in go to me",
            "how do i look up a map value",
            "what happens if a map key is not there",
            "how do i add entries to a map",
            "tell me what maps are for in go",
            "how do map keys work",
            "when should i use a map in go",
            "how do i delete a map entry",
            "what can be a map key in go",
            "explain looking things up in a map",
            "why use a map instead of a slice",
        ],
        "fresh": [
            "explain what a map is in go",
            "how do maps store pairs in go",
            "what does a missing map key give back",
            "tell me how to use a map in go",
        ],
    },
    "explain_array": {
        "train_new": [
            "what is an array in go",
            "explain arrays in go to me",
            "how do arrays hold values in go",
            "what is an array length in go",
            "tell me what arrays are for",
            "how do i make an array in go",
            "when should i use an array",
            "how are arrays copied in go",
            "what does an array index mean",
            "how do i fill an array in go",
            "explain fixed size arrays in go",
            "when is an array too small",
        ],
        "fresh": [
            "explain what an array is in go",
            "how does an array store things",
            "what fixes an array size in go",
            "tell me about arrays in go",
        ],
    },
    "ask_time": {
        "train_new": [
            "what is the time right now",
            "do you know the time",
            "what is the time at the moment",
            "can you tell me the time",
            "what hour is it",
            "is it late already",
            "what does the clock say",
            "is it morning or afternoon",
            "how much of the day is left",
            "what time does it feel like",
        ],
        "fresh": [
            "what time do you have",
            "tell me the current time",
            "how late is it now",
        ],
    },
    "work_talk": {
        "train_new": [
            "work was busy all day",
            "my shift ran long today",
            "the office was quiet this morning",
            "i have a meeting at work tomorrow",
            "work has been piling up lately",
            "my boss asked for the report today",
            "it was a long day at work",
            "i am off work this weekend",
            "work kept me busy till evening",
            "my coworkers were helpful today",
            "i have deadlines at work this week",
            "the job was quieter today",
            "i took a break from work at lunch",
            "work starts again on monday",
        ],
        "fresh": [
            "today at work dragged on",
            "my job kept me late yesterday",
            "the workday flew by today",
            "i start work early tomorrow",
        ],
    },
    "thanks": {
        "train_new": [
            "thanks, that helps",
            "thank you for explaining",
            "thanks a bunch",
            "i appreciate it, thanks",
            "thank you, that makes sense",
            "thanks for taking the time",
            "many thanks for that",
            "thank you so much for that",
            "thanks, i needed that",
            "grateful for the help, thanks",
        ],
        "fresh": [
            "thanks, that cleared it up",
            "thank you for that answer",
            "appreciate the help, thanks",
            "thanks for walking me through it",
        ],
    },
    "explain_channel": {
        "train_new": [
            "what is a channel in go",
            "explain channels in go to me",
            "how do channels pass values",
            "when should i use a channel",
            "what does closing a channel do",
            "how do i send on a channel",
            "tell me what channels are for",
            "what is a buffered channel for",
        ],
        "fresh": [
            "explain what a channel is in go",
            "how does a channel move data",
            "what happens when a channel closes",
            "tell me how channels work in go",
        ],
    },
    "explain_mutex": {
        "train_new": [
            "what is a mutex in go",
            "explain mutexes to me",
            "how does a mutex lock work",
            "when do i need a mutex",
            "tell me what a mutex protects",
            "what does locking a mutex do",
        ],
        "fresh": [
            "explain what a mutex is in go",
            "how do mutexes stop data races",
            "when should i lock a mutex",
        ],
    },
    "find_file_location": {
        "train_new": [
            "where did i put that file",
            "can you find where my notes file is",
            "which folder is that document in",
            "where is the file i saved yesterday",
            "help me locate that spreadsheet",
            "do you know where my photo file went",
        ],
        "fresh": [
            "where is that file i was editing",
            "can you locate my resume file",
            "which directory holds that file",
        ],
    },
    "media_talk": {
        "train_new": [
            "i watched a good movie last night",
            "that song has been stuck in my head",
            "i started a new show yesterday",
            "the album i found is great",
            "i love listening to music while i work",
            "we watched the game on tv",
        ],
        "fresh": [
            "i heard a song i liked today",
            "the film last night was wonderful",
            "i have been streaming that show",
        ],
    },
    "pet_talk": {
        "train_new": [
            "my dog loves going for walks",
            "the cat slept all afternoon",
            "my pet is getting old now",
            "the dog barked at the mailman",
            "my cat knocked a cup over",
            "feeding the dog takes a minute",
        ],
        "fresh": [
            "my cat is hiding under the bed",
            "the dog wants to go outside",
            "my pet learned a new trick",
        ],
    },
    "explain_json": {
        "train_new": [
            "what is json in go",
            "explain json encoding in go",
            "how do i turn a struct into json",
            "how does go read json data",
            "tell me what json tags do",
            "what does marshal mean in go json",
        ],
        "fresh": [
            "explain what json is in go",
            "how do i decode json in go",
            "what are json struct tags for",
        ],
    },
    "explain_benchmark": {
        "train_new": [
            "what is a benchmark in go",
            "explain benchmarking go code",
            "how do i benchmark a function in go",
            "what does a benchmark measure",
            "tell me how go benchmarks work",
            "when should i write a benchmark",
        ],
        "fresh": [
            "explain what a benchmark is in go",
            "how do benchmarks time go code",
            "what is benchmarking for",
        ],
    },
    "explain_struct": {
        "train_new": [
            "what is a struct in go",
            "explain structs in go to me",
            "how do struct fields work",
            "how do i make a struct value",
            "tell me what structs are for",
            "when should i define a struct",
            "how do i read a field from a struct",
            "what does embedding a struct do",
        ],
        "fresh": [
            "explain what a struct is in go",
            "how do structs group data in go",
            "what is a struct field",
            "tell me how to use a struct in go",
        ],
    },
    "feelings": {
        "train_new": [
            "i feel frustrated with my code today",
            "coding has me feeling stuck",
            "i am annoyed at this bug",
            "i feel worn down by this problem",
            "honestly i am fed up with this error",
            "i feel tense about the deadline",
            "this has me feeling discouraged",
            "i am irritated that it broke again",
        ],
        "fresh": [
            "i am getting frustrated with this server today",
            "i feel stuck and a bit fed up",
            "this problem has me feeling low",
            "i am annoyed with myself today",
        ],
    },
    "claim_start": {
        "train_new": [
            "start the dev server for me please",
            "get my local server running",
            "the dev server is not starting",
            "run the server so i can test it",
            "please bring the dev server up",
            "my server will not come up",
            "start up the development server",
            "the local server keeps failing to start",
            "can you launch the dev server",
            "i need the dev server running",
            "the server refuses to start today",
            "fire up my local dev server",
            "get the website server going",
            "start the server on my machine",
        ],
        "fresh": [
            "the local dev server keeps refusing to come up",
            "could you start my dev server",
            "my development server is not starting",
            "please get the local server running",
            "the server for my site will not start",
            "launch the dev server for me",
        ],
    },
    "opener_building": {
        "train_new": [
            "i am building a server in go for my website",
            "my project right now is a go web server",
            "i have been writing a web server in go",
            "i am putting a go server together for my site",
            "working on a little http server in go today",
            "i am coding the backend server in go",
            "my website backend is a go server i am building",
            "i am in the middle of a go web server project",
            "building my site server in go this week",
            "i started a web server in go for my page",
        ],
        "fresh": [
            "my little website needs a server so i am building one in go",
            "i am writing a go server for my own site",
            "been putting together a web server in go",
            "my current build is a small go http server",
            "i have been coding in go since this morning",
        ],
    },
    "vague_broken": {
        "train_new": [
            "it still is not starting",
            "same problem, it will not start",
            "no, still nothing from the server",
            "tried that, still broken",
            "it just will not come up",
            "still failing to start",
            "the server still sits there dead",
            "again it refuses to start",
            "no luck starting it yet",
            "it keeps not starting",
        ],
        "fresh": [
            "tried starting it again and still nothing",
            "still no server, same as before",
            "it will not budge, still not starting",
            "nope, the server stays down",
        ],
    },
}

hand_texts = set()
for per_split in HAND.values():
    for lines in per_split.values():
        hand_texts.update(lines)
assert not (hand_texts & prior_texts), "hand line already in a prior corpus"

# Sampled pool: unused pairs lines only, hand phrasings
# removed, spent without replacement (fresh first).
sampled = {}
for label, lines in pools.items():
    unused = [x for x in lines if x not in prior_texts and x not in hand_texts]
    random.shuffle(unused)
    sampled[label] = unused

hand_pool = {
    split: {name: list(per_split[split]) for name, per_split in HAND.items()}
    for split in ("train_new", "fresh")
}
for split in hand_pool:
    for lines in hand_pool[split].values():
        random.shuffle(lines)

hand_used = collections.Counter()
sampled_used = collections.Counter()

def draw_hand(split, pool_name):
    hp = hand_pool[split][pool_name]
    if not hp:
        raise RuntimeError(f"hand pool dry: {split} {pool_name}")
    hand_used[(split, pool_name)] += 1
    return hp.pop()

# ---------- subjects and pairings ----------
# Declared subjects: the v1 pointread subjects plus
# neighboring topic-bucket subjects whose unused pairs
# pools are healthy (the named subjects' pools alone
# cannot supply 250 disjoint conversations — see the
# module docstring). Neighbors are the family labels a
# pile may carry alongside its declared label. Talk
# subjects have no neighbors: their piles repeat the
# label itself, as v1's weather/work piles did.

SUBJECTS = {
    "explain_http_server": ["explain_json", "explain_templates"],
    "explain_goroutine": ["explain_channel", "explain_mutex",
                          "explain_waitgroup", "explain_buffered_channel",
                          "explain_select"],
    "explain_channel": ["explain_buffered_channel", "explain_select",
                        "explain_mutex", "explain_waitgroup"],
    "explain_slice": ["explain_array", "explain_range", "explain_map"],
    "explain_array": ["explain_range", "explain_map", "explain_slice"],
    "explain_map": ["explain_struct", "explain_array", "explain_slice"],
    "explain_code": ["explain_function", "explain_variable",
                     "explain_compiler"],
    "explain_error": ["explain_panic", "explain_errors", "explain_recover"],
    "explain_function": ["explain_closure", "explain_variadic",
                         "explain_multiple_return", "explain_defer"],
    "explain_pointer": ["explain_struct", "explain_memory", "explain_nil",
                        "explain_make_new"],
    "weather_talk": [],
    "work_talk": [],
    "media_talk": [],
    "food_talk": [],
    "pet_talk": [],
    "find_file_location": ["ask_directory", "explain_directory",
                           "explain_file_io"],
    "ask_time": ["ask_status"],
    "ask_directory": ["explain_directory", "find_file_location",
                      "explain_file_io"],
    "explain_struct": ["explain_embedding", "explain_method",
                       "explain_interface"],
    "explain_interface": ["explain_method", "explain_embedding",
                          "explain_generics"],
    "explain_json": ["explain_templates", "explain_string_rune",
                     "explain_file_io"],
    "explain_variable": ["explain_constant", "explain_values",
                         "explain_zero_value"],
    "explain_for_loop": ["explain_range", "explain_if_else",
                         "explain_switch"],
    "explain_panic": ["explain_recover", "explain_errors", "explain_error"],
    "explain_mutex": ["explain_waitgroup", "explain_race_condition",
                      "explain_channel"],
    "explain_context": ["explain_channel", "explain_defer", "explain_select"],
    "explain_defer": ["explain_recover", "explain_panic",
                      "explain_function"],
    "explain_string_rune": ["explain_byte", "explain_conversion",
                            "explain_range"],
    "explain_testing": ["explain_benchmark", "explain_panic",
                        "explain_error", "explain_function",
                        "explain_variable"],
    "explain_file_io": ["explain_directory", "ask_directory",
                        "find_file_location", "explain_json"],
}

# Appearance caps (as A or B, both splits together).
# Tight subjects are capped near what their unused
# sampled pool plus hand top-up can supply, so they
# still appear but cannot drain their pools; large-pool
# subjects get headroom so pairing selection does not
# stall on the pairing graph.
CAPS = {
    "explain_http_server": 11, "explain_goroutine": 13,
    "explain_channel": 15, "explain_slice": 11,
    "explain_array": 11, "explain_map": 15,
    "explain_code": 9, "explain_error": 13,
    "explain_function": 20, "explain_pointer": 16,
    "weather_talk": 8, "work_talk": 11, "media_talk": 42,
    "food_talk": 44, "pet_talk": 18,
    "find_file_location": 12, "ask_time": 8,
    "ask_directory": 18, "explain_struct": 24,
    "explain_interface": 28, "explain_json": 25,
    "explain_variable": 20, "explain_for_loop": 30,
    "explain_panic": 24, "explain_mutex": 14,
    "explain_context": 50, "explain_defer": 24,
    "explain_string_rune": 36, "explain_testing": 18,
    "explain_file_io": 25,
}

# Neighboring families: pairings are mostly ordered pairs
# within a family (server/goroutine, slice/map, code/
# error, weather/work are all family neighbours here),
# plus a minority of distant cross pairs so the shape,
# not the pairing, is what there is to learn.
FAMILIES = [
    ["explain_http_server", "explain_goroutine", "explain_json",
     "explain_file_io"],
    ["explain_goroutine", "explain_channel", "explain_mutex",
     "explain_context", "explain_defer"],
    ["explain_slice", "explain_map", "explain_array",
     "explain_pointer", "explain_struct", "explain_string_rune"],
    ["explain_code", "explain_function", "explain_variable",
     "explain_for_loop", "explain_interface", "explain_error"],
    ["explain_error", "explain_panic", "explain_testing",
     "explain_defer"],
    ["find_file_location", "ask_directory", "explain_file_io",
     "explain_json"],
    ["weather_talk", "work_talk", "media_talk", "food_talk",
     "pet_talk", "ask_time"],
    ["explain_struct", "explain_interface", "explain_pointer",
     "explain_function"],
]
DISTANT = [
    ("weather_talk", "explain_goroutine"),
    ("media_talk", "explain_slice"),
    ("explain_http_server", "weather_talk"),
    ("work_talk", "explain_code"),
    ("explain_slice", "weather_talk"),
    ("food_talk", "explain_map"),
    ("explain_goroutine", "media_talk"),
    ("ask_time", "explain_function"),
    ("pet_talk", "explain_channel"),
    ("explain_code", "weather_talk"),
    ("find_file_location", "explain_goroutine"),
    ("explain_map", "work_talk"),
]

pairings = []
seen_pairs = set()
for fam in FAMILIES:
    for a in fam:
        for b in fam:
            if a != b and (a, b) not in seen_pairs:
                seen_pairs.add((a, b))
                pairings.append((a, b))
for a, b in DISTANT:
    if (a, b) not in seen_pairs:
        seen_pairs.add((a, b))
        pairings.append((a, b))
random.shuffle(pairings)

appearances = collections.Counter()
split_appearances = collections.Counter()
pair_cursor = [0]
# Fresh is only 42 conversations; no subject may hog it
# (the judge should span subjects, not pile on one).
FRESH_SUBJECT_CAP = 4

def next_pair(split):
    for _ in range(len(pairings) * 3):
        a, b = pairings[pair_cursor[0] % len(pairings)]
        pair_cursor[0] += 1
        if appearances[a] >= CAPS[a] or appearances[b] >= CAPS[b]:
            continue
        if split == "fresh" and (
                split_appearances[("fresh", a)] >= FRESH_SUBJECT_CAP
                or split_appearances[("fresh", b)] >= FRESH_SUBJECT_CAP):
            continue
        appearances[a] += 1
        appearances[b] += 1
        split_appearances[(split, a)] += 1
        split_appearances[(split, b)] += 1
        return a, b
    raise RuntimeError("no pairing under caps")

def claim_pair(split, a, b):
    appearances[a] += 1
    appearances[b] += 1
    split_appearances[(split, a)] += 1
    split_appearances[(split, b)] += 1
    return a, b

# ---------- pile construction ----------
# A pile is a list of slot labels. The declared label
# opens the pile (the opener read is the subject's) and
# may repeat once; the rest are family neighbors. Talk
# subjects repeat their own label.

# Slot demand counted as conversations are built, before
# any line is materialized; remaining() is what a split
# could still draw for a label given demand so far.
demand = collections.Counter()
filler_demand = collections.Counter()

def remaining(split, label):
    # Lines for this label not yet spoken for, across
    # both splits: sampled pool plus hand top-ups minus
    # demand counted so far.
    return (len(sampled.get(label, []))
            + len(hand_pool["fresh"].get(label, []))
            + len(hand_pool["train_new"].get(label, []))
            - demand[("fresh", label)]
            - demand[("train_new", label)])

def pick_filler(split, neighbors, used):
    """The neighbor with the least demand so far (ties
    broken by shuffle), preferring one not already in
    the pile and never spending a neighbor past its
    pool. Subject neighbors carry a reserve penalty, so
    filler duty falls on pure neighbor labels first and
    spreads across them instead of draining one pool."""
    order = neighbors[:]
    random.shuffle(order)
    fresh = [n for n in order if n not in used] or order
    solvent = [n for n in fresh if remaining(split, n) > 0]
    if solvent:
        fresh = solvent
    return min(fresh, key=lambda n: filler_demand[n]
               + 0.6 * CAPS.get(n, 0))

def pile(split, subject, size, repeats=None, exclude=frozenset()):
    # Fillers never come from the other subject's family:
    # an A pile carrying a B-family read would blur the
    # shape (an anchor conversation must contain exactly
    # one B read, the challenger). If excluding the whole
    # family leaves no neighbor, exclude only the other
    # subject's label itself.
    neighbors = [n for n in SUBJECTS[subject] if n not in exclude]
    if not neighbors and SUBJECTS[subject]:
        # Every neighbor is in the other subject's family:
        # repeat the subject label rather than borrow a
        # B-family read.
        slots = [subject] * min(size, 3)
        demand[(split, subject)] += len(slots)
        return slots
    if not neighbors:
        # A talk pile repeats its one label; cap it at 3
        # reads so a talk subject does not drain its pool
        # on pile size alone.
        slots = [subject] * min(size, 3)
        demand[(split, subject)] += len(slots)
        return slots
    if repeats is None:
        repeats = 2 if size >= 3 and random.random() < 0.5 else 1
    repeats = min(repeats, size)
    fillers = []
    while len(fillers) < size - repeats:
        filler = pick_filler(split, neighbors, fillers)
        fillers.append(filler)
        filler_demand[filler] += 1
    slots = [subject] + fillers
    if repeats == 2:
        slots.append(subject)
    for label in slots:
        demand[(split, label)] += 1
    return slots

def challengers(split, subject, exclude=frozenset()):
    """Two B-family reads for gray: neighbor, then the
    declared B label itself closest to the end."""
    neighbors = [n for n in SUBJECTS[subject] if n not in exclude]
    if not neighbors:
        # No neighbor outside the other subject's family:
        # both challenger reads are the B label itself.
        slots = [subject, subject]
    else:
        filler = pick_filler(split, neighbors, [])
        filler_demand[filler] += 1
        slots = [filler, subject]
    for label in slots:
        demand[(split, label)] += 1
    return slots

WANTS = ["start-dev-server", "clean_downloads", "backup_photos",
         "backup_files", "play_music", "set_reminder",
         "deploy_site", "migrate_database"]
WANT_CAPS = {"start-dev-server": 16, "clean_downloads": 14,
             "backup_photos": 16, "backup_files": 14,
             "play_music": 14, "set_reminder": 16,
             "deploy_site": 6, "migrate_database": 14}
want_used = collections.Counter()
want_order = WANTS[:]
random.shuffle(want_order)
want_cursor = [0]

want_used_split = collections.Counter()
FRESH_WANT_CAPS = {"deploy_site": 1}

def next_want(split):
    for _ in range(len(want_order) * 3):
        w = want_order[want_cursor[0] % len(want_order)]
        want_cursor[0] += 1
        if want_used[w] >= WANT_CAPS[w]:
            continue
        if split == "fresh" and want_used_split[("fresh", w)] >= \
                FRESH_WANT_CAPS.get(w, 3):
            continue
        want_used[w] += 1
        want_used_split[(split, w)] += 1
        return w
    raise RuntimeError("no want under caps")

tone_used = collections.Counter()
tone_used_split = collections.Counter()

def next_tone(split):
    # feelings about twice as often as thanks (the thanks
    # pool is the smaller one).
    tone = "feelings" if random.random() < 0.67 else "thanks"
    if split == "fresh":
        cap = 10 if tone == "feelings" else 6
        if tone_used_split[("fresh", tone)] >= cap:
            tone = "thanks" if tone == "feelings" else "feelings"
    tone_used[tone] += 1
    tone_used_split[(split, tone)] += 1
    return tone

# ---------- conversation builder ----------
# Slots are (slot_label, text). Slot labels are tracked
# for validation only; the output schema is the v1 one.

def build(split, shape, a, b, want, tone, arc=False, fixed=None):
    slots = []          # topic/want/tone slots in order
    tail = []           # slots after the want/tone insert zone
    if arc:
        # John's arc shape, train phrasings: building
        # opener, server reads, claim, vague follow-up,
        # one late goroutine challenger.
        labels = ["opener_building", "explain_http_server",
                  "start-dev-server", "explain_http_server"]
        if tone != "none":
            labels.append(tone)
        labels.append("vague_broken")
        slots = [(label, None) for label in labels]
        tail = [("explain_goroutine", None)]
        for label, _ in slots + tail:
            demand[(split, label)] += 1
        topic = "explain_http_server"
        return finish(split, shape, a, b, slots + tail, topic, want, tone)

    fam_a = frozenset({a} | set(SUBJECTS[a]))
    fam_b = frozenset({b} | set(SUBJECTS[b]))
    if shape == "anchor":
        size = fixed or random.choice([2, 3, 3, 4])
        body = pile(split, a, size, exclude=fam_b)
        tail = [(b, None)]  # the one late challenger
        demand[(split, b)] += 1
        topic = a
    elif shape == "shift":
        a_size, b_size = fixed or (random.choice([1, 2]),
                                   random.choice([3, 3, 4]))
        body = pile(split, a, a_size, repeats=1, exclude=fam_b)
        tail = [(label, None) for label in pile(
            split, b, b_size,
            repeats=2 if random.random() < 0.8 else 1,
            exclude=fam_a)]
        topic = b
    elif shape == "gray-still":
        size = random.choice([2, 3, 3, 4])
        body = pile(split, a, size, exclude=fam_b)
        tail = [(label, None) for label in challengers(split, b, exclude=fam_a)]
        tail.append((a, None))  # the return to A
        demand[(split, a)] += 1
        topic = a
    elif shape == "gray-moved":
        size = random.choice([2, 3, 3, 4])
        body = pile(split, a, size, exclude=fam_b)
        tail = [(label, None) for label in challengers(split, b, exclude=fam_a)]
        topic = b
    elif shape == "plain":
        size = random.choice([3, 4, 4, 5])
        body = pile(split, a, size, repeats=2)
        tail = []
        topic = a
    else:
        raise ValueError(shape)

    slots = [(label, None) for label in body]
    # Want/tone go after the opener, before the tail —
    # except a thanks closing an anchor conversation,
    # which leaves the challenger second-to-last.
    extras = []
    if want != "none":
        extras.append((want, None))
        demand[(split, want)] += 1
    if tone != "none":
        extras.append((tone, None))
        demand[(split, tone)] += 1
    random.shuffle(extras)
    closing_thanks = (shape == "anchor" and tone == "thanks"
                      and random.random() < 0.5)
    for label, _ in extras:
        if closing_thanks and label == "thanks":
            continue
        pos = random.randint(1, len(slots))
        slots.insert(pos, (label, None))
    slots = slots + tail
    if closing_thanks:
        slots.append(("thanks", None))

    out_shape = "gray" if shape.startswith("gray") else shape
    return finish(split, out_shape, a, b, slots, topic, want, tone,
                  gray_kind=shape if shape.startswith("gray") else None)

def finish(split, shape, a, b, slots, topic, want, tone, gray_kind=None):
    short = lambda label: label.replace("explain_", "").replace("_talk", "")
    if shape == "plain":
        scenario = f"plain-{short(a)}"
    elif gray_kind == "gray-still":
        scenario = f"gray-still-{short(a)}-to-{short(b)}"
    elif gray_kind == "gray-moved":
        scenario = f"gray-moved-{short(a)}-to-{short(b)}"
    else:
        scenario = f"{shape}-{short(a)}-to-{short(b)}"
    conv = {
        "id": None,  # assigned after shuffling
        "scenario": scenario,
        "shape": shape,
        "lines": [text for _, text in slots],
        "point": {"topic": topic, "want": want, "tone": tone},
    }
    return conv, [label for label, _ in slots]

# ---------- spec lists ----------
# Counts: train_new 208 = 88 anchor + 88 shift + 32 gray;
# fresh 42 = 14 anchor + 14 shift + 6 gray + 8 plain.
# Gray splits half still-A, half moved-to-B in both.
# Want/tone quotas: about a third of each split each.

def specs(split, n_anchor, n_shift, n_gray, n_plain,
          n_want, n_tone, forced):
    """forced: list of spec dicts already counted in the
    shape totals, with want/tone predeclared."""
    shape_list = (["anchor"] * n_anchor + ["shift"] * n_shift
                  + ["gray-still"] * (n_gray // 2)
                  + ["gray-moved"] * (n_gray - n_gray // 2)
                  + ["plain"] * n_plain)
    for f in forced:
        shape_list.remove(f["shape"])
    random.shuffle(shape_list)
    want_flags = [True] * n_want + [False] * (len(shape_list) - n_want)
    tone_flags = [True] * n_tone + [False] * (len(shape_list) - n_tone)
    random.shuffle(want_flags)
    random.shuffle(tone_flags)
    out = list(forced)
    for shape, has_want, has_tone in zip(shape_list, want_flags, tone_flags):
        out.append({
            "shape": shape,
            "want": next_want(split) if has_want else "none",
            "tone": next_tone(split) if has_tone else "none",
        })
    return out

# Fresh forced: the arc variant (hand-written below) and
# the concurrency-to-data-structures shift variant.
fresh_forced = [
    {"shape": "anchor", "arc_fresh": True,
     "want": "start-dev-server", "tone": "feelings"},
    {"shape": "shift", "pair": ("explain_goroutine", "explain_slice"),
     "fixed": (2, 4), "want": "none", "tone": "none"},
]
# Train forced: six arc-shaped anchors, six
# concurrency-to-data-structures shifts, and one
# shift onto goroutines, so the named
# shapes are well represented in training.
train_forced = (
    [{"shape": "anchor", "arc": True, "want": "start-dev-server",
      "tone": "feelings" if i < 4 else "none"} for i in range(6)]
    + [{"shape": "shift",
        "pair": pair, "want": "none", "tone": "none"}
       for pair in [("explain_goroutine", "explain_slice"),
                    ("explain_channel", "explain_map"),
                    ("explain_goroutine", "explain_map"),
                    ("explain_channel", "explain_slice"),
                    ("explain_mutex", "explain_array"),
                    ("explain_goroutine", "explain_array"),
                    ("explain_channel", "explain_goroutine")]]
)
for f in train_forced + fresh_forced:
    if f.get("arc") or f.get("arc_fresh"):
        claim_pair("fresh" if f.get("arc_fresh") else "train_new",
                   "explain_http_server", "explain_goroutine")
        want_used["start-dev-server"] += 1
        want_used_split[("fresh" if f.get("arc_fresh") else "train_new",
                         "start-dev-server")] += 1
        if f["tone"] != "none":
            tone_used[f["tone"]] += 1
            tone_used_split[("fresh" if f.get("arc_fresh")
                             else "train_new", f["tone"])] += 1
    elif "pair" in f:
        claim_pair("fresh" if f in fresh_forced else "train_new",
                   *f["pair"])

# Quotas net of the forced want/tone declarations.
fresh_specs = specs("fresh", 14, 14, 6, 8, 14 - 1, 14 - 1, fresh_forced)
train_specs = specs("train_new", 88, 88, 32, 0, 70 - 6, 68 - 4,
                    train_forced)

# The fresh arc variant: John's arc shape in new
# phrasings, written for this corpus — building a Go web
# server, it won't start, frustrated, one late goroutine
# sub-question. Declared point identical in shape to his.
FRESH_ARC_LINES = [
    ("opener_building",
     "i have been coding in go since this morning"),
    ("opener_building",
     "my little website needs a server so i am building one in go"),
    ("start-dev-server",
     "the local dev server keeps refusing to come up"),
    ("explain_http_server",
     "what does a port actually do on a server"),
    ("explain_http_server",
     "how does a go http server answer requests"),
    ("feelings",
     "i am getting frustrated with this server today"),
    ("vague_broken",
     "tried starting it again and still nothing"),
    ("explain_goroutine",
     "what does a goroutine do exactly"),
]
assert not ({text for _, text in FRESH_ARC_LINES} & prior_texts)
# Spend the arc's hand-pool twins so no line repeats:
# its claim/http/goroutine/vague lines are the fresh hand
# pools' phrasings, removed there before generation.
for label, text in FRESH_ARC_LINES:
    pool_name = "claim_start" if label == "start-dev-server" else label
    pool = hand_pool["fresh"].get(pool_name, [])
    if text in pool:
        pool.remove(text)
        hand_used[("fresh", pool_name)] += 1

def build_split(split, spec_list):
    built = []
    for spec in spec_list:
        if spec.get("arc_fresh"):
            conv, labels = finish(
                split, "anchor", "explain_http_server",
                "explain_goroutine", FRESH_ARC_LINES,
                "explain_http_server", "start-dev-server", "feelings")
            conv["scenario"] = "anchor-fresh-arc"
        elif spec.get("arc"):
            conv, labels = build(split, "anchor", "explain_http_server",
                                 "explain_goroutine", spec["want"],
                                 spec["tone"], arc=True)
            conv["scenario"] = "anchor-arc-server-to-goroutine"
        else:
            if "pair" in spec:
                a, b = spec["pair"]
            elif spec["shape"] == "plain":
                # A plain conversation has no B; draw a
                # pairing and use only its A subject.
                a, _b = next_pair(split)
                b = a
            else:
                a, b = next_pair(split)
            conv, labels = build(split, spec["shape"], a, b,
                                 spec["want"], spec["tone"],
                                 fixed=spec.get("fixed"))
        built.append((conv, labels))
    random.shuffle(built)
    for i, (conv, _) in enumerate(built):
        conv["id"] = f"{split}-{conv['shape']}-{i}"
    return built

# Fresh first: it is the judge, generated before any
# training; its reserved pools are spent first.
fresh_built = build_split("fresh", fresh_specs)
train_built = build_split("train_new", train_specs)

# ---------- materialize lines ----------
# Allocate each label's sampled pool between the splits
# by need: a split must keep enough sampled lines to
# cover the demand its hand pool cannot. Fresh then
# draws sampled lines first (its hand pool is the
# top-up), train_new likewise. The fresh arc's fixed
# lines are already spent (their hand-pool twins were
# removed above) and are not in demand.

HAND_ONLY = {"start-dev-server": "claim_start",
             "opener_building": "opener_building",
             "vague_broken": "vague_broken"}

alloc = {"fresh": {}, "train_new": {}}
for label in sorted({label for _, label in demand}):
    if label in HAND_ONLY:
        for split in ("fresh", "train_new"):
            avail = len(hand_pool[split][HAND_ONLY[label]])
            assert demand[(split, label)] <= avail, (
                f"hand pool short: {split} {label} demand "
                f"{demand[(split, label)]} avail {avail}")
        continue
    pool = sampled.get(label, [])
    need = {}
    for split in ("fresh", "train_new"):
        hand_avail = len(hand_pool[split].get(label, []))
        need[split] = max(0, demand[(split, label)] - hand_avail)
    assert need["fresh"] + need["train_new"] <= len(pool), (
        f"pool short: {label} demand fresh "
        f"{demand[('fresh', label)]} train_new "
        f"{demand[('train_new', label)]}, sampled {len(pool)}, "
        f"hand fresh {len(hand_pool['fresh'].get(label, []))} "
        f"train_new {len(hand_pool['train_new'].get(label, []))}")
    n_fresh = min(demand[("fresh", label)],
                  len(pool) - need["train_new"])
    alloc["fresh"][label] = pool[:n_fresh]
    alloc["train_new"][label] = pool[n_fresh:]

def materialize(split, built):
    for conv, labels in built:
        lines = []
        for label, text in zip(labels, conv["lines"]):
            if text is not None:
                lines.append(text)  # the fresh arc's fixed lines
            elif label in HAND_ONLY:
                lines.append(draw_hand(split, HAND_ONLY[label]))
            elif alloc[split].get(label):
                sampled_used[(split, label)] += 1
                lines.append(alloc[split][label].pop())
            else:
                lines.append(draw_hand(split, label))
        conv["lines"] = lines

materialize("fresh", fresh_built)
materialize("train_new", train_built)
fresh = [c for c, _ in fresh_built]
train_new = [c for c, _ in train_built]

# ---------- validation ----------

def check(name, ok, detail=""):
    print(f"check {name}: {'PASS' if ok else 'FAIL'} {detail}")
    assert ok, name

for split, convs, expected in (
        ("train_new", train_new, {"anchor": 88, "shift": 88, "gray": 32}),
        ("fresh", fresh, {"anchor": 14, "shift": 14, "gray": 6,
                          "plain": 8})):
    counts = collections.Counter(c["shape"] for c in convs)
    check(f"{split} shape counts", counts == expected,
          f"{dict(counts)} total {len(convs)}")

train_lines = [line for c in train_new for line in c["lines"]]
fresh_lines = [line for c in fresh for line in c["lines"]]
check("no duplicate lines within train_new",
      len(train_lines) == len(set(train_lines)),
      f"{len(train_lines)} lines")
check("no duplicate lines within fresh",
      len(fresh_lines) == len(set(fresh_lines)),
      f"{len(fresh_lines)} lines")
check("zero line overlap train_new vs fresh",
      not (set(train_lines) & set(fresh_lines)))
check("zero line overlap vs prior corpora",
      not ((set(train_lines) | set(fresh_lines)) & prior_texts),
      f"prior lines excluded: {len(prior_texts)}")

# Declared point vs slot labels, by construction record.
for split, built in (("train_new", train_built), ("fresh", fresh_built)):
    for conv, labels in built:
        point = conv["point"]
        assert point["topic"] in labels, (conv["id"], point, labels)
        if point["want"] == "none":
            assert not (set(labels) & set(WANTS)), conv["id"]
        else:
            assert point["want"] in labels, conv["id"]
        if point["tone"] == "none":
            assert not (set(labels) & {"feelings", "thanks"}), conv["id"]
        else:
            assert point["tone"] in labels, conv["id"]
    print(f"check {split} declared topic/want/tone present in slots: PASS")

for split, convs in (("train_new", train_new), ("fresh", fresh)):
    wants = collections.Counter(c["point"]["want"] for c in convs)
    tones = collections.Counter(c["point"]["tone"] for c in convs)
    topics = collections.Counter(c["point"]["topic"] for c in convs)
    print(f"{split}: want {dict(wants)}")
    print(f"{split}: tone {dict(tones)}")
    print(f"{split}: declared topics {len(topics)} labels, "
          f"{dict(sorted(topics.items()))}")

gray_kinds = collections.Counter(
    c["scenario"].rsplit("-", 3)[0] if False else
    ("gray-still" if c["scenario"].startswith("gray-still")
     else "gray-moved")
    for c in train_new + fresh if c["shape"] == "gray")
print(f"gray split: {dict(gray_kinds)}")

pairings_used = collections.Counter()
for c in train_new + fresh:
    if c["shape"] != "plain":
        pairings_used[c["scenario"]] += 1
print(f"distinct scenarios: {len(pairings_used)}")
print(f"subject appearances: {dict(sorted(appearances.items()))}")
print(f"hand lines used: {dict(sorted(hand_used.items()))}")
print(f"sampled lines used: {sum(sampled_used.values())} "
      f"across {len(sampled_used)} (split,label) pools")

with open("anchor-conversations.json", "w") as f:
    json.dump({"train_new": train_new, "fresh": fresh}, f, indent=1)

canonical_fresh = json.dumps(fresh, sort_keys=True)
print(f"fresh md5 (canonical json, sort_keys): "
      f"{hashlib.md5(canonical_fresh.encode()).hexdigest()}")
print(f"train_new conversations: {len(train_new)}")
print(f"fresh conversations: {len(fresh)}")
