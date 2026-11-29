package cmdmatch

import (
	"math"
	"sort"
	"strings"
	"unicode"
)

// The matcher, in one paragraph: a typed line is reduced to
// its content words (stopwords dropped, words crudely
// stemmed). Each registered script has a PROFILE — the
// content words of its description and name (its defining
// words) plus the content words of its examples. A line
// scores against a script by how much of the line's
// weighted word mass the profile covers: words are weighted
// by inverse document frequency across the registry (a word
// only one script uses is strong evidence; a word every
// script uses is weak), and words from the description or
// name count half again as much as words that appear only
// in examples. The best script wins when it clears all
// three bars declared below; otherwise the matcher says it
// does not know. That abstention is the talk guard: an
// everyday line shares few content words with any
// description, so it covers little of its own mass against
// any profile and lands below the threshold.
//
// The bars (chosen at design time; see the verification
// notes in the repo's scratch record):
//
//   - Threshold: the winning score must reach 0.40.
//   - Mass floor: the matched weighted mass must reach 1.2,
//     so one stray common word on a short line cannot win.
//   - Margin: the winner must beat the runner-up by 0.08,
//     so a line two scripts explain equally well is a
//     question, not a coin flip.
//   - Two words: a match must rest on at least two distinct
//     matched content words. One word, however distinctive,
//     is not a claim about a whole sentence — a short line
//     of talk that happens to contain a script's topic word
//     ("i keep my notes in a paper notebook") must not fire
//     it. (Added after the first measured run, which fired
//     exactly that line on the single word "notes"; the
//     run is on record in the README.)
//   - The destination bar: a line that names a destination
//     folder ("to the folder main") can only be claimed by
//     a script with a slot that could seat that destination
//     (to / folder / directory / dir / place). Two of a
//     description's ordinary words are not a claim about a
//     line whose whole point is a destination the script
//     cannot take: "move it to the folder main" matched
//     clean-downloads at 0.85 on "moves" and "folder" from
//     its description, though the command has no slots at
//     all and the line is not about cleaning anything.
//     (Round 8; the wider shape "to a folder …" was
//     measured and rejected — it reaches a standing
//     determinism probe line, "i copied my photos to a
//     folder last week", whose past-tense talk verdict is
//     recorded.)
//
// A word the typo repair supplied counts at half weight in
// the numerator: a guess is weaker evidence than a word
// actually typed. (Also from that run: "joke" repaired to
// the stemmed "jak" of "jake", and "crashed" to "trash" —
// real words sitting one edit from a registry word. Repair
// stays, because it also carries true hits like "clear"
// for "clean"; it just speaks more quietly now.)
//
// Each profile is also EXPANDED with the synonym table
// (synonyms.go): every cousin of every profile word joins
// the profile as an expanded word, so a description
// written with one word matches requests phrased with its
// cousins — "renames the photos" in the registry,
// "change the file names" on the keyboard. A cousin match
// borrows the profile word's evidence at a discount
// (synonymFactor), keeping the weight ladder ordered —
// defining exact > defining cousin > example exact >
// example cousin: class dominates, exactness discounts
// within class, and a cousin never outweighs the word it
// came from. Document frequencies and the repair
// vocabulary are computed from the exact profiles only:
// expansion changes what a profile can match, not what
// words are worth.
const (
	Threshold  = 0.40
	massFloor  = 1.2
	marginBars = 0.08
	minMatched = 2

	// synonymFactor is the discount on a cousin match,
	// relative to the exact match of the word it came
	// from (same idf, same defining/example class
	// factor). Three quarters, NOT the typo repair's
	// half: a repair is a guess at a word the user did
	// not type, while a synonym is a word the user DID
	// type that means the profile word — its only
	// discount is that the profile never said it. At a
	// half, a line carried entirely by typed cousins
	// structurally could not clear the threshold (the
	// denominator charges full idf for every word while
	// the numerator paid half); both factors were
	// measured, and 0.75 changed exactly one verdict —
	// an all-cousin line landing on its script — with
	// wrong at 0 and the talk set unmoved. The runs are
	// on record in the README.
	synonymFactor = 0.75
)

// stopwords are dropped from lines and profiles alike:
// grammar words, pronouns, auxiliaries, and the shape
// prepositions (in/on/from/to carry slot structure, which
// is the extractor's business, not topic). A small set of
// all-purpose verbs (make, take, put, keep, get) goes too —
// they appear in every description and request and so carry
// no topic either.
var stopwords = map[string]bool{
	"the": true, "a": true, "an": true, "my": true, "me": true,
	"i": true, "you": true, "it": true, "its": true, "this": true,
	"that": true, "these": true, "those": true, "one": true,
	"ones": true, "and": true, "or": true, "of": true, "for": true,
	"with": true, "without": true, "in": true, "on": true,
	"at": true, "by": true, "from": true, "to": true,
	"into": true, "onto": true, "over": true, "under": true,
	"again": true, "just": true, "please": true, "can": true,
	"could": true, "would": true, "should": true, "do": true,
	"does": true, "did": true, "is": true, "are": true,
	"was": true, "were": true, "be": true, "been": true,
	"am": true, "have": true, "has": true, "had": true,
	"will": true, "shall": true, "may": true, "might": true,
	"must": true, "not": true, "no": true, "yes": true,
	"if": true, "then": true, "than": true, "too": true,
	"very": true, "so": true, "as": true, "out": true,
	"up": true, "down": true, "off": true, "about": true,
	"between": true, "through": true, "during": true,
	"before": true, "after": true, "when": true, "while": true,
	"what": true, "which": true, "who": true, "whom": true,
	"how": true, "all": true, "any": true, "some": true,
	"more": true, "most": true, "other": true, "own": true,
	"same": true, "only": true, "also": true, "get": true,
	"got": true, "make": true, "made": true, "take": true,
	"takes": true, "put": true, "puts": true, "keep": true,
	"keeps": true,
}

// stem crudely reduces a word to a topic form: copies ->
// copy, migrates -> migrat, migrate -> migrat, backed ->
// back, logs -> log. It is not linguistics; it only has to
// be CONSISTENT, because both the line and the profiles are
// stemmed with the same rules, so a word and its common
// inflections land on the same form.
func stem(w string) string {
	switch {
	case len(w) > 4 && strings.HasSuffix(w, "ies"):
		w = w[:len(w)-3] + "y"
	case len(w) > 5 && strings.HasSuffix(w, "ing"):
		w = w[:len(w)-3]
	case len(w) > 4 && strings.HasSuffix(w, "ed"):
		w = w[:len(w)-2]
	case len(w) > 4 && strings.HasSuffix(w, "es"):
		w = w[:len(w)-2]
	case len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss"):
		w = w[:len(w)-1]
	}
	if len(w) > 3 && strings.HasSuffix(w, "e") {
		w = w[:len(w)-1]
	}
	return w
}

// contentWords reduces text to its distinct stemmed content
// words, in first-appearance order: lowercase, split on
// anything that is not a letter or digit, drop tokens with
// no letter, drop stopwords (checked before stemming), stem
// the rest.
func contentWords(text string) []string {
	var out []string
	seen := map[string]bool{}
	for _, tok := range strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	}) {
		hasLetter := false
		for _, r := range tok {
			if unicode.IsLetter(r) {
				hasLetter = true
				break
			}
		}
		if !hasLetter || stopwords[tok] {
			continue
		}
		w := stem(tok)
		if w == "" || seen[w] {
			continue
		}
		seen[w] = true
		out = append(out, w)
	}
	return out
}

// expandedWord is a synonym cousin of a profile word:
// the word it came from and that word's class, which the
// cousin's match weight is borrowed from.
type expandedWord struct {
	source   string // the profile word this cousin expands
	defining bool   // the source word's class
}

// profile is one script's matchable word set: defining
// words (description + name parts), example-only words,
// and expanded words (synonym cousins of the other two).
type profile struct {
	decl     Declaration
	defining map[string]bool         // description and name words
	example  map[string]bool         // words appearing only in examples
	expanded map[string]expandedWord // cousin -> its source word
}

func (p *profile) has(w string) (defining bool, ok bool) {
	if p.defining[w] {
		return true, true
	}
	if p.example[w] {
		return false, true
	}
	return false, false
}

// expand adds the synonym cousins of one profile word to
// the profile's expanded set. A word that is in the
// profile exactly is never demoted to expanded status.
// When two source words claim the same cousin, exactly
// one claim wins, by a rule that does not depend on the
// order the sources are visited in:
//
//   - a defining source beats an example-only one (the
//     cousin borrows the stronger word's evidence);
//   - within one class, the source with the higher idf
//     wins — again the stronger evidence, and the class
//     factor is constant within a class, so idf is the
//     whole comparison;
//   - a remaining tie goes to the lexicographically
//     smaller source word.
//
// The rule matters because the cousin borrows its
// source's idf: which source wins changes scores. An
// earlier version kept the first claim visited, and the
// expansion loops ranged over maps — so the same line
// against the same registry could score differently in
// different processes ("save" in backup-photos' profile
// is claimed by both "back" and "backup", and the winner
// flipped per process, flipping verdicts with it). The
// claim comparison below is total, so every visit order
// settles on the same winner; NewMatcher also visits the
// sources in sorted order, so the construction itself
// reads the same way it computes.
func (p *profile) expand(source string, defining bool, idf func(string) float64) {
	for _, c := range cousinsOf(source) {
		if p.defining[c] || p.example[c] {
			continue
		}
		if have, ok := p.expanded[c]; ok && !claimWins(source, defining, have, idf) {
			continue
		}
		p.expanded[c] = expandedWord{source: source, defining: defining}
	}
}

// claimWins reports whether the claim of (source,
// defining) on a cousin beats the claim already stored
// for it, under the rule expand documents: class first,
// then the source's idf, then the source's name.
func claimWins(source string, defining bool, have expandedWord, idf func(string) float64) bool {
	if defining != have.defining {
		return defining
	}
	if mine, theirs := idf(source), idf(have.source); mine != theirs {
		return mine > theirs
	}
	return source < have.source
}

// sortedKeys returns a string set's keys in sorted
// order, for iterations whose order must not depend on
// Go's map ranging.
func sortedKeys(set map[string]bool) []string {
	out := make([]string, 0, len(set))
	for w := range set {
		out = append(out, w)
	}
	sort.Strings(out)
	return out
}

// Matcher scores lines against a registry's profiles. Build
// one with NewMatcher; rebuild it when the registry changes
// (it is cheap — registries are small).
type Matcher struct {
	profiles      []profile
	df            map[string]int // word -> number of profiles containing it
	idfMax        float64        // idf of a word no profile contains
	vocab         map[string]bool
	expandedVocab map[string]bool // every profile's expanded (cousin) words
}

// NewMatcher builds the profiles and document frequencies
// of a registry, in two passes: the exact profiles and
// their document frequencies first (df is counted over
// the exact sets alone — expansion changes what a profile
// can match, not what words are worth), then the synonym
// expansion of every profile, which needs the finished
// idf table to settle competing cousin claims (see
// expand). The passes keep the result independent of
// construction order: a Matcher built from the same
// registry is the same matcher in every process.
func NewMatcher(r *Registry) *Matcher {
	m := &Matcher{df: map[string]int{}, vocab: map[string]bool{}, expandedVocab: map[string]bool{}}
	for _, s := range r.Scripts {
		p := profile{decl: s, defining: map[string]bool{}, example: map[string]bool{}, expanded: map[string]expandedWord{}}
		for _, w := range contentWords(s.Description) {
			p.defining[w] = true
		}
		for _, w := range contentWords(strings.ReplaceAll(s.Name, "-", " ")) {
			p.defining[w] = true
		}
		for _, ex := range s.Examples {
			for _, w := range contentWords(ex) {
				if !p.defining[w] {
					p.example[w] = true
				}
			}
		}
		for w := range p.defining {
			m.df[w]++
			m.vocab[w] = true
		}
		for w := range p.example {
			m.df[w]++
			m.vocab[w] = true
		}
		m.profiles = append(m.profiles, p)
	}
	m.idfMax = math.Log(float64(len(r.Scripts)+1)) + 0.5
	// Expansion comes last and only fills gaps: the
	// exact sets are final, and sources are visited in
	// sorted order (the claim rule in expand is total,
	// so the winner would be the same in any order —
	// sorted visiting keeps the construction as
	// deterministic as its result).
	for i := range m.profiles {
		p := &m.profiles[i]
		for _, w := range sortedKeys(p.defining) {
			p.expand(w, true, m.idf)
		}
		for _, w := range sortedKeys(p.example) {
			p.expand(w, false, m.idf)
		}
		for w := range p.expanded {
			m.expandedVocab[w] = true
		}
	}
	return m
}

func (m *Matcher) idf(w string) float64 {
	if df, ok := m.df[w]; ok && df > 0 {
		return math.Log(float64(len(m.profiles)+1)/float64(df)) + 0.5
	}
	return m.idfMax
}

// repair returns the registry-vocabulary word a mistyped
// line word most likely meant: the UNIQUE vocabulary word
// at edit distance 1 (one substitution, insertion,
// deletion, or adjacent transposition). No unique neighbour
// — no repair; the word stays unknown.
func (m *Matcher) repair(w string) (string, bool) {
	found := ""
	for v := range m.vocab {
		if editDistance1(w, v) {
			if found != "" {
				return "", false // ambiguous: two neighbours
			}
			found = v
		}
	}
	return found, found != ""
}

// editDistance1 reports whether a and b differ by exactly
// one elementary edit.
func editDistance1(a, b string) bool {
	ra, rb := []rune(a), []rune(b)
	switch {
	case len(ra) == len(rb):
		diff := -1
		for i := range ra {
			if ra[i] != rb[i] {
				if diff >= 0 {
					// Second difference: only a transposition
					// of the two differing neighbours repairs it.
					if i == diff+1 && ra[diff] == rb[i] && ra[i] == rb[diff] {
						// verify the rest matches
						for j := i + 1; j < len(ra); j++ {
							if ra[j] != rb[j] {
								return false
							}
						}
						return true
					}
					return false
				}
				diff = i
			}
		}
		return diff >= 0
	case len(ra)+1 == len(rb):
		return oneInsertion(rb, ra)
	case len(rb)+1 == len(ra):
		return oneInsertion(ra, rb)
	}
	return false
}

// oneInsertion reports whether short is long with exactly
// one rune removed.
func oneInsertion(long, short []rune) bool {
	i, j := 0, 0
	skipped := false
	for i < len(long) && j < len(short) {
		if long[i] == short[j] {
			i++
			j++
			continue
		}
		if skipped {
			return false
		}
		skipped = true
		i++
	}
	return true
}

// Scored is one script's score against a line.
type Scored struct {
	Script  Declaration
	Score   float64 // weighted coverage of the line, 0..1
	Mass    float64 // matched weighted mass (the floor's measure)
	Matched int     // distinct matched content words (the two-words bar)

	// Fit and DefMass are the SEMANTIC TIEBREAK keys:
	// they order candidates whose primary Score is
	// exactly equal, and nothing else — a candidate
	// behind on Score never passes one ahead of it,
	// however well it fits. Fit is slot-type fit: the
	// line carries a shape (a from…to span, a file name,
	// a folder word) and the script declares the slot
	// that shape seats in. DefMass is the part of Mass
	// resting on the script's DEFINING words matched
	// exactly — the description its owner wrote, as
	// opposed to examples or cousins.
	Fit     int
	DefMass float64
}

// lineShape is what the semantic tiebreak can see of a
// line's shape: the slot-shaped spans it carries,
// computed from the raw line (from/to are stopwords to
// the content pass, so the shape must be read before
// they are dropped).
type lineShape struct {
	fromTo     bool // a "from" word before a "to" word
	fileToken  bool // a dotted file name (notes.txt)
	folderWord bool // folder / directory / dir
}

func shapeOf(line string) lineShape {
	var sh lineShape
	seenFrom := false
	for _, tok := range wordTokens(line) {
		switch tok {
		case "from":
			seenFrom = true
		case "to":
			if seenFrom {
				sh.fromTo = true
			}
		case "folder", "directory", "dir":
			sh.folderWord = true
		}
	}
	for _, f := range strings.Fields(line) {
		f = strings.Trim(f, ".,;:!?\"'")
		if i := strings.Index(f, "."); i > 0 && i < len(f)-1 {
			sh.fileToken = true
		}
	}
	return sh
}

// slotFit scores a declaration's declared slots against
// the line's shape: a candidate that takes the arguments
// the line is shaped to give fits the line better than
// one that takes none of them.
func slotFit(decl Declaration, sh lineShape) int {
	has := map[string]bool{}
	for _, s := range decl.Slots {
		has[s] = true
	}
	fit := 0
	if sh.fromTo && has["from"] && has["to"] {
		fit += 2
	}
	if sh.fileToken && has["file"] {
		fit += 2
	}
	if sh.folderWord && has["folder"] {
		fit++
	}
	return fit
}

// Rank scores a line against every registered script,
// best first — by Score, with exact Score ties ordered
// by the semantic keys on Scored (Fit, then DefMass)
// before registry order. It applies the typo repair to
// line words no profile knows before scoring.
func (m *Matcher) Rank(line string) []Scored {
	words := contentWords(line)
	// Typo repair: an unknown word with exactly one
	// vocabulary neighbour at distance 1 is scored as that
	// neighbour, at half weight — a guess is weaker
	// evidence than a word actually typed. (A word known
	// to ANY profile is left alone, even if another
	// profile would want it.) A word the synonym table
	// claims — a cousin of some profile word — is also
	// left alone: it is a known cousin, not a typo, and
	// repairing it first would steal it from the
	// expansion that was written for it ("pack" repaired
	// to "back" before compress could claim it as zip's
	// cousin — measured, and the reason for this rule).
	repaired := make([]string, len(words))
	wasRepaired := make([]bool, len(words))
	for i, w := range words {
		repaired[i] = w
		if _, known := m.df[w]; !known && !m.expandedVocab[w] {
			if fix, ok := m.repair(w); ok {
				repaired[i] = fix
				wasRepaired[i] = true
			}
		}
	}
	denom := 0.0
	for _, w := range repaired {
		denom += m.idf(w)
	}
	sh := shapeOf(line)
	out := make([]Scored, 0, len(m.profiles))
	for _, p := range m.profiles {
		mass := 0.0
		defMass := 0.0
		matched := 0
		for i, w := range repaired {
			weight := 0.0
			exactDefining := false
			if defining, ok := p.has(w); ok {
				weight = m.idf(w)
				if defining {
					weight *= 1.5
					exactDefining = true
				}
			} else if ex, ok := p.expanded[w]; ok {
				// A cousin match: borrow the source
				// word's evidence, discounted — the
				// user's word means the profile word,
				// but the profile never said it.
				weight = m.idf(ex.source) * synonymFactor
				if ex.defining {
					weight *= 1.5
				}
			} else {
				continue
			}
			matched++
			if wasRepaired[i] {
				weight *= 0.5
			}
			mass += weight
			if exactDefining {
				defMass += weight
			}
		}
		score := 0.0
		if denom > 0 {
			score = mass / denom
		}
		out = append(out, Scored{Script: p.decl, Score: score, Mass: mass, Matched: matched, Fit: slotFit(p.decl, sh), DefMass: defMass})
	}
	// Best first by Score; an EXACT tie on Score falls
	// to the semantic keys (slot-type fit, then defining
	// mass) before it falls to registry order, which the
	// stable sort preserves as the last resort. Every key
	// is computed from slices in fixed order, so the
	// ordering is as deterministic as the scores are.
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		if out[i].Fit != out[j].Fit {
			return out[i].Fit > out[j].Fit
		}
		return out[i].DefMass > out[j].DefMass
	})
	return out
}

// Match returns the script a line means, its score, and
// true — or false when the line clears none of the bars
// (below threshold, below the mass floor, fewer than two
// matched words, or too close to call between two
// scripts): the matcher does not know, and says so.
func (m *Matcher) Match(line string) (Declaration, float64, bool) {
	ranked := m.Rank(line)
	if len(ranked) == 0 {
		return Declaration{}, 0, false
	}
	best := ranked[0]
	if best.Score < Threshold || best.Mass < massFloor || best.Matched < minMatched {
		return Declaration{}, best.Score, false
	}
	if len(ranked) > 1 && best.Score-ranked[1].Score < marginBars {
		return Declaration{}, best.Score, false
	}
	// The destination bar (see the bars comment at the top
	// of this file): a line naming a destination folder
	// cannot be claimed by a script with no seat for it.
	if _, dest := destinationFolder(line); dest && !seatsDestination(best.Script) {
		return Declaration{}, best.Score, false
	}
	return best.Script, best.Score, true
}

// destinationFolder reports the value of a line's
// destination-folder phrase — "to the folder <value>" —
// when the line carries one. The value is the word right
// after "folder": a destination's name. A stopword or a
// second container word in that seat is not a name, and
// the phrase does not count.
func destinationFolder(line string) (string, bool) {
	toks := wordTokens(line)
	for i := 0; i+3 < len(toks); i++ {
		if toks[i] == "to" && toks[i+1] == "the" && toks[i+2] == "folder" {
			v := toks[i+3]
			if stopwords[v] || v == "folder" || v == "directory" || v == "dir" {
				continue
			}
			return v, true
		}
	}
	return "", false
}

// seatsDestination reports whether a declaration declares
// a slot a destination folder could seat in: a to-slot, a
// folder-shaped slot, or a place.
func seatsDestination(decl Declaration) bool {
	for _, s := range decl.Slots {
		switch s {
		case "to", "folder", "directory", "dir", "place":
			return true
		}
	}
	return false
}

// WordHit is one line word's provenance against one
// script's profile — the inspect surface (round 4):
// which words of the line the profile knows, and HOW
// it knows them. Via is "defining" (the word is in the
// script's description or name), "example" (only in an
// example sentence), "cousin" (the word is a synonym
// cousin of a profile word — Source names that word and
// Defining its class), or "" when the word does not
// reach the profile at all. ScoredAs differs from Word
// when the typo repair scored the word as a neighbouring
// vocabulary word.
type WordHit struct {
	Word     string
	ScoredAs string
	Via      string
	Source   string
	Defining bool
}

// Explain returns the provenance of a line's content
// words against the named script's profile, in line
// order, applying the same typo repair Rank applies
// before scoring — so the explanation is of the match
// that actually happened, not of a cleaner line. An
// unknown script name explains nothing (nil). Explain
// changes no scores: it reads the same profiles Rank
// reads, and exists so a match can be inspected instead
// of treated as a black-box guess.
func (m *Matcher) Explain(line, name string) []WordHit {
	var prof *profile
	for i := range m.profiles {
		if m.profiles[i].decl.Name == name {
			prof = &m.profiles[i]
			break
		}
	}
	if prof == nil {
		return nil
	}
	words := contentWords(line)
	out := make([]WordHit, 0, len(words))
	for _, w := range words {
		hit := WordHit{Word: w, ScoredAs: w}
		scored := w
		if _, known := m.df[w]; !known && !m.expandedVocab[w] {
			if fix, ok := m.repair(w); ok {
				scored = fix
				hit.ScoredAs = fix
			}
		}
		if defining, ok := prof.has(scored); ok {
			if defining {
				hit.Via = "defining"
			} else {
				hit.Via = "example"
			}
		} else if ex, ok := prof.expanded[scored]; ok {
			hit.Via = "cousin"
			hit.Source = ex.source
			hit.Defining = ex.defining
		}
		out = append(out, hit)
	}
	return out
}
