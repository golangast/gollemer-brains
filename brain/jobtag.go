package brain

import "strings"

// Job words for the merged brain. Corpora up to 12 carried
// the job as a declared tag prepended to every training
// input, and the surface prepended the same tag at inference
// -- which meant code, not the brain, chose the job. Corpus
// 13 (2026-12-31, John's "nothing hard coded... brain picks
// the job itself") moves the job word to the head of the
// OUTPUT: plain input in, the model generates its job word
// first, then the answer, and code only strips the generated
// word before printing. The user never types or sees it.
// The constants stay declared data either way: augmentation
// must never mangle them, and stripping must know the set.
const (
	FileTaskTag  = "filetask"
	SlotsTaskTag = "slotstask"
	// PointTaskTag is the third job: read a short
	// conversation (lines joined by LineSeparator) and
	// answer with its point, in pointread's format:
	// topic <label> want <label|none> tone <label|none>.
	// Corpus 5 keeps the tag and changes the topic slot
	// to copied subject words (examples/BUILDLABEL.md).
	PointTaskTag = "pointtask"
	// Abstract point jobs (2026-12-21, John's "do all
	// three"; design examples/ABSTRACTPOINT.md). Same
	// conversation input, three other ways of showing
	// the point was understood, all learned:
	//   gisttask: say the point in one plain sentence.
	//   nexttask: predict the conversation's next line.
	//   sametask: two conversations joined by
	//     ConvSeparator; answer "same point" or
	//     "different point" (the seq2seq-shaped proxy
	//     for meaning-as-distance; see the design doc
	//     for what it does and does not prove).
	GistTaskTag = "gisttask"
	NextTaskTag = "nexttask"
	SameTaskTag = "sametask"
	// ChatTaskTag is the social job (corpus 11,
	// 2026-12-25, John's "make sure its everything"):
	// one user line, the shipped chat brain's reply --
	// small talk answered, action lines answered as
	// understanding (not acting), code explained only.
	// Single line, so not a ConversationTag: augment
	// applies, as in the shipped chat recipe.
	ChatTaskTag = "chattask"
	// LineSeparator joins conversation lines inside a
	// pointtask input. Declared invented token, no other
	// use in any corpus, never typed or seen by the user.
	LineSeparator = "nextline"
	// ConvSeparator joins the two conversations inside a
	// sametask input. Same declared-token discipline.
	ConvSeparator = "otherconv"
	// UserTurnToken marks each packed session line inside a
	// conversation input (corpus 9 synthesis onward; corpus
	// 13 packs every conversation job this way). Plain data
	// token, never typed or seen by the user.
	UserTurnToken = "userturn"
)

// JobTags is every declared job word. trainIntents strips a
// leading tag before fitting the classifier sidecar (corpus
// 13 inputs are already plain, so stripping is the identity
// there), and askbrain strips the job word the model
// generated at the head of its reply.
var JobTags = []string{FileTaskTag, SlotsTaskTag, PointTaskTag,
	GistTaskTag, NextTaskTag, SameTaskTag, ChatTaskTag}

// ConversationTags are the jobs whose input is a whole
// conversation: their rows train clean (augment 0), because
// sequence rows' few load-bearing tone/want/subject words
// and the declared separators must not be mangled.
var ConversationTags = []string{PointTaskTag, GistTaskTag,
	NextTaskTag, SameTaskTag}

// DeclaredTokens are the invented tokens augmentation must
// never mangle: job tags and the conversation separators.
var DeclaredTokens = map[string]bool{
	FileTaskTag: true, SlotsTaskTag: true,
	PointTaskTag: true, GistTaskTag: true,
	NextTaskTag: true, SameTaskTag: true,
	ChatTaskTag:   true,
	LineSeparator: true, ConvSeparator: true,
	UserTurnToken: true,
}

// HasConversationTag reports whether a training input is a
// conversation row in the pre-corpus-13 shape (any of
// ConversationTags at the head).
func HasConversationTag(line string) bool {
	for _, tag := range ConversationTags {
		if strings.HasPrefix(line, tag+" ") {
			return true
		}
	}
	return false
}

// IsConversationInput reports whether a training input is a
// conversation row, in either shape: a legacy conversation
// tag at the head (corpora up to 12), or corpus 13's plain
// packing -- session lines marked with UserTurnToken (the
// topic/gist forms carry the user's typed word before the
// packing), or two packed conversations joined by
// ConvSeparator. Conversation rows train clean (augment 0);
// single chat/file/slots lines augment as before.
func IsConversationInput(line string) bool {
	if HasConversationTag(line) {
		return true
	}
	fields := strings.Fields(line)
	for _, w := range fields {
		if w == UserTurnToken || w == ConvSeparator {
			return true
		}
	}
	return false
}

// StripJobTag removes one declared leading job tag from a line,
// returning the line unchanged when it carries none.
func StripJobTag(line string) string {
	for _, tag := range JobTags {
		if line == tag {
			return ""
		}
		if strings.HasPrefix(line, tag+" ") {
			return strings.TrimPrefix(line, tag+" ")
		}
	}
	return line
}
