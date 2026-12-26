package brain

import "strings"

// Job tags for the brain-merge experiment (stage 1: file +
// extractor in one model). A tag is declared data: the merged
// corpus generator prepends it to every training input and the
// router prepends the same tag at inference, so the model is
// told which job it is doing instead of guessing from the line.
// The user never types or sees a tag.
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
)

// JobTags is every declared job tag. trainIntents strips a
// leading tag before fitting the classifier sidecar, so the
// sidecar trains on byte-identical rows to the unmerged file
// brain and filePredict cannot drift.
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
	ChatTaskTag: true,
	LineSeparator: true, ConvSeparator: true,
}

// HasConversationTag reports whether a training input is a
// conversation row (any of ConversationTags at the head).
func HasConversationTag(line string) bool {
	for _, tag := range ConversationTags {
		if strings.HasPrefix(line, tag+" ") {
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
