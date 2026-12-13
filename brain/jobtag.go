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
)

// JobTags is every declared job tag. trainIntents strips a
// leading tag before fitting the classifier sidecar, so the
// sidecar trains on byte-identical rows to the unmerged file
// brain and filePredict cannot drift.
var JobTags = []string{FileTaskTag, SlotsTaskTag}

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
