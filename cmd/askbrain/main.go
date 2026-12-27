// askbrain is a small probe for talking to a merged
// gob (corpus 11+) the way the real brain will be used:
// just type. The job tags are training labels inside the
// model; the user never types one. The surface picks the
// job from the shape of the conversation, not from the
// words in a line:
//
//   - first plain line of a session: chattask, the social
//     reply to that line
//
//   - each plain line after that: nexttask, the tying
//     reply over the last 2-3 session lines, packed
//     exactly as corpus 9 synthesis rows serialize them:
//
//     nexttask userturn <line> userturn <line> ...
//
// Bare commands, for looking at the point directly:
//
//	topic  pointtask read of the session so far
//	gist   gisttask sentence for the session so far
//	reset  forget the session lines (next line is a
//	       fresh first line, so it gets a social reply)
//	quit   exit (EOF also exits)
//
// The other trained jobs are not typed at either:
// filetask and slotstask feed the acting side (customcmd)
// and sametask is a training proxy, so none of them is a
// reply surface here. A legacy "chat <line>" still works
// and means the same as typing the line plain.
//
// Usage:
//
//	go run ./cmd/askbrain -gob testbrain11.gob
package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/golangast/gollemer-brains/brain"
)

func main() {
	gobPath := flag.String("gob", "testbrain11.gob",
		"path to a merged brain (.gob, e.g. wrapckpt output)")
	flag.Parse()

	b, err := brain.LoadBrain(*gobPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "askbrain:", err)
		os.Exit(1)
	}
	fmt.Printf("loaded %s — just type. First line gets a "+
		"reply, more lines get the point tying them "+
		"together. Commands: topic, gist, reset, quit\n",
		*gobPath)

	var session []string
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for {
		fmt.Print("> ")
		if !sc.Scan() {
			break
		}
		line := strings.TrimSpace(sc.Text())
		switch strings.ToLower(line) {
		case "":
			continue
		case "quit", "exit":
			return
		case "reset":
			session = nil
			fmt.Println("(session cleared)")
			continue
		case "topic":
			ask(b, convInput(brain.PointTaskTag, session))
			continue
		case "gist":
			ask(b, convInput(brain.GistTaskTag, session))
			continue
		}
		var input string
		session, input = plainTurn(session, line)
		ask(b, input)
	}
	if err := sc.Err(); err != nil {
		fmt.Fprintln(os.Stderr, "askbrain:", err)
		os.Exit(1)
	}
}

// plainTurn records one plain typed line in the session
// and returns the model input for its reply. No tag is
// typed by the user: a session's first line is answered
// socially (chattask), later lines get the tying reply
// over the session so far (nexttask). A legacy leading
// "chat " is stripped and treated as a plain line.
func plainTurn(session []string, line string) ([]string, string) {
	if len(line) > 5 && strings.EqualFold(line[:5], "chat ") {
		line = strings.TrimSpace(line[5:])
	}
	session = append(session, line)
	if len(session) == 1 {
		return session, brain.ChatTaskTag + " " + line
	}
	return session, synthesisInput(last(session, 3))
}

func ask(b *brain.Brain, input string) {
	reply, err := b.Answer(input)
	if err != nil {
		fmt.Fprintln(os.Stderr, "askbrain:", err)
		return
	}
	fmt.Println(reply)
}

// synthesisInput is the corpus 9 synthesis serialization:
// nexttask tag, each user line prefixed with the plain
// userturn data token (see examples/MULTITURN.md).
func synthesisInput(lines []string) string {
	parts := make([]string, len(lines))
	for i, line := range lines {
		parts[i] = "userturn " + line
	}
	return brain.NextTaskTag + " " + strings.Join(parts, " ")
}

// convInput is the pointtask/gisttask serialization: tag,
// then session lines joined by the declared separator.
func convInput(tag string, lines []string) string {
	return tag + " " + strings.Join(last(lines, 8),
		" "+brain.LineSeparator+" ")
}

func last(lines []string, n int) []string {
	if len(lines) > n {
		return lines[len(lines)-n:]
	}
	return lines
}
