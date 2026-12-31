// askbrain is a small probe for talking to a merged
// gob (corpus 13+) the way the real brain will be used:
// just type. The brain picks the job itself -- code never
// supplies a job tag (John, 2026-12-31: nothing hard
// coded, learning by training). Corpus 13 trains plain
// input -> job word + answer, so the model generates
// which job it is doing as its first word; this surface
// only strips that generated word before printing.
//
// What code still does is session bookkeeping and
// serialization, no meaning decision:
//
//   - a plain line is sent as-is (the brain decides
//     social vs file vs slots from the words)
//   - once the session has more than one line, the last
//     2-3 lines are sent packed, each marked userturn,
//     exactly as corpus 13 packs conversation rows; the
//     brain decides what a packed conversation gets
//     (trained: the tying reply)
//
// Bare commands the USER types, for looking at the point
// directly -- the word is the user's ask, carried into
// the input, and the brain still generates its job word:
//
//	topic  point read of the session so far
//	gist   gist sentence for the session so far
//	reset  forget the session lines
//	quit   exit (EOF also exits)
//
// A legacy "chat <line>" still works and means the same
// as typing the line plain.
//
// Usage:
//
//	go run ./cmd/askbrain -gob testbrain13.gob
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
	gobPath := flag.String("gob", "testbrain13.gob",
		"path to a merged brain (.gob, e.g. wrapckpt output)")
	flag.Parse()

	b, err := brain.LoadBrain(*gobPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "askbrain:", err)
		os.Exit(1)
	}
	fmt.Printf("loaded %s — just type, the brain picks "+
		"the job itself. Commands: topic, gist, reset, quit\n",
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
			ask(b, commandInput("topic", session))
			continue
		case "gist":
			ask(b, commandInput("gist", session))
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
// and returns the model input for its reply. No job is
// chosen here: a lone line goes in as-is, and once the
// session holds several lines the last three go in
// packed. Which job either gets is the brain's learned
// call, generated as the first word of its reply. A
// legacy leading "chat " is stripped and treated as a
// plain line.
func plainTurn(session []string, line string) ([]string, string) {
	if len(line) > 5 && strings.EqualFold(line[:5], "chat ") {
		line = strings.TrimSpace(line[5:])
	}
	session = append(session, line)
	if len(session) == 1 {
		return session, line
	}
	return session, packLines(last(session, 3))
}

// commandInput is the topic/gist serialization: the word
// the user typed, then the packed session, as corpus 13
// trains it. The brain still generates its own job word.
func commandInput(word string, session []string) string {
	if len(session) == 0 {
		return word
	}
	return word + " " + packLines(last(session, 8))
}

// packLines is the corpus 13 conversation serialization:
// each user line prefixed with the plain userturn data
// token (see examples/MULTITURN.md).
func packLines(lines []string) string {
	parts := make([]string, len(lines))
	for i, line := range lines {
		parts[i] = brain.UserTurnToken + " " + line
	}
	return strings.Join(parts, " ")
}

// stripJobWord removes the job word the brain generated
// at the very start of its reply (only the seven known
// job words, only at the head), so the user sees the
// answer, never the label.
func stripJobWord(reply string) string {
	return brain.StripJobTag(strings.TrimSpace(reply))
}

func ask(b *brain.Brain, input string) {
	reply, err := b.Answer(input)
	if err != nil {
		fmt.Fprintln(os.Stderr, "askbrain:", err)
		return
	}
	fmt.Println(stripJobWord(reply))
}

func last(lines []string, n int) []string {
	if len(lines) > n {
		return lines[len(lines)-n:]
	}
	return lines
}
