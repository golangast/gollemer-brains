// askbrain is a small probe for talking to a merged
// pointtask gob (corpus 9+) before the tying reply is
// wired into the one prompt. Type lines; each turn the
// last 2-3 session lines are packed exactly as corpus 9
// synthesis rows serialize them:
//
//	nexttask userturn <line> userturn <line> ...
//
// and the model's tying reply is printed. Bare commands:
//
//	topic       pointtask read of the session so far
//	gist        gisttask sentence for the session so far
//	chat <line> chattask social reply to one line
//	            (corpus 11+; older gobs never learned it)
//	reset       forget the session lines
//	quit        exit (EOF also exits)
//
// Usage:
//
//	go run ./cmd/askbrain -gob testbrain9.gob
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
	gobPath := flag.String("gob", "testbrain9.gob",
		"path to a merged pointtask brain (.gob, e.g. wrapckpt output)")
	flag.Parse()

	b, err := brain.LoadBrain(*gobPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "askbrain:", err)
		os.Exit(1)
	}
	fmt.Printf("loaded %s — type lines, it replies with the point. "+
		"Commands: topic, gist, chat <line>, reset, quit\n", *gobPath)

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
		if len(line) > 5 && strings.EqualFold(line[:5], "chat ") {
			ask(b, brain.ChatTaskTag+" "+
				strings.TrimSpace(line[5:]))
			continue
		}
		session = append(session, line)
		ask(b, synthesisInput(last(session, 3)))
	}
	if err := sc.Err(); err != nil {
		fmt.Fprintln(os.Stderr, "askbrain:", err)
		os.Exit(1)
	}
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
