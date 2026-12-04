package main

import (
	"encoding/json"
	"fmt"
	"os"
)

// The routing policy (round 15, stage 3). The precedence
// that decides a line's fate in this program — the order
// the readers read in, the talk guard's veto, the
// arbitration's contradiction rules — was scattered
// conditionals: a literal in the guard, branches in the
// arbitration, a chain composed in code. It is now
// stated ONCE, as data, in a policy file
// (examples/policy.json): the reader chain's order, the
// guard's switch and its typed-words bar, the
// arbitration's switch and each of its rules' switches.
// The mechanisms stay code; WHICH of them run, in what
// order, and at what bar is the declaration.
//
// The shipped policy declares the behaviour the system
// already had — the migration rule of this stage: the
// declared policy first reproduces current behaviour
// exactly (the fence battery, byte-identical), and only
// then may a policy CHANGE be proposed, as its own
// commit measured on the sets it touches. A demo with
// no policy wired runs the built-in default, which is
// the shipped policy's values — so every older test,
// wiring none, keeps the behaviour it pinned.

// routePolicy is the declared routing policy.
type routePolicy struct {
	// Readers is the routing chain's reader order
	// (router.go): the names of the interpret surface's
	// readers, in the order they read a line.
	Readers []string `json:"readers"`
	// TalkGuard is the round-8 guard's declaration:
	// whether it may veto a claim, and the typed-words
	// bar a talk-read claim must rest on to stand.
	TalkGuard struct {
		Enabled       bool `json:"enabled"`
		MinTypedWords int  `json:"min_typed_words"`
	} `json:"talk_guard"`
	// Arbitration is the round-10 arbitration's
	// declaration: whether the trained read may
	// contradict a standing claim at all, and which of
	// its three rules are in force.
	Arbitration struct {
		Enabled         bool `json:"enabled"`
		TalkWithholds   bool `json:"talk_withholds"`
		ReplaceBound    bool `json:"replace_bound"`
		WithholdUnbound bool `json:"withhold_unbound"`
	} `json:"arbitration"`
}

// defaultPolicy is the built-in policy: the shipped
// policy's values, the behaviour the system runs when
// no policy file is wired.
func defaultPolicy() *routePolicy {
	p := &routePolicy{Readers: []string{"matcher", "label", "kind", "fallback"}}
	p.TalkGuard.Enabled = true
	p.TalkGuard.MinTypedWords = 2
	p.Arbitration.Enabled = true
	p.Arbitration.TalkWithholds = true
	p.Arbitration.ReplaceBound = true
	p.Arbitration.WithholdUnbound = true
	return p
}

// policyOrDefault is the demo's effective policy: the
// wired one, or the built-in default.
func (d *demo) policyOrDefault() *routePolicy {
	if d.policy != nil {
		return d.policy
	}
	return defaultPolicy()
}

// loadPolicy reads a policy file over the built-in
// default: fields the file states override, fields it
// omits keep the default's values. An absent file is
// the default itself, no error. A malformed file — bad
// JSON, an unknown or duplicated reader name, a
// typed-words bar below one — is an error that names
// the problem; the caller decides what to do with it
// (main reports it and runs the built-in policy: the
// declaration failed, the behaviour must not).
func loadPolicy(path string) (*routePolicy, error) {
	p := defaultPolicy()
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return p, nil
		}
		return nil, err
	}
	if err := json.Unmarshal(b, p); err != nil {
		return nil, fmt.Errorf("policy %s: %w", path, err)
	}
	seen := map[string]bool{}
	for _, name := range p.Readers {
		switch name {
		case "matcher", "label", "kind", "fallback":
		default:
			return nil, fmt.Errorf("policy %s: unknown reader %q (the readers are matcher, label, kind, fallback)", path, name)
		}
		if seen[name] {
			return nil, fmt.Errorf("policy %s: reader %q is named twice", path, name)
		}
		seen[name] = true
	}
	if len(p.Readers) == 0 {
		return nil, fmt.Errorf("policy %s: the readers list is empty — a policy must state the chain it routes on", path)
	}
	if p.TalkGuard.MinTypedWords < 1 {
		return nil, fmt.Errorf("policy %s: talk_guard.min_typed_words is %d — the bar is at least one typed word", path, p.TalkGuard.MinTypedWords)
	}
	return p, nil
}
