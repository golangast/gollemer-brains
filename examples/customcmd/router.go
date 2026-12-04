package main

import (
	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/interpret"
)

// The routing surface (round 15, stage 2). This
// program's read of a line — the matcher's claim and
// the intent read alike — comes through the interpret
// package's Reader contract: the same engines the
// library surface runs (interpret/readers.go), composed
// here into the chain this program routes on:
//
//	matcher → label head → kind head → factorized fallback
//
// The composition is narrower than the library
// surface's own chain, deliberately: the relational
// composition and the session layer are the library's
// (a host program's readings carry relation facts and
// session memory), while this program's presentations
// carry their own object layer (objects.go) and its
// claims were never relation-composed. The engines are
// shared; only the composition is this program's — and
// the precedence the chain states is the precedence
// handle() always applied by hand: the matcher reads
// first, the trained read steers what it leaves behind.
//
// The chain is built lazily from the wired matcher and
// classifier and rebuilt whenever the matcher is (a
// registry reload, a taught command, a correction), so
// it can never read from a registry the program has
// already replaced.

func (d *demo) routerChain() *interpret.Chain {
	pol := d.policyOrDefault()
	if d.routeChain != nil && d.routeChainFor == d.matcher && d.routePolicyFor == pol {
		return d.routeChain
	}
	// The chain's order is the policy's declaration
	// (policy.go): the readers read in the order the
	// policy names them, each present only when its
	// source is wired.
	var readers []interpret.Reader
	for _, name := range pol.Readers {
		switch name {
		case "matcher":
			if d.matcher != nil {
				readers = append(readers, interpret.MatcherReader(d.matcher))
			}
		case "label":
			if d.clf != nil {
				readers = append(readers, interpret.LabelReader(d.clf))
			}
		case "kind":
			if d.clf != nil {
				readers = append(readers, interpret.KindReader(d.clf))
			}
		case "fallback":
			if d.clf != nil {
				readers = append(readers, interpret.FallbackReader(d.clf, d.factors()))
			}
		}
	}
	if len(readers) == 0 {
		d.routeChain = nil
		d.routeChainFor = d.matcher
		d.routePolicyFor = pol
		return nil
	}
	d.routeChain = interpret.NewChain(readers...)
	d.routeChainFor = d.matcher
	d.routePolicyFor = pol
	if d.routeSession == nil {
		d.routeSession = interpret.NewSession()
	}
	return d.routeChain
}

// routerReading runs the routing chain over one line.
// ok is false when nothing is wired that can read —
// neither a matcher nor a classifier.
func (d *demo) routerReading(line string) (interpret.Reading, bool) {
	chain := d.routerChain()
	if chain == nil {
		return interpret.Reading{}, false
	}
	r := chain.Read(line, d.routeSession)
	// The consistency checker (stage 4): when an
	// ontology is attached, the reading comes back
	// checked — an incoherent part set aside, the
	// reason named on the reading and in its trace.
	if d.checker != nil {
		d.checker.Degrade(&r)
	}
	return r, true
}

// claimFor reads a line for its matcher claim through
// the routing surface: the chain's matcher reader
// chooses, and the declaration returned is the
// registry's own entry for the chosen name, at the
// matcher's score. A wiring the chain cannot speak for
// (a matcher with no registry behind it) falls back to
// the matcher itself — the same engine, read directly.
func (d *demo) claimFor(line string) (cmdmatch.Declaration, float64, bool) {
	if reading, have := d.routerReading(line); have && reading.Command != "" && d.reg != nil {
		if decl, found := d.reg.Find(reading.Command); found {
			return decl, reading.CommandScore, true
		}
	}
	if d.matcher != nil {
		return d.matcher.Match(line)
	}
	return cmdmatch.Declaration{}, 0, false
}
