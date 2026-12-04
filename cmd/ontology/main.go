// Command ontology assembles and validates the ontology
// declaration (round 15): the system's classification —
// kinds, concepts, relations, bindings — declared once
// as data, in one file.
//
// Build mode (the default) assembles the declaration
// from the live sources — a training-pairs file (the
// corpus: kinds, concepts, kind paths) and a
// declarations file (the registry: bindings, command
// shapes) — and writes it:
//
//	go run ./cmd/ontology -pairs examples/pairs.jsonl -registry examples/commands.json -out examples/ontology.json
//
// Check mode holds an existing declaration against the
// same sources and names every violation it finds (a
// corpus label with no concept, a binding that resolves
// nowhere, a relation endpoint that does not exist):
//
//	go run ./cmd/ontology -check -ontology examples/ontology.json -pairs examples/pairs.jsonl -registry examples/commands.json
//
// Violations are reported, never silently dropped, and
// the exit code says so: 0 when the declaration and the
// sources agree, 1 when they do not.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/data"
	"github.com/golangast/gollemer-brains/intent"
	"github.com/golangast/gollemer-brains/interpret"
)

func main() {
	pairsFlag := flag.String("pairs", "examples/pairs.jsonl", "path to the training-pairs file (the corpus)")
	registryFlag := flag.String("registry", "examples/commands.json", "path to the declarations file (the registry)")
	outFlag := flag.String("out", "examples/ontology.json", "where to write the assembled declaration (build mode)")
	checkFlag := flag.Bool("check", false, "validate an existing declaration against the sources instead of building one")
	ontologyFlag := flag.String("ontology", "examples/ontology.json", "path to the declaration to validate (check mode)")
	flag.Parse()

	reg, err := cmdmatch.LoadRegistry(*registryFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, "ontology:", err)
		os.Exit(2)
	}
	pairs, err := data.LoadPairs(*pairsFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, "ontology:", err)
		os.Exit(2)
	}
	var clf *intent.Classifier
	if len(intent.Rows(pairs)) > 0 {
		c, err := intent.Train(pairs, intent.DefaultThreshold)
		if err != nil {
			fmt.Fprintln(os.Stderr, "ontology:", err)
			os.Exit(2)
		}
		clf = c
	}

	var o *interpret.Ontology
	if *checkFlag {
		o, err = interpret.LoadOntology(*ontologyFlag)
		if err != nil {
			fmt.Fprintln(os.Stderr, "ontology:", err)
			os.Exit(2)
		}
	} else {
		o = interpret.BuildOntology(reg, clf)
		o.Comment = "The ontology of the shipped chat domain: kinds, concepts, relations and bindings, assembled from examples/pairs.jsonl and examples/commands.json by cmd/ontology (round 15). It describes the system as it is — regenerate it when the corpus or the registry changes, and let the validator (cmd/ontology -check) say whether the declaration and the sources still agree."
	}

	violations := o.Validate(reg, clf)
	if *checkFlag {
		if len(violations) > 0 {
			for _, v := range violations {
				fmt.Println("violation:", v)
			}
			fmt.Fprintf(os.Stderr, "ontology: %d violation(s)\n", len(violations))
			os.Exit(1)
		}
		fmt.Println("ontology: the declaration and the sources agree — no violations.")
		return
	}
	if len(violations) > 0 {
		// An assembly that does not validate against its
		// own sources is not written: the disagreement
		// is the report.
		for _, v := range violations {
			fmt.Println("violation:", v)
		}
		fmt.Fprintf(os.Stderr, "ontology: the assembled declaration does not validate against its sources — not written\n")
		os.Exit(1)
	}
	if err := o.Save(*outFlag); err != nil {
		fmt.Fprintln(os.Stderr, "ontology:", err)
		os.Exit(2)
	}
	n := 0
	for _, k := range o.Kinds {
		n += len(k.Concepts)
	}
	fmt.Printf("ontology: wrote %s — %d kinds, %d concepts, %d relations, %d bindings, %d commands; no violations.\n",
		*outFlag, len(o.Kinds), n, len(o.Relations), len(o.Bindings), len(o.Commands))
}
