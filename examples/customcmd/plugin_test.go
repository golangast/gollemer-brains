package main

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/data"
	"github.com/golangast/gollemer-brains/intent"
	"github.com/golangast/gollemer-brains/interpret"
)

// The plug-in proof (round 15, stage 5): a NEW domain
// joins this program by DECLARATION ONLY — a folder
// under examples/ carrying a plugin.json marker and the
// domain's own data files (commands.json, pairs.jsonl,
// probes.jsonl, and the ontology.json assembled from
// them). No code names the domain; this harness
// discovers every marked folder and drives its declared
// probes through the demo's own routing machinery —
// the reader chain, the talk guard, the arbitration,
// the consistency checker — with the domain's registry
// and an in-memory-trained classifier. No gobs: a
// plug-in domain trains at load, like the read itself.
//
// Probes score the way triage's do: right / wrong /
// abstain, where a probe expecting "" is a control from
// outside the domain and reading it as anything is the
// one unforgivable failure. The domain's own ontology
// must also validate clean against its sources — a
// plug-in whose declaration disagrees with its data
// does not get to route.

type pluginProbe struct {
	Input  string `json:"input"`
	Expect string `json:"expect"` // a label, "cmd:<name>", or "" for abstain
}

// routedAs is the demo's routing decision for one line,
// up to the point handle() commits to a claim or a
// read: the claim path (claim, guard, arbitration) or,
// unclaimed, the intent read's label. It mirrors
// handle()'s own order — the harness judges the
// program's decisions, not a parallel reimplementation
// of them.
func (d *demo) routedAs(line string) string {
	decl, _, ok := d.claimFor(line)
	if ok {
		if v, _ := d.talkGuardVeto(line, decl); v {
			ok = false
		}
	}
	if ok {
		if repl, _, outcome, _ := d.arbitrateClaim(line, decl); outcome != arbStand {
			if outcome == arbReplace {
				return "cmd:" + repl.Name
			}
			ok = false
		}
	}
	if ok {
		return "cmd:" + decl.Name
	}
	read, have := d.readIntent(line)
	if !have {
		return ""
	}
	return read.label
}

func TestPluginDomains(t *testing.T) {
	entries, err := os.ReadDir("..")
	if err != nil {
		t.Fatal(err)
	}
	found := 0
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		dir := filepath.Join("..", e.Name())
		if _, err := os.Stat(filepath.Join(dir, "plugin.json")); err != nil {
			continue
		}
		found++
		t.Run(e.Name(), func(t *testing.T) { runPluginDomain(t, dir) })
	}
	if found == 0 {
		t.Fatal("no plug-in domains discovered — the stage-5 proof domain is missing")
	}
}

func runPluginDomain(t *testing.T, dir string) {
	reg, err := cmdmatch.LoadRegistry(filepath.Join(dir, "commands.json"))
	if err != nil {
		t.Fatalf("the plug-in's registry must load: %v", err)
	}
	pairs, err := data.LoadPairs(filepath.Join(dir, "pairs.jsonl"))
	if err != nil {
		t.Fatalf("the plug-in's pairs must load: %v", err)
	}
	clf, err := intent.Train(pairs, intent.DefaultThreshold)
	if err != nil {
		t.Fatalf("the plug-in's pairs must train: %v", err)
	}
	onto, err := interpret.LoadOntology(filepath.Join(dir, "ontology.json"))
	if err != nil {
		t.Fatalf("the plug-in's ontology must load: %v", err)
	}
	if v := onto.Validate(reg, clf); len(v) > 0 {
		t.Fatalf("the plug-in's ontology must agree with its sources:\n%s", strings.Join(v, "\n"))
	}
	d := &demo{
		reg:       reg,
		matcher:   cmdmatch.NewMatcher(reg),
		clf:       clf,
		arbitrate: true,
		checker:   interpret.NewChecker(onto),
	}
	f, err := os.Open(filepath.Join(dir, "probes.jsonl"))
	if err != nil {
		t.Fatalf("the plug-in's probes must load: %v", err)
	}
	defer f.Close()
	var probes []pluginProbe
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var p pluginProbe
		if err := json.Unmarshal([]byte(line), &p); err != nil {
			t.Fatalf("bad probe line %q: %v", line, err)
		}
		probes = append(probes, p)
	}
	var right, wrong, abstain int
	for _, p := range probes {
		got := d.routedAs(p.Input)
		switch {
		case got == p.Expect:
			right++
		case got == "":
			abstain++
			if p.Expect != "" {
				t.Logf("ABSTAIN: %q, want %q", p.Input, p.Expect)
			}
		default:
			wrong++
			t.Logf("WRONG: %q -> %s, want %q", p.Input, got, p.Expect)
			if p.Expect == "" {
				t.Errorf("control line read as something — the failure mode must be abstention: %q -> %s", p.Input, got)
			}
		}
	}
	t.Logf("plug-in %s: %d right / %d wrong / %d abstain of %d", filepath.Base(dir), right, wrong, abstain, len(probes))
	if wrong > 0 {
		t.Errorf("plug-in %s: %d probes read wrong (see log)", filepath.Base(dir), wrong)
	}
}
