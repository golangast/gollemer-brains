package interpret

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"

	"github.com/golangast/gollemer-brains/cmdmatch"
	"github.com/golangast/gollemer-brains/intent"
)

// The ontology (round 15, stage 1): the system's
// classification, declared ONCE as data — kinds, the
// concepts under them (with sub-kinds), each concept's
// kind path, object words, object type and default
// relations, the relation vocabulary, the value-type
// vocabulary, the bindings between declared commands
// and trained concepts, and each command's stated
// shape. Before this file the same knowledge was real
// but scattered: kinds lived in the corpus, relations
// in cmdmatch's vocabulary, bindings in the registry,
// properties in derivations run at read time. The
// ontology assembles those sources into one declaration
// (BuildOntology) that a validator can hold against the
// sources themselves (Validate): every corpus label
// resolves to a kind path, every binding resolves to a
// concept, every relation's endpoints exist — and a
// violation is REPORTED, never silently dropped.
//
// The declaration describes the system as it is. It
// changes no behaviour: nothing in the read path
// consults it in this stage. Later stages route and
// check against it.

// Ontology is the whole declaration: one system's
// kinds, concepts, vocabularies, bindings, and command
// shapes, in a single data file (see FORMATS.md, "The
// ontology file").
type Ontology struct {
	Comment    string         `json:"comment,omitempty"`
	Kinds      []KindDecl     `json:"kinds"`
	Relations  []RelationDecl `json:"relations"`
	ValueTypes []string       `json:"value_types"`
	Bindings   []BindingDecl  `json:"bindings,omitempty"`
	Commands   []CommandDecl  `json:"commands,omitempty"`
}

// KindDecl is one kind and the concepts that live in
// it: the neighbourhood level of the kind path.
type KindDecl struct {
	Name     string        `json:"name"`
	Concepts []ConceptDecl `json:"concepts"`
}

// ConceptDecl is one trained meaning (a classifier
// label) filed in the ontology: its kind path (the
// kind it sits under, named by the KindDecl holding
// it, plus its sub-kind when the corpus declared one),
// the object words its factorized name carries, the
// type of the object it acts on, and its default
// relations — the properties layer's facts, stated.
type ConceptDecl struct {
	Label      string              `json:"label"`
	SubKind    string              `json:"subkind,omitempty"`
	Objects    []string            `json:"objects,omitempty"`
	ObjectType string              `json:"object_type,omitempty"`
	Relations  []cmdmatch.Relation `json:"relations,omitempty"`
}

// RelationDecl is one relation type's contract, as the
// vocabulary states it: its name, its inverse reading
// ("" when it has none), and the value type its slot
// expects ("" = any).
type RelationDecl struct {
	Name    string `json:"name"`
	Inverse string `json:"inverse,omitempty"`
	Range   string `json:"range,omitempty"`
}

// BindingDecl binds one declared command to the trained
// concept that speaks for it — the registry's stated
// intent field, assembled into the open.
type BindingDecl struct {
	Command string `json:"command"`
	Concept string `json:"concept"`
}

// CommandDecl is one declared command's stated shape:
// the slots it takes, their declared types, the type
// of the thing it acts on, the relations it states,
// and the concept it binds to ("" when it states none —
// a command with no trained voice). Verbatim from the
// registry: the ontology reports declarations, it does
// not edit them.
type CommandDecl struct {
	Name       string              `json:"name"`
	Slots      []string            `json:"slots,omitempty"`
	SlotTypes  map[string]string   `json:"slot_types,omitempty"`
	ObjectType string              `json:"object_type,omitempty"`
	Relations  []cmdmatch.Relation `json:"relations,omitempty"`
	Intent     string              `json:"intent,omitempty"`
}

// Concept returns the declaration of one concept by
// label, and the kind it is filed under.
func (o *Ontology) Concept(label string) (ConceptDecl, string, bool) {
	for _, k := range o.Kinds {
		for _, c := range k.Concepts {
			if c.Label == label {
				return c, k.Name, true
			}
		}
	}
	return ConceptDecl{}, "", false
}

// KindOf returns the kind a concept is filed under in
// the ontology — the declared kind path's top level —
// or "" when the ontology does not know the label.
func (o *Ontology) KindOf(label string) string {
	_, kind, ok := o.Concept(label)
	if !ok {
		return ""
	}
	return kind
}

// BoundConcept returns the concept a command binds to,
// or "" when the command states no binding (or is not
// declared here).
func (o *Ontology) BoundConcept(command string) string {
	for _, b := range o.Bindings {
		if b.Command == command {
			return b.Concept
		}
	}
	return ""
}

// BoundCommand returns the command bound to a concept,
// or "" when no command serves it.
func (o *Ontology) BoundCommand(concept string) string {
	for _, b := range o.Bindings {
		if b.Concept == concept {
			return b.Command
		}
	}
	return ""
}

// BuildOntology assembles the ontology declaration
// from the live sources: a declarations registry and a
// trained intent classifier. Every fact in it is read
// off those sources by the same derivations the read
// path uses (DeriveFactors for the object words, the
// properties layer for object types and default
// relations), so the declaration cannot drift from the
// machinery it describes. Assembly is deterministic:
// kinds and their concepts are sorted, the vocabularies
// sorted, commands in registry order, bindings in
// registry order.
func BuildOntology(reg *cmdmatch.Registry, clf *intent.Classifier) *Ontology {
	o := &Ontology{}
	// The vocabularies, whole, from cmdmatch.
	for _, name := range cmdmatch.RelationNames() {
		spec, _ := cmdmatch.RelationSpecFor(name)
		o.Relations = append(o.Relations, RelationDecl{Name: spec.Name, Inverse: spec.Inverse, Range: spec.Range})
	}
	o.ValueTypes = cmdmatch.ValueTypes()
	if clf != nil {
		factors := DeriveFactors(clf)
		byKind := map[string][]ConceptDecl{}
		for _, label := range clf.Labels {
			f := factors.ByLabel[label]
			props := labelProperties(label, f)
			cd := ConceptDecl{
				Label:      label,
				SubKind:    clf.SubKindOf(label),
				Objects:    f.Objects,
				ObjectType: props.ObjectType,
				Relations:  props.Relations,
			}
			kind := clf.KindOf(label)
			byKind[kind] = append(byKind[kind], cd)
		}
		kinds := make([]string, 0, len(byKind))
		for k := range byKind {
			kinds = append(kinds, k)
		}
		sort.Strings(kinds)
		for _, k := range kinds {
			concepts := byKind[k]
			sort.Slice(concepts, func(i, j int) bool { return concepts[i].Label < concepts[j].Label })
			o.Kinds = append(o.Kinds, KindDecl{Name: k, Concepts: concepts})
		}
	}
	if reg != nil {
		for _, decl := range reg.Scripts {
			cd := CommandDecl{
				Name:       decl.Name,
				Slots:      decl.Slots,
				SlotTypes:  decl.SlotTypes,
				ObjectType: decl.ObjectType,
				Relations:  decl.Relations,
				Intent:     decl.Intent,
			}
			o.Commands = append(o.Commands, cd)
			if decl.Intent != "" {
				o.Bindings = append(o.Bindings, BindingDecl{Command: decl.Name, Concept: decl.Intent})
			}
		}
	}
	return o
}

// LoadOntology reads an ontology declaration from a
// JSON file (the shape BuildOntology writes).
func LoadOntology(path string) (*Ontology, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var o Ontology
	if err := json.Unmarshal(b, &o); err != nil {
		return nil, fmt.Errorf("interpret: ontology %s: %w", path, err)
	}
	return &o, nil
}

// Save writes the declaration as indented JSON — the
// form the ontology files are kept in.
func (o *Ontology) Save(path string) error {
	b, err := json.MarshalIndent(o, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

// Validate holds the declaration against the sources it
// claims to describe — a registry and a trained
// classifier, either of which may be nil to skip its
// checks — and returns every violation it finds, each
// naming the fact that does not resolve. An empty
// result means the declaration and the sources agree.
// Nothing is repaired or dropped here: a violation is
// a report, and fixing it is a data decision made in
// the open (a corpus row, a registry entry, or the
// declaration itself).
func (o *Ontology) Validate(reg *cmdmatch.Registry, clf *intent.Classifier) []string {
	var out []string
	report := func(format string, args ...any) {
		out = append(out, fmt.Sprintf(format, args...))
	}

	// The vocabularies must be the vocabularies: the
	// relation section states cmdmatch's own table,
	// the value-type section its own list.
	vocab := map[string]RelationDecl{}
	for _, r := range o.Relations {
		if _, dup := vocab[r.Name]; dup {
			report("relation %q is declared twice", r.Name)
		}
		vocab[r.Name] = r
		spec, ok := cmdmatch.RelationSpecFor(r.Name)
		if !ok {
			report("relation %q is not in the relation vocabulary", r.Name)
			continue
		}
		if spec.Inverse != r.Inverse || spec.Range != r.Range {
			report("relation %q declares inverse %q range %q, but the vocabulary says inverse %q range %q", r.Name, r.Inverse, r.Range, spec.Inverse, spec.Range)
		}
	}
	for _, name := range cmdmatch.RelationNames() {
		if _, ok := vocab[name]; !ok {
			report("relation %q is missing from the declaration", name)
		}
	}
	knownType := map[string]bool{}
	for _, t := range o.ValueTypes {
		if knownType[t] {
			report("value type %q is declared twice", t)
		}
		knownType[t] = true
		if !cmdmatch.KnownValueType(t) {
			report("value type %q is not in the value-type vocabulary", t)
		}
	}
	for _, t := range cmdmatch.ValueTypes() {
		if !knownType[t] {
			report("value type %q is missing from the declaration", t)
		}
	}
	checkType := func(where, t string) {
		if t != "" && !knownType[t] {
			report("%s names type %q, which the declaration's value-type vocabulary does not know", where, t)
		}
	}
	checkRelations := func(where string, rels []cmdmatch.Relation, slots []string, reg *cmdmatch.Registry) {
		slotSet := map[string]bool{}
		for _, s := range slots {
			slotSet[s] = true
		}
		for _, r := range rels {
			if _, ok := vocab[r.Name]; !ok {
				report("%s states relation %q, which is not in the declared vocabulary", where, r.Name)
			}
			if r.Slot != "" && slots != nil && !slotSet[r.Slot] {
				report("%s states relation %q on slot %q, which is not one of its declared slots", where, r.Name, r.Slot)
			}
			if r.Target != "" && reg != nil {
				if _, ok := reg.Find(r.Target); !ok {
					report("%s states relation %q targeting %q, which is not a declared command — the endpoint does not exist", where, r.Name, r.Target)
				}
			}
		}
	}

	// Concepts: every one filed once, under a kind path
	// the corpus agrees with.
	filed := map[string]string{} // label -> kind it is filed under
	for _, k := range o.Kinds {
		seen := map[string]bool{}
		for _, c := range k.Concepts {
			if seen[c.Label] {
				report("concept %q is declared twice under kind %q", c.Label, k.Name)
			}
			seen[c.Label] = true
			if prev, dup := filed[c.Label]; dup {
				report("concept %q is filed under two kinds: %q and %q", c.Label, prev, k.Name)
			}
			filed[c.Label] = k.Name
			checkType(fmt.Sprintf("concept %q", c.Label), c.ObjectType)
			checkRelations(fmt.Sprintf("concept %q", c.Label), c.Relations, nil, reg)
			if clf != nil {
				if want := clf.KindOf(c.Label); want != k.Name {
					report("concept %q is filed under kind %q, but the corpus puts it under %q", c.Label, k.Name, want)
				}
				if want := clf.SubKindOf(c.Label); want != c.SubKind {
					report("concept %q declares subkind %q, but the corpus says %q", c.Label, c.SubKind, want)
				}
				if c.SubKind != "" {
					if parent := clf.SubKindParent(c.SubKind); parent != "" && parent != k.Name {
						report("concept %q sits in subkind %q, whose parent kind is %q, not %q", c.Label, c.SubKind, parent, k.Name)
					}
				}
			}
		}
	}
	if clf != nil {
		for _, label := range clf.Labels {
			if _, ok := filed[label]; !ok {
				report("corpus label %q (kind %q) resolves to no concept in the declaration", label, clf.KindOf(label))
			}
		}
	}

	// Commands and bindings: stated shapes check out,
	// and the bindings are exactly the registry's
	// stated intents, each resolving to a concept.
	stated := map[string]string{} // command -> intent the registry states
	if reg != nil {
		for _, decl := range reg.Scripts {
			if decl.Intent != "" {
				stated[decl.Name] = decl.Intent
			}
		}
	}
	declaredCmd := map[string]CommandDecl{}
	for _, cd := range o.Commands {
		if _, dup := declaredCmd[cd.Name]; dup {
			report("command %q is declared twice", cd.Name)
		}
		declaredCmd[cd.Name] = cd
		where := fmt.Sprintf("command %q", cd.Name)
		checkType(where, cd.ObjectType)
		for slot, t := range cd.SlotTypes {
			checkType(fmt.Sprintf("%s slot %q", where, slot), t)
		}
		checkRelations(where, cd.Relations, cd.Slots, reg)
		if reg != nil {
			decl, ok := reg.Find(cd.Name)
			if !ok {
				report("command %q is declared in the ontology but not in the registry", cd.Name)
				continue
			}
			if decl.Intent != cd.Intent {
				report("command %q declares intent %q in the ontology, but the registry states %q", cd.Name, cd.Intent, decl.Intent)
			}
		}
	}
	if reg != nil {
		for _, decl := range reg.Scripts {
			if _, ok := declaredCmd[decl.Name]; !ok {
				report("registry command %q is missing from the ontology's commands", decl.Name)
			}
		}
	}
	bound := map[string]string{}
	for _, b := range o.Bindings {
		if prev, dup := bound[b.Command]; dup {
			report("command %q is bound twice: to %q and to %q", b.Command, prev, b.Concept)
		}
		bound[b.Command] = b.Concept
		if reg != nil {
			if _, ok := reg.Find(b.Command); !ok {
				report("binding names command %q, which is not in the registry", b.Command)
			}
		}
		if _, _, ok := o.Concept(b.Concept); !ok {
			report("binding for command %q names concept %q, which resolves to no concept in the declaration", b.Command, b.Concept)
		}
		if want, ok := stated[b.Command]; ok && want != b.Concept {
			report("binding says command %q serves concept %q, but the registry states intent %q", b.Command, b.Concept, want)
		}
	}
	for cmd, intent := range stated {
		if bound[cmd] != intent {
			report("registry command %q states intent %q, but the bindings carry no such binding", cmd, intent)
		}
	}
	return out
}
