package cmdmatch

import "testing"

// The destination bar (round 8): a line that names a
// destination folder — "to the folder <value>" — can only
// be claimed by a script with a slot that could seat that
// destination. Two ordinary words of a slotless script's
// description ("moves", "folder") are not a claim about
// such a line.

func destinationRegistry() *Registry {
	return &Registry{Scripts: []Declaration{
		{
			Name:        "clean-downloads",
			Command:     "./clean.sh",
			Description: "cleans out the downloads folder and moves old files to the trash",
		},
		{
			Name:        "migrate-database",
			Command:     "./migrate.sh",
			Description: "migrates a database from one folder to another",
			Slots:       []string{"from", "to"},
			Examples:    []string{"move the database to the folder archives"},
		},
	}}
}

func TestDestinationBarVetoesSlotlessClaim(t *testing.T) {
	m := NewMatcher(destinationRegistry())
	for _, line := range []string{
		"move it to the folder main",
		"move it to the folder backups",
	} {
		if decl, _, ok := m.Match(line); ok {
			t.Errorf("Match(%q) = %s, want abstention (destination bar)", line, decl.Name)
		}
		// The ranking itself is untouched: the bar is a
		// claim rule, not a scoring change.
		if ranked := m.Rank(line); len(ranked) == 0 || ranked[0].Script.Name != "clean-downloads" {
			t.Errorf("Rank(%q) top = %v, want clean-downloads still ranked first", line, ranked)
		}
	}
}

func TestDestinationBarLeavesSeatedAndOrdinaryClaimsAlone(t *testing.T) {
	m := NewMatcher(destinationRegistry())
	// A winner that CAN seat the destination keeps it.
	if decl, _, ok := m.Match("move the database to the folder main"); !ok || decl.Name != "migrate-database" {
		t.Errorf("Match(move the database…) = %v %v, want migrate-database", decl.Name, ok)
	}
	// No destination phrase: the slotless script's own
	// territory is unchanged.
	if decl, _, ok := m.Match("clean out the downloads folder"); !ok || decl.Name != "clean-downloads" {
		t.Errorf("Match(clean out…) = %v %v, want clean-downloads", decl.Name, ok)
	}
	if decl, _, ok := m.Match("my downloads folder is a mess, tidy it up"); ok && decl.Name != "clean-downloads" {
		t.Errorf("Match(downloads folder mess) = %v, want clean-downloads or abstention", decl.Name)
	}
}
