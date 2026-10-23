package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestTerminalHistoryRoundTripsSubmittedText(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".gobot", terminalHistoryFilename)
	history := newTerminalHistory(path, false)
	inputs := []string{"  leading and trailing  ", "first line\n second line\n", "こんにちは 🌙"}
	for _, input := range inputs {
		if err := history.remember(input); err != nil {
			t.Fatal(err)
		}
	}

	reloaded := newTerminalHistory(path, false)
	if err := reloaded.load(); err != nil {
		t.Fatal(err)
	}
	if got := reloaded.entriesSnapshot(); !reflect.DeepEqual(got, inputs) {
		t.Fatalf("entries = %#v, want %#v", got, inputs)
	}
}

func TestTerminalHistorySkipsBlankDeduplicatesAndCaps(t *testing.T) {
	history := newTerminalHistory(filepath.Join(t.TempDir(), "history.json"), true)
	if err := history.remember(" \n\t "); err != nil {
		t.Fatal(err)
	}
	if err := history.remember("same"); err != nil {
		t.Fatal(err)
	}
	if err := history.remember("same"); err != nil {
		t.Fatal(err)
	}
	if got := history.entriesSnapshot(); !reflect.DeepEqual(got, []string{"same"}) {
		t.Fatalf("consecutive duplicate was not skipped: %#v", got)
	}
	for i := 0; i < terminalHistoryMaxItems+2; i++ {
		if err := history.remember("x" + string(rune('a'+i%20))); err != nil {
			t.Fatal(err)
		}
	}

	entries := history.entriesSnapshot()
	if len(entries) != terminalHistoryMaxItems {
		t.Fatalf("got %d entries, want %d", len(entries), terminalHistoryMaxItems)
	}
	if entries[0] != "xc" {
		t.Fatalf("oldest retained entry = %q, want %q", entries[0], "xc")
	}
	for _, entry := range entries {
		if strings.TrimSpace(entry) == "" {
			t.Fatalf("blank entry persisted: %q", entry)
		}
	}
}

func TestTerminalHistoryOmitsOversizedEntryWithoutChangingIt(t *testing.T) {
	path := filepath.Join(t.TempDir(), "history.json")
	history := newTerminalHistory(path, false)
	large := strings.Repeat("λ", terminalHistoryMaxEntryBytes/2+1)
	if len(large) <= terminalHistoryMaxEntryBytes {
		t.Fatal("test entry is not oversized in bytes")
	}
	if err := history.remember(large); err != nil {
		t.Fatal(err)
	}
	if got := history.entriesSnapshot(); len(got) != 0 {
		t.Fatalf("oversized input retained in history: %d entries", len(got))
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("oversized input created a history file: %v", err)
	}
	if len(large) != (terminalHistoryMaxEntryBytes/2+1)*2 {
		t.Fatal("UTF-8 test value changed")
	}
}

func TestTerminalHistoryCorruptFileIsNotOverwritten(t *testing.T) {
	path := filepath.Join(t.TempDir(), "history.json")
	original := []byte("{\"version\":1,\"entries\":[")
	if err := os.WriteFile(path, original, 0o600); err != nil {
		t.Fatal(err)
	}
	history := newTerminalHistory(path, false)
	if err := history.load(); err == nil {
		t.Fatal("load succeeded for corrupt history")
	}
	if err := history.remember("new input"); err == nil {
		t.Fatal("remember succeeded while history file is corrupt")
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(original) {
		t.Fatalf("corrupt file changed: got %q, want %q", got, original)
	}
}

func TestTerminalHistoryUnknownSchemaIsNotOverwritten(t *testing.T) {
	path := filepath.Join(t.TempDir(), "history.json")
	original := []byte("{\"version\":1,\"entries\":[\"old\"],\"other_data\":true}")
	if err := os.WriteFile(path, original, 0o600); err != nil {
		t.Fatal(err)
	}
	history := newTerminalHistory(path, false)
	if err := history.load(); err == nil {
		t.Fatal("load succeeded for an unknown schema")
	}
	if err := history.remember("new input"); err == nil {
		t.Fatal("remember succeeded while the file has an unknown schema")
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(original) {
		t.Fatalf("unknown file changed: got %q, want %q", got, original)
	}
}

func TestTerminalHistoryRejectsOversizedFileWithoutOverwriting(t *testing.T) {
	path := filepath.Join(t.TempDir(), "history.json")
	original := make([]byte, terminalHistoryMaxFileBytes+1)
	copy(original, []byte("{\"version\":1,\"entries\":[]}"))
	if err := os.WriteFile(path, original, 0o600); err != nil {
		t.Fatal(err)
	}
	history := newTerminalHistory(path, false)
	if err := history.load(); err == nil {
		t.Fatal("load succeeded for an oversized history file")
	}
	if err := history.remember("new input"); err == nil {
		t.Fatal("remember succeeded while history file is oversized")
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Size() != int64(len(original)) {
		t.Fatalf("oversized file changed size: got %d, want %d", info.Size(), len(original))
	}
}

func TestTerminalHistoryDisableKeepsOnlyInMemoryEntries(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, ".gobot", terminalHistoryFilename)
	history := newTerminalHistory(path, true)
	if err := history.remember("in memory"); err != nil {
		t.Fatal(err)
	}
	if got := history.entriesSnapshot(); !reflect.DeepEqual(got, []string{"in memory"}) {
		t.Fatalf("entries = %#v", got)
	}
	if _, err := os.Stat(filepath.Dir(path)); !os.IsNotExist(err) {
		t.Fatalf("disabled history created its directory: %v", err)
	}
}

func TestConfigureTerminalHistoryEnvironmentOptOut(t *testing.T) {
	previousHistory := activeTerminalHistory
	t.Cleanup(func() { activeTerminalHistory = previousHistory })
	oldValue, hadValue := os.LookupEnv("GOBOT_HISTORY")
	t.Cleanup(func() {
		if hadValue {
			_ = os.Setenv("GOBOT_HISTORY", oldValue)
		} else {
			_ = os.Unsetenv("GOBOT_HISTORY")
		}
	})
	if err := os.Setenv("GOBOT_HISTORY", "0"); err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	if err := configureTerminalHistory(root); err != nil {
		t.Fatal(err)
	}
	if err := rememberTerminalInput("memory only"); err != nil {
		t.Fatal(err)
	}
	if got := terminalHistoryEntries(); !reflect.DeepEqual(got, []string{"memory only"}) {
		t.Fatalf("entries = %#v", got)
	}
	if _, err := os.Stat(filepath.Join(root, ".gobot")); !os.IsNotExist(err) {
		t.Fatalf("opt-out created project history directory: %v", err)
	}
}

func TestTerminalHistoryConcurrentInstancesMergeEntries(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".gobot", terminalHistoryFilename)
	const writers = 12
	var wg sync.WaitGroup
	errs := make(chan error, writers)
	for i := 0; i < writers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			history := newTerminalHistory(path, false)
			if err := history.remember(string(rune('A' + i))); err != nil {
				errs <- err
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}

	history := newTerminalHistory(path, false)
	if err := history.load(); err != nil {
		t.Fatal(err)
	}
	entries := history.entriesSnapshot()
	if len(entries) != writers {
		t.Fatalf("got %d merged entries, want %d: %#v", len(entries), writers, entries)
	}
	seen := make(map[string]bool)
	for _, entry := range entries {
		seen[entry] = true
	}
	if len(seen) != writers {
		t.Fatalf("entries were lost or duplicated: %#v", entries)
	}
}

func TestTerminalHistoryFileAndDirectoryPermissions(t *testing.T) {
	root := t.TempDir()
	history := newTerminalHistory(filepath.Join(root, ".gobot", terminalHistoryFilename), false)
	if err := history.remember("private"); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(history.path)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Fatalf("history permissions = %04o, want 0600", got)
	}
	dirInfo, err := os.Stat(filepath.Dir(history.path))
	if err != nil {
		t.Fatal(err)
	}
	if got := dirInfo.Mode().Perm(); got&0o077 != 0 {
		t.Fatalf("history directory permissions = %04o, expected no group/other access", got)
	}
	data, err := os.ReadFile(history.path)
	if err != nil {
		t.Fatal(err)
	}
	var file terminalHistoryFile
	if err := json.Unmarshal(data, &file); err != nil {
		t.Fatal(err)
	}
	if len(data) > terminalHistoryMaxFileBytes {
		t.Fatalf("file has %d bytes, over cap", len(data))
	}
}

func TestTerminalHistoryEncodedFileBudgetMatchesMemorySnapshot(t *testing.T) {
	path := filepath.Join(t.TempDir(), "history.json")
	history := newTerminalHistory(path, false)
	for i := 0; i < 100; i++ {
		input := strings.Repeat("\x00", 2048) + string(rune('A'+i))
		if err := history.remember(input); err != nil {
			t.Fatal(err)
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) > terminalHistoryMaxFileBytes {
		t.Fatalf("encoded history file has %d bytes, over cap", len(data))
	}
	reloaded := newTerminalHistory(path, false)
	if err := reloaded.load(); err != nil {
		t.Fatal(err)
	}
	if got, want := history.entriesSnapshot(), reloaded.entriesSnapshot(); !reflect.DeepEqual(got, want) {
		t.Fatalf("memory snapshot differs from persisted history: got %d entries, disk has %d", len(got), len(want))
	}
	if len(history.entriesSnapshot()) >= 100 {
		t.Fatal("expected byte cap to discard older entries")
	}
}
