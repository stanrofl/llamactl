package instance

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testState(t *testing.T, port int) instanceState {
	t.Helper()
	identity, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	token, err := newLaunchToken()
	if err != nil {
		t.Fatal(err)
	}
	return instanceState{
		Version: 1, PID: os.Getpid(), Port: port, Identity: identity,
		Token: token, Status: "running",
	}
}

func TestInstanceStateRoundTripAndValidation(t *testing.T) {
	state := testState(t, 9000)
	state.Model = "org/model:Q4_K_M"
	path, logPath := instancePaths(t.TempDir(), 9000)
	if filepath.Base(path) != "llama-server-9000.json" || filepath.Base(logPath) != "llama-server-9000.log" {
		t.Fatalf("unexpected per-port paths: %s, %s", path, logPath)
	}
	ref := instanceRef{path: path, state: state}
	if err := saveState(ref); err != nil {
		t.Fatal(err)
	}
	loaded, err := readState(path, 9000)
	if err != nil || loaded == nil || loaded.state.Token != state.Token || loaded.state.Identity != state.Identity || loaded.state.Model != state.Model {
		t.Fatalf("invalid state round trip: %+v, %v", loaded, err)
	}
	splashState := testState(t, 9002)
	splashState.Engine = "splash"
	splashPath, _ := instancePaths(t.TempDir(), 9002)
	if err := saveState(instanceRef{path: splashPath, state: splashState}); err != nil {
		t.Fatal(err)
	}
	loadedSplash, err := readState(splashPath, 9002)
	if err != nil || loadedSplash == nil || loadedSplash.state.Engine != "splash" {
		t.Fatalf("invalid splash state round trip: %+v, %v", loadedSplash, err)
	}
	if _, err := readState(path, 9001); err == nil {
		t.Fatal("state for the wrong port should fail")
	}
	for _, change := range []struct {
		name   string
		mutate func(*instanceState)
	}{
		{"version", func(s *instanceState) { s.Version = 2 }},
		{"pid", func(s *instanceState) { s.PID = 0 }},
		{"port", func(s *instanceState) { s.Port = 0 }},
		{"token", func(s *instanceState) { s.Token = "invalid" }},
		{"creation", func(s *instanceState) { s.Identity.Started = "" }},
		{"executable", func(s *instanceState) { s.Identity.Executable = "relative" }},
		{"status", func(s *instanceState) { s.Status = "invalid" }},
		{"stop-owner", func(s *instanceState) { s.Status = "stopping" }},
		{"engine", func(s *instanceState) { s.Engine = "vllm" }},
	} {
		t.Run(change.name, func(t *testing.T) {
			invalid := state
			change.mutate(&invalid)
			data, err := json.Marshal(invalid)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := decodeState(data, 9000); err == nil {
				t.Fatalf("accepted invalid %s", change.name)
			}
		})
	}
	for _, data := range []string{`{}`, `not-json`, `{"version":1,"unknown":true}`, "{} {}"} {
		if _, err := decodeState([]byte(data), 9000); err == nil {
			t.Fatalf("accepted malformed state %q", data)
		}
	}
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), ".llamactl-state-") {
			t.Fatalf("temporary state leaked: %s", entry.Name())
		}
	}
}

func TestCorruptAndConflictingStateIsNotDiscarded(t *testing.T) {
	home := useTempHome(t)
	dir := filepath.Join(home, ".llamactl")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	port := freeTestPort(t)
	path, _ := instancePaths(dir, port)
	data := []byte("corrupt-state")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := Stop(port); err == nil {
		t.Fatal("corrupt state should fail")
	}
	if _, err := startBackground(testBinary(t), nil, "", port); err == nil {
		t.Fatal("launch should not overwrite corrupt state")
	}
	if got, err := os.ReadFile(path); err != nil || string(got) != string(data) {
		t.Fatalf("corrupt state was discarded: %q, %v", got, err)
	}
	state := testState(t, port)
	if err := saveState(instanceRef{path: path, state: state}); err != nil {
		t.Fatal(err)
	}
	legacyPath := filepath.Join(dir, pidFileName)
	if err := os.WriteFile(legacyPath, fmt.Appendf(nil, "123\n%d", port), 0600); err != nil {
		t.Fatal(err)
	}
	if err := Stop(port); err == nil || !strings.Contains(err.Error(), "conflicting") {
		t.Fatalf("conflicting state should fail explicitly: %v", err)
	}
	for _, file := range []string{path, legacyPath} {
		if _, err := os.Stat(file); err != nil {
			t.Fatalf("conflicting file was removed: %s: %v", file, err)
		}
	}
}

func TestLegacyMalformedAndOtherPortState(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, pidFileName)
	if err := os.WriteFile(path, []byte("malformed"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := findInstance(dir, 8888); err == nil {
		t.Fatal("malformed legacy state should produce a diagnostic")
	}
	if err := os.WriteFile(path, []byte("123\n9000"), 0600); err != nil {
		t.Fatal(err)
	}
	if ref, err := findInstance(dir, 8888); err != nil || ref != nil {
		t.Fatalf("other-port legacy state should not block lookup: %+v, %v", ref, err)
	}
	if ref, err := findInstance(dir, 9000); err != nil || ref == nil || !ref.state.Legacy {
		t.Fatalf("expected port-matched legacy record: %+v, %v", ref, err)
	}
}

func TestStateReadErrorPreservesPath(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state.json")
	if err := os.Mkdir(path, 0700); err != nil {
		t.Fatal(err)
	}
	if _, err := readState(path, 8888); err == nil || errors.Is(err, os.ErrNotExist) {
		t.Fatalf("state inspection failure must not be absence: %v", err)
	}
	if info, err := os.Stat(path); err != nil || !info.IsDir() {
		t.Fatalf("inspection error changed path: %v", err)
	}
}
