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
	state.ContextSize = 32768
	path := instancePath(t.TempDir(), 9000)
	if filepath.Base(path) != "llama-server-9000.json" {
		t.Fatalf("unexpected per-port path: %s", path)
	}
	ref := instanceRef{path: path, state: state}
	if err := saveState(ref); err != nil {
		t.Fatal(err)
	}
	loaded, err := readState(path, 9000)
	if err != nil || loaded == nil || loaded.state.Token != state.Token || loaded.state.Identity != state.Identity || loaded.state.Model != state.Model || loaded.state.ContextSize != state.ContextSize {
		t.Fatalf("invalid state round trip: %+v, %v", loaded, err)
	}
	// Existing v1 state files without context_size still decode with 0.
	raw, err := json.Marshal(state)
	if err != nil {
		t.Fatal(err)
	}
	var withoutCtx map[string]any
	if err := json.Unmarshal(raw, &withoutCtx); err != nil {
		t.Fatal(err)
	}
	delete(withoutCtx, "context_size")
	legacyV1, err := json.Marshal(withoutCtx)
	if err != nil {
		t.Fatal(err)
	}
	if decoded, err := decodeState(legacyV1, 9000); err != nil || decoded.ContextSize != 0 {
		t.Fatalf("expected state without context_size to decode as 0, got %+v, %v", decoded, err)
	}
	splashState := testState(t, 9002)
	splashState.Engine = "splash"
	splashPath := instancePath(t.TempDir(), 9002)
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
		{"exec_path", func(s *instanceState) { s.Identity.ExecPath = "relative" }},
		{"status", func(s *instanceState) { s.Status = "invalid" }},
		{"context_size", func(s *instanceState) { s.ContextSize = -1 }},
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
	path := instancePath(dir, port)
	data := []byte("corrupt-state")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := Stop(port); err == nil {
		t.Fatal("corrupt state should fail")
	}
	if _, err := startBackgroundForEngine(testBinary(t), nil, LaunchOptions{Port: port}); err == nil {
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

func TestSameProcessIdentity(t *testing.T) {
	base := processIdentity{
		Executable: "/opt/homebrew/Cellar/splash/0.1.0/libexec/python/bin/python3.13",
		ExecPath:   "/opt/homebrew/opt/splash/libexec/python/bin/python3",
		Started:    "1796700000:123456",
	}

	tests := []struct {
		name     string
		expected processIdentity
		actual   processIdentity
		want     bool
	}{
		{
			name:     "exact match",
			expected: base,
			actual:   base,
			want:     true,
		},
		{
			name:     "symlink updated while running",
			expected: base,
			actual: processIdentity{
				Executable: "/opt/homebrew/Cellar/splash/0.2.0/libexec/python/bin/python3.13",
				ExecPath:   base.ExecPath,
				Started:    base.Started,
			},
			want: true,
		},
		{
			name: "legacy identity without exec path matches exact executable",
			expected: processIdentity{
				Executable: base.Executable,
				Started:    base.Started,
			},
			actual: base,
			want:   true,
		},
		{
			name: "legacy identity without exec path rejects changed executable",
			expected: processIdentity{
				Executable: base.Executable,
				Started:    base.Started,
			},
			actual: processIdentity{
				Executable: "/opt/homebrew/Cellar/splash/0.2.0/libexec/python/bin/python3.13",
				ExecPath:   base.ExecPath,
				Started:    base.Started,
			},
			want: false,
		},
		{
			name:     "started mismatch rejected even when exec path matches",
			expected: base,
			actual: processIdentity{
				Executable: base.Executable,
				ExecPath:   base.ExecPath,
				Started:    "1796700001:000000",
			},
			want: false,
		},
		{
			name:     "executable and exec path mismatch rejected",
			expected: base,
			actual: processIdentity{
				Executable: "/usr/bin/python3",
				ExecPath:   "/usr/bin/python3",
				Started:    base.Started,
			},
			want: false,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := sameProcessIdentity(test.expected, test.actual); got != test.want {
				t.Fatalf("sameProcessIdentity(%+v, %+v) = %t, want %t", test.expected, test.actual, got, test.want)
			}
		})
	}
}
