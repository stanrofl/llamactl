package server

import (
	"errors"
	"reflect"
	"testing"
)

func TestRunCypherStartsServerAndStopsWhenEphemeral(t *testing.T) {
	started := false
	stopped := false
	var gotBinary string
	var gotArgs []string

	deps := cypherRunnerDeps{
		findBinary:    func() (string, error) { return "/usr/local/bin/cypher", nil },
		listInstances: func() ([]InstanceInfo, error) { return nil, nil },
		checkPort:     func(int) error { return nil },
		lookupModel: func(int) string {
			if started {
				return "resolved/model-id"
			}
			return ""
		},
		startServer: func(p CLIParams) error {
			started = true
			if p.Verbose {
				t.Fatalf("expected server to start in background, got Verbose=true")
			}
			return nil
		},
		stopServer: func(port int) error {
			stopped = true
			if port != 8888 {
				t.Fatalf("stopServer port = %d, want 8888", port)
			}
			return nil
		},
		execCypher: func(binary string, args []string) error {
			gotBinary = binary
			gotArgs = args
			return nil
		},
	}

	err := runCypherWithDeps(CypherParams{
		Server: CLIParams{
			Type: "agentic",
			Port: 8888,
		},
		Ephemeral: true,
		Args:      []string{"--sandbox", "read-only", "fix tests"},
	}, deps)
	if err != nil {
		t.Fatalf("runCypherWithDeps returned error: %v", err)
	}
	if !started || !stopped {
		t.Fatalf("expected started=true and stopped=true, got started=%v stopped=%v", started, stopped)
	}
	if gotBinary != "/usr/local/bin/cypher" {
		t.Fatalf("binary = %q, want /usr/local/bin/cypher", gotBinary)
	}
	wantArgs := []string{
		"--base-url", "http://localhost:8888/v1",
		"--model", "resolved/model-id",
		"--context-window", "262144",
		"--sandbox", "read-only", "fix tests",
	}
	if !reflect.DeepEqual(gotArgs, wantArgs) {
		t.Fatalf("cypher args = %v, want %v", gotArgs, wantArgs)
	}
}

func TestRunCypherReusesRunningInstanceEvenWithEphemeral(t *testing.T) {
	started := false
	stopped := false
	var gotArgs []string

	deps := cypherRunnerDeps{
		findBinary: func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) {
			return []InstanceInfo{
				{Port: 9000, Engine: "splash", Model: "preset/model", PID: 42, Status: "running"},
			}, nil
		},
		checkPort:   func(int) error { t.Fatalf("checkPort should not be called when reusing managed instance"); return nil },
		lookupModel: func(int) string { return "" },
		startServer: func(CLIParams) error { started = true; return nil },
		stopServer:  func(int) error { stopped = true; return nil },
		execCypher: func(_ string, args []string) error {
			gotArgs = args
			return nil
		},
	}

	ctx := 32768
	err := runCypherWithDeps(CypherParams{
		Server: CLIParams{
			Type:        "agentic",
			Port:        9000,
			ContextSize: &ctx,
		},
		Ephemeral: true,
	}, deps)
	if err != nil {
		t.Fatalf("runCypherWithDeps returned error: %v", err)
	}
	if started {
		t.Fatalf("did not expect startServer when reusing running instance")
	}
	if stopped {
		t.Fatalf("did not expect stopServer when reusing pre-existing instance")
	}
	wantArgs := []string{
		"--base-url", "http://localhost:9000/v1",
		"--model", "preset/model",
		"--context-window", "32768",
	}
	if !reflect.DeepEqual(gotArgs, wantArgs) {
		t.Fatalf("cypher args = %v, want %v", gotArgs, wantArgs)
	}
}

func TestRunCypherLeavesStartedServerRunningByDefault(t *testing.T) {
	stopped := false
	deps := cypherRunnerDeps{
		findBinary:    func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) { return nil, nil },
		checkPort:     func(int) error { return nil },
		lookupModel:   func(int) string { return "org/model" },
		startServer:   func(CLIParams) error { return nil },
		stopServer:    func(int) error { stopped = true; return nil },
		execCypher:    func(string, []string) error { return nil },
	}

	err := runCypherWithDeps(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
	}, deps)
	if err != nil {
		t.Fatalf("runCypherWithDeps returned error: %v", err)
	}
	if stopped {
		t.Fatalf("expected server to stay running when Ephemeral=false")
	}
}

func TestRunCypherPreservesExitCodeWithEphemeralStop(t *testing.T) {
	stopped := false
	deps := cypherRunnerDeps{
		findBinary:    func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) { return nil, nil },
		checkPort:     func(int) error { return nil },
		lookupModel:   func(int) string { return "org/model" },
		startServer:   func(CLIParams) error { return nil },
		stopServer:    func(int) error { stopped = true; return nil },
		execCypher:    func(string, []string) error { return &CypherExitError{Code: 2} },
	}

	err := runCypherWithDeps(CypherParams{
		Server:    CLIParams{Type: "agentic", Port: 8888},
		Ephemeral: true,
	}, deps)
	var exitErr *CypherExitError
	if !errors.As(err, &exitErr) || exitErr.Code != 2 {
		t.Fatalf("expected CypherExitError{Code: 2}, got %v", err)
	}
	if !stopped {
		t.Fatalf("expected ephemeral server to be stopped even when cypher exits non-zero")
	}
}

func TestBuildCypherArgsAddsChatModeForWritingProfiles(t *testing.T) {
	got := buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "writing", Port: 8888},
	}, "org/writer", "")
	want := []string{
		"--base-url", "http://localhost:8888/v1",
		"--model", "org/writer",
		"--context-window", "262144",
		"--mode", "chat",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("writing args = %v, want %v", got, want)
	}

	// Explicit --mode in pass-through args suppresses automatic --mode chat.
	overridden := buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "voice", Port: 8888},
		Args:   []string{"--mode", "agent"},
	}, "org/voice", "")
	wantOverridden := []string{
		"--base-url", "http://localhost:8888/v1",
		"--model", "org/voice",
		"--context-window", "262144",
		"--mode", "agent",
	}
	if !reflect.DeepEqual(overridden, wantOverridden) {
		t.Fatalf("overridden args = %v, want %v", overridden, wantOverridden)
	}
}
