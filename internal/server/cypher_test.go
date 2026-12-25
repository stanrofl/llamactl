package server

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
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
		startServer: func(p CLIParams) (LaunchResult, error) {
			started = true
			if p.Verbose {
				t.Fatalf("expected server to start in background, got Verbose=true")
			}
			return LaunchResult{Port: p.Port, Token: "tok-1"}, nil
		},
		stopOwnedServer: func(port int, token string) (bool, error) {
			stopped = true
			if port != 8888 || token != "tok-1" {
				t.Fatalf("stopOwnedServer(%d, %q), want (8888, %q)", port, token, "tok-1")
			}
			return true, nil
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
		"--base-url", "http://127.0.0.1:8888/v1",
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
				{Port: 9000, Engine: "splash", Model: "preset/model", PID: 42, Status: "ready"},
			}, nil
		},
		checkPort:   func(int) error { t.Fatalf("checkPort should not be called when reusing managed instance"); return nil },
		lookupModel: func(int) string { return "" },
		startServer:     func(CLIParams) (LaunchResult, error) { started = true; return LaunchResult{}, nil },
		stopOwnedServer: func(int, string) (bool, error) { stopped = true; return true, nil },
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
		"--base-url", "http://127.0.0.1:9000/v1",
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
		startServer:     func(p CLIParams) (LaunchResult, error) { return LaunchResult{Port: p.Port, Token: "tok-leave"}, nil },
		stopOwnedServer: func(int, string) (bool, error) { stopped = true; return true, nil },
		execCypher:      func(string, []string) error { return nil },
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
		startServer:     func(p CLIParams) (LaunchResult, error) { return LaunchResult{Port: p.Port, Token: "tok-exit"}, nil },
		stopOwnedServer: func(int, string) (bool, error) { stopped = true; return true, nil },
		execCypher:      func(string, []string) error { return &CypherExitError{Code: 2} },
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
	}, "org/writer", "", false, 0)
	want := []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/writer",
		"--context-window", "262144",
		"--mode", "chat",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("writing args = %v, want %v", got, want)
	}

	// Explicit --mode, --preset, or --resume in pass-through args suppresses automatic --mode chat.
	overridden := buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "voice", Port: 8888},
		Args:   []string{"--mode", "agent"},
	}, "org/voice", "", false, 0)
	wantOverridden := []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/voice",
		"--context-window", "262144",
		"--mode", "agent",
	}
	if !reflect.DeepEqual(overridden, wantOverridden) {
		t.Fatalf("overridden args = %v, want %v", overridden, wantOverridden)
	}

	for _, args := range [][]string{
		{"--preset", "coding"},
		{"--preset=coding"},
		{"--resume", "sess-123"},
		{"--resume"},
	} {
		suppressed := buildCypherArgs(CypherParams{
			Server: CLIParams{Type: "writing", Port: 8888},
			Args:   args,
		}, "org/writer", "", false, 0)
		for _, a := range suppressed {
			if a == "--mode" {
				t.Fatalf("did not expect --mode chat with %v, got %v", args, suppressed)
			}
		}
	}
}

func TestRunCypherMetaFlagsSkipServerLifecycle(t *testing.T) {
	for _, flag := range []string{"--help", "-h", "--list-sessions"} {
		t.Run(flag, func(t *testing.T) {
			var gotArgs []string
			deps := cypherRunnerDeps{
				findBinary:    func() (string, error) { return "cypher", nil },
				listInstances: func() ([]InstanceInfo, error) { t.Fatal("listInstances should not be called"); return nil, nil },
				checkPort:     func(int) error { t.Fatal("checkPort should not be called"); return nil },
				lookupModel:   func(int) string { t.Fatal("lookupModel should not be called"); return "" },
				startServer:     func(CLIParams) (LaunchResult, error) { t.Fatal("startServer should not be called"); return LaunchResult{}, nil },
				stopOwnedServer: func(int, string) (bool, error) { t.Fatal("stopOwnedServer should not be called"); return false, nil },
				execCypher: func(_ string, args []string) error {
					gotArgs = args
					return nil
				},
			}
			err := runCypherWithDeps(CypherParams{
				Server: CLIParams{Type: "agentic", Port: 8888},
				Args:   []string{flag},
			}, deps)
			if err != nil {
				t.Fatalf("runCypherWithDeps(%s) returned error: %v", flag, err)
			}
			if !reflect.DeepEqual(gotArgs, []string{flag}) {
				t.Fatalf("gotArgs = %v, want [%s]", gotArgs, flag)
			}
		})
	}

	// Positional task "-- --help" after "--" must still launch/reuse a server.
	started := false
	err := runCypherWithDeps(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
		Args:   []string{"--", "--help"},
	}, cypherRunnerDeps{
		findBinary:    func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) { return nil, nil },
		checkPort:     func(int) error { return nil },
		lookupModel:   func(int) string { return "org/model" },
		startServer:     func(p CLIParams) (LaunchResult, error) { started = true; return LaunchResult{Port: p.Port, Token: "tok-task"}, nil },
		stopOwnedServer: func(int, string) (bool, error) { return true, nil },
		execCypher:    func(string, []string) error { return nil },
	})
	if err != nil || !started {
		t.Fatalf("expected server startup for positional task after '--', started=%t err=%v", started, err)
	}
}

func TestBuildCypherArgsReusedContextWindowPrecedence(t *testing.T) {
	// Reused preset server with persisted 262144 context window.
	got := buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
	}, "org/model", "", true, 262144)
	want := []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/model",
		"--context-window", "262144",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("reused 262144 args = %v, want %v", got, want)
	}

	// Reused server configured for 32K context window.
	got = buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
	}, "org/model", "", true, 32768)
	want = []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/model",
		"--context-window", "32768",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("reused 32768 args = %v, want %v", got, want)
	}

	// Explicit --ctx overrides persisted context window.
	explicitCtx := 16384
	got = buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888, ContextSize: &explicitCtx},
	}, "org/model", "", true, 32768)
	want = []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/model",
		"--context-window", "16384",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("explicit --ctx args = %v, want %v", got, want)
	}

	// Explicit --context-window pass-through suppresses automatic --context-window.
	got = buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
		Args:   []string{"--context-window", "8192"},
	}, "org/model", "", true, 32768)
	want = []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/model",
		"--context-window", "8192",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("explicit --context-window args = %v, want %v", got, want)
	}

	// Reused server without persisted context window omits --context-window.
	got = buildCypherArgs(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
	}, "org/model", "", true, 0)
	want = []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/model",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("reused unknown ctx args = %v, want %v", got, want)
	}
}

func TestRunCypherReusesPersistedContextSize(t *testing.T) {
	var gotArgs []string
	deps := cypherRunnerDeps{
		findBinary: func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) {
			return []InstanceInfo{
				{Port: 8888, Engine: "llama.cpp", Model: "org/model", ContextSize: 32768, PID: 100, Status: "ready"},
			}, nil
		},
		checkPort:       func(int) error { t.Fatal("checkPort should not be called"); return nil },
		lookupModel:     func(int) string { return "" },
		startServer:     func(CLIParams) (LaunchResult, error) { t.Fatal("startServer should not be called"); return LaunchResult{}, nil },
		stopOwnedServer: func(int, string) (bool, error) { t.Fatal("stopOwnedServer should not be called"); return false, nil },
		execCypher: func(_ string, args []string) error {
			gotArgs = args
			return nil
		},
	}

	err := runCypherWithDeps(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
	}, deps)
	if err != nil {
		t.Fatalf("runCypherWithDeps returned error: %v", err)
	}
	wantArgs := []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "org/model",
		"--context-window", "32768",
	}
	if !reflect.DeepEqual(gotArgs, wantArgs) {
		t.Fatalf("gotArgs = %v, want %v", gotArgs, wantArgs)
	}
}

func TestRunCypherWaitsForNotReadyInstanceBeforeExec(t *testing.T) {
	var order []string
	deps := cypherRunnerDeps{
		findBinary: func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) {
			return []InstanceInfo{
				{Port: 9000, Engine: "llama.cpp", Model: "org/model", ContextSize: 65536, PID: 77, Token: "wait-tok", Status: "not ready"},
			}, nil
		},
		checkPort: func(int) error { t.Fatal("checkPort should not be called"); return nil },
		waitReady: func(port int, token string) error {
			if port != 9000 || token != "wait-tok" {
				t.Fatalf("waitReady(%d, %q), want (9000, %q)", port, token, "wait-tok")
			}
			order = append(order, "wait")
			return nil
		},
		lookupModel: func(int) string {
			order = append(order, "lookup")
			return "org/model"
		},
		startServer:     func(CLIParams) (LaunchResult, error) { t.Fatal("startServer should not be called"); return LaunchResult{}, nil },
		stopOwnedServer: func(int, string) (bool, error) { t.Fatal("stopOwnedServer should not be called"); return false, nil },
		execCypher: func(_ string, args []string) error {
			order = append(order, "exec")
			want := []string{
				"--base-url", "http://127.0.0.1:9000/v1",
				"--model", "org/model",
				"--context-window", "65536",
			}
			if !reflect.DeepEqual(args, want) {
				t.Fatalf("args = %v, want %v", args, want)
			}
			return nil
		},
	}

	err := runCypherWithDeps(CypherParams{
		Server:    CLIParams{Type: "agentic", Port: 9000},
		Ephemeral: true,
	}, deps)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !reflect.DeepEqual(order, []string{"wait", "lookup", "exec"}) {
		t.Fatalf("order = %v, want [wait lookup exec]", order)
	}
}

func TestRunCypherNotReadyFailureAndStoppingRejectExec(t *testing.T) {
	waitErr := errors.New("server exited before becoming ready")
	err := runCypherWithDeps(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 9000},
	}, cypherRunnerDeps{
		findBinary: func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) {
			return []InstanceInfo{{Port: 9000, Engine: "llama.cpp", PID: 77, Token: "tok", Status: "not ready"}}, nil
		},
		checkPort:       func(int) error { t.Fatal("checkPort should not be called"); return nil },
		waitReady:       func(int, string) error { return waitErr },
		lookupModel:     func(int) string { t.Fatal("lookupModel should not be called"); return "" },
		startServer:     func(CLIParams) (LaunchResult, error) { t.Fatal("startServer should not be called"); return LaunchResult{}, nil },
		stopOwnedServer: func(int, string) (bool, error) { t.Fatal("stopOwnedServer should not be called"); return false, nil },
		execCypher:      func(string, []string) error { t.Fatal("execCypher should not be called"); return nil },
	})
	if !errors.Is(err, waitErr) {
		t.Fatalf("expected waitErr, got %v", err)
	}

	err = runCypherWithDeps(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 9000},
	}, cypherRunnerDeps{
		findBinary: func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) {
			return []InstanceInfo{{Port: 9000, Engine: "llama.cpp", PID: 77, Status: "stopping"}}, nil
		},
		checkPort:       func(int) error { t.Fatal("checkPort should not be called"); return nil },
		waitReady:       func(int, string) error { t.Fatal("waitReady should not be called"); return nil },
		lookupModel:     func(int) string { t.Fatal("lookupModel should not be called"); return "" },
		startServer:     func(CLIParams) (LaunchResult, error) { t.Fatal("startServer should not be called"); return LaunchResult{}, nil },
		stopOwnedServer: func(int, string) (bool, error) { t.Fatal("stopOwnedServer should not be called"); return false, nil },
		execCypher:      func(string, []string) error { t.Fatal("execCypher should not be called"); return nil },
	})
	if err == nil || !strings.Contains(err.Error(), "stopping") {
		t.Fatalf("expected stopping error, got %v", err)
	}
}

func TestRunCypherEphemeralCleansUpOnStartupCancel(t *testing.T) {
	var gotPort int
	var gotToken string
	err := runCypherWithDeps(CypherParams{
		Server:    CLIParams{Type: "agentic", Port: 9100},
		Ephemeral: true,
	}, cypherRunnerDeps{
		findBinary:    func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) { return nil, nil },
		checkPort:     func(int) error { return nil },
		lookupModel:   func(int) string { return "" },
		startServer: func(p CLIParams) (LaunchResult, error) {
			return LaunchResult{Port: p.Port, Token: "cancel-tok"}, context.Canceled
		},
		stopOwnedServer: func(port int, token string) (bool, error) {
			gotPort = port
			gotToken = token
			return true, nil
		},
		execCypher: func(string, []string) error { t.Fatal("execCypher should not be called"); return nil },
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if gotPort != 9100 || gotToken != "cancel-tok" {
		t.Fatalf("stopOwnedServer(%d, %q), want (9100, %q)", gotPort, gotToken, "cancel-tok")
	}
}

func TestRunCypherEphemeralPassesLaunchTokenAndSkipsReplacedServer(t *testing.T) {
	var gotPort int
	var gotToken string
	deps := cypherRunnerDeps{
		findBinary:    func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) { return nil, nil },
		checkPort:     func(int) error { return nil },
		lookupModel:   func(int) string { return "org/model" },
		startServer: func(p CLIParams) (LaunchResult, error) {
			return LaunchResult{Port: p.Port, Token: "launch-token-123"}, nil
		},
		stopOwnedServer: func(port int, token string) (bool, error) {
			gotPort = port
			gotToken = token
			return false, nil
		},
		execCypher: func(string, []string) error { return nil },
	}

	err := runCypherWithDeps(CypherParams{
		Server:    CLIParams{Type: "agentic", Port: 9123},
		Ephemeral: true,
	}, deps)
	if err != nil {
		t.Fatalf("expected replaced/already-stopped server cleanup to succeed, got: %v", err)
	}
	if gotPort != 9123 || gotToken != "launch-token-123" {
		t.Fatalf("stopOwnedServer(%d, %q), want (9123, %q)", gotPort, gotToken, "launch-token-123")
	}
}

func TestRunCypherReusesInstanceWithUnrelatedCorruptStateAndOmitsDefaultCtx(t *testing.T) {
	started := false
	var gotArgs []string
	deps := cypherRunnerDeps{
		findBinary: func() (string, error) { return "cypher", nil },
		listInstances: func() ([]InstanceInfo, error) {
			return []InstanceInfo{
				{Port: 8888, Engine: "llama.cpp", Model: "voice/model", PID: 100, Status: "ready"},
				{Port: 9999, Status: "unknown", Problem: "corrupt state file"},
			}, errors.New("corrupt state on port 9999")
		},
		checkPort:   func(int) error { t.Fatal("checkPort should not be called"); return nil },
		lookupModel: func(int) string { return "" },
		startServer:     func(CLIParams) (LaunchResult, error) { started = true; return LaunchResult{}, nil },
		stopOwnedServer: func(int, string) (bool, error) { return false, nil },
		execCypher: func(_ string, args []string) error {
			gotArgs = args
			return nil
		},
	}

	err := runCypherWithDeps(CypherParams{
		Server: CLIParams{Type: "agentic", Port: 8888},
	}, deps)
	if err != nil {
		t.Fatalf("runCypherWithDeps returned error: %v", err)
	}
	if started {
		t.Fatal("did not expect startServer when valid running instance exists")
	}
	wantArgs := []string{
		"--base-url", "http://127.0.0.1:8888/v1",
		"--model", "voice/model",
	}
	if !reflect.DeepEqual(gotArgs, wantArgs) {
		t.Fatalf("gotArgs = %v, want %v", gotArgs, wantArgs)
	}
}

func createTestExecutable(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestResolveCypherBinaryPrefersSiblingOverPath(t *testing.T) {
	binDir := t.TempDir()
	sibling := filepath.Join(binDir, cypherBinaryName())
	createTestExecutable(t, sibling)

	got, err := resolveCypherBinary(filepath.Join(binDir, "llamactl"), func(string) (string, error) {
		return "/other/path/cypher", nil
	})
	if err != nil {
		t.Fatalf("resolveCypherBinary returned error: %v", err)
	}
	if got != sibling {
		t.Fatalf("got %q, want sibling %q", got, sibling)
	}
}

func TestResolveCypherBinaryPrefersExeRelativeReleaseOverPath(t *testing.T) {
	repoRoot := t.TempDir()
	repoRelease := filepath.Join(repoRoot, "cypher", "target", "release", cypherBinaryName())
	createTestExecutable(t, repoRelease)

	got, err := resolveCypherBinary(filepath.Join(repoRoot, "llamactl"), func(string) (string, error) {
		return "/old/bin/cypher", nil
	})
	if err != nil {
		t.Fatalf("resolveCypherBinary returned error: %v", err)
	}
	if got != repoRelease {
		t.Fatalf("got %q, want exe-relative release %q", got, repoRelease)
	}
}

func TestResolveCypherBinaryPathAndCwdFallbacks(t *testing.T) {
	exePath := filepath.Join(t.TempDir(), "llamactl")

	got, err := resolveCypherBinary(exePath, func(string) (string, error) {
		return "/usr/local/bin/cypher", nil
	})
	if err != nil {
		t.Fatalf("resolveCypherBinary PATH fallback returned error: %v", err)
	}
	if got != "/usr/local/bin/cypher" {
		t.Fatalf("got %q, want /usr/local/bin/cypher", got)
	}

	cwdRoot := t.TempDir()
	cwdRelease := filepath.Join(cwdRoot, "cypher", "target", "release", cypherBinaryName())
	createTestExecutable(t, cwdRelease)

	origWD, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(cwdRoot); err != nil {
		t.Fatalf("chdir: %v", err)
	}
	t.Cleanup(func() {
		_ = os.Chdir(origWD)
	})
	resolvedWD, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd after chdir: %v", err)
	}
	wantCwdRelease := filepath.Join(resolvedWD, "cypher", "target", "release", cypherBinaryName())

	got, err = resolveCypherBinary(exePath, func(string) (string, error) {
		return "", os.ErrNotExist
	})
	if err != nil {
		t.Fatalf("resolveCypherBinary cwd fallback returned error: %v", err)
	}
	if got != wantCwdRelease {
		t.Fatalf("got %q, want cwd release %q", got, wantCwdRelease)
	}
}

func TestResolveCypherBinaryMissingErrorHint(t *testing.T) {
	cwd := t.TempDir()
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(cwd); err != nil {
		t.Fatalf("chdir: %v", err)
	}
	t.Cleanup(func() {
		_ = os.Chdir(origWD)
	})

	_, err = resolveCypherBinary(filepath.Join(t.TempDir(), "llamactl"), func(string) (string, error) {
		return "", os.ErrNotExist
	})
	if err == nil {
		t.Fatal("expected error when cypher binary is missing")
	}
	msg := err.Error()
	if strings.Contains(msg, "--with-cypher") {
		t.Fatalf("unexpected stale --with-cypher hint in error: %q", msg)
	}
	if !strings.Contains(msg, cypherBuildCommand()) {
		t.Fatalf("error %q does not mention %q", msg, cypherBuildCommand())
	}
}

func TestCypherFlagScannersSkipOptionValues(t *testing.T) {
	if isCypherMetaCommand([]string{"--system-prompt", "-h", "task"}) {
		t.Fatal("expected -h value for --system-prompt not to be treated as help flag")
	}
	if isCypherMetaCommand([]string{"--system-prompt", "--list-sessions", "task"}) {
		t.Fatal("expected --list-sessions value for --system-prompt not to be treated as meta command")
	}
	if hasCypherFlag([]string{"--system-prompt", "--mode", "write"}, "--mode") {
		t.Fatal("expected --mode value for --system-prompt not to be treated as --mode flag")
	}
	if !hasCypherFlag([]string{"--system-prompt=--mode", "--mode", "agent"}, "--mode") {
		t.Fatal("expected explicit --mode flag after inline --system-prompt= to be detected")
	}
	args := buildCypherArgs(
		CypherParams{
			Server: CLIParams{Type: "writing", Port: 8888},
			Args:   []string{"--system-prompt", "--mode", "write"},
		},
		"qwen",
		"",
		false,
		0,
	)
	if !hasArgPair(args, "--mode", "chat") {
		t.Fatalf("expected --mode chat to be injected for writing profile, got %v", args)
	}
}
