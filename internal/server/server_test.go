package server

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestBuildArgsBindsToAllInterfaces(t *testing.T) {
	args := buildArgsForConfig(ModelConfig{Model: "model", TopP: 1.0}, 4096, 0.7, 8888, "", false, false)
	if !hasArgPair(args, "--host", "0.0.0.0") {
		t.Fatalf("expected --host 0.0.0.0 in args: %v", args)
	}
	if hasArgPair(args, "--host", "127.0.0.1") {
		t.Fatalf("unexpected loopback binding in args: %v", args)
	}
}

func TestBuildArgsCanDisableReasoning(t *testing.T) {
	args := buildArgsWithReasoning("", true)
	for index := range args {
		if args[index] == "--reasoning" && index+1 < len(args) && args[index+1] == "off" {
			return
		}
	}
	t.Fatalf("expected reasoning-off arguments: %v", args)
}

func TestDeviceForOS(t *testing.T) {
	tests := map[string]string{
		"darwin":  "MTL0",
		"linux":   "CUDA0",
		"windows": "CUDA0",
	}
	for goos, want := range tests {
		if got := deviceForOS(goos); got != want {
			t.Errorf("deviceForOS(%q) = %q, want %q", goos, got, want)
		}
	}
}

func TestLlamaPathsForHome(t *testing.T) {
	paths := llamaPathsForHome("/home/user", "linux")
	if paths.repoDir != filepath.Join("/home/user", "workspace", "llama.cpp") {
		t.Fatalf("unexpected repo path: %s", paths.repoDir)
	}
	if paths.serverBinary != filepath.Join(paths.repoDir, "build", "bin", "llama-server") {
		t.Fatalf("unexpected server path: %s", paths.serverBinary)
	}
	windowsPaths := llamaPathsForHome(`C:\Users\user`, "windows")
	if filepath.Base(windowsPaths.serverBinary) != "llama-server.exe" {
		t.Fatalf("unexpected Windows server name: %s", windowsPaths.serverBinary)
	}
}

func TestSourceBuildPlanForOS(t *testing.T) {
	tests := []struct {
		goos        string
		backendFlag string
	}{
		{goos: "darwin", backendFlag: "-DGGML_METAL=ON"},
		{goos: "linux", backendFlag: "-DGGML_CUDA=ON"},
		{goos: "windows", backendFlag: "-DGGML_CUDA=ON"},
	}
	for _, test := range tests {
		t.Run(test.goos, func(t *testing.T) {
			paths := llamaPathsForHome(t.TempDir(), test.goos)
			plan, err := sourceBuildPlanForOS(test.goos, paths)
			if err != nil {
				t.Fatal(err)
			}
			foundBackend := false
			for _, arg := range plan.configureArgs {
				if arg == test.backendFlag {
					foundBackend = true
				}
			}
			if !foundBackend {
				t.Fatalf("configure args %v do not include %s", plan.configureArgs, test.backendFlag)
			}
			if !hasArg(plan.configureArgs, "-DLLAMA_OPENSSL=ON") {
				t.Fatalf("configure args %v do not enable OpenSSL", plan.configureArgs)
			}
			if !reflect.DeepEqual(plan.buildArgs, []string{"--build", paths.buildDir, "--config", "Release", "--target", "llama-server", "--parallel"}) {
				t.Fatalf("unexpected build args: %v", plan.buildArgs)
			}
		})
	}
	if _, err := sourceBuildPlanForOS("freebsd", llamaPaths{}); err == nil {
		t.Fatal("expected unsupported OS to be rejected")
	}
}

type commandInvocation struct {
	name string
	args []string
}

func assertOpenSSLProbe(t *testing.T, command commandInvocation) {
	t.Helper()
	if command.name != "cmake" || len(command.args) != 4 || command.args[0] != "-S" || command.args[2] != "-B" || filepath.Dir(command.args[3]) != command.args[1] {
		t.Fatalf("unexpected OpenSSL check command: %#v", command)
	}
}

func TestInstallLlamaCPPClonesAndBuilds(t *testing.T) {
	paths := llamaPathsForHome(t.TempDir(), "linux")
	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		if name == "git" && len(args) > 0 && args[0] == "clone" {
			return os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755)
		}
		if name == "cmake" && len(args) > 0 && args[0] == "--build" {
			if err := os.MkdirAll(paths.binDir, 0755); err != nil {
				return err
			}
			return os.WriteFile(paths.serverBinary, []byte("binary"), 0755)
		}
		return nil
	}
	if err := installLlamaCPP(paths, "linux", runner); err != nil {
		t.Fatal(err)
	}
	plan, err := sourceBuildPlanForOS("linux", paths)
	if err != nil {
		t.Fatal(err)
	}
	want := []commandInvocation{
		{name: "git", args: []string{"clone", "--branch", "master", "--single-branch", llamaCppRepositoryURL, paths.repoDir}},
		{name: "git", args: []string{"-C", paths.repoDir, "switch", "master"}},
		{name: "cmake", args: plan.configureArgs},
		{name: "cmake", args: plan.buildArgs},
	}
	if len(commands) != len(want)+1 {
		t.Fatalf("commands = %#v, want OpenSSL check followed by %#v", commands, want)
	}
	assertOpenSSLProbe(t, commands[0])
	if !reflect.DeepEqual(commands[1:], want) {
		t.Fatalf("commands after OpenSSL check = %#v, want %#v", commands[1:], want)
	}
}

func TestUpdateLlamaCPPPullsMasterAndRebuilds(t *testing.T) {
	paths := llamaPathsForHome(t.TempDir(), "darwin")
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(paths.binDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.serverBinary, []byte("binary"), 0755); err != nil {
		t.Fatal(err)
	}
	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		return nil
	}
	if err := updateLlamaCPP(paths, "darwin", runner); err != nil {
		t.Fatal(err)
	}
	plan, err := sourceBuildPlanForOS("darwin", paths)
	if err != nil {
		t.Fatal(err)
	}
	want := []commandInvocation{
		{name: "git", args: []string{"-C", paths.repoDir, "switch", "master"}},
		{name: "git", args: []string{"-C", paths.repoDir, "pull", "--ff-only", "origin", "master"}},
		{name: "cmake", args: plan.configureArgs},
		{name: "cmake", args: plan.buildArgs},
	}
	if len(commands) != len(want)+1 {
		t.Fatalf("commands = %#v, want OpenSSL check followed by %#v", commands, want)
	}
	assertOpenSSLProbe(t, commands[0])
	if !reflect.DeepEqual(commands[1:], want) {
		t.Fatalf("commands after OpenSSL check = %#v, want %#v", commands[1:], want)
	}
}

func TestInstallAndUpdateCheckOpenSSLBeforeGit(t *testing.T) {
	tests := []struct {
		name    string
		prepare func(*testing.T, llamaPaths)
		run     func(llamaPaths, string, commandRunner) error
	}{
		{name: "install", run: installLlamaCPP},
		{
			name: "update",
			prepare: func(t *testing.T, paths llamaPaths) {
				t.Helper()
				if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll(paths.binDir, 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(paths.serverBinary, []byte("binary"), 0755); err != nil {
					t.Fatal(err)
				}
			},
			run: updateLlamaCPP,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			paths := llamaPathsForHome(t.TempDir(), "linux")
			if test.prepare != nil {
				test.prepare(t, paths)
			}
			var commands []commandInvocation
			runner := func(name string, args ...string) error {
				commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
				return errors.New("OpenSSL unavailable")
			}

			err := test.run(paths, "linux", runner)
			if err == nil || !strings.Contains(err.Error(), "OpenSSL 3.0 or newer development files are required") {
				t.Fatalf("expected missing OpenSSL error, got %v", err)
			}
			if len(commands) != 1 {
				t.Fatalf("expected only the OpenSSL check before failure, got %#v", commands)
			}
			assertOpenSSLProbe(t, commands[0])
		})
	}
}

func TestUpdateLlamaCPPRequiresManagedServer(t *testing.T) {
	paths := llamaPathsForHome(t.TempDir(), "linux")
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	var commandCount int
	runner := func(string, ...string) error {
		commandCount++
		return nil
	}
	if err := updateLlamaCPP(paths, "linux", runner); err == nil || !strings.Contains(err.Error(), "llama-server is not installed") {
		t.Fatalf("expected missing server error, got %v", err)
	}
	if commandCount != 0 {
		t.Fatalf("expected no commands before missing-server error, got %d", commandCount)
	}
}

func TestBuildArgsUsesHostDevice(t *testing.T) {
	args := buildArgsWithReasoning("", false)
	if !hasArgPair(args, "--device", deviceForOS(runtime.GOOS)) {
		t.Fatalf("expected device %q in args: %v", deviceForOS(runtime.GOOS), args)
	}
}

func TestBuildArgsUsesRuntimeReasoningOverride(t *testing.T) {
	config := ModelConfig{Model: "model", TopP: 1.0}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false)
	if hasArg(args, "--reasoning") {
		t.Fatalf("did not expect reasoning argument by default: %v", args)
	}

	args = buildArgsForConfig(config, 4096, 0.7, 9000, "", true, false)
	if !hasArgPair(args, "--reasoning", "off") {
		t.Fatalf("expected reasoning-off argument when disabled at runtime: %v", args)
	}
}

func TestBuildArgsDoesNotDuplicateReasoningOverride(t *testing.T) {
	config := ModelConfig{Model: "model", TopP: 1.0}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", true, false)
	count := 0
	for _, arg := range args {
		if arg == "--reasoning" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("expected one reasoning argument when disabled at runtime: %v", args)
	}
}

func TestBuildArgsDefaultsReasoningOnForAllProfiles(t *testing.T) {
	for _, modelType := range []string{"general", "agentic", "thinking", "creative", "rp"} {
		args := buildArgsForConfig(modelConfigs[modelType], 4096, 0.7, 9000, "", false, false)
		if hasArg(args, "--reasoning") {
			t.Fatalf("did not expect reasoning override by default for %s: %v", modelType, args)
		}
	}
}

func TestBuildArgsUsesTemplateFileFlag(t *testing.T) {
	args := buildArgsWithReasoning("template.jinja", false)
	if !hasArgPair(args, "--chat-template-file", "template.jinja") {
		t.Fatalf("expected chat template file argument: %v", args)
	}
	if hasArgPair(args, "--chat-template", "template.jinja") {
		t.Fatalf("unexpected inline chat template argument: %v", args)
	}
}

func TestCheckPortAvailableRejectsInvalidPort(t *testing.T) {
	for _, port := range []int{0, 65536} {
		if err := CheckPortAvailable(port); err == nil {
			t.Errorf("expected invalid port %d to be rejected", port)
		}
	}
}

func TestSupportedModelTypesAreStable(t *testing.T) {
	expected := []string{"agentic", "creative", "general", "rp", "thinking"}
	if actual := SupportedModelTypes(); !reflect.DeepEqual(actual, expected) {
		t.Fatalf("expected model types %v, got %v", expected, actual)
	}
}

func TestParsePIDFileValidatesState(t *testing.T) {
	pid, port, err := parsePIDFile([]byte("123\n8888"))
	if err != nil || pid != 123 || port != 8888 {
		t.Fatalf("expected valid PID state, got pid=%d port=%d err=%v", pid, port, err)
	}

	for _, data := range []string{"0\n8888", "123\n0", "123\n65536", "123\n8888\nextra"} {
		if _, _, err := parsePIDFile([]byte(data)); err == nil {
			t.Errorf("expected invalid PID state %q to be rejected", data)
		}
	}
}

func TestIsLlamaServerProcessName(t *testing.T) {
	for _, name := range []string{"llama-server", "llama-server.exe", "LLAMA-SERVER.EXE"} {
		if !isLlamaServerProcessName(name) {
			t.Errorf("expected process name %q to be recognized", name)
		}
	}
	if isLlamaServerProcessName("other-process") {
		t.Fatal("unexpected process name match")
	}
}

func TestBuildArgsIncludesPort(t *testing.T) {
	args := buildArgsForConfig(ModelConfig{Model: "model", TopP: 1.0}, 4096, 0.7, 9000, "", false, false)
	if !hasArgPair(args, "--port", strconv.Itoa(9000)) {
		t.Fatalf("expected port argument: %v", args)
	}
}

func TestBuildArgsIncludesModelConfigFlags(t *testing.T) {
	config := ModelConfig{
		Model:     "model",
		RepeatPen: 1.2,
		DryBase:   0.5,
		DryMulti:  1.2,
		TopK:      0,
		TopP:      1.0,
		MinP:      0.08,
	}
	args := buildArgsForConfig(config, 32768, 1.0, 9000, "", false, false)

	expected := map[string]string{
		"--ctx-size":       "32768",
		"--temp":           "1",
		"--top-k":          "0",
		"--top-p":          "1",
		"--min-p":          "0.08",
		"--parallel":       "1",
		"--port":           "9000",
		"--repeat-penalty": "1.2",
		"--dry-base":       "0.5",
		"--dry-multiplier": "1.2",
	}
	for flag, value := range expected {
		if !hasArgPair(args, flag, value) {
			t.Errorf("expected %s %s in args: %v", flag, value, args)
		}
	}
}

func TestBuildArgsUsesConfiguredModel(t *testing.T) {
	config := ModelConfig{Model: "org/custom-model", TopP: 1.0}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false)

	if !hasArgPair(args, "-hf", "org/custom-model") {
		t.Fatalf("expected configured model in args: %v", args)
	}
}

func TestBuildArgsForCustomModelUsesGenericDefaults(t *testing.T) {
	args := buildArgsForCustomModel("bartowski/Ling-3.0-tiny-GGUF:Q8_0", nil, nil, 9000, "", false, false)

	if !hasArgPair(args, "-hf", "bartowski/Ling-3.0-tiny-GGUF:Q8_0") {
		t.Fatalf("expected custom model in args: %v", args)
	}
	if !hasArg(args, "--no-mmproj") || !hasArgPair(args, "--port", "9000") {
		t.Fatalf("expected generic runtime defaults in args: %v", args)
	}
	for _, flag := range []string{"--spec-type", "--spec-draft-n-max", "--ctx-size", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "--dry-base", "--dry-multiplier"} {
		if hasArg(args, flag) {
			t.Errorf("did not expect preset-specific flag %s: %v", flag, args)
		}
	}
}

func TestBuildArgsForCustomModelUsesExplicitOverrides(t *testing.T) {
	ctxSize := 8192
	temp := 0.7
	args := buildArgsForCustomModel("org/model", &ctxSize, &temp, 9000, "", false, false)

	if !hasArgPair(args, "--ctx-size", "8192") || !hasArgPair(args, "--temp", "0.7") {
		t.Fatalf("expected explicit custom model overrides in args: %v", args)
	}
}

func TestBuildArgsControlsMultimodalAtRuntime(t *testing.T) {
	for _, modelType := range []string{"general", "agentic", "thinking", "creative", "rp"} {
		config := modelConfigs[modelType]
		args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false)
		if !hasArg(args, "--no-mmproj") {
			t.Fatalf("expected multimodal to be disabled by default for %s: %v", modelType, args)
		}
		args = buildArgsForConfig(config, 4096, 0.7, 9000, "", false, true)
		if hasArg(args, "--no-mmproj") {
			t.Fatalf("did not expect --no-mmproj when multimodal is enabled for %s: %v", modelType, args)
		}
	}
}

func TestBuildArgsOmitsUnsetOptionalModelConfigFlags(t *testing.T) {
	config := ModelConfig{Model: "model", TopP: 1.0}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false)

	for _, flag := range []string{"--repeat-penalty", "--dry-base", "--dry-multiplier"} {
		for _, arg := range args {
			if arg == flag {
				t.Errorf("did not expect unset optional flag %s in args: %v", flag, args)
			}
		}
	}
}

func TestBuildArgsScopesSpeculativeDecodingToProfiles(t *testing.T) {
	mtpArgs := buildArgsForConfig(modelConfigs["general"], 4096, 0.7, 9000, "", false, false)
	if !hasArgPair(mtpArgs, "--spec-type", "draft-mtp") || !hasArgPair(mtpArgs, "--spec-draft-n-max", "2") {
		t.Fatalf("expected MTP flags for general profile: %v", mtpArgs)
	}

	creativeArgs := buildArgsForConfig(modelConfigs["creative"], 4096, 1.0, 9000, "", false, false)
	for _, flag := range []string{"--spec-type", "--spec-draft-n-max"} {
		for _, arg := range creativeArgs {
			if arg == flag {
				t.Fatalf("did not expect MTP flag %s for creative profile: %v", flag, creativeArgs)
			}
		}
	}

	unsupportedArgs := buildArgsForConfig(ModelConfig{Model: "model", SpecDecode: "unsupported"}, 4096, 0.7, 9000, "", false, false)
	for _, flag := range []string{"--spec-type", "--spec-draft-n-max"} {
		if hasArg(unsupportedArgs, flag) {
			t.Fatalf("did not expect speculative decoding flag %s for unsupported mode: %v", flag, unsupportedArgs)
		}
	}
}

func TestPrintRuntimeInfoIncludesVersionAndFlags(t *testing.T) {
	originalStdout := os.Stdout
	reader, writer, err := os.Pipe()
	if err != nil {
		t.Fatalf("failed to create output pipe: %v", err)
	}
	os.Stdout = writer
	printRuntimeInfo("1.2.3", []string{"--ctx-size", "4096", "--reasoning", "off"})
	writer.Close()
	os.Stdout = originalStdout

	output, err := io.ReadAll(reader)
	if err != nil {
		t.Fatalf("failed to read output: %v", err)
	}
	reader.Close()

	text := string(output)
	if !strings.Contains(text, "llamactl version: 1.2.3") {
		t.Fatalf("expected llamactl version in output: %q", text)
	}
	if !strings.Contains(text, "llama-server runtime flags: --ctx-size 4096 --reasoning off") {
		t.Fatalf("expected runtime flags in output: %q", text)
	}
}

// useTempHome points the home directory at a temporary folder so tests never touch the real state directory.
func useTempHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	return home
}

func TestReservePIDFileReplacesStaleState(t *testing.T) {
	path := filepath.Join(t.TempDir(), pidFileName)
	// The current test process is not llama-server, so its PID counts as stale state.
	if err := os.WriteFile(path, []byte(strconv.Itoa(os.Getpid())+"\n8888"), 0600); err != nil {
		t.Fatal(err)
	}

	if err := reservePIDFile(path); err != nil {
		t.Fatalf("expected stale PID file to be replaced: %v", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) != 0 {
		t.Fatalf("expected freshly reserved PID file to be empty, got %q", data)
	}
}

func TestWritePIDFileRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), pidFileName)
	if err := writePIDFile(path, 4242, 9001); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	pid, port, err := parsePIDFile(data)
	if err != nil || pid != 4242 || port != 9001 {
		t.Fatalf("unexpected round trip result pid=%d port=%d err=%v", pid, port, err)
	}
}

func TestStopRemovesStalePIDFile(t *testing.T) {
	home := useTempHome(t)
	dir := filepath.Join(home, ".llamactl")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, pidFileName)
	if err := writePIDFile(path, os.Getpid(), 8888); err != nil {
		t.Fatal(err)
	}

	if err := Stop(); err == nil {
		t.Fatal("expected Stop to report a stale PID")
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected stale PID file to be removed, stat err=%v", err)
	}
}

func TestStopWithoutStateReportsMissingInstance(t *testing.T) {
	useTempHome(t)
	if err := Stop(); err == nil {
		t.Fatal("expected Stop to fail when no PID file exists")
	}
}

func TestWaitUntilReadySucceedsOnHealthyServer(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			http.NotFound(w, r)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	ready, err := waitUntilReady(server.URL, make(chan error), 5*time.Second)
	if err != nil || !ready {
		t.Fatalf("expected ready server, got ready=%t err=%v", ready, err)
	}
}

func TestWaitUntilReadyReportsEarlyExit(t *testing.T) {
	exited := make(chan error, 1)
	exited <- errors.New("boom")

	ready, err := waitUntilReady("http://127.0.0.1:1", exited, 5*time.Second)
	if err == nil || ready {
		t.Fatalf("expected early exit to be reported, got ready=%t err=%v", ready, err)
	}
}

func TestWaitUntilReadyTimesOut(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer server.Close()

	ready, err := waitUntilReady(server.URL, make(chan error), 100*time.Millisecond)
	if err != nil || ready {
		t.Fatalf("expected timeout without error, got ready=%t err=%v", ready, err)
	}
}

func TestTailFileReturnsLastLines(t *testing.T) {
	path := filepath.Join(t.TempDir(), logFileName)
	if err := os.WriteFile(path, []byte("1\n2\n3\n4\n5\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if got := tailFile(path, 2); got != "4\n5" {
		t.Fatalf("tailFile returned %q", got)
	}
	if got := tailFile(filepath.Join(t.TempDir(), "missing.log"), 2); got != "(log unavailable)" {
		t.Fatalf("expected placeholder for missing log, got %q", got)
	}
}

func hasArgPair(args []string, flag string, value string) bool {
	for index := range args {
		if args[index] == flag && index+1 < len(args) && args[index+1] == value {
			return true
		}
	}
	return false
}

func hasArg(args []string, expected string) bool {
	for _, arg := range args {
		if arg == expected {
			return true
		}
	}
	return false
}
