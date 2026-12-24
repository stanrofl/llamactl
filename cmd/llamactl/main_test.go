package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llamactl/internal/server"
)

func TestPrintVersionIncludesFullLlamaServerOutput(t *testing.T) {
	var output bytes.Buffer
	serverVersion := "version: 1.2.3 (abc123)\nbuilt with Go 1.27.3"
	printVersion(&output, func() (string, error) {
		return serverVersion, nil
	})

	want := "llamactl version " + version + "\n\n" + "llama-server version: 1.2.3 (abc123)\nbuilt with Go 1.27.3\n"
	if output.String() != want {
		t.Fatalf("version output = %q, want %q", output.String(), want)
	}
}

func TestPrintVersionReportsMissingLlamaServer(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)

	var output bytes.Buffer
	printVersion(&output, server.LlamaServerVersion)
	if !strings.Contains(output.String(), "llama-server is not installed") || !strings.Contains(output.String(), "run 'llamactl install'") {
		t.Fatalf("version output does not report the missing server and install command: %q", output.String())
	}
}

func TestPrintAllVersionsIncludesSplashWhenSupported(t *testing.T) {
	var output bytes.Buffer
	printAllVersions(&output,
		func() (string, error) { return "version: 1.2.3 (abc123)", nil },
		func() (string, error) { return "Splash (source checkout) (def456)", nil },
		func() bool { return true },
	)
	text := output.String()
	if !strings.Contains(text, "llama-server version: 1.2.3 (abc123)") || !strings.Contains(text, "splash version: Splash (source checkout) (def456)") {
		t.Fatalf("unexpected combined version output: %q", text)
	}

	output.Reset()
	printAllVersions(&output,
		func() (string, error) { return "version: 1.2.3", nil },
		func() (string, error) { return "", os.ErrNotExist },
		func() bool { return false },
	)
	if strings.Contains(output.String(), "splash") {
		t.Fatalf("did not expect splash version on unsupported platform: %q", output.String())
	}
}

func TestParseArgsListCommand(t *testing.T) {
	opts, err := parseArgs([]string{"list"})
	if err != nil || opts.profile != "list" {
		t.Fatalf("expected standalone list, got %+v, %v", opts, err)
	}
	for _, args := range [][]string{
		{"list", "--port", "9000"},
		{"list", "--verbose"},
		{"list", "general"},
		{"--port", "9000", "list"},
		{"--temp=0.7", "list"},
	} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected list command arguments %v to be rejected", args)
		}
	}
}

func TestParseArgsHelpAndVersionCommands(t *testing.T) {
	for _, command := range []string{"help", "version"} {
		t.Run(command, func(t *testing.T) {
			opts, err := parseArgs([]string{command})
			if err != nil || opts.profile != command {
				t.Fatalf("expected standalone %s command, got %+v, %v", command, opts, err)
			}
			for _, args := range [][]string{{command, "--port", "9000"}, {command, "va"}, {"--port", "9000", command}} {
				if _, err := parseArgs(args); err == nil {
					t.Errorf("expected %s command arguments %v to be rejected", command, args)
				}
			}
		})
	}

	for _, args := range [][]string{{"--help"}, {"-h"}, {"--version"}} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected flag-style command %v to be rejected", args)
		}
	}
}

func TestPrintInstanceList(t *testing.T) {
	var output bytes.Buffer
	instances := []server.InstanceInfo{
		{Port: 9000, Engine: "splash", Model: "org/model:Q4_K_M", PID: 123, Status: "ready"},
		{Port: 9001, Engine: "llama.cpp", Model: "org/loading:Q4_K_M", PID: 124, Status: "not ready"},
		{Port: 8888, Engine: "llama.cpp", PID: 456, Status: "stale", Legacy: true, Problem: "process identity changed"},
	}
	if err := printInstanceList(&output, instances); err != nil {
		t.Fatal(err)
	}
	text := output.String()
	for _, want := range []string{
		"PORT\tENGINE\tMODEL\tPID\tSTATUS",
		"9000\tsplash\torg/model:Q4_K_M\t123\tready",
		"9001\tllama.cpp\torg/loading:Q4_K_M\t124\tnot ready",
		"8888\tllama.cpp\t-\t456\tstale (legacy)",
		"process identity changed",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("list output does not contain %q: %q", want, text)
		}
	}
}

func TestParseArgsUpdateCommand(t *testing.T) {
	opts, err := parseArgs([]string{"update"})
	if err != nil || opts.profile != "update" {
		t.Fatalf("expected standalone update command, got %+v, %v", opts, err)
	}
	for _, args := range [][]string{{"update", "--port", "9000"}, {"--port", "9000", "update"}} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected update combined with arguments %v to be rejected", args)
		}
	}
}

func TestParseArgsUpdateTarget(t *testing.T) {
	tests := []struct {
		args     []string
		engine   string
		backend  string
		commit   string
		build    int
		buildSet bool
	}{
		{args: []string{"update", "--commit", "7aca0d2"}, commit: "7aca0d2"},
		{args: []string{"update", "--commit=7aca0d2"}, commit: "7aca0d2"},
		{args: []string{"update", "--build", "11913"}, build: 11913, buildSet: true},
		{args: []string{"update", "--build=11913"}, build: 11913, buildSet: true},
		{args: []string{"update", "--backend", "cuda"}, backend: "cuda"},
		{args: []string{"update", "--backend=vulkan"}, backend: "vulkan"},
		{args: []string{"update", "--engine", "llama.cpp", "--backend", "cpu"}, engine: "llama.cpp", backend: "cpu"},
		{args: []string{"update", "--engine", "all", "--backend", "auto"}, engine: "all", backend: "auto"},
		{args: []string{"update", "--engine", "splash"}, engine: "splash"},
		{args: []string{"update", "--engine=splash", "--commit", "abc123"}, engine: "splash", commit: "abc123"},
		{args: []string{"update", "--engine", "llama.cpp", "--build", "11913"}, engine: "llama.cpp", build: 11913, buildSet: true},
		{args: []string{"update", "--engine", "all"}, engine: "all"},
	}
	for _, test := range tests {
		t.Run(strings.Join(test.args, "_"), func(t *testing.T) {
			opts, err := parseArgs(test.args)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if opts.profile != "update" || opts.engine != test.engine || opts.backend != test.backend || opts.updateCommit != test.commit || opts.updateBuild != test.build || opts.updateBuildSet != test.buildSet {
				t.Fatalf("unexpected options: %+v", opts)
			}
		})
	}
}

func TestParseArgsRejectsInvalidUpdateTargets(t *testing.T) {
	for _, args := range [][]string{
		{"update", "--commit"},
		{"update", "--commit", "   "},
		{"update", "--build"},
		{"update", "--build", "0"},
		{"update", "--build", "-1"},
		{"update", "--build", "not-a-number"},
		{"update", "--backend"},
		{"update", "--backend", ""},
		{"update", "--backend", "bogus"},
		{"update", "--engine", "splash", "--backend", "cuda"},
		{"update", "--commit", "abc", "--build", "11913"},
		{"update", "--engine", "bogus"},
		{"update", "--engine", "splash", "--build", "11913"},
		{"update", "--engine", "all", "--commit", "abc"},
		{"update", "--engine", "all", "--build", "11913"},
		{"update", "unexpected"},
		{"update", "--port", "9000"},
	} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected update arguments %v to be rejected", args)
		}
	}
}

func TestParseArgsInstallCommand(t *testing.T) {
	for _, test := range []struct {
		args    []string
		engine  string
		backend string
	}{
		{args: []string{"install"}, engine: ""},
		{args: []string{"install", "--engine", "llama.cpp"}, engine: "llama.cpp"},
		{args: []string{"install", "--engine=splash"}, engine: "splash"},
		{args: []string{"install", "--engine", "all"}, engine: "all"},
		{args: []string{"install", "--backend", "auto"}, backend: "auto"},
		{args: []string{"install", "--backend", "metal"}, backend: "metal"},
		{args: []string{"install", "--backend", "vulkan"}, backend: "vulkan"},
		{args: []string{"install", "--backend=cuda"}, backend: "cuda"},
		{args: []string{"install", "--engine", "llama.cpp", "--backend", "cpu"}, engine: "llama.cpp", backend: "cpu"},
	} {
		opts, err := parseArgs(test.args)
		if err != nil || opts.profile != "install" || opts.engine != test.engine || opts.backend != test.backend {
			t.Fatalf("expected install command %v to parse, got %+v, %v", test.args, opts, err)
		}
	}
	for _, args := range [][]string{
		{"install", "--port", "9000"},
		{"--port", "9000", "install"},
		{"install", "--engine", "bogus"},
		{"install", "--backend"},
		{"install", "--backend", ""},
		{"install", "--backend", "bogus"},
		{"install", "--engine", "splash", "--backend", "vulkan"},
		{"install", "extra"},
		{"stop", "--backend", "cpu"},
		{"voice", "--backend", "cpu"},
	} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected install combined with arguments %v to be rejected", args)
		}
	}
}

func TestParseArgsEngineOverride(t *testing.T) {
	opts, err := parseArgs([]string{"agentic", "--engine", "llama.cpp"})
	if err != nil || opts.profile != "agentic" || opts.engine != "llama.cpp" {
		t.Fatalf("unexpected options: %+v, %v", opts, err)
	}
	opts, err = parseArgs([]string{"--model", "mlx-community/Qwen3.8-27B-4bit", "--engine=splash"})
	if err != nil || opts.model != "mlx-community/Qwen3.8-27B-4bit" || opts.engine != "splash" {
		t.Fatalf("unexpected options: %+v, %v", opts, err)
	}
	for _, args := range [][]string{
		{"agentic", "--engine", "bogus"},
		{"agentic", "--engine", "all"},
		{"stop", "--engine", "splash"},
	} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected args %v to be rejected", args)
		}
	}
}

func TestParseArgsDefaultsToVoiceProfile(t *testing.T) {
	opts, err := parseArgs([]string{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if opts.profile != defaultProfile || opts.verbose || opts.port != 8888 {
		t.Fatalf("unexpected options: %+v", opts)
	}
}

func TestParseArgsAcceptsProfileAfterOptions(t *testing.T) {
	opts, err := parseArgs([]string{"--port", "9000", "writing", "--verbose"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if opts.profile != "writing" || opts.port != 9000 || !opts.verbose {
		t.Fatalf("unexpected options: %+v", opts)
	}
}

func TestParseArgsAcceptsEqualsSyntax(t *testing.T) {
	opts, err := parseArgs([]string{"thinking", "--port=9100", "--temp=0.4", "--ctx=8192"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if opts.port != 9100 || opts.temperature != 0.4 || opts.ctxSize != 8192 {
		t.Fatalf("unexpected options: %+v", opts)
	}
	if !opts.isSet("temp") || !opts.isSet("ctx") || opts.isSet("template") {
		t.Fatalf("unexpected explicit set: %v", opts.explicit)
	}
}

func TestParseArgsModelOverride(t *testing.T) {
	opts, err := parseArgs([]string{"--model", "org/model:Q4_K_M"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if opts.model != "org/model:Q4_K_M" || opts.profile != defaultProfile {
		t.Fatalf("unexpected options: %+v", opts)
	}
}

func TestParseArgsRejectsProfileWithModel(t *testing.T) {
	if _, err := parseArgs([]string{"creative", "--model", "org/model"}); err == nil {
		t.Fatal("expected profile and --model to be rejected together")
	}
}

func TestParseArgsRejectsExtraPositionalArguments(t *testing.T) {
	if _, err := parseArgs([]string{"writing", "voice"}); err == nil {
		t.Fatal("expected a second profile to be rejected")
	}
}

func TestParseArgsStopCommand(t *testing.T) {
	opts, err := parseArgs([]string{"stop"})
	if err != nil || opts.profile != "stop" || opts.port != 8888 {
		t.Fatalf("expected standalone stop, got %+v, %v", opts, err)
	}
	for _, args := range [][]string{
		{"stop", "--port", "9000"},
		{"--port", "9000", "stop"},
		{"stop", "--port=9000"},
		{"--port=9000", "stop"},
	} {
		opts, err := parseArgs(args)
		if err != nil || opts.profile != "stop" || opts.port != 9000 {
			t.Errorf("expected port-targeted stop for %v, got %+v, %v", args, opts, err)
		}
	}
	for _, args := range [][]string{
		{"stop", "--port", "0"},
		{"stop", "--port", "65536"},
		{"stop", "--port", "abc"},
		{"stop", "--port"},
		{"stop", "--verbose"},
		{"stop", "--verbose=false"},
		{"stop", "--ctx=4096"},
		{"--temp=0.7", "stop"},
		{"stop", "--model", "org/model"},
		{"stop", "--template", "missing"},
		{"stop", "--multimodal"},
		{"stop", "--disable-reasoning"},
		{"stop", "general"},
	} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected stop combined with arguments %v to be rejected", args)
		}
	}
}

func TestParseArgsCypherCommand(t *testing.T) {
	opts, err := parseArgs([]string{"cypher"})
	if err != nil {
		t.Fatalf("unexpected error for bare cypher: %v", err)
	}
	if !opts.cypherMode || opts.profile != "agentic" || opts.port != 8888 || opts.ephemeral {
		t.Fatalf("unexpected bare cypher options: %+v", opts)
	}

	opts, err = parseArgs([]string{"cypher", "thinking", "--port", "9001", "--ephemeral", "--", "--sandbox", "read-only", "fix tests"})
	if err != nil {
		t.Fatalf("unexpected error for cypher with args: %v", err)
	}
	if !opts.cypherMode || opts.profile != "thinking" || opts.port != 9001 || !opts.ephemeral {
		t.Fatalf("unexpected cypher options: %+v", opts)
	}
	wantPassThrough := []string{"--sandbox", "read-only", "fix tests"}
	if len(opts.cypherArgs) != len(wantPassThrough) {
		t.Fatalf("cypherArgs = %v, want %v", opts.cypherArgs, wantPassThrough)
	}
	for i := range wantPassThrough {
		if opts.cypherArgs[i] != wantPassThrough[i] {
			t.Fatalf("cypherArgs[%d] = %q, want %q", i, opts.cypherArgs[i], wantPassThrough[i])
		}
	}

	opts, err = parseArgs([]string{"cypher", "--model", "org/model:Q4_K_M", "--ctx", "65536"})
	if err != nil {
		t.Fatalf("unexpected error for cypher --model: %v", err)
	}
	if opts.model != "org/model:Q4_K_M" || opts.ctxSize != 65536 {
		t.Fatalf("unexpected cypher --model options: %+v", opts)
	}

	for _, args := range [][]string{
		{"--port", "9000", "cypher"},
		{"cypher", "--verbose"},
		{"cypher", "thinking", "--model", "org/model"},
		{"cypher", "agentic", "extra"},
		{"cypher", "--port", "0"},
	} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected cypher args %v to be rejected", args)
		}
	}
}

func TestParseArgsRejectsInvalidValues(t *testing.T) {
	cases := [][]string{
		{"--port", "0"},
		{"--port", "70000"},
		{"--port", "abc"},
		{"--ctx", "0"},
		{"--temp", "-1"},
		{"--temp", "NaN"},
		{"--model", ""},
		{"--model"},
		{"--background"},
		{"--update"},
		{"--bogus"},
		{"creative"},
		{"assistant"},
		{"unknown-profile"},
		{"--template", filepath.Join(t.TempDir(), "missing.jinja")},
	}
	for _, args := range cases {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected args %v to be rejected", args)
		}
	}
}

func TestParseArgsAcceptsExistingTemplate(t *testing.T) {
	templatePath := filepath.Join(t.TempDir(), "template.jinja")
	if err := os.WriteFile(templatePath, []byte("template"), 0600); err != nil {
		t.Fatal(err)
	}
	opts, err := parseArgs([]string{"voice", "--template", templatePath})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if opts.templatePath != templatePath || !opts.isSet("template") {
		t.Fatalf("unexpected options: %+v", opts)
	}
}

func TestParseArgsLora(t *testing.T) {
	for _, tc := range []struct {
		args     []string
		wantLora string
	}{
		{args: []string{"agentic", "--lora", "/tmp/abliteration-lora.gguf"}, wantLora: "/tmp/abliteration-lora.gguf"},
		{args: []string{"agentic", "--lora=org/peft-adapter:sub/dir"}, wantLora: "org/peft-adapter:sub/dir"},
		{args: []string{"--model", "org/model:Q4_K_M", "--lora", "org/lora"}, wantLora: "org/lora"},
		{args: []string{"cypher", "agentic", "--lora", "./adapter"}, wantLora: "./adapter"},
	} {
		opts, err := parseArgs(tc.args)
		if err != nil {
			t.Fatalf("parseArgs(%v) returned error: %v", tc.args, err)
		}
		if opts.lora != tc.wantLora || !opts.isSet("lora") {
			t.Fatalf("parseArgs(%v) lora=%q set=%t, want %q", tc.args, opts.lora, opts.isSet("lora"), tc.wantLora)
		}
	}

	for _, args := range [][]string{
		{"agentic", "--lora"},
		{"agentic", "--lora", ""},
		{"agentic", "--lora", "   "},
		{"stop", "--lora", "foo"},
		{"install", "--lora", "foo"},
		{"update", "--lora", "foo"},
		{"list", "--lora", "foo"},
	} {
		if _, err := parseArgs(args); err == nil {
			t.Errorf("expected args %v to be rejected", args)
		}
	}
}

func TestFileExistsRequiresRegularFile(t *testing.T) {
	temporaryDirectory := t.TempDir()
	if fileExists(temporaryDirectory) {
		t.Fatal("expected directory to be rejected as a template file")
	}

	temporaryFile := filepath.Join(temporaryDirectory, "template.jinja")
	if err := os.WriteFile(temporaryFile, []byte("template"), 0600); err != nil {
		t.Fatalf("failed to create temporary template: %v", err)
	}
	if !fileExists(temporaryFile) {
		t.Fatal("expected regular template file to be accepted")
	}
}

func TestFormatUsageIncludesConfiguredProfiles(t *testing.T) {
	usage := formatUsage()
	wantProfiles := strings.Join(server.SupportedModelTypes(), ", ")
	wantChat := strings.Join(server.CypherChatModelTypes(), "/")
	if !strings.Contains(usage, wantProfiles) {
		t.Fatalf("usage missing configured profiles %q:\n%s", wantProfiles, usage)
	}
	if !strings.Contains(usage, wantChat+" use chat mode") {
		t.Fatalf("usage missing chat-mode profiles %q:\n%s", wantChat, usage)
	}
}
