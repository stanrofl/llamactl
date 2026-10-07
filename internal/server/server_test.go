package server

import (
	"io"
	"os"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

func TestBuildArgsBindsToLocalhost(t *testing.T) {
	args := buildArgs("model", 4096, 0.7, 8888, "", 20, 0.0)
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "--host 0.0.0.0") {
		t.Fatalf("expected localhost binding in args: %s", joined)
	}
	if strings.Contains(joined, "--host 127.0.0.1") {
		t.Fatalf("unexpected public binding in args: %s", joined)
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
		"linux":   "VULKAN0",
		"windows": "VULKAN0",
	}
	for goos, want := range tests {
		if got := deviceForOS(goos); got != want {
			t.Errorf("deviceForOS(%q) = %q, want %q", goos, got, want)
		}
	}
}

func TestUpdatePlanForOS(t *testing.T) {
	tests := []struct {
		goos      string
		want      updatePlan
		supported bool
	}{
		{
			goos: "windows",
			want: updatePlan{
				checkArgs:   []string{"winget", "upgrade"},
				upgradeArgs: []string{"winget", "upgrade", "llama.cpp"},
			},
			supported: true,
		},
		{
			goos: "darwin",
			want: updatePlan{
				checkArgs:   []string{"brew", "outdated", "--quiet", "llama.cpp"},
				upgradeArgs: []string{"brew", "upgrade", "llama.cpp"},
			},
			supported: true,
		},
		{
			goos: "linux",
			want: updatePlan{
				checkArgs:   []string{"brew", "outdated", "--quiet", "llama.cpp"},
				upgradeArgs: []string{"brew", "upgrade", "llama.cpp"},
			},
			supported: true,
		},
		{goos: "freebsd"},
	}

	for _, test := range tests {
		t.Run(test.goos, func(t *testing.T) {
			got, supported := updatePlanForOS(test.goos)
			if supported != test.supported {
				t.Fatalf("updatePlanForOS(%q) supported = %t, want %t", test.goos, supported, test.supported)
			}
			if !reflect.DeepEqual(got, test.want) {
				t.Errorf("updatePlanForOS(%q) = %#v, want %#v", test.goos, got, test.want)
			}
		})
	}
}

func TestUpdateAvailable(t *testing.T) {
	tests := []struct {
		name   string
		goos   string
		output string
		want   bool
	}{
		{name: "windows-outdated", goos: "windows", output: "llama.cpp available", want: true},
		{name: "windows-current", goos: "windows", output: "another package available", want: false},
		{name: "darwin-outdated", goos: "darwin", output: "llama.cpp", want: true},
		{name: "darwin-current", goos: "darwin", output: "  \n", want: false},
		{name: "linux-outdated", goos: "linux", output: "llama.cpp", want: true},
		{name: "linux-current", goos: "linux", output: "  \n", want: false},
		{name: "unsupported", goos: "freebsd", output: "llama.cpp", want: false},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := updateAvailable(test.goos, []byte(test.output)); got != test.want {
				t.Errorf("updateAvailable(%q, %q) = %t, want %t", test.goos, test.output, got, test.want)
			}
		})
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
	args := buildArgs("model", 4096, 0.7, 9000, "", 20, 0.0)
	for index := range args {
		if args[index] == "--port" && index+1 < len(args) && args[index+1] == strconv.Itoa(9000) {
			return
		}
	}
	t.Fatalf("expected port argument: %v", args)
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
