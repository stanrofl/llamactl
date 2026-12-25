package server

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"llamactl/internal/llamacpp"
)

func TestBuildArgsBindsToAllInterfaces(t *testing.T) {
	args := buildArgsForConfig(ModelConfig{Model: "model", TopP: floatPtr(1.0)}, 4096, 0.7, 8888, "", "", false, false, "")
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

func TestDeviceForBackend(t *testing.T) {
	tests := map[string]string{
		llamacpp.BackendMetal:  "MTL0",
		llamacpp.BackendCUDA:   "CUDA0",
		llamacpp.BackendVulkan: "Vulkan0",
		llamacpp.BackendCPU:    "",
		"":                     "",
	}
	for backend, want := range tests {
		if got := deviceForBackend(backend); got != want {
			t.Errorf("deviceForBackend(%q) = %q, want %q", backend, got, want)
		}
	}
}

func TestBuildArgsUsesBackendDeviceAndGPULayers(t *testing.T) {
	commonArgs := buildArgsWithReasoning("", false)
	if hasArg(commonArgs, "--device") {
		t.Fatalf("did not expect device in common flags: %v", commonArgs)
	}

	for backend, wantDevice := range map[string]string{
		llamacpp.BackendMetal:  "MTL0",
		llamacpp.BackendCUDA:   "CUDA0",
		llamacpp.BackendVulkan: "Vulkan0",
	} {
		args := buildArgsForModel("model", "", false, backend)
		if !hasArgPair(args, "--device", wantDevice) {
			t.Fatalf("expected device %q for backend %q in args: %v", wantDevice, backend, args)
		}
		if !hasArgPair(args, "--gpu-layers", "all") {
			t.Fatalf("expected --gpu-layers all for backend %q in args: %v", backend, args)
		}
	}

	cpuArgs := buildArgsForModel("model", "", false, llamacpp.BackendCPU)
	if hasArg(cpuArgs, "--device") {
		t.Fatalf("did not expect --device for cpu backend: %v", cpuArgs)
	}
	if hasArg(cpuArgs, "--gpu-layers") {
		t.Fatalf("did not expect --gpu-layers for cpu backend: %v", cpuArgs)
	}

	unknownArgs := buildArgsForModel("model", "", false, "")
	if hasArg(unknownArgs, "--device") {
		t.Fatalf("did not expect --device for unknown backend: %v", unknownArgs)
	}
	if !hasArgPair(unknownArgs, "--gpu-layers", "all") {
		t.Fatalf("expected --gpu-layers all for unknown backend: %v", unknownArgs)
	}
}

func TestBuildArgsUsesRuntimeReasoningOverride(t *testing.T) {
	config := ModelConfig{Model: "model", TopP: floatPtr(1.0)}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", "", false, false, "")
	if hasArg(args, "--reasoning") {
		t.Fatalf("did not expect reasoning argument by default: %v", args)
	}

	args = buildArgsForConfig(config, 4096, 0.7, 9000, "", "", true, false, "")
	if !hasArgPair(args, "--reasoning", "off") {
		t.Fatalf("expected reasoning-off argument when disabled at runtime: %v", args)
	}
}

func TestBuildArgsDoesNotDuplicateReasoningOverride(t *testing.T) {
	config := ModelConfig{Model: "model", TopP: floatPtr(1.0)}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", "", true, false, "")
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
	for _, modelType := range []string{"agentic", "thinking", "voice", "writing"} {
		args := buildArgsForConfig(modelConfigs[modelType], 4096, 0.7, 9000, "", "", false, false, "")
		if hasArg(args, "--reasoning") {
			t.Fatalf("did not expect reasoning override by default for %s: %v", modelType, args)
		}
	}
}

func TestBuildArgsUsesConfiguredLoadMode(t *testing.T) {
	for modelType, want := range map[string]string{
		"voice":    "mlock",
		"agentic":  "mlock",
		"thinking": "mmap",
		"writing":  "mlock",
	} {
		args := buildArgsForConfig(modelConfigs[modelType], 4096, 0.7, 9000, "", "", false, false, "")
		if !hasArgPair(args, "--load-mode", want) {
			t.Errorf("expected --load-mode %s for %s profile: %v", want, modelType, args)
		}
	}
}

func TestBuildArgsUsesConfiguredLazyMode(t *testing.T) {
	for modelType, want := range map[string]string{
		"voice":    "off",
		"agentic":  "off",
		"thinking": "on",
		"writing":  "off",
	} {
		args := buildArgsForConfig(modelConfigs[modelType], 4096, 0.7, 9000, "", "", false, false, "")
		if !hasArgPair(args, "--lazy-mode", want) {
			t.Errorf("expected --lazy-mode %s for %s profile: %v", want, modelType, args)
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

func TestSupportedModelTypesAreStable(t *testing.T) {
	expected := []string{"agentic", "thinking", "voice", "writing"}
	if actual := SupportedModelTypes(); !reflect.DeepEqual(actual, expected) {
		t.Fatalf("expected model types %v, got %v", expected, actual)
	}
}

func TestBuildArgsIncludesPort(t *testing.T) {
	args := buildArgsForConfig(ModelConfig{Model: "model", TopP: floatPtr(1.0)}, 4096, 0.7, 9000, "", "", false, false, "")
	if !hasArgPair(args, "--port", strconv.Itoa(9000)) {
		t.Fatalf("expected port argument: %v", args)
	}
}

func TestBuildArgsIncludesModelConfigFlags(t *testing.T) {
	config := ModelConfig{
		Model:     "model",
		RepeatPen: floatPtr(1.2),
		TopK:      intPtr(0),
		TopP:      floatPtr(1.0),
		MinP:      floatPtr(0.08),
		DryBase:   0.5,
		DryMulti:  1.2,
	}
	args := buildArgsForConfig(config, 32768, 1.0, 9000, "", "", false, false, "")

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
	config := ModelConfig{Model: "org/custom-model", TopP: floatPtr(1.0)}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", "", false, false, "")

	if !hasArgPair(args, "-hf", "org/custom-model") {
		t.Fatalf("expected configured model in args: %v", args)
	}
}

func TestBuildArgsUsesConfiguredSpecDraftModel(t *testing.T) {
	config := ModelConfig{
		Model:      "org/model",
		SpecDecode: "DFlash",
		SDModel:    "org/draft-model",
	}
	args := buildArgsForConfig(config, 4096, 1.0, 9000, "", "", false, false, "")

	if !hasArgPair(args, "--spec-type", "draft-dflash") || !hasArgPair(args, "--spec-draft-n-max", "15") {
		t.Fatalf("expected DFlash speculative decoding flags in args: %v", args)
	}
	if !hasArgPair(args, "--spec-draft-hf", config.SDModel) {
		t.Fatalf("expected configured speculative draft model in args: %v", args)
	}
}

func TestBuildArgsForCustomModelUsesGenericDefaults(t *testing.T) {
	args := buildArgsForCustomModel("bartowski/Ling-3.0-tiny-GGUF:Q8_0", nil, nil, 9000, "", "", false, false, "")

	if !hasArgPair(args, "-hf", "bartowski/Ling-3.0-tiny-GGUF:Q8_0") {
		t.Fatalf("expected custom model in args: %v", args)
	}
	if !hasArg(args, "--no-mmproj") || !hasArgPair(args, "--port", "9000") {
		t.Fatalf("expected generic runtime defaults in args: %v", args)
	}
	if !hasArgPair(args, "--load-mode", "mlock") {
		t.Fatalf("expected default load mode for custom model: %v", args)
	}
	for _, flag := range []string{"--spec-type", "--spec-draft-n-max", "--ctx-size", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "--dry-base", "--dry-multiplier", "--lazy-mode", "--lora"} {
		if hasArg(args, flag) {
			t.Errorf("did not expect preset-specific flag %s: %v", flag, args)
		}
	}
}

func TestBuildArgsForCustomModelUsesExplicitOverrides(t *testing.T) {
	ctxSize := 8192
	temp := 0.7
	args := buildArgsForCustomModel("org/model", &ctxSize, &temp, 9000, "", "", false, false, "")

	if !hasArgPair(args, "--ctx-size", "8192") || !hasArgPair(args, "--temp", "0.7") {
		t.Fatalf("expected explicit custom model overrides in args: %v", args)
	}
}

func TestBuildArgsControlsMultimodalAtRuntime(t *testing.T) {
	for _, modelType := range []string{"agentic", "thinking", "voice", "writing"} {
		config := modelConfigs[modelType]
		args := buildArgsForConfig(config, 4096, 0.7, 9000, "", "", false, false, "")
		if !hasArg(args, "--no-mmproj") {
			t.Fatalf("expected multimodal to be disabled by default for %s: %v", modelType, args)
		}
		args = buildArgsForConfig(config, 4096, 0.7, 9000, "", "", false, true, "")
		if hasArg(args, "--no-mmproj") {
			t.Fatalf("did not expect --no-mmproj when multimodal is enabled for %s: %v", modelType, args)
		}
	}
}

func TestBuildArgsOmitsUnsetOptionalModelConfigFlags(t *testing.T) {
	config := ModelConfig{Model: "model"}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", "", false, false, "")

	for _, flag := range []string{"--load-mode", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "--dry-base", "--dry-multiplier", "--lazy-mode", "--spec-draft-hf", "--lora"} {
		for _, arg := range args {
			if arg == flag {
				t.Errorf("did not expect unset optional flag %s in args: %v", flag, args)
			}
		}
	}
}

func TestBuildArgsSupportsLlamaCPPKVCacheOverrides(t *testing.T) {
	defaultArgs := buildArgsForConfig(ModelConfig{Model: "model"}, 4096, 0.7, 9000, "", "", false, false, "")
	if !hasArgPair(defaultArgs, "--cache-type-k", "q8_0") || !hasArgPair(defaultArgs, "--cache-type-v", "q8_0") {
		t.Fatalf("expected default q8_0 KV cache args: %v", defaultArgs)
	}

	bf16Args := buildArgsForConfig(ModelConfig{
		Model:      "model",
		CacheTypeK: "bf16",
		CacheTypeV: "bf16",
	}, 4096, 0.7, 9000, "", "", false, false, "")
	if !hasArgPair(bf16Args, "--cache-type-k", "bf16") || !hasArgPair(bf16Args, "--cache-type-v", "bf16") {
		t.Fatalf("expected bf16 KV cache override args: %v", bf16Args)
	}
}

func TestBuildArgsScopesSpeculativeDecodingToProfiles(t *testing.T) {
	for _, profile := range []string{"thinking", "voice"} {
		mtpArgs := buildArgsForConfig(modelConfigs[profile], 4096, 0.7, 9000, "", "", false, false, "")
		if !hasArgPair(mtpArgs, "--spec-type", "draft-mtp") || !hasArgPair(mtpArgs, "--spec-draft-n-max", "2") {
			t.Fatalf("expected MTP flags for %s profile: %v", profile, mtpArgs)
		}
		if hasArg(mtpArgs, "--spec-draft-hf") {
			t.Fatalf("did not expect --spec-draft-hf for %s profile: %v", profile, mtpArgs)
		}
	}

	agenticArgs := buildArgsForConfig(modelConfigs["agentic"], 4096, 1.0, 9000, "", "", false, false, "")
	if !hasArgPair(agenticArgs, "--spec-type", "draft-dflash2") || !hasArgPair(agenticArgs, "--spec-draft-n-max", "15") {
		t.Fatalf("expected DFlash2 flags for agentic profile: %v", agenticArgs)
	}
	if hasArg(agenticArgs, "--spec-draft-hf") {
		t.Fatalf("did not expect --spec-draft-hf for agentic profile: %v", agenticArgs)
	}

	writingArgs := buildArgsForConfig(modelConfigs["writing"], 4096, 1.0, 9000, "", "", false, false, "")
	for _, flag := range []string{"--spec-type", "--spec-draft-n-max", "--spec-draft-hf"} {
		for _, arg := range writingArgs {
			if arg == flag {
				t.Fatalf("did not expect speculative decoding flag %s for writing profile: %v", flag, writingArgs)
			}
		}
	}

	unsupportedArgs := buildArgsForConfig(ModelConfig{Model: "model", SpecDecode: "unsupported"}, 4096, 0.7, 9000, "", "", false, false, "")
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
	printEngineRuntimeInfo(EngineLlamaCPP, "1.2.3", []string{"--ctx-size", "4096", "--reasoning", "off"})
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

func TestPresetEngineAssignments(t *testing.T) {
	wantPreferSplash := map[string]bool{
		"agentic":  true,
		"thinking": true,
		"voice":    false,
		"writing":  false,
	}
	for _, profile := range SupportedModelTypes() {
		config := modelConfigs[profile]
		preferSplash := config.Splash != nil
		if preferSplash != wantPreferSplash[profile] {
			t.Errorf("modelConfigs[%q].Splash != nil is %t, want %t", profile, preferSplash, wantPreferSplash[profile])
		}
		appleEngine, err := resolveEngine(preferSplash, "", "darwin", "arm64")
		if err != nil {
			t.Fatalf("resolveEngine(%q) on darwin/arm64 failed: %v", profile, err)
		}
		wantAppleEngine := EngineLlamaCPP
		if wantPreferSplash[profile] {
			wantAppleEngine = EngineSplash
		}
		if appleEngine != wantAppleEngine {
			t.Errorf("resolveEngine(%q) on darwin/arm64 = %q, want %q", profile, appleEngine, wantAppleEngine)
		}
		linuxEngine, err := resolveEngine(preferSplash, "", "linux", "amd64")
		if err != nil {
			t.Fatalf("resolveEngine(%q) on linux/amd64 failed: %v", profile, err)
		}
		if linuxEngine != EngineLlamaCPP {
			t.Errorf("resolveEngine(%q) on linux/amd64 = %q, want %q", profile, linuxEngine, EngineLlamaCPP)
		}
	}
}

func TestResolveEngineFallbacksAndOverrides(t *testing.T) {
	tests := []struct {
		name         string
		preferSplash bool
		override     string
		goos         string
		goarch       string
		wantEngine   string
		wantErr      bool
	}{
		{name: "splash preset on apple silicon", preferSplash: true, goos: "darwin", goarch: "arm64", wantEngine: EngineSplash},
		{name: "splash preset defaults to llama.cpp on linux", preferSplash: true, goos: "linux", goarch: "amd64", wantEngine: EngineLlamaCPP},
		{name: "splash preset defaults to llama.cpp on windows", preferSplash: true, goos: "windows", goarch: "amd64", wantEngine: EngineLlamaCPP},
		{name: "splash preset defaults to llama.cpp on intel mac", preferSplash: true, goos: "darwin", goarch: "amd64", wantEngine: EngineLlamaCPP},
		{name: "default preset on apple silicon uses llama.cpp", preferSplash: false, goos: "darwin", goarch: "arm64", wantEngine: EngineLlamaCPP},
		{name: "explicit llama.cpp override on apple silicon", preferSplash: true, override: EngineLlamaCPP, goos: "darwin", goarch: "arm64", wantEngine: EngineLlamaCPP},
		{name: "explicit splash override on apple silicon", preferSplash: false, override: EngineSplash, goos: "darwin", goarch: "arm64", wantEngine: EngineSplash},
		{name: "explicit splash override rejected on linux", preferSplash: false, override: EngineSplash, goos: "linux", goarch: "amd64", wantErr: true},
		{name: "invalid override rejected", preferSplash: false, override: "vllm", goos: "darwin", goarch: "arm64", wantErr: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := resolveEngine(test.preferSplash, test.override, test.goos, test.goarch)
			if test.wantErr {
				if err == nil {
					t.Fatalf("expected error, got engine=%q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != test.wantEngine {
				t.Fatalf("got %q, want %q", got, test.wantEngine)
			}
		})
	}
}

func TestBuildSplashArgsForConfig(t *testing.T) {
	config := modelConfigs["thinking"]
	args := buildSplashArgsForConfig(config, 262144, 1.0, 8888, "chat.jinja", "", true, false)

	if len(args) == 0 || args[0] != "serve" {
		t.Fatalf("expected splash args to start with serve: %v", args)
	}
	for flag, value := range map[string]string{
		"--model":              config.Model,
		"--host":               "0.0.0.0",
		"--port":               "8888",
		"--idle-release":       "off",
		"--max-context":        "262144",
		"--reasoning-effort":   "none",
		"--chat-template-file": "chat.jinja",
		"--kv-format":          "bf16",
		"--cached-states":      "exact",
		"--activations":        "bf16",
	} {
		if !hasArgPair(args, flag, value) {
			t.Errorf("expected %s %s in splash args: %v", flag, value, args)
		}
	}
	if !hasArg(args, "--disable-ane") {
		t.Errorf("expected --disable-ane in splash args: %v", args)
	}
	if !hasArg(args, "--language-only") {
		t.Errorf("expected --language-only when multimodal is false: %v", args)
	}
	for _, sampling := range []string{"temperature=1", "top_k=20", "top_p=0.95", "min_p=0"} {
		if !hasArgPair(args, "--sampling-default", sampling) {
			t.Errorf("expected --sampling-default %s in splash args: %v", sampling, args)
		}
	}
	for _, llamaFlag := range []string{"-hf", "--spec-type", "--spec-draft-hf", "--load-mode", "--lazy-mode", "--no-mmproj", "--lora"} {
		if hasArg(args, llamaFlag) {
			t.Errorf("did not expect llama.cpp flag %s in splash args: %v", llamaFlag, args)
		}
	}

	multimodalArgs := buildSplashArgsForConfig(config, 262144, 1.0, 8888, "", "", false, true)
	if hasArg(multimodalArgs, "--language-only") {
		t.Errorf("did not expect --language-only when multimodal is true: %v", multimodalArgs)
	}
	if hasArg(multimodalArgs, "--reasoning-effort") {
		t.Errorf("did not expect --reasoning-effort when disableReasoning is false: %v", multimodalArgs)
	}

	agenticArgs := buildSplashArgsForConfig(modelConfigs["agentic"], 262144, 1.0, 8888, "", "", false, false)
	for flag, value := range map[string]string{
		"--kv-format":   "bf16",
		"--activations": "bf16",
	} {
		if !hasArgPair(agenticArgs, flag, value) {
			t.Errorf("expected %s %s in splash args for agentic: %v", flag, value, agenticArgs)
		}
	}
	for _, splashFlag := range []string{"--cached-states", "--disable-ane"} {
		if hasArg(agenticArgs, splashFlag) {
			t.Errorf("did not expect %s in splash args for agentic: %v", splashFlag, agenticArgs)
		}
	}

	defaultSplashArgs := buildSplashArgsForConfig(ModelConfig{Model: "org/model", Splash: &SplashConfig{}}, 262144, 1.0, 8888, "", "", false, false)
	for _, splashFlag := range []string{"--kv-format", "--cached-states", "--activations", "--disable-ane"} {
		if hasArg(defaultSplashArgs, splashFlag) {
			t.Errorf("did not expect %s when Splash overrides are unset: %v", splashFlag, defaultSplashArgs)
		}
	}

	voiceSplashArgs := buildSplashArgsForConfig(modelConfigs["voice"], 262144, 1.0, 8888, "", "", false, false)
	if !hasArgPair(voiceSplashArgs, "--sampling-default", "min_p=0") {
		t.Errorf("expected explicit min_p=0 in splash args for voice: %v", voiceSplashArgs)
	}

	unsetSplashArgs := buildSplashArgsForConfig(ModelConfig{Model: "org/model"}, 4096, 0.7, 8888, "", "", false, false)
	for _, sampling := range []string{"top_k=", "top_p=", "min_p=", "repetition_penalty="} {
		for index := 0; index+1 < len(unsetSplashArgs); index++ {
			if unsetSplashArgs[index] == "--sampling-default" && strings.HasPrefix(unsetSplashArgs[index+1], sampling) {
				t.Errorf("did not expect unset sampling override %q in splash args: %v", unsetSplashArgs[index+1], unsetSplashArgs)
			}
		}
	}
}

func TestBuildArgsIncludesLora(t *testing.T) {
	configArgs := buildArgsForConfig(modelConfigs["agentic"], 4096, 1.0, 9000, "", "/tmp/adapter.gguf", false, false, "")
	if !hasArgPair(configArgs, "--lora", "/tmp/adapter.gguf") {
		t.Fatalf("expected --lora in config args: %v", configArgs)
	}

	customArgs := buildArgsForCustomModel("org/model", nil, nil, 9000, "", "/tmp/adapter.gguf", false, false, "")
	if !hasArgPair(customArgs, "--lora", "/tmp/adapter.gguf") {
		t.Fatalf("expected --lora in custom args: %v", customArgs)
	}
}

func TestBuildSplashArgsIncludesLora(t *testing.T) {
	configArgs := buildSplashArgsForConfig(modelConfigs["agentic"], 262144, 1.0, 8888, "", "org/peft-adapter", false, false)
	if !hasArgPair(configArgs, "--lora", "org/peft-adapter") {
		t.Fatalf("expected --lora in splash config args: %v", configArgs)
	}

	customArgs := buildSplashArgsForCustomModel("org/model", nil, nil, 9000, "", "org/peft-adapter:sub", false, false)
	if !hasArgPair(customArgs, "--lora", "org/peft-adapter:sub") {
		t.Fatalf("expected --lora in splash custom args: %v", customArgs)
	}
}

func TestValidateLoraForEngine(t *testing.T) {
	tempDir := t.TempDir()

	ggufFile := filepath.Join(tempDir, "abliteration-lora.gguf")
	if err := os.WriteFile(ggufFile, []byte("gguf"), 0600); err != nil {
		t.Fatal(err)
	}
	upperGGUFFile := filepath.Join(tempDir, "abliteration-lora.GGUF")
	if err := os.WriteFile(upperGGUFFile, []byte("gguf"), 0600); err != nil {
		t.Fatal(err)
	}
	txtFile := filepath.Join(tempDir, "adapter.safetensors")
	if err := os.WriteFile(txtFile, []byte("weights"), 0600); err != nil {
		t.Fatal(err)
	}
	peftDir := filepath.Join(tempDir, "peft-adapter")
	if err := os.Mkdir(peftDir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(peftDir, "adapter_config.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	emptyDir := filepath.Join(tempDir, "empty-dir")
	if err := os.Mkdir(emptyDir, 0700); err != nil {
		t.Fatal(err)
	}
	missingGGUF := filepath.Join(tempDir, "missing.gguf")
	missingTxt := filepath.Join(tempDir, "missing.safetensors")
	missingNoExt := filepath.Join(tempDir, "missing-adapter")
	adapterConfigDir := filepath.Join(tempDir, "dir-with-config-dir")
	if err := os.MkdirAll(filepath.Join(adapterConfigDir, "adapter_config.json"), 0700); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name    string
		engine  string
		lora    string
		wantErr string
	}{
		{name: "empty llama.cpp", engine: EngineLlamaCPP, lora: ""},
		{name: "whitespace llama.cpp", engine: EngineLlamaCPP, lora: "   "},
		{name: "empty splash", engine: EngineSplash, lora: ""},
		{name: "llama.cpp accepts local gguf", engine: EngineLlamaCPP, lora: ggufFile},
		{name: "llama.cpp accepts uppercase GGUF", engine: EngineLlamaCPP, lora: upperGGUFFile},
		{name: "llama.cpp rejects peft dir", engine: EngineLlamaCPP, lora: peftDir, wantErr: "PEFT adapter directory"},
		{name: "llama.cpp rejects non-peft dir", engine: EngineLlamaCPP, lora: emptyDir, wantErr: "directory"},
		{name: "llama.cpp rejects non-gguf file", engine: EngineLlamaCPP, lora: txtFile, wantErr: ".gguf"},
		{name: "llama.cpp rejects hf repo ref", engine: EngineLlamaCPP, lora: "org/peft-adapter", wantErr: "Hugging Face repository"},
		{name: "llama.cpp rejects hf repo subpath ref", engine: EngineLlamaCPP, lora: "org/peft-adapter:sub/dir", wantErr: "Hugging Face repository"},
		{name: "llama.cpp rejects missing non-gguf path", engine: EngineLlamaCPP, lora: missingTxt, wantErr: "local .gguf"},
		{name: "llama.cpp rejects missing gguf path", engine: EngineLlamaCPP, lora: missingGGUF, wantErr: "not found"},
		{name: "llama.cpp rejects missing plain path", engine: EngineLlamaCPP, lora: missingNoExt, wantErr: "not found"},
		{name: "splash accepts peft dir", engine: EngineSplash, lora: peftDir},
		{name: "splash accepts hf repo", engine: EngineSplash, lora: "org/peft-adapter"},
		{name: "splash accepts hf repo with subpath", engine: EngineSplash, lora: "org/peft-adapter:sub/dir"},
		{name: "splash rejects existing gguf file", engine: EngineSplash, lora: ggufFile, wantErr: "GGUF LoRA"},
		{name: "splash rejects missing gguf path", engine: EngineSplash, lora: missingGGUF, wantErr: "GGUF LoRA"},
		{name: "splash rejects uppercase GGUF path", engine: EngineSplash, lora: upperGGUFFile, wantErr: "GGUF LoRA"},
		{name: "splash rejects dir missing adapter_config.json", engine: EngineSplash, lora: emptyDir, wantErr: "adapter_config.json"},
		{name: "splash rejects dir where adapter_config.json is dir", engine: EngineSplash, lora: adapterConfigDir, wantErr: "adapter_config.json"},
		{name: "splash rejects regular non-gguf file", engine: EngineSplash, lora: txtFile, wantErr: "not a PEFT adapter directory"},
		{name: "splash rejects invalid relative ref", engine: EngineSplash, lora: "./missing-adapter", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects absolute missing path", engine: EngineSplash, lora: missingNoExt, wantErr: "not a valid Hugging Face"},
		{name: "splash rejects tilde ref", engine: EngineSplash, lora: "~/adapter", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects backslash ref", engine: EngineSplash, lora: `org\adapter`, wantErr: "not a valid Hugging Face"},
		{name: "splash rejects whitespace ref", engine: EngineSplash, lora: "org/my adapter", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects traversal subpath", engine: EngineSplash, lora: "org/repo:../escape", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects trailing slash subpath", engine: EngineSplash, lora: "org/repo:sub/", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects empty subpath", engine: EngineSplash, lora: "org/repo:", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects multiple colons", engine: EngineSplash, lora: "org/repo:a:b", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects single segment ref", engine: EngineSplash, lora: "only-one-segment", wantErr: "not a valid Hugging Face"},
		{name: "splash rejects three segment ref", engine: EngineSplash, lora: "a/b/c", wantErr: "not a valid Hugging Face"},
		{name: "unsupported engine rejected", engine: "vllm", lora: "org/repo", wantErr: "unsupported engine"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateLoraForEngine(tc.engine, tc.lora)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("expected nil error, got: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestRunValidatesLoraBeforeEngineInstallCheck(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)

	err := Run(CLIParams{
		Type:   "voice",
		Engine: EngineLlamaCPP,
		Lora:   "org/peft-adapter",
		Port:   8888,
	})
	if err == nil {
		t.Fatal("expected LoRA format validation error, got nil")
	}
	if !strings.Contains(err.Error(), "Hugging Face repository") {
		t.Fatalf("expected LoRA format validation error before install check, got: %v", err)
	}
}

func TestBuildSplashArgsForCustomModel(t *testing.T) {
	args := buildSplashArgsForCustomModel("mlx-community/Qwen3.8-27B-4bit", nil, nil, 9000, "", "", false, false)
	if !hasArgPair(args, "--model", "mlx-community/Qwen3.8-27B-4bit") || !hasArgPair(args, "--port", "9000") || !hasArg(args, "--language-only") {
		t.Fatalf("unexpected custom splash args: %v", args)
	}
	if hasArg(args, "--max-context") || hasArg(args, "--sampling-default") || hasArg(args, "--lora") {
		t.Fatalf("did not expect optional context, sampling, or lora overrides when unset: %v", args)
	}

	ctx := 65536
	temp := 0.6
	overrideArgs := buildSplashArgsForCustomModel("mlx-community/Qwen3.8-27B-4bit", &ctx, &temp, 9000, "", "", false, true)
	if !hasArgPair(overrideArgs, "--max-context", "65536") || !hasArgPair(overrideArgs, "--sampling-default", "temperature=0.6") {
		t.Fatalf("expected explicit context and temperature overrides: %v", overrideArgs)
	}
}

func TestInstallAndUpdateRejectInvalidEngineBackendAndBuildForSplash(t *testing.T) {
	if err := Install("bogus", ""); err == nil {
		t.Fatal("expected invalid install engine to fail")
	}
	if err := Install(EngineLlamaCPP, "bogus"); err == nil {
		t.Fatal("expected invalid install backend to fail")
	}
	if err := Install(EngineSplash, llamacpp.BackendCPU); err == nil || !strings.Contains(err.Error(), EngineLlamaCPP) {
		t.Fatalf("expected --backend with splash install to fail, got %v", err)
	}
	if err := Update("bogus", "", "", nil); err == nil {
		t.Fatal("expected invalid update engine to fail")
	}
	if err := Update(EngineLlamaCPP, "bogus", "", nil); err == nil {
		t.Fatal("expected invalid update backend to fail")
	}
	if err := Update(EngineSplash, llamacpp.BackendCUDA, "", nil); err == nil || !strings.Contains(err.Error(), EngineLlamaCPP) {
		t.Fatalf("expected --backend with splash update to fail, got %v", err)
	}
	build := 123
	if err := Update(EngineSplash, "", "", &build); err == nil || !strings.Contains(err.Error(), "llama.cpp") {
		t.Fatalf("expected --build with splash update to fail, got %v", err)
	}
	if err := Update("all", "", "abc123", nil); err == nil {
		t.Fatal("expected --commit with --engine all to fail")
	}
}

func TestPrintEngineRuntimeInfoForSplash(t *testing.T) {
	originalStdout := os.Stdout
	reader, writer, err := os.Pipe()
	if err != nil {
		t.Fatalf("failed to create output pipe: %v", err)
	}
	os.Stdout = writer
	printEngineRuntimeInfo(EngineSplash, "1.2.3", []string{"serve", "--model", "org/model"})
	writer.Close()
	os.Stdout = originalStdout

	output, err := io.ReadAll(reader)
	if err != nil {
		t.Fatalf("failed to read output: %v", err)
	}
	reader.Close()

	if !strings.Contains(string(output), "splash runtime flags: serve --model org/model") {
		t.Fatalf("expected splash runtime flags in output: %q", string(output))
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

func TestValidateLoraForEngineAllowsHFRefsWhenLocalPathComponentIsFile(t *testing.T) {
	dir := t.TempDir()
	// Create a regular file named "org" so os.Stat("org/adapter") returns ENOTDIR on Unix.
	if err := os.WriteFile(filepath.Join(dir, "org"), []byte("file"), 0600); err != nil {
		t.Fatal(err)
	}
	origDir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(dir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(origDir) })

	if err := validateLoraForEngine(EngineSplash, "org/adapter"); err != nil {
		t.Fatalf("expected splash HF ref to succeed, got %v", err)
	}
	if err := validateLoraForEngine(EngineSplash, "org/adapter:sub/dir"); err != nil {
		t.Fatalf("expected splash HF ref with subpath to succeed, got %v", err)
	}
	err = validateLoraForEngine(EngineLlamaCPP, "org/adapter")
	if err == nil || !strings.Contains(err.Error(), "Hugging Face") {
		t.Fatalf("expected llama.cpp HF error, got %v", err)
	}
}

func TestUpdateEngineAllHandlesSingleAndDualEngineInstalls(t *testing.T) {
	run := func(llamaInst, splashInst bool, backend string, llamaErr error) (calledLlama, calledSplash bool, err error) {
		deps := updateDeps{
			llamaInstalled: func() bool { return llamaInst },
			updateLlama: func(string, string, *int) error {
				calledLlama = true
				return llamaErr
			},
			splashInstalled: func() bool { return splashInst },
			updateSplash: func(string) error {
				calledSplash = true
				return nil
			},
		}
		err = updateWithDeps("all", backend, "", nil, deps)
		return calledLlama, calledSplash, err
	}

	// Splash-only succeeds and updates only Splash.
	if cl, cs, err := run(false, true, "", nil); err != nil || cl || !cs {
		t.Fatalf("splash-only: calledLlama=%t calledSplash=%t err=%v", cl, cs, err)
	}
	// llama.cpp-only succeeds and updates only llama.cpp.
	if cl, cs, err := run(true, false, "", nil); err != nil || !cl || cs {
		t.Fatalf("llama-only: calledLlama=%t calledSplash=%t err=%v", cl, cs, err)
	}
	// Dual install updates both.
	if cl, cs, err := run(true, true, "", nil); err != nil || !cl || !cs {
		t.Fatalf("dual: calledLlama=%t calledSplash=%t err=%v", cl, cs, err)
	}
	// Splash-only with --backend still invokes updateLlama and returns its error.
	sentinel := errors.New("not installed")
	if cl, cs, err := run(false, true, "metal", sentinel); !errors.Is(err, sentinel) || !cl || cs {
		t.Fatalf("splash-only with backend: calledLlama=%t calledSplash=%t err=%v", cl, cs, err)
	}
	// Neither installed invokes updateLlama and returns its error.
	if cl, cs, err := run(false, false, "", sentinel); !errors.Is(err, sentinel) || !cl || cs {
		t.Fatalf("neither installed: calledLlama=%t calledSplash=%t err=%v", cl, cs, err)
	}
}
