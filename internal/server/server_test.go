package server

import (
	"io"
	"os"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"llamactl/internal/llamacpp"
)

func TestBuildArgsBindsToAllInterfaces(t *testing.T) {
	args := buildArgsForConfig(ModelConfig{Model: "model", TopP: floatPtr(1.0)}, 4096, 0.7, 8888, "", false, false, "")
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
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false, "")
	if hasArg(args, "--reasoning") {
		t.Fatalf("did not expect reasoning argument by default: %v", args)
	}

	args = buildArgsForConfig(config, 4096, 0.7, 9000, "", true, false, "")
	if !hasArgPair(args, "--reasoning", "off") {
		t.Fatalf("expected reasoning-off argument when disabled at runtime: %v", args)
	}
}

func TestBuildArgsDoesNotDuplicateReasoningOverride(t *testing.T) {
	config := ModelConfig{Model: "model", TopP: floatPtr(1.0)}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", true, false, "")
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
		args := buildArgsForConfig(modelConfigs[modelType], 4096, 0.7, 9000, "", false, false, "")
		if hasArg(args, "--reasoning") {
			t.Fatalf("did not expect reasoning override by default for %s: %v", modelType, args)
		}
	}
}

func TestBuildArgsUsesConfiguredLoadMode(t *testing.T) {
	for modelType, want := range map[string]string{
		"voice":    "mlock",
		"agentic":  "mlock",
		"thinking": "mlock",
		"writing":  "mlock",
	} {
		args := buildArgsForConfig(modelConfigs[modelType], 4096, 0.7, 9000, "", false, false, "")
		if !hasArgPair(args, "--load-mode", want) {
			t.Errorf("expected --load-mode %s for %s profile: %v", want, modelType, args)
		}
	}
}

func TestBuildArgsUsesConfiguredLazyMode(t *testing.T) {
	for modelType, want := range map[string]string{
		"voice":    "off",
		"agentic":  "off",
		"thinking": "off",
		"writing":  "off",
	} {
		args := buildArgsForConfig(modelConfigs[modelType], 4096, 0.7, 9000, "", false, false, "")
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
	args := buildArgsForConfig(ModelConfig{Model: "model", TopP: floatPtr(1.0)}, 4096, 0.7, 9000, "", false, false, "")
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
	args := buildArgsForConfig(config, 32768, 1.0, 9000, "", false, false, "")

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
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false, "")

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
	args := buildArgsForConfig(config, 4096, 1.0, 9000, "", false, false, "")

	if !hasArgPair(args, "--spec-type", "draft-dflash") || !hasArgPair(args, "--spec-draft-n-max", "15") {
		t.Fatalf("expected DFlash speculative decoding flags in args: %v", args)
	}
	if !hasArgPair(args, "--spec-draft-hf", config.SDModel) {
		t.Fatalf("expected configured speculative draft model in args: %v", args)
	}
}

func TestBuildArgsForCustomModelUsesGenericDefaults(t *testing.T) {
	args := buildArgsForCustomModel("bartowski/Ling-3.0-tiny-GGUF:Q8_0", nil, nil, 9000, "", false, false, "")

	if !hasArgPair(args, "-hf", "bartowski/Ling-3.0-tiny-GGUF:Q8_0") {
		t.Fatalf("expected custom model in args: %v", args)
	}
	if !hasArg(args, "--no-mmproj") || !hasArgPair(args, "--port", "9000") {
		t.Fatalf("expected generic runtime defaults in args: %v", args)
	}
	if !hasArgPair(args, "--load-mode", "mlock") {
		t.Fatalf("expected default load mode for custom model: %v", args)
	}
	for _, flag := range []string{"--spec-type", "--spec-draft-n-max", "--ctx-size", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "--dry-base", "--dry-multiplier", "--lazy-mode"} {
		if hasArg(args, flag) {
			t.Errorf("did not expect preset-specific flag %s: %v", flag, args)
		}
	}
}

func TestBuildArgsForCustomModelUsesExplicitOverrides(t *testing.T) {
	ctxSize := 8192
	temp := 0.7
	args := buildArgsForCustomModel("org/model", &ctxSize, &temp, 9000, "", false, false, "")

	if !hasArgPair(args, "--ctx-size", "8192") || !hasArgPair(args, "--temp", "0.7") {
		t.Fatalf("expected explicit custom model overrides in args: %v", args)
	}
}

func TestBuildArgsControlsMultimodalAtRuntime(t *testing.T) {
	for _, modelType := range []string{"agentic", "thinking", "voice", "writing"} {
		config := modelConfigs[modelType]
		args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false, "")
		if !hasArg(args, "--no-mmproj") {
			t.Fatalf("expected multimodal to be disabled by default for %s: %v", modelType, args)
		}
		args = buildArgsForConfig(config, 4096, 0.7, 9000, "", false, true, "")
		if hasArg(args, "--no-mmproj") {
			t.Fatalf("did not expect --no-mmproj when multimodal is enabled for %s: %v", modelType, args)
		}
	}
}

func TestBuildArgsOmitsUnsetOptionalModelConfigFlags(t *testing.T) {
	config := ModelConfig{Model: "model"}
	args := buildArgsForConfig(config, 4096, 0.7, 9000, "", false, false, "")

	for _, flag := range []string{"--load-mode", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "--dry-base", "--dry-multiplier", "--lazy-mode", "--spec-draft-hf"} {
		for _, arg := range args {
			if arg == flag {
				t.Errorf("did not expect unset optional flag %s in args: %v", flag, args)
			}
		}
	}
}

func TestBuildArgsSupportsLlamaCPPKVCacheOverrides(t *testing.T) {
	defaultArgs := buildArgsForConfig(ModelConfig{Model: "model"}, 4096, 0.7, 9000, "", false, false, "")
	if !hasArgPair(defaultArgs, "--cache-type-k", "q8_0") || !hasArgPair(defaultArgs, "--cache-type-v", "q8_0") {
		t.Fatalf("expected default q8_0 KV cache args: %v", defaultArgs)
	}

	bf16Args := buildArgsForConfig(ModelConfig{
		Model:      "model",
		CacheTypeK: "bf16",
		CacheTypeV: "bf16",
	}, 4096, 0.7, 9000, "", false, false, "")
	if !hasArgPair(bf16Args, "--cache-type-k", "bf16") || !hasArgPair(bf16Args, "--cache-type-v", "bf16") {
		t.Fatalf("expected bf16 KV cache override args: %v", bf16Args)
	}
}

func TestBuildArgsScopesSpeculativeDecodingToProfiles(t *testing.T) {
	mtpArgs := buildArgsForConfig(modelConfigs["voice"], 4096, 0.7, 9000, "", false, false, "")
	if !hasArgPair(mtpArgs, "--spec-type", "draft-mtp") || !hasArgPair(mtpArgs, "--spec-draft-n-max", "2") {
		t.Fatalf("expected MTP flags for voice profile: %v", mtpArgs)
	}

	for _, profile := range []string{"agentic", "thinking"} {
		dflash2Args := buildArgsForConfig(modelConfigs[profile], 4096, 1.0, 9000, "", false, false, "")
		if !hasArgPair(dflash2Args, "--spec-type", "draft-dflash2") || !hasArgPair(dflash2Args, "--spec-draft-n-max", "15") {
			t.Fatalf("expected DFlash2 flags for %s profile: %v", profile, dflash2Args)
		}
		if profile == "thinking" {
			if !hasArgPair(dflash2Args, "--spec-draft-hf", modelConfigs["thinking"].SDModel) {
				t.Fatalf("expected configured DFlash2 draft model for thinking profile: %v", dflash2Args)
			}
		} else if hasArg(dflash2Args, "--spec-draft-hf") {
			t.Fatalf("did not expect --spec-draft-hf for %s profile: %v", profile, dflash2Args)
		}
	}

	writingArgs := buildArgsForConfig(modelConfigs["writing"], 4096, 1.0, 9000, "", false, false, "")
	for _, flag := range []string{"--spec-type", "--spec-draft-n-max", "--spec-draft-hf"} {
		for _, arg := range writingArgs {
			if arg == flag {
				t.Fatalf("did not expect speculative decoding flag %s for writing profile: %v", flag, writingArgs)
			}
		}
	}

	unsupportedArgs := buildArgsForConfig(ModelConfig{Model: "model", SpecDecode: "unsupported"}, 4096, 0.7, 9000, "", false, false, "")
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
	config := ModelConfig{
		Model: "org/splash-model",
		TopK:  intPtr(20),
		TopP:  floatPtr(0.95),
		MinP:  floatPtr(0.0),
		Splash: &SplashConfig{
			KVFormat:     "bf16",
			CachedStates: "exact",
			Activations:  "bf16",
			DisableANE:   true,
		},
	}
	args := buildSplashArgsForConfig(config, 262144, 1.0, 8888, "chat.jinja", true, false)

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
	for _, llamaFlag := range []string{"-hf", "--spec-type", "--spec-draft-hf", "--load-mode", "--lazy-mode", "--no-mmproj"} {
		if hasArg(args, llamaFlag) {
			t.Errorf("did not expect llama.cpp flag %s in splash args: %v", llamaFlag, args)
		}
	}

	multimodalArgs := buildSplashArgsForConfig(config, 262144, 1.0, 8888, "", false, true)
	if hasArg(multimodalArgs, "--language-only") {
		t.Errorf("did not expect --language-only when multimodal is true: %v", multimodalArgs)
	}
	if hasArg(multimodalArgs, "--reasoning-effort") {
		t.Errorf("did not expect --reasoning-effort when disableReasoning is false: %v", multimodalArgs)
	}

	agenticArgs := buildSplashArgsForConfig(modelConfigs["agentic"], 262144, 1.0, 8888, "", false, false)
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

	thinkingArgs := buildSplashArgsForConfig(modelConfigs["thinking"], 262144, 1.0, 8888, "", false, false)
	for _, splashFlag := range []string{"--kv-format", "--cached-states", "--activations", "--disable-ane"} {
		if hasArg(thinkingArgs, splashFlag) {
			t.Errorf("did not expect %s when Splash overrides are unset: %v", splashFlag, thinkingArgs)
		}
	}

	voiceSplashArgs := buildSplashArgsForConfig(modelConfigs["voice"], 262144, 1.0, 8888, "", false, false)
	if !hasArgPair(voiceSplashArgs, "--sampling-default", "min_p=0") {
		t.Errorf("expected explicit min_p=0 in splash args for voice: %v", voiceSplashArgs)
	}

	unsetSplashArgs := buildSplashArgsForConfig(ModelConfig{Model: "org/model"}, 4096, 0.7, 8888, "", false, false)
	for _, sampling := range []string{"top_k=", "top_p=", "min_p=", "repetition_penalty="} {
		for index := 0; index+1 < len(unsetSplashArgs); index++ {
			if unsetSplashArgs[index] == "--sampling-default" && strings.HasPrefix(unsetSplashArgs[index+1], sampling) {
				t.Errorf("did not expect unset sampling override %q in splash args: %v", unsetSplashArgs[index+1], unsetSplashArgs)
			}
		}
	}
}

func TestBuildSplashArgsForCustomModel(t *testing.T) {
	args := buildSplashArgsForCustomModel("mlx-community/Qwen3.8-27B-4bit", nil, nil, 9000, "", false, false)
	if !hasArgPair(args, "--model", "mlx-community/Qwen3.8-27B-4bit") || !hasArgPair(args, "--port", "9000") || !hasArg(args, "--language-only") {
		t.Fatalf("unexpected custom splash args: %v", args)
	}
	if hasArg(args, "--max-context") || hasArg(args, "--sampling-default") {
		t.Fatalf("did not expect optional context or sampling overrides when unset: %v", args)
	}

	ctx := 65536
	temp := 0.6
	overrideArgs := buildSplashArgsForCustomModel("mlx-community/Qwen3.8-27B-4bit", &ctx, &temp, 9000, "", false, true)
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
