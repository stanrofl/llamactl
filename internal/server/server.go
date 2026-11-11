package server

import (
	"fmt"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"llamactl/internal/llamacpp"
	"llamactl/internal/server/instance"
	"llamactl/internal/terminal"
)

// ModelConfig holds the configuration for a model type
type ModelConfig struct {
	Model       string
	ContextSize int
	Temperature float64
	TopK        int
	TopP        float64
	MinP        float64
	DryBase     float64
	DryMulti    float64
	RepeatPen   float64
	SpecDecode  string
	SDModel     string
	LoadMode    string
	LazyMode    string
}

// CLIParams holds the command-line parameters
type CLIParams struct {
	Type             string
	Model            string
	Port             int
	ContextSize      *int
	Temperature      *float64
	Verbose          bool
	TemplatePath     *string
	Multimodal       bool
	DisableReasoning bool
	Version          string
}

// modelConfigs maps model type to configuration
var modelConfigs = map[string]ModelConfig{
	"agentic": {
		Model:       "AtomicChat/Qwen3.8-Flash-Next-GGUF:Q4_K_M",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.08,
		SpecDecode:  "MTP",
		SDModel:     "unsloth/Qwen3.8-Flash-Next-GGUF",
		LoadMode:    "mmap",
		LazyMode:    "on",
	},
	"thinking": {
		Model:       "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q8_K_XL",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.06,
		SpecDecode:  "MTP",
		LoadMode:    "mlock",
		LazyMode:    "off",
	},
	"writing": {
		Model:       "llmfan46/gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic-GGUF:Q4_K_M",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.03,
		RepeatPen:   1.1,
		DryBase:     2.0,
		DryMulti:    0.8,
		SpecDecode:  "none",
		LoadMode:    "mlock",
		LazyMode:    "off",
	},
	"rp": {
		Model:       "huihui-ai/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-GGUF:Q4_0",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.03,
		RepeatPen:   1.1,
		DryBase:     2.0,
		DryMulti:    0.8,
		SpecDecode:  "MTP",
		LoadMode:    "mlock",
		LazyMode:    "off",
	},
	"va": {
		Model:       "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        64,
		TopP:        0.95,
		MinP:        0.0,
		SpecDecode:  "MTP",
		LoadMode:    "mlock",
		LazyMode:    "off",
	},
}

// IsSupportedModelType reports whether a model profile exists for the given type.
func IsSupportedModelType(modelType string) bool {
	_, ok := modelConfigs[modelType]
	return ok
}

// SupportedModelTypes returns the configured model profile names in stable order.
func SupportedModelTypes() []string {
	types := make([]string, 0, len(modelConfigs))
	for modelType := range modelConfigs {
		types = append(types, modelType)
	}
	sort.Strings(types)
	return types
}

// Run starts the llama-server with the given parameters
func Run(params CLIParams) error {
	customModel := strings.TrimSpace(params.Model)
	config, ok := modelConfigs[params.Type]
	if customModel != "" {
		config = ModelConfig{Model: customModel}
		ok = true
	}
	if !ok {
		return fmt.Errorf("unknown model type: %s", params.Type)
	}

	binary, err := CheckServerInstalled()
	if err != nil {
		return err
	}

	// Check if the port is available before proceeding
	if err := CheckPortAvailable(params.Port); err != nil {
		return err
	}

	ctxSize := config.ContextSize
	if params.ContextSize != nil {
		ctxSize = *params.ContextSize
	}

	temp := config.Temperature
	if params.Temperature != nil {
		temp = *params.Temperature
	}

	template := ""
	if params.TemplatePath != nil {
		template = *params.TemplatePath
	}

	// Build arguments
	var args []string
	if customModel != "" {
		args = buildArgsForCustomModel(config.Model, params.ContextSize, params.Temperature, params.Port, template, params.DisableReasoning, params.Multimodal)
	} else {
		args = buildArgsForConfig(config, ctxSize, temp, params.Port, template, params.DisableReasoning, params.Multimodal)
	}
	printRuntimeInfo(params.Version, args)

	if params.Verbose {
		return instance.LaunchForeground(binary, args)
	}

	return instance.LaunchBackground(binary, args, config.Model, ctxSize, params.Port)
}

func printRuntimeInfo(version string, args []string) {
	if version == "" {
		version = "dev"
	}
	fmt.Printf("%sllamactl version: %s%s\n", terminal.ColorCyan, version, terminal.ColorReset)
	fmt.Printf("%sllama-server runtime flags: %s%s\n", terminal.ColorCyan, strings.Join(args, " "), terminal.ColorReset)
}

func deviceForOS(goos string) string {
	switch goos {
	case "darwin":
		return "MTL0"
	case "windows", "linux":
		return "CUDA0"
	default:
		return "VULKAN0"
	}
}

func buildArgsWithReasoning(template string, disableReasoning bool) []string {
	args := []string{
		"--batch-size", "512",
		"--ubatch-size", "512",
		"--gpu-layers", "all",
		"--flash-attn", "on",
		"--host", "0.0.0.0",
		"--cache-type-k", "q8_0",
		"--cache-type-v", "q8_0",
		"--no-warmup",
		"--parallel", "1",
		"--fit", "off",
	}

	if disableReasoning {
		args = append(args, "--reasoning", "off")
	}

	if template != "" {
		fmt.Printf("%sUsing custom chat template: %s%s\n", terminal.ColorBlue, template, terminal.ColorReset)
		args = append(args, "--chat-template-file", template)
	}

	return args
}

func buildArgsForModel(model, template string, disableReasoning bool) []string {
	args := []string{"-hf", model}
	args = append(args, buildArgsWithReasoning(template, disableReasoning)...)
	return append(args, "--device", deviceForOS(runtime.GOOS))
}

func buildArgsForCustomModel(model string, ctxSize *int, temp *float64, port int, template string, disableReasoning, multimodal bool) []string {
	args := buildArgsForModel(model, template, disableReasoning)
	args = append(args, "--load-mode", "mlock")
	if !multimodal {
		args = append(args, "--no-mmproj")
	}
	if ctxSize != nil {
		args = append(args, "--ctx-size", strconv.Itoa(*ctxSize))
	}
	if temp != nil {
		args = append(args, "--temp", formatFloat(*temp))
	}
	return append(args, "--port", strconv.Itoa(port))
}

func buildArgsForConfig(config ModelConfig, ctxSize int, temp float64, port int, template string, disableReasoning, multimodal bool) []string {
	args := buildArgsForModel(config.Model, template, disableReasoning)
	if config.LoadMode != "" {
		args = append(args, "--load-mode", config.LoadMode)
	}
	if config.LazyMode != "" {
		args = append(args, "--lazy-mode", config.LazyMode)
	}
	if !multimodal {
		args = append(args, "--no-mmproj")
	}
	switch config.SpecDecode {
	case "MTP":
		args = append(args, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2")
	case "DFlash":
		args = append(args, "--spec-type", "draft-dflash", "--spec-draft-n-max", "15")
	}
	if config.SDModel != "" {
		args = append(args, "--spec-draft-hf", config.SDModel)
	}
	args = append(args,
		"--top-k", strconv.Itoa(config.TopK),
		"--min-p", formatFloat(config.MinP),
		"--ctx-size", strconv.Itoa(ctxSize),
		"--temp", formatFloat(temp),
		"--top-p", formatFloat(config.TopP),
		"--port", strconv.Itoa(port),
	)

	args = appendOptionalFloatArg(args, "--repeat-penalty", config.RepeatPen)
	args = appendOptionalFloatArg(args, "--dry-base", config.DryBase)
	args = appendOptionalFloatArg(args, "--dry-multiplier", config.DryMulti)
	return args
}

func appendOptionalFloatArg(args []string, flag string, value float64) []string {
	if value == 0 {
		return args
	}
	return append(args, flag, formatFloat(value))
}

func formatFloat(value float64) string {
	return strconv.FormatFloat(value, 'f', -1, 64)
}

// CheckServerInstalled returns the managed llama-server path and prints its version.
func CheckServerInstalled() (string, error) {
	return llamacpp.CheckServerInstalled()
}

// LlamaServerVersion returns the full output of the managed llama-server --version command.
func LlamaServerVersion() (string, error) {
	return llamacpp.LlamaServerVersion()
}

// CheckPortAvailable reports whether a port can be bound by llama-server.
func CheckPortAvailable(port int) error {
	return instance.CheckPortAvailable(port)
}

// Install clones llama.cpp and builds the managed llama-server binary.
func Install() error {
	return llamacpp.Install()
}

// Update rebuilds llama-server from master or the requested commit/build number.
func Update(commit string, buildNumber *int) error {
	return llamacpp.Update(commit, buildNumber)
}

// Stop terminates the managed background instance on port.
func Stop(port int) error {
	return instance.Stop(port)
}

type InstanceInfo = instance.InstanceInfo

// List returns managed background instances ordered by port.
func List() ([]InstanceInfo, error) {
	return instance.List()
}
