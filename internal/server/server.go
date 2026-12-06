package server

import (
	"fmt"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"llamactl/internal/llamacpp"
	"llamactl/internal/server/instance"
	"llamactl/internal/splash"
	"llamactl/internal/terminal"
)

const (
	EngineLlamaCPP = "llama.cpp"
	EngineSplash   = "splash"
)

// LlamaCPPConfig holds llama.cpp-specific options for a model preset.
type LlamaCPPConfig struct {
	DryBase    float64
	DryMulti   float64
	SpecDecode string
	SDModel    string
	LoadMode   string
	LazyMode   string
}

// SplashConfig holds splash-specific options for a model preset.
type SplashConfig struct {
	KVFormat     string
	CachedStates string
	Activations  string
	DisableANE   bool
}

// ModelConfig holds the configuration for a model type
type ModelConfig struct {
	Engine      string
	Model       string
	ContextSize int
	Temperature float64
	TopK        int
	TopP        float64
	MinP        float64
	RepeatPen   float64
	Splash      SplashConfig
	LlamaCPP    LlamaCPPConfig
}

// CLIParams holds the command-line parameters
type CLIParams struct {
	Type             string
	Engine           string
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
		Engine:      "splash",
		Model:       "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.08,
		Splash: SplashConfig{
			KVFormat:     "bf16",
			CachedStates: "exact",
			Activations:  "bf16",
			DisableANE:   true,
		},
		LlamaCPP: LlamaCPPConfig{
			SpecDecode: "MTP",
			SDModel:    "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL",
			LoadMode:   "mmap",
			LazyMode:   "on",
		},
	},
	"thinking": {
		Engine:      "splash",
		Model:       "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q8_K_XL",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.06,
		LlamaCPP: LlamaCPPConfig{
			SpecDecode: "MTP",
			LoadMode:   "mlock",
			LazyMode:   "off",
		},
	},
	"writing": {
		Engine:      "llama.cpp",
		Model:       "llmfan46/gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic-GGUF:Q4_K_M",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.03,
		RepeatPen:   1.1,
		LlamaCPP: LlamaCPPConfig{
			DryBase:    2.0,
			DryMulti:   0.8,
			SpecDecode: "none",
			LoadMode:   "mlock",
			LazyMode:   "off",
		},
	},
	"rp": {
		Engine:      "llama.cpp",
		Model:       "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:Q4_K_M",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.03,
		RepeatPen:   1.1,
		LlamaCPP: LlamaCPPConfig{
			DryBase:    2.0,
			DryMulti:   0.8,
			SpecDecode: "MTP",
			LoadMode:   "mmap",
			LazyMode:   "on",
		},
	},
	"va": {
		Engine:      "llama.cpp",
		Model:       "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        64,
		TopP:        0.95,
		MinP:        0.0,
		LlamaCPP: LlamaCPPConfig{
			SpecDecode: "MTP",
			LoadMode:   "mlock",
			LazyMode:   "off",
		},
	},
}

// IsSupportedEngine reports whether engine is a recognized inference engine name.
func IsSupportedEngine(engine string) bool {
	return engine == EngineLlamaCPP || engine == EngineSplash
}

// SupportedEngines returns the supported inference engine names in stable order.
func SupportedEngines() []string {
	return []string{EngineLlamaCPP, EngineSplash}
}

func isSplashHost(goos, goarch string) bool {
	return goos == "darwin" && goarch == "arm64"
}

func resolveEngine(configEngine, overrideEngine, goos, goarch string) (string, bool, error) {
	overrideEngine = strings.TrimSpace(overrideEngine)
	if overrideEngine != "" {
		if !IsSupportedEngine(overrideEngine) {
			return "", false, fmt.Errorf("invalid engine %q. Must be one of: %s", overrideEngine, strings.Join(SupportedEngines(), ", "))
		}
		if overrideEngine == EngineSplash && !isSplashHost(goos, goarch) {
			return "", false, fmt.Errorf("splash is only supported on Apple Silicon (darwin/arm64), not %s/%s", goos, goarch)
		}
		return overrideEngine, false, nil
	}

	engine := strings.TrimSpace(configEngine)
	if engine == "" {
		return EngineLlamaCPP, false, nil
	}
	if !IsSupportedEngine(engine) {
		return "", false, fmt.Errorf("invalid preset engine %q", engine)
	}
	if engine == EngineSplash && !isSplashHost(goos, goarch) {
		return EngineLlamaCPP, true, nil
	}
	return engine, false, nil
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

// Run starts the configured inference engine with the given parameters.
func Run(params CLIParams) error {
	customModel := strings.TrimSpace(params.Model)
	config, ok := modelConfigs[params.Type]
	if customModel != "" {
		config = ModelConfig{Engine: EngineLlamaCPP, Model: customModel}
		ok = true
	}
	if !ok {
		return fmt.Errorf("unknown model type: %s", params.Type)
	}

	engine, fellBack, err := resolveEngine(config.Engine, params.Engine, runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return err
	}
	if fellBack {
		fmt.Printf("%sPreset %q targets splash, which requires Apple Silicon; falling back to %s on %s/%s.%s\n", terminal.ColorYellow, params.Type, engine, runtime.GOOS, runtime.GOARCH, terminal.ColorReset)
	}

	var binary string
	var prefixArgs []string
	var healthPath string
	switch engine {
	case EngineSplash:
		binary, prefixArgs, err = CheckSplashInstalled()
		healthPath = "/ready"
	case EngineLlamaCPP:
		binary, err = CheckServerInstalled()
		healthPath = "/health"
	default:
		return fmt.Errorf("unsupported engine: %s", engine)
	}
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

	// Build engine arguments
	var args []string
	switch engine {
	case EngineSplash:
		if customModel != "" {
			args = buildSplashArgsForCustomModel(config.Model, params.ContextSize, params.Temperature, params.Port, template, params.DisableReasoning, params.Multimodal)
		} else {
			args = buildSplashArgsForConfig(config, ctxSize, temp, params.Port, template, params.DisableReasoning, params.Multimodal)
		}
	case EngineLlamaCPP:
		if customModel != "" {
			args = buildArgsForCustomModel(config.Model, params.ContextSize, params.Temperature, params.Port, template, params.DisableReasoning, params.Multimodal)
		} else {
			args = buildArgsForConfig(config, ctxSize, temp, params.Port, template, params.DisableReasoning, params.Multimodal)
		}
	}
	printEngineRuntimeInfo(engine, params.Version, args)

	launchArgs := append(prefixArgs, args...)
	if params.Verbose {
		return instance.LaunchForegroundForEngine(engine, binary, launchArgs)
	}

	return instance.LaunchBackgroundWithOptions(binary, launchArgs, instance.LaunchOptions{
		Engine:     engine,
		HealthPath: healthPath,
		Model:      config.Model,
		CtxSize:    ctxSize,
		Port:       params.Port,
	})
}

func printRuntimeInfo(version string, args []string) {
	printEngineRuntimeInfo(EngineLlamaCPP, version, args)
}

func printEngineRuntimeInfo(engine, version string, args []string) {
	if version == "" {
		version = "dev"
	}
	label := "llama-server"
	if engine == EngineSplash {
		label = "splash"
	}
	fmt.Printf("%sllamactl version: %s%s\n", terminal.ColorCyan, version, terminal.ColorReset)
	fmt.Printf("%s%s runtime flags: %s%s\n", terminal.ColorCyan, label, strings.Join(args, " "), terminal.ColorReset)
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
	if config.LlamaCPP.LoadMode != "" {
		args = append(args, "--load-mode", config.LlamaCPP.LoadMode)
	}
	if config.LlamaCPP.LazyMode != "" {
		args = append(args, "--lazy-mode", config.LlamaCPP.LazyMode)
	}
	if !multimodal {
		args = append(args, "--no-mmproj")
	}
	switch config.LlamaCPP.SpecDecode {
	case "MTP":
		args = append(args, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2")
	case "DFlash":
		args = append(args, "--spec-type", "draft-dflash", "--spec-draft-n-max", "15")
	}
	if config.LlamaCPP.SDModel != "" {
		args = append(args, "--spec-draft-hf", config.LlamaCPP.SDModel)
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
	args = appendOptionalFloatArg(args, "--dry-base", config.LlamaCPP.DryBase)
	args = appendOptionalFloatArg(args, "--dry-multiplier", config.LlamaCPP.DryMulti)
	return args
}

func appendOptionalFloatArg(args []string, flag string, value float64) []string {
	if value == 0 {
		return args
	}
	return append(args, flag, formatFloat(value))
}

func buildSplashBaseArgs(model string, port int, template string, disableReasoning, multimodal bool) []string {
	args := []string{
		"serve",
		"--model", model,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(port),
		"--idle-release", "off",
	}
	if !multimodal {
		args = append(args, "--language-only")
	}
	if disableReasoning {
		args = append(args, "--reasoning-effort", "none")
	}
	if template != "" {
		fmt.Printf("%sUsing custom chat template: %s%s\n", terminal.ColorBlue, template, terminal.ColorReset)
		args = append(args, "--chat-template-file", template)
	}
	return args
}

func buildSplashArgsForCustomModel(model string, ctxSize *int, temp *float64, port int, template string, disableReasoning, multimodal bool) []string {
	args := buildSplashBaseArgs(model, port, template, disableReasoning, multimodal)
	if ctxSize != nil {
		args = append(args, "--max-context", strconv.Itoa(*ctxSize))
	}
	if temp != nil {
		args = append(args, "--sampling-default", "temperature="+formatFloat(*temp))
	}
	return args
}

func buildSplashArgsForConfig(config ModelConfig, ctxSize int, temp float64, port int, template string, disableReasoning, multimodal bool) []string {
	args := buildSplashBaseArgs(config.Model, port, template, disableReasoning, multimodal)
	if ctxSize > 0 {
		args = append(args, "--max-context", strconv.Itoa(ctxSize))
	}
	args = append(args,
		"--sampling-default", "temperature="+formatFloat(temp),
		"--sampling-default", "top_k="+strconv.Itoa(config.TopK),
	)
	if config.TopP != 0 {
		args = append(args, "--sampling-default", "top_p="+formatFloat(config.TopP))
	}
	if config.MinP != 0 {
		args = append(args, "--sampling-default", "min_p="+formatFloat(config.MinP))
	}
	if config.RepeatPen != 0 {
		args = append(args, "--sampling-default", "repetition_penalty="+formatFloat(config.RepeatPen))
	}
	if config.Splash.KVFormat != "" {
		args = append(args, "--kv-format", config.Splash.KVFormat)
	}
	if config.Splash.CachedStates != "" {
		args = append(args, "--cached-states", config.Splash.CachedStates)
	}
	if config.Splash.Activations != "" {
		args = append(args, "--activations", config.Splash.Activations)
	}
	if config.Splash.DisableANE {
		args = append(args, "--disable-ane")
	}
	return args
}

func formatFloat(value float64) string {
	return strconv.FormatFloat(value, 'f', -1, 64)
}

// CheckServerInstalled returns the managed llama-server path and prints its version.
func CheckServerInstalled() (string, error) {
	return llamacpp.CheckServerInstalled()
}

// CheckSplashInstalled returns the managed Splash launcher executable and prefix args and prints its version.
func CheckSplashInstalled() (string, []string, error) {
	return splash.CheckServerInstalled()
}

// LlamaServerVersion returns the full output of the managed llama-server --version command.
func LlamaServerVersion() (string, error) {
	return llamacpp.LlamaServerVersion()
}

// SplashVersion returns the managed Splash version string.
func SplashVersion() (string, error) {
	return splash.Version()
}

// SplashSupported reports whether Splash is supported on this host.
func SplashSupported() bool {
	return splash.IsSupportedPlatform()
}

// SplashInstalled reports whether Splash is installed on this host.
func SplashInstalled() bool {
	return splash.IsInstalled()
}

// CheckPortAvailable reports whether a port can be bound by an inference server.
func CheckPortAvailable(port int) error {
	return instance.CheckPortAvailable(port)
}

// Install clones and builds the requested inference engine ("", "all", "llama.cpp", or "splash").
func Install(engine string) error {
	engine = strings.TrimSpace(engine)
	switch engine {
	case "", "all":
		if err := llamacpp.Install(); err != nil {
			return err
		}
		if splash.IsSupportedPlatform() {
			return splash.Install()
		}
		return nil
	case EngineLlamaCPP:
		return llamacpp.Install()
	case EngineSplash:
		return splash.Install()
	default:
		return fmt.Errorf("invalid engine %q. Must be one of: %s, all", engine, strings.Join(SupportedEngines(), ", "))
	}
}

// Update rebuilds the requested inference engine from its default branch or selected revision.
func Update(engine, commit string, buildNumber *int) error {
	engine = strings.TrimSpace(engine)
	commit = strings.TrimSpace(commit)

	switch engine {
	case "":
		if commit != "" || buildNumber != nil {
			return llamacpp.Update(commit, buildNumber)
		}
		llamaInstalled := llamacpp.IsInstalled()
		splashInstalled := splash.IsInstalled()
		if !llamaInstalled && !splashInstalled {
			return llamacpp.Update("", nil)
		}
		if llamaInstalled {
			if err := llamacpp.Update("", nil); err != nil {
				return err
			}
		}
		if splashInstalled {
			if err := splash.Update(""); err != nil {
				return err
			}
		}
		return nil
	case "all":
		if commit != "" || buildNumber != nil {
			return fmt.Errorf("--commit and --build require --engine %s or --engine %s", EngineLlamaCPP, EngineSplash)
		}
		if err := llamacpp.Update("", nil); err != nil {
			return err
		}
		if splash.IsInstalled() {
			return splash.Update("")
		}
		return nil
	case EngineLlamaCPP:
		return llamacpp.Update(commit, buildNumber)
	case EngineSplash:
		if buildNumber != nil {
			return fmt.Errorf("--build is only supported when updating %s", EngineLlamaCPP)
		}
		return splash.Update(commit)
	default:
		return fmt.Errorf("invalid engine %q. Must be one of: %s, all", engine, strings.Join(SupportedEngines(), ", "))
	}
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
