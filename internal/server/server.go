package server

import (
	"fmt"
	"runtime"
	"strconv"
	"strings"

	"llamactl/internal/engine"
	"llamactl/internal/llamacpp"
	"llamactl/internal/server/instance"
	"llamactl/internal/splash"
	"llamactl/internal/terminal"
)

const (
	EngineLlamaCPP = engine.LlamaCPP
	EngineSplash   = engine.Splash
)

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

// IsSupportedEngine reports whether e is a recognized inference engine name.
func IsSupportedEngine(e string) bool {
	return engine.IsSupported(e)
}

// SupportedEngines returns the supported inference engine names in stable order.
func SupportedEngines() []string {
	return engine.Supported()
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

	resolved := strings.TrimSpace(configEngine)
	if resolved == "" {
		return EngineLlamaCPP, false, nil
	}
	if !IsSupportedEngine(resolved) {
		return "", false, fmt.Errorf("invalid preset engine %q", resolved)
	}
	if resolved == EngineSplash && !isSplashHost(goos, goarch) {
		return EngineLlamaCPP, true, nil
	}
	return resolved, false, nil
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

	selectedEngine, fellBack, err := resolveEngine(config.Engine, params.Engine, runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return err
	}
	if fellBack {
		fmt.Printf("%sPreset %q targets splash, which requires Apple Silicon; falling back to %s on %s/%s.%s\n", terminal.ColorYellow, params.Type, selectedEngine, runtime.GOOS, runtime.GOARCH, terminal.ColorReset)
	}

	var binary string
	var prefixArgs []string
	var healthPath string
	switch selectedEngine {
	case EngineSplash:
		binary, prefixArgs, err = CheckSplashInstalled()
		healthPath = "/ready"
	case EngineLlamaCPP:
		binary, err = CheckServerInstalled()
		healthPath = "/health"
	default:
		return fmt.Errorf("unsupported engine: %s", selectedEngine)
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
	switch selectedEngine {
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
	printEngineRuntimeInfo(selectedEngine, params.Version, args)

	launchArgs := append(prefixArgs, args...)
	if params.Verbose {
		return instance.LaunchForegroundForEngine(selectedEngine, binary, launchArgs)
	}

	return instance.LaunchBackgroundWithOptions(binary, launchArgs, instance.LaunchOptions{
		Engine:     selectedEngine,
		HealthPath: healthPath,
		Model:      config.Model,
		CtxSize:    ctxSize,
		Port:       params.Port,
	})
}

func printEngineRuntimeInfo(selectedEngine, version string, args []string) {
	if version == "" {
		version = "dev"
	}
	label := "llama-server"
	if selectedEngine == EngineSplash {
		label = "splash"
	}
	fmt.Printf("%sllamactl version: %s%s\n", terminal.ColorCyan, version, terminal.ColorReset)
	fmt.Printf("%s%s runtime flags: %s%s\n", terminal.ColorCyan, label, strings.Join(args, " "), terminal.ColorReset)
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
