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
	Lora             string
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

// SupportedLlamaBackends returns the supported llama.cpp backend selectors in stable order.
func SupportedLlamaBackends() []string {
	return llamacpp.SupportedBackends()
}

// IsSupportedLlamaBackend reports whether name is a recognized llama.cpp backend selector.
func IsSupportedLlamaBackend(name string) bool {
	return llamacpp.IsSupportedBackend(name)
}

func isSplashHost(goos, goarch string) bool {
	return goos == "darwin" && goarch == "arm64"
}

func resolveEngine(preferSplash bool, overrideEngine, goos, goarch string) (string, error) {
	overrideEngine = strings.TrimSpace(overrideEngine)
	if overrideEngine != "" {
		if !IsSupportedEngine(overrideEngine) {
			return "", fmt.Errorf("invalid engine %q. Must be one of: %s", overrideEngine, strings.Join(SupportedEngines(), ", "))
		}
		if overrideEngine == EngineSplash && !isSplashHost(goos, goarch) {
			return "", fmt.Errorf("splash is only supported on Apple Silicon (darwin/arm64), not %s/%s", goos, goarch)
		}
		return overrideEngine, nil
	}

	if preferSplash && isSplashHost(goos, goarch) {
		return EngineSplash, nil
	}
	return EngineLlamaCPP, nil
}

// Run starts the configured inference engine with the given parameters.
func Run(params CLIParams) error {
	_, err := run(params)
	return err
}

func run(params CLIParams) (LaunchResult, error) {
	customModel := strings.TrimSpace(params.Model)
	config, ok := modelConfigs[params.Type]
	if customModel != "" {
		config = ModelConfig{Model: customModel}
		ok = true
	}
	if !ok {
		return LaunchResult{}, fmt.Errorf("unknown model type: %s", params.Type)
	}

	selectedEngine, err := resolveEngine(config.Splash != nil, params.Engine, runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return LaunchResult{}, err
	}

	lora := strings.TrimSpace(params.Lora)
	if err := validateLoraForEngine(selectedEngine, lora); err != nil {
		return LaunchResult{}, err
	}

	var binary string
	var prefixArgs []string
	switch selectedEngine {
	case EngineSplash:
		binary, prefixArgs, err = CheckSplashInstalled()
	case EngineLlamaCPP:
		binary, err = CheckServerInstalled()
	default:
		return LaunchResult{}, fmt.Errorf("unsupported engine: %s", selectedEngine)
	}
	healthPath := instance.HealthPathForEngine(selectedEngine)
	if err != nil {
		return LaunchResult{}, err
	}

	// Check managed instance state and port availability under the state lock before launching.
	if err := instance.CheckPortReadyForLaunch(params.Port); err != nil {
		return LaunchResult{}, err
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
			args = buildSplashArgsForCustomModel(config.Model, params.ContextSize, params.Temperature, params.Port, template, lora, params.DisableReasoning, params.Multimodal)
		} else {
			args = buildSplashArgsForConfig(config, ctxSize, temp, params.Port, template, lora, params.DisableReasoning, params.Multimodal)
		}
	case EngineLlamaCPP:
		backend := llamacpp.InstalledBackend()
		if customModel != "" {
			args = buildArgsForCustomModel(config.Model, params.ContextSize, params.Temperature, params.Port, template, lora, params.DisableReasoning, params.Multimodal, backend)
		} else {
			args = buildArgsForConfig(config, ctxSize, temp, params.Port, template, lora, params.DisableReasoning, params.Multimodal, backend)
		}
	}
	printEngineRuntimeInfo(selectedEngine, params.Version, args)

	launchArgs := append(prefixArgs, args...)
	if params.Verbose {
		return LaunchResult{}, instance.LaunchForegroundForEngine(selectedEngine, binary, launchArgs)
	}

	return instance.LaunchBackground(binary, launchArgs, instance.LaunchOptions{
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
func Install(engine, backend string) error {
	engine = strings.TrimSpace(engine)
	backend = strings.TrimSpace(backend)
	if backend != "" {
		if !llamacpp.IsSupportedBackend(backend) {
			return fmt.Errorf("invalid backend %q. Must be one of: %s", backend, strings.Join(llamacpp.SupportedBackends(), ", "))
		}
		if engine == EngineSplash {
			return fmt.Errorf("--backend is only supported with %s", EngineLlamaCPP)
		}
	}
	switch engine {
	case "", "all":
		if err := llamacpp.Install(backend); err != nil {
			return err
		}
		if splash.IsSupportedPlatform() {
			return splash.Install()
		}
		return nil
	case EngineLlamaCPP:
		return llamacpp.Install(backend)
	case EngineSplash:
		return splash.Install()
	default:
		return fmt.Errorf("invalid engine %q. Must be one of: %s, all", engine, strings.Join(SupportedEngines(), ", "))
	}
}

type updateDeps struct {
	llamaInstalled  func() bool
	updateLlama     func(backend, commit string, buildNumber *int) error
	splashInstalled func() bool
	updateSplash    func(commit string) error
}

// Update rebuilds the requested inference engine from its default branch or selected revision.
func Update(engine, backend, commit string, buildNumber *int) error {
	return updateWithDeps(engine, backend, commit, buildNumber, updateDeps{
		llamaInstalled:  llamacpp.IsInstalled,
		updateLlama:     llamacpp.Update,
		splashInstalled: splash.IsInstalled,
		updateSplash:    splash.Update,
	})
}

func updateWithDeps(engine, backend, commit string, buildNumber *int, deps updateDeps) error {
	engine = strings.TrimSpace(engine)
	backend = strings.TrimSpace(backend)
	commit = strings.TrimSpace(commit)
	if backend != "" {
		if !llamacpp.IsSupportedBackend(backend) {
			return fmt.Errorf("invalid backend %q. Must be one of: %s", backend, strings.Join(llamacpp.SupportedBackends(), ", "))
		}
		if engine == EngineSplash {
			return fmt.Errorf("--backend is only supported with %s", EngineLlamaCPP)
		}
	}

	switch engine {
	case "":
		if backend != "" || commit != "" || buildNumber != nil {
			return deps.updateLlama(backend, commit, buildNumber)
		}
		llamaInstalled := deps.llamaInstalled()
		splashInstalled := deps.splashInstalled()
		if !llamaInstalled && !splashInstalled {
			return deps.updateLlama("", "", nil)
		}
		if llamaInstalled {
			if err := deps.updateLlama("", "", nil); err != nil {
				return err
			}
		}
		if splashInstalled {
			if err := deps.updateSplash(""); err != nil {
				return err
			}
		}
		return nil
	case "all":
		if commit != "" || buildNumber != nil {
			return fmt.Errorf("--commit and --build require --engine %s or --engine %s", EngineLlamaCPP, EngineSplash)
		}
		llamaInstalled := deps.llamaInstalled()
		splashInstalled := deps.splashInstalled()
		if !llamaInstalled && !splashInstalled {
			return deps.updateLlama(backend, "", nil)
		}
		if llamaInstalled || backend != "" {
			if err := deps.updateLlama(backend, "", nil); err != nil {
				return err
			}
		}
		if splashInstalled {
			return deps.updateSplash("")
		}
		return nil
	case EngineLlamaCPP:
		return deps.updateLlama(backend, commit, buildNumber)
	case EngineSplash:
		if buildNumber != nil {
			return fmt.Errorf("--build is only supported when updating %s", EngineLlamaCPP)
		}
		return deps.updateSplash(commit)
	default:
		return fmt.Errorf("invalid engine %q. Must be one of: %s, all", engine, strings.Join(SupportedEngines(), ", "))
	}
}

// Stop terminates the managed background instance on port.
func Stop(port int) error {
	return instance.Stop(port)
}

// StopIfOwned terminates the managed background instance on port only if its launch token matches token.
func StopIfOwned(port int, token string) (bool, error) {
	return instance.StopIfOwned(port, token)
}

// WaitUntilReady blocks until the managed background instance on port reports ready, exits, is stopped/replaced, or is interrupted.
func WaitUntilReady(port int, token string) error {
	return instance.WaitUntilReady(port, token)
}

type LaunchResult = instance.LaunchResult
type InstanceInfo = instance.InstanceInfo

// List returns managed background instances ordered by port.
func List() ([]InstanceInfo, error) {
	return instance.List()
}
