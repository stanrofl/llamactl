package server

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// ANSI color codes, cleared when NO_COLOR is set or stdout is not a terminal
var (
	ColorReset  = "\033[0m"
	ColorRed    = "\033[31m"
	ColorCyan   = "\033[36m"
	ColorYellow = "\033[33m"
	ColorGreen  = "\033[32m"
	ColorBlue   = "\033[34m"
	ColorGray   = "\033[90m"
)

func init() {
	if os.Getenv("NO_COLOR") == "" && isTerminal(os.Stdout) {
		return
	}
	for _, color := range []*string{&ColorReset, &ColorRed, &ColorCyan, &ColorYellow, &ColorGreen, &ColorBlue, &ColorGray} {
		*color = ""
	}
}

func isTerminal(file *os.File) bool {
	info, err := file.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

// pidFileName is the name of the file used to store the llama-server PID
const pidFileName = "llama-server.pid"

// logFileName is the name of the file that receives background llama-server output
const logFileName = "llama-server.log"

const llamaCppRepositoryURL = "https://github.com/ggerganov/llama.cpp.git"
const llamaCppBranch = "master"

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

type llamaPaths struct {
	workspaceDir string
	repoDir      string
	buildDir     string
	binDir       string
	serverBinary string
}

func llamaPathsForHome(home, goos string) llamaPaths {
	workspaceDir := filepath.Join(home, "workspace")
	repoDir := filepath.Join(workspaceDir, "llama.cpp")
	buildDir := filepath.Join(repoDir, "build")
	binDir := filepath.Join(buildDir, "bin")
	serverName := "llama-server"
	if goos == "windows" {
		serverName += ".exe"
	}
	return llamaPaths{
		workspaceDir: workspaceDir,
		repoDir:      repoDir,
		buildDir:     buildDir,
		binDir:       binDir,
		serverBinary: filepath.Join(binDir, serverName),
	}
}

func currentLlamaPaths() (llamaPaths, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return llamaPaths{}, fmt.Errorf("find home directory: %w", err)
	}
	if home == "" {
		return llamaPaths{}, errors.New("home directory is not set")
	}
	return llamaPathsForHome(home, runtime.GOOS), nil
}

func validateLlamaCheckout(repoDir string) error {
	info, err := os.Stat(repoDir)
	if err != nil {
		return fmt.Errorf("llama.cpp checkout not found at %s: %w", repoDir, err)
	}
	if !info.IsDir() {
		return fmt.Errorf("llama.cpp checkout path is not a directory: %s", repoDir)
	}
	if _, err := os.Stat(filepath.Join(repoDir, ".git")); err != nil {
		return fmt.Errorf("path is not a git checkout: %s", repoDir)
	}
	return nil
}

func validateServerBinary(path string) error {
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("not a regular file: %s", path)
	}
	return nil
}

// CheckServerInstalled returns the managed llama-server path and prints its version.
func CheckServerInstalled() (string, error) {
	paths, err := currentLlamaPaths()
	if err != nil {
		return "", err
	}
	if err := validateServerBinary(paths.serverBinary); err != nil {
		return "", fmt.Errorf("llama-server is not installed at %s; run 'llamactl install': %w", paths.serverBinary, err)
	}

	cmd := exec.Command(paths.serverBinary, "--version")
	output, err := cmd.CombinedOutput()
	if err != nil {
		fmt.Printf("%sWarning: could not retrieve llama-server version: %v%s\n", ColorYellow, err, ColorReset)
		return paths.serverBinary, nil
	}

	version := strings.TrimSpace(string(output))
	// llama-server --version outputs "version: XXX (YYY)\nbuilt with ..." — take only the first line
	lines := strings.SplitN(version, "\n", 2)
	version = strings.TrimPrefix(lines[0], "version: ")
	fmt.Printf("%sllama-server version: %s%s\n", ColorCyan, version, ColorReset)
	return paths.serverBinary, nil
}

// CheckPortAvailable verifies that the specified port is not already in use.
// It tries multiple approaches to detect an active listener:
// 1. net.Dial with explicit IPv4 to detect an active connection
// 2. net.Listen to detect if the port is already bound
func CheckPortAvailable(port int) error {
	if port < 1 || port > 65535 {
		return fmt.Errorf("port %d must be between 1 and 65535", port)
	}

	addr := fmt.Sprintf("127.0.0.1:%d", port)

	// Try connecting with explicit IPv4 — if something is actively listening, the dial will succeed
	dialer := net.Dialer{Timeout: time.Second}
	if conn, err := dialer.Dial("tcp4", addr); err == nil {
		conn.Close()
		return fmt.Errorf("port %d is already in use", port)
	}

	// Any dial failure means nothing accepted the connection, so check by binding
	listener, err := net.Listen("tcp4", fmt.Sprintf("0.0.0.0:%d", port))
	if err != nil {
		if errors.Is(err, syscall.EADDRINUSE) {
			return fmt.Errorf("port %d is already in use: %w", port, err)
		}
		return fmt.Errorf("could not check port %d: %w", port, err)
	}
	listener.Close()
	return nil
}

// modelConfigs maps model type to configuration
var modelConfigs = map[string]ModelConfig{
	"general": {
		Model:       "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
		ContextSize: 262144,
		Temperature: 0.7,
		TopK:        64,
		TopP:        0.95,
		MinP:        0.0,
		SpecDecode:  "MTP",
	},
	"agentic": {
		Model:       "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS",
		ContextSize: 262144,
		Temperature: 0.3,
		TopK:        20,
		TopP:        0.95,
		MinP:        0.0,
		SpecDecode:  "MTP",
	},
	"thinking": {
		Model:       "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-IQ4_XS",
		ContextSize: 262144,
		Temperature: 0.5,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.08,
		RepeatPen:   1.1,
		DryBase:     2.0,
		DryMulti:    0.8,
		SpecDecode:  "MTP",
	},
	"creative": {
		Model:       "llmfan46/gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic-GGUF:Q4_K_M",
		ContextSize: 262144,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.08,
		RepeatPen:   1.1,
		DryBase:     2.0,
		DryMulti:    0.8,
		SpecDecode:  "none",
	},
	"rp": {
		Model:       "huihui-ai/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-GGUF:Q4_0",
		ContextSize: 262144,
		Temperature: 0.5,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.08,
		RepeatPen:   1.1,
		DryBase:     2.0,
		DryMulti:    0.8,
		SpecDecode:  "MTP",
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
		return launchForeground(binary, args)
	}

	return launchBackground(binary, args, config.Model, ctxSize, params.Port)
}

func printRuntimeInfo(version string, args []string) {
	if version == "" {
		version = "dev"
	}
	fmt.Printf("%sllamactl version: %s%s\n", ColorCyan, version, ColorReset)
	fmt.Printf("%sllama-server runtime flags: %s%s\n", ColorCyan, strings.Join(args, " "), ColorReset)
}

type sourceBuildPlan struct {
	configureArgs []string
	buildArgs     []string
}

func sourceBuildPlanForOS(goos string, paths llamaPaths) (sourceBuildPlan, error) {
	backendFlag := ""
	switch goos {
	case "darwin":
		backendFlag = "-DGGML_METAL=ON"
	case "windows", "linux":
		backendFlag = "-DGGML_CUDA=ON"
	default:
		return sourceBuildPlan{}, fmt.Errorf("building llama.cpp is not supported on %s", goos)
	}
	return sourceBuildPlan{
		configureArgs: []string{
			"-S", paths.repoDir,
			"-B", paths.buildDir,
			"-DCMAKE_BUILD_TYPE=Release",
			"-DLLAMA_BUILD_SERVER=ON",
			"-DLLAMA_OPENSSL=ON",
			"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=" + paths.binDir,
			"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=" + paths.binDir,
			backendFlag,
		},
		buildArgs: []string{
			"--build", paths.buildDir,
			"--config", "Release",
			"--target", "llama-server",
			"--parallel",
		},
	}, nil
}

type commandRunner func(name string, args ...string) error

const opensslCheckCMakeLists = `cmake_minimum_required(VERSION 3.14)
project(llamactl_openssl_check NONE)
find_package(OpenSSL 3.0 QUIET COMPONENTS SSL)
if(NOT OpenSSL_FOUND)
    message(FATAL_ERROR "OpenSSL 3.0+ development files not found")
endif()
`

func checkOpenSSLDevelopmentFiles(runner commandRunner) error {
	dir, err := os.MkdirTemp("", "llamactl-openssl-check-")
	if err != nil {
		return fmt.Errorf("prepare OpenSSL check: %w", err)
	}
	defer os.RemoveAll(dir)

	projectPath := filepath.Join(dir, "CMakeLists.txt")
	if err := os.WriteFile(projectPath, []byte(opensslCheckCMakeLists), 0600); err != nil {
		return fmt.Errorf("write OpenSSL check project: %w", err)
	}

	if err := runCommand(runner, "cmake", "-S", dir, "-B", filepath.Join(dir, "build")); err != nil {
		return fmt.Errorf("OpenSSL 3.0 or newer development files are required for llama.cpp HTTPS support; install them or make them discoverable to CMake: %w", err)
	}
	return nil
}

func executeCommand(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func runCommand(runner commandRunner, name string, args ...string) error {
	commandLine := strings.Join(append([]string{name}, args...), " ")
	fmt.Printf("%s> %s%s\n", ColorGray, commandLine, ColorReset)
	if err := runner(name, args...); err != nil {
		return fmt.Errorf("command %q failed: %w", commandLine, err)
	}
	return nil
}

func buildLlamaServer(paths llamaPaths, goos string, runner commandRunner) error {
	plan, err := sourceBuildPlanForOS(goos, paths)
	if err != nil {
		return err
	}
	fmt.Printf("%sConfiguring llama.cpp for %s...%s\n", ColorBlue, goos, ColorReset)
	if err := runCommand(runner, "cmake", plan.configureArgs...); err != nil {
		return fmt.Errorf("configure llama.cpp: %w", err)
	}
	if err := runCommand(runner, "cmake", plan.buildArgs...); err != nil {
		return fmt.Errorf("build llama-server: %w", err)
	}
	if err := validateServerBinary(paths.serverBinary); err != nil {
		return fmt.Errorf("llama-server build completed but binary was not found at %s: %w", paths.serverBinary, err)
	}
	return nil
}

// Install clones llama.cpp into the managed workspace and builds llama-server.
func Install() error {
	paths, err := currentLlamaPaths()
	if err != nil {
		return err
	}
	return installLlamaCPP(paths, runtime.GOOS, executeCommand)
}

func installLlamaCPP(paths llamaPaths, goos string, runner commandRunner) error {
	if _, err := sourceBuildPlanForOS(goos, paths); err != nil {
		return err
	}
	if err := checkOpenSSLDevelopmentFiles(runner); err != nil {
		return err
	}
	if err := os.MkdirAll(paths.workspaceDir, 0755); err != nil {
		return fmt.Errorf("create workspace directory %s: %w", paths.workspaceDir, err)
	}

	if _, err := os.Stat(paths.repoDir); errors.Is(err, os.ErrNotExist) {
		fmt.Printf("%sCloning llama.cpp into %s...%s\n", ColorBlue, paths.repoDir, ColorReset)
		if err := runCommand(runner, "git", "clone", "--branch", llamaCppBranch, "--single-branch", llamaCppRepositoryURL, paths.repoDir); err != nil {
			return fmt.Errorf("clone llama.cpp: %w", err)
		}
	} else if err != nil {
		return fmt.Errorf("inspect llama.cpp checkout %s: %w", paths.repoDir, err)
	}
	if err := validateLlamaCheckout(paths.repoDir); err != nil {
		return err
	}
	if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", llamaCppBranch); err != nil {
		return fmt.Errorf("switch llama.cpp to %s: %w", llamaCppBranch, err)
	}
	if err := buildLlamaServer(paths, goos, runner); err != nil {
		return err
	}
	fmt.Printf("%sllama.cpp installed successfully.%s\n", ColorGreen, ColorReset)
	return nil
}

// Update fast-forwards the managed master branch and rebuilds llama-server.
func Update() error {
	paths, err := currentLlamaPaths()
	if err != nil {
		return err
	}
	return updateLlamaCPP(paths, runtime.GOOS, executeCommand)
}

func updateLlamaCPP(paths llamaPaths, goos string, runner commandRunner) error {
	if _, err := sourceBuildPlanForOS(goos, paths); err != nil {
		return err
	}
	if err := validateLlamaCheckout(paths.repoDir); err != nil {
		return fmt.Errorf("llama.cpp is not installed; run 'llamactl install': %w", err)
	}
	if err := validateServerBinary(paths.serverBinary); err != nil {
		return fmt.Errorf("llama-server is not installed at %s; run 'llamactl install': %w", paths.serverBinary, err)
	}
	if err := checkOpenSSLDevelopmentFiles(runner); err != nil {
		return err
	}

	fmt.Printf("%sUpdating llama.cpp on %s...%s\n", ColorBlue, llamaCppBranch, ColorReset)
	if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", llamaCppBranch); err != nil {
		return fmt.Errorf("switch llama.cpp to %s: %w", llamaCppBranch, err)
	}
	if err := runCommand(runner, "git", "-C", paths.repoDir, "pull", "--ff-only", "origin", llamaCppBranch); err != nil {
		return fmt.Errorf("pull llama.cpp %s: %w", llamaCppBranch, err)
	}
	if err := buildLlamaServer(paths, goos, runner); err != nil {
		return err
	}
	fmt.Printf("%sllama.cpp update complete.%s\n", ColorGreen, ColorReset)
	return nil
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
		"--load-mode", "mlock",
		"--batch-size", "512",
		"--ubatch-size", "512",
		"--device", deviceForOS(runtime.GOOS),
		"--gpu-layers", "all",
		"--flash-attn", "on",
		"--host", "0.0.0.0",
		"--cache-type-k", "q8_0",
		"--cache-type-v", "q8_0",
		"--no-warmup",
		"--parallel", "1",
	}

	if disableReasoning {
		args = append(args, "--reasoning", "off")
	}

	if template != "" {
		fmt.Printf("%sUsing custom chat template: %s%s\n", ColorBlue, template, ColorReset)
		args = append(args, "--chat-template-file", template)
	}

	return args
}

func buildArgsForModel(model, template string, disableReasoning bool) []string {
	args := []string{"-hf", model}
	return append(args, buildArgsWithReasoning(template, disableReasoning)...)
}

func buildArgsForCustomModel(model string, ctxSize *int, temp *float64, port int, template string, disableReasoning, multimodal bool) []string {
	args := buildArgsForModel(model, template, disableReasoning)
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
	if !multimodal {
		args = append(args, "--no-mmproj")
	}
	switch config.SpecDecode {
	case "MTP":
		args = append(args, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2")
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

const (
	// readyTimeout bounds how long a background launch waits for the model to load.
	readyTimeout = 5 * time.Minute
	// stopGracePeriod is how long Stop waits after SIGTERM before sending SIGKILL.
	stopGracePeriod = 10 * time.Second
)

func clientURL(port int) string {
	return fmt.Sprintf("http://localhost:%d", port)
}

// launchBackground starts llama-server detached from llamactl and waits until it is ready or has failed.
func launchBackground(binary string, args []string, model string, ctxSize, port int) error {
	dir, err := stateDir()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("could not create state directory: %w", err)
	}

	pidPath := filepath.Join(dir, pidFileName)
	if err := reservePIDFile(pidPath); err != nil {
		return err
	}

	logPath := filepath.Join(dir, logFileName)
	logFile, err := os.Create(logPath)
	if err != nil {
		_ = removePIDFile(pidPath)
		return fmt.Errorf("could not create log file: %w", err)
	}
	defer logFile.Close()

	fmt.Printf("%sLaunching llama-server (background)...%s\n", ColorGray, ColorReset)

	cmd := exec.Command(binary, args...)
	configureBackgroundCommand(cmd, logFile)
	if err := cmd.Start(); err != nil {
		_ = removePIDFile(pidPath)
		return fmt.Errorf("failed to launch llama-server in background: %w", err)
	}

	// Waiting on the child (rather than Release) lets startup detect that it exited.
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()

	if err := writePIDFile(pidPath, cmd.Process.Pid, port); err != nil {
		_ = cmd.Process.Kill()
		_ = removePIDFile(pidPath)
		return err
	}
	fmt.Printf("%sllama-server started (PID: %d), waiting for it to become ready...%s\n", ColorGray, cmd.Process.Pid, ColorReset)

	ready, err := waitUntilReady(clientURL(port), exited, readyTimeout)
	if err != nil {
		_ = removePIDFile(pidPath)
		return fmt.Errorf("%w\nLast log lines (%s):\n%s", err, logPath, tailFile(logPath, 20))
	}
	if ready {
		fmt.Printf("%sllama-server is ready.%s\n", ColorGreen, ColorReset)
	} else {
		fmt.Printf("%sllama-server is still loading after %s; progress is in %s%s\n", ColorYellow, readyTimeout, logPath, ColorReset)
	}

	// Print summary info
	fmt.Printf("\n%s  Model:       %s%s\n", ColorCyan, model, ColorReset)
	if ctxSize > 0 {
		fmt.Printf("%s  ContextSize: %d%s\n", ColorCyan, ctxSize, ColorReset)
	} else {
		fmt.Printf("%s  ContextSize: llama-server default%s\n", ColorCyan, ColorReset)
	}
	fmt.Printf("%s  Port:        %d%s\n", ColorCyan, port, ColorReset)
	fmt.Printf("%s  Client:      %s%s\n", ColorCyan, clientURL(port), ColorReset)
	fmt.Printf("%s  Log:         %s%s\n", ColorCyan, logPath, ColorReset)

	return nil
}

// waitUntilReady polls the health endpoint until it returns OK, the process exits, or the timeout passes.
func waitUntilReady(baseURL string, exited <-chan error, timeout time.Duration) (bool, error) {
	client := &http.Client{Timeout: 2 * time.Second}
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()

	for {
		select {
		case err := <-exited:
			if err == nil {
				err = errors.New("exit status 0")
			}
			return false, fmt.Errorf("llama-server exited during startup: %w", err)
		case <-ticker.C:
			if isHealthy(client, baseURL) {
				return true, nil
			}
			if time.Now().After(deadline) {
				return false, nil
			}
		}
	}
}

func isHealthy(client *http.Client, baseURL string) bool {
	resp, err := client.Get(baseURL + "/health")
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// tailFile returns the last lines of a file, or a placeholder if it cannot be read.
func tailFile(path string, lines int) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return "(log unavailable)"
	}
	all := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if len(all) > lines {
		all = all[len(all)-lines:]
	}
	return strings.Join(all, "\n")
}

// launchForeground launches llama-server in the foreground (blocking)
func launchForeground(binary string, args []string) error {
	fmt.Printf("%sLaunching llama-server (foreground)...%s\n", ColorGray, ColorReset)

	cmd := exec.Command(binary, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Run(); err != nil {
		exitErr, ok := err.(*exec.ExitError)
		if !ok {
			return fmt.Errorf("failed to start llama-server: %w", err)
		}
		if code := exitErr.ExitCode(); code >= 0 {
			return fmt.Errorf("llama-server exited with code %d", code)
		}
		return errors.New("llama-server was terminated by a signal")
	}

	return nil
}

// isLlamaServerProcess reports whether pid currently belongs to a llama-server process.
func isLlamaServerProcess(pid int) bool {
	if runtime.GOOS == "windows" {
		cmd := exec.Command("tasklist", "/FI", "PID eq "+strconv.Itoa(pid), "/FO", "CSV", "/NH")
		output, err := cmd.Output()
		if err != nil {
			return false
		}
		fields := strings.SplitN(strings.TrimSpace(string(output)), ",", 2)
		if len(fields) == 0 {
			return false
		}
		imageName := strings.Trim(strings.TrimSpace(fields[0]), "\"")
		return isLlamaServerProcessName(imageName)
	}

	// ps is available on Unix systems that do not expose Linux's /proc filesystem.
	processInfo := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "comm=")
	output, err := processInfo.Output()
	if err == nil {
		processName := strings.TrimSpace(strings.SplitN(string(output), "\n", 2)[0])
		return isLlamaServerProcessName(processName)
	}

	// Fall back to /proc when ps is unavailable.
	executable, err := os.Readlink(filepath.Join("/proc", strconv.Itoa(pid), "exe"))
	if err != nil {
		return false
	}
	return isLlamaServerProcessName(filepath.Base(executable))
}

func isLlamaServerProcessName(name string) bool {
	name = filepath.Base(strings.TrimSpace(name))
	return strings.EqualFold(name, "llama-server.exe") || strings.EqualFold(name, "llama-server")
}

// stateDir returns the directory holding the PID and log files.
func stateDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("could not locate home directory: %w", err)
	}
	return filepath.Join(home, ".llamactl"), nil
}

// reservePIDFile claims the PID file exclusively so two launches cannot both start a server.
func reservePIDFile(path string) error {
	for attempt := 0; attempt < 3; attempt++ {
		file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err == nil {
			return file.Close()
		}
		if !errors.Is(err, os.ErrExist) {
			return fmt.Errorf("could not create PID file: %w", err)
		}

		data, err := os.ReadFile(path)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return fmt.Errorf("could not inspect existing PID file: %w", err)
		}
		if pid, _, parseErr := parsePIDFile(data); parseErr == nil && isLlamaServerProcess(pid) {
			return fmt.Errorf("another llamactl-managed llama-server is already running (PID %d)", pid)
		}
		if err := removePIDFile(path); err != nil {
			return fmt.Errorf("could not remove stale PID file: %w", err)
		}
	}
	return fmt.Errorf("could not claim PID file %s", path)
}

// writePIDFile records the PID and port of a launched server.
func writePIDFile(path string, pid, port int) error {
	content := fmt.Sprintf("%d\n%d", pid, port)
	if err := os.WriteFile(path, []byte(content), 0600); err != nil {
		return fmt.Errorf("could not save PID file: %w", err)
	}
	return nil
}

func parsePIDFile(data []byte) (int, int, error) {
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 2 {
		return 0, 0, fmt.Errorf("invalid PID file format")
	}

	pid, err := strconv.Atoi(strings.TrimSpace(lines[0]))
	if err != nil {
		return 0, 0, fmt.Errorf("invalid PID in file: %w", err)
	}
	if pid < 1 {
		return 0, 0, fmt.Errorf("invalid PID in file: must be greater than zero")
	}

	port, err := strconv.Atoi(strings.TrimSpace(lines[1]))
	if err != nil {
		return 0, 0, fmt.Errorf("invalid port in PID file: %w", err)
	}
	if port < 1 || port > 65535 {
		return 0, 0, fmt.Errorf("invalid port in PID file: must be between 1 and 65535")
	}
	return pid, port, nil
}

func removePIDFile(filePath string) error {
	err := os.Remove(filePath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

// Stop terminates the running llama-server background instance
func Stop() error {
	dir, err := stateDir()
	if err != nil {
		return err
	}
	filePath := filepath.Join(dir, pidFileName)

	data, err := os.ReadFile(filePath)
	if err != nil {
		return fmt.Errorf("no running instance found (PID file not found): %w", err)
	}

	pid, port, err := parsePIDFile(data)
	if err != nil {
		return err
	}

	// Check if the process is still running
	if !isLlamaServerProcess(pid) {
		fmt.Printf("%sNo running instance found (PID %d is not active).%s\n", ColorYellow, pid, ColorReset)
		if err := removePIDFile(filePath); err != nil {
			return fmt.Errorf("could not remove stale PID file: %w", err)
		}
		return fmt.Errorf("no llamactl-managed llama-server found for PID %d", pid)
	}

	// Process is running — terminate it
	fmt.Printf("%sTerminating llama-server (PID: %d, Port: %d)...%s\n", ColorYellow, pid, port, ColorReset)

	if runtime.GOOS == "windows" {
		// taskkill cannot signal a console process gracefully, so termination is always forced
		killCmd := exec.Command("taskkill", "/F", "/T", "/PID", strconv.Itoa(pid))
		if err := killCmd.Run(); err != nil {
			return fmt.Errorf("failed to terminate process %d: %w", pid, err)
		}
	} else {
		process, err := os.FindProcess(pid)
		if err != nil {
			return fmt.Errorf("could not find process %d: %w", pid, err)
		}
		if err := process.Signal(syscall.SIGTERM); err != nil {
			return fmt.Errorf("failed to send SIGTERM to process %d: %w", pid, err)
		}
		if !waitForExit(pid, stopGracePeriod) {
			fmt.Printf("%sllama-server did not exit within %s, sending SIGKILL.%s\n", ColorYellow, stopGracePeriod, ColorReset)
			if err := process.Signal(syscall.SIGKILL); err != nil && isLlamaServerProcess(pid) {
				return fmt.Errorf("failed to send SIGKILL to process %d: %w", pid, err)
			}
			if !waitForExit(pid, stopGracePeriod) {
				return fmt.Errorf("process %d did not exit after SIGKILL", pid)
			}
		}
	}

	// Remove PID file
	if err := removePIDFile(filePath); err != nil {
		return fmt.Errorf("llama-server terminated but could not remove PID file: %w", err)
	}

	fmt.Printf("%sllama-server (PID: %d) terminated.%s\n", ColorGreen, pid, ColorReset)
	return nil
}

// waitForExit reports whether pid stopped being a llama-server process within the timeout.
func waitForExit(pid int, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	for isLlamaServerProcess(pid) {
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(250 * time.Millisecond)
	}
	return true
}
