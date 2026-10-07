package server

import (
	"errors"
	"fmt"
	"net"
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

// ANSI color codes
const (
	ColorReset  = "\033[0m"
	ColorRed    = "\033[31m"
	ColorCyan   = "\033[36m"
	ColorYellow = "\033[33m"
	ColorGreen  = "\033[32m"
	ColorBlue   = "\033[34m"
	ColorGray   = "\033[90m"
)

// pidFileName is the name of the file used to store the llama-server PID
const pidFileName = "llama-server.pid"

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
	Background       bool
	TemplatePath     *string
	Multimodal       bool
	DisableReasoning bool
	Update           bool
	Version          string
}

// CheckServerInstalled verifies that llama-server is installed and returns its version.
// It prints a warning and returns an error if the binary is not found.
func CheckServerInstalled() (string, error) {
	path, err := exec.LookPath("llama-server")
	if err != nil {
		fmt.Printf("%sError: llama-server is not installed.%s\n", ColorRed, ColorReset)
		fmt.Println("Please install llama.cpp from https://github.com/ggerganov/llama.cpp")
		fmt.Println("or via Homebrew: brew install llama.cpp")
		fmt.Println("or via winget: winget install llama.cpp")
		return "", fmt.Errorf("llama-server not found: %w", err)
	}

	cmd := exec.Command(path, "--version")
	output, err := cmd.CombinedOutput()
	if err != nil {
		fmt.Printf("%sWarning: could not retrieve llama-server version: %v%s\n", ColorYellow, err, ColorReset)
		return "", nil
	}

	version := strings.TrimSpace(string(output))
	// llama-server --version outputs "version: XXX (YYY)\nbuilt with ..." — take only the first line
	lines := strings.SplitN(version, "\n", 2)
	version = strings.TrimPrefix(lines[0], "version: ")
	fmt.Printf("%sllama-server version: %s%s\n", ColorCyan, version, ColorReset)
	return version, nil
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
	conn, err := dialer.Dial("tcp4", addr)
	if err == nil {
		conn.Close()
		portInUse(port)
		return fmt.Errorf("port %d is already in use", port)
	}
	// "connection refused" is expected when no server is running — only print debug for other errors
	if !strings.Contains(err.Error(), "connection refused") && !strings.Contains(err.Error(), "No connection could be made") {
		fmt.Printf("%sDebug: dial to %s failed: %v%s\n", ColorGray, addr, err, ColorReset)
	}

	// Dial failed — try binding to see if the port is occupied
	listener, err := net.Listen("tcp4", fmt.Sprintf("0.0.0.0:%d", port))
	if err != nil {
		if errors.Is(err, syscall.EADDRINUSE) {
			portInUse(port)
			return fmt.Errorf("port %d is already in use: %w", port, err)
		}
		return fmt.Errorf("could not check port %d: %w", port, err)
	}
	listener.Close()
	return nil
}

func portInUse(port int) {
	fmt.Printf("%sWarning: Port %d is already in use.%s\n", ColorRed, port, ColorReset)
	fmt.Printf("%sAnother service may be running on this port.%s\n", ColorYellow, ColorReset)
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
		Model:       "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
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

	// Updates are intentionally opt-in because they require network access and may replace the server binary.
	if params.Update {
		Update()
	}

	// Build arguments
	var args []string
	if customModel != "" {
		args = buildArgsForCustomModel(config.Model, params.ContextSize, params.Temperature, params.Port, template, params.DisableReasoning, params.Multimodal)
	} else {
		args = buildArgsForConfig(config, ctxSize, temp, params.Port, template, params.DisableReasoning, params.Multimodal)
	}
	printRuntimeInfo(params.Version, args)

	// Launch server
	clienturl := fmt.Sprintf("http://localhost:%d", params.Port)

	if params.Background {
		return launchBackground(args, clienturl, config.Model, ctxSize, params.Port)
	}

	return launchForeground(args)
}

func printRuntimeInfo(version string, args []string) {
	if version == "" {
		version = "dev"
	}
	fmt.Printf("%sllamactl version: %s%s\n", ColorCyan, version, ColorReset)
	fmt.Printf("%sllama-server runtime flags: %s%s\n", ColorCyan, strings.Join(args, " "), ColorReset)
}

type updatePlan struct {
	checkArgs   []string
	upgradeArgs []string
}

func updatePlanForOS(goos string) (updatePlan, bool) {
	switch goos {
	case "windows":
		return updatePlan{
			checkArgs:   []string{"winget", "upgrade"},
			upgradeArgs: []string{"winget", "upgrade", "llama.cpp"},
		}, true
	case "darwin", "linux":
		return updatePlan{
			checkArgs:   []string{"brew", "outdated", "--quiet", "llama.cpp"},
			upgradeArgs: []string{"brew", "upgrade", "llama.cpp"},
		}, true
	default:
		return updatePlan{}, false
	}
}

func updateAvailable(goos string, output []byte) bool {
	switch goos {
	case "windows":
		return strings.Contains(string(output), "llama.cpp")
	case "darwin", "linux":
		return strings.TrimSpace(string(output)) != ""
	default:
		return false
	}
}

// Update checks for llama.cpp updates via the platform package manager and updates if available.
func Update() {
	fmt.Printf("%sChecking for llama.cpp updates...%s\n", ColorBlue, ColorReset)

	plan, ok := updatePlanForOS(runtime.GOOS)
	if !ok {
		fmt.Printf("%sAutomatic updates are not supported on %s.%s\n", ColorYellow, runtime.GOOS, ColorReset)
		return
	}

	cmd := exec.Command(plan.checkArgs[0], plan.checkArgs[1:]...)
	output, err := cmd.Output()
	if err != nil {
		// The package manager may be unavailable or fail due to network issues.
		fmt.Printf("%sCould not check for updates: %v%s\n", ColorYellow, err, ColorReset)
		return
	}

	if updateAvailable(runtime.GOOS, output) {
		fmt.Printf("%sA newer version of llama.cpp was found. Updating now...%s\n", ColorYellow, ColorReset)
		updateCmd := exec.Command(plan.upgradeArgs[0], plan.upgradeArgs[1:]...)
		updateCmd.Stdout = os.Stdout
		updateCmd.Stderr = os.Stderr
		if err := updateCmd.Run(); err != nil {
			fmt.Printf("%sUpdate failed: %v%s\n", ColorRed, err, ColorReset)
		} else {
			fmt.Printf("%sUpdate complete.%s\n", ColorGreen, ColorReset)
		}
	} else {
		fmt.Printf("%sllama.cpp is up to date.%s\n", ColorGreen, ColorReset)
	}
}

// buildArgs constructs the argument slice for llama-server
func buildArgs(model string, ctxSize int, temp float64, port int, template string, topk int, minP float64) []string {
	config := ModelConfig{
		Model:       model,
		ContextSize: ctxSize,
		Temperature: temp,
		TopK:        topk,
		TopP:        1.0,
		MinP:        minP,
	}
	return buildArgsForConfig(config, ctxSize, temp, port, template, false, false)
}

func deviceForOS(goos string) string {
	if goos == "darwin" {
		return "MTL0"
	}
	return "VULKAN0"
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

// launchBackground launches llama-server in the background and returns immediately
func launchBackground(args []string, clienturl, model string, ctxSize, port int) error {
	fmt.Printf("%sLaunching llama-server (background)...%s\n", ColorGray, ColorReset)

	cmd := exec.Command("llama-server", args...)
	configureBackgroundCommand(cmd)

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to launch llama-server in background: %w", err)
	}

	// Save PID to file for later termination
	if err := savePID(cmd.Process.Pid, port); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("failed to save background server state: %w", err)
	}
	if err := cmd.Process.Release(); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		_ = removePIDFile(filepath.Join(pidDir(), pidFileName))
		return fmt.Errorf("failed to detach background server: %w", err)
	}

	fmt.Printf("%sllama-server launched in background (PID: %d).%s\n", ColorGreen, cmd.Process.Pid, ColorReset)

	// Print summary info
	fmt.Printf("\n%s  Model:       %s%s\n", ColorCyan, model, ColorReset)
	if ctxSize > 0 {
		fmt.Printf("%s  ContextSize: %d%s\n", ColorCyan, ctxSize, ColorReset)
	} else {
		fmt.Printf("%s  ContextSize: llama-server default%s\n", ColorCyan, ColorReset)
	}
	fmt.Printf("%s  Port:        %d%s\n", ColorCyan, port, ColorReset)
	fmt.Printf("%s  Client:      %s%s\n", ColorCyan, clienturl, ColorReset)

	return nil
}

// launchForeground launches llama-server in the foreground (blocking)
func launchForeground(args []string) error {
	fmt.Printf("%sLaunching llama-server (foreground)...%s\n", ColorGray, ColorReset)

	cmd := exec.Command("llama-server", args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Run(); err != nil {
		if exitErr, ok := err.(*exec.ExitError); ok {
			return fmt.Errorf("llama-server exited with code %d", exitErr.ExitCode())
		}
		return fmt.Errorf("failed to start llama-server: %w", err)
	}

	return nil
}

// isProcessRunning checks whether a process with the given PID is still active.
// On Windows it uses tasklist to verify the PID exists, since os.FindProcess
// doesn't support Signal(0) on Windows.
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

// pidDir returns the directory where PID files are stored
func pidDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "."
	}
	return filepath.Join(home, ".llamactl")
}

// savePID writes the PID and port to a file for later termination
func savePID(pid int, port int) error {
	dir := pidDir()
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("could not create PID directory: %w", err)
	}

	content := fmt.Sprintf("%d\n%d", pid, port)
	filePath := filepath.Join(dir, pidFileName)
	if existingData, err := os.ReadFile(filePath); err == nil {
		existingPID, _, parseErr := parsePIDFile(existingData)
		if parseErr == nil && isLlamaServerProcess(existingPID) {
			return fmt.Errorf("another llamactl-managed llama-server is already running (PID %d)", existingPID)
		}
		if err := removePIDFile(filePath); err != nil {
			return fmt.Errorf("could not remove stale PID file: %w", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("could not inspect existing PID file: %w", err)
	}
	if err := os.WriteFile(filePath, []byte(content), 0600); err != nil {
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
	dir := pidDir()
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
		// On Windows, use taskkill to terminate the process tree
		killCmd := exec.Command("taskkill", "/F", "/T", "/PID", strconv.Itoa(pid))
		if err := killCmd.Run(); err != nil {
			return fmt.Errorf("failed to terminate process %d: %w", pid, err)
		}
	} else {
		// On Unix, send SIGTERM
		process, _ := os.FindProcess(pid)
		if err := process.Signal(syscall.SIGTERM); err != nil {
			return fmt.Errorf("failed to send SIGTERM to process %d: %w", pid, err)
		}
		// Give it a moment to shut down gracefully, then SIGKILL if needed
		time.Sleep(2 * time.Second)
		// Re-check if still alive
		process, _ = os.FindProcess(pid)
		if err := process.Signal(syscall.Signal(0)); err == nil {
			process.Signal(syscall.SIGKILL)
		}
	}

	// Remove PID file
	if err := removePIDFile(filePath); err != nil {
		return fmt.Errorf("llama-server terminated but could not remove PID file: %w", err)
	}

	fmt.Printf("%sllama-server (PID: %d) terminated.%s\n", ColorGreen, pid, ColorReset)
	return nil
}
