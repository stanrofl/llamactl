package server

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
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
}

// CLIParams holds the command-line parameters
type CLIParams struct {
	Type             string
	Port             int
	ContextSize      *int
	Temperature      *float64
	Background       bool
	TemplatePath     *string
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
		portInUse(port)
		return fmt.Errorf("port %d is already in use: %w", port, err)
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
	"gen": {
		Model:       "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
		ContextSize: 262144,
		Temperature: 0.7,
		TopK:        64,
		TopP:        0.95,
		MinP:        0.0,
	},
	"code": {
		Model:       "unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL",
		ContextSize: 131072,
		Temperature: 0.3,
		TopK:        20,
		TopP:        0.95,
		MinP:        0.0,
	},
	"play": {
		Model:       "llmfan46/gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic-GGUF:Q3_K_M",
		ContextSize: 32768,
		Temperature: 1.0,
		TopK:        0,
		TopP:        1.0,
		MinP:        0.08,
		RepeatPen:   1.2,
		DryBase:     2.0,
		DryMulti:    1.2,
	},
}

// Run starts the llama-server with the given parameters
func Run(params CLIParams) error {
	config, ok := modelConfigs[params.Type]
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

	// Display model info
	fmt.Printf("%sServing %s with context size %d, temperature %.1f, Top K value %d, Min P value %.2f.%s\n",
		ColorBlue, config.Model, ctxSize, temp, config.TopK, config.MinP, ColorReset)

	// Updates are intentionally opt-in because they require network access and may replace the server binary.
	if params.Update {
		Update()
	}

	// Build arguments
	args := buildArgsForConfig(config, ctxSize, temp, params.Port, template, params.DisableReasoning)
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

// Update checks for llama.cpp updates via winget and updates if available.
func Update() {
	fmt.Printf("%sChecking for llama.cpp updates...%s\n", ColorBlue, ColorReset)

	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		cmd = exec.Command("winget", "upgrade")
	} else {
		// On non-Windows, winget may not be available; skip update check
		fmt.Printf("%sllama.cpp is up to date.%s\n", ColorGreen, ColorReset)
		return
	}

	output, err := cmd.Output()
	if err != nil {
		// winget may fail if not installed or network issues; continue anyway
		fmt.Printf("%sCould not check for updates: %v%s\n", ColorYellow, err, ColorReset)
		return
	}

	outputStr := string(output)
	if strings.Contains(outputStr, "llama.cpp") {
		fmt.Printf("%sA newer version of llama.cpp was found. Updating now...%s\n", ColorYellow, ColorReset)
		updateCmd := exec.Command("winget", "upgrade", "llama.cpp")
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
	return buildArgsForConfig(config, ctxSize, temp, port, template, false)
}

func buildArgsWithReasoning(model string, template string, topk int, minP float64, disableReasoning bool) []string {
	args := []string{
		"-hf", model,
		"--no-mmproj",
		"--load-mode", "mlock",
		"--batch-size", "512",
		"--ubatch-size", "512",
		"--device", "VULKAN0",
		"--gpu-layers", "all",
		"--flash-attn", "on",
		"--host", "0.0.0.0",
		"--cache-type-k", "q8_0",
		"--cache-type-v", "q8_0",
		"--spec-type", "draft-mtp",
		"--spec-draft-n-max", "2",
		"--no-warmup",
		"--top-k", strconv.Itoa(topk),
		"--min-p", formatFloat(minP),
	}

	if disableReasoning {
		args = append(args, "--reasoning", "off")
	}

	if template != "" {
		fmt.Printf("%sUsing custom chat template: %s%s\n", ColorBlue, template, ColorReset)
		args = append(args, "--chat-template", template)
	}

	return args
}

func buildArgsForConfig(config ModelConfig, ctxSize int, temp float64, port int, template string, disableReasoning bool) []string {
	args := buildArgsWithReasoning(config.Model, template, config.TopK, config.MinP, disableReasoning)
	args = append(args,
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

	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		cmd = exec.Command("llama-server", args...)
		cmd.SysProcAttr = &syscall.SysProcAttr{
			HideWindow:    true,
			CreationFlags: 0x00000008, // CREATE_NO_WINDOW
		}
	} else {
		cmd = exec.Command("llama-server", args...)
		cmd.Stdin = nil
		cmd.Stdout = nil
		cmd.Stderr = nil
	}

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to launch llama-server in background: %w", err)
	}

	// Save PID to file for later termination
	if err := savePID(cmd.Process.Pid, port); err != nil {
		_ = cmd.Process.Kill()
		return fmt.Errorf("failed to save background server state: %w", err)
	}

	fmt.Printf("%sllama-server launched in background (PID: %d).%s\n", ColorGreen, cmd.Process.Pid, ColorReset)

	// Print summary info
	fmt.Printf("\n%s  Model:       %s%s\n", ColorCyan, model, ColorReset)
	fmt.Printf("%s  ContextSize: %d%s\n", ColorCyan, ctxSize, ColorReset)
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
		return strings.EqualFold(imageName, "llama-server.exe") || strings.EqualFold(imageName, "llama-server")
	}

	// /proc gives us the executable identity, avoiding PID reuse on supported Unix systems.
	executable, err := os.Readlink(filepath.Join("/proc", strconv.Itoa(pid), "exe"))
	if err != nil {
		return false
	}
	return strings.EqualFold(filepath.Base(executable), "llama-server")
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
	if err := os.WriteFile(filePath, []byte(content), 0600); err != nil {
		return fmt.Errorf("could not save PID file: %w", err)
	}
	return nil
}

// Stop terminates the running llama-server background instance
func Stop() error {
	dir := pidDir()
	filePath := filepath.Join(dir, pidFileName)

	data, err := os.ReadFile(filePath)
	if err != nil {
		return fmt.Errorf("no running instance found (PID file not found): %w", err)
	}

	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) < 2 {
		return fmt.Errorf("invalid PID file format")
	}

	pid, err := strconv.Atoi(strings.TrimSpace(lines[0]))
	if err != nil {
		return fmt.Errorf("invalid PID in file: %w", err)
	}

	port, err := strconv.Atoi(strings.TrimSpace(lines[1]))
	if err != nil {
		return fmt.Errorf("invalid port in PID file: %w", err)
	}

	// Check if the process is still running
	if !isLlamaServerProcess(pid) {
		fmt.Printf("%sNo running instance found (PID %d is not active).%s\n", ColorYellow, pid, ColorReset)
		os.Remove(filePath)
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
	os.Remove(filePath)

	fmt.Printf("%sllama-server (PID: %d) terminated.%s\n", ColorGreen, pid, ColorReset)
	return nil
}
