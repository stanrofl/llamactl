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

// CheckServerInstalled locates llama-server, prints its version, and returns the binary path.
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
		return path, nil
	}

	version := strings.TrimSpace(string(output))
	// llama-server --version outputs "version: XXX (YYY)\nbuilt with ..." — take only the first line
	lines := strings.SplitN(version, "\n", 2)
	version = strings.TrimPrefix(lines[0], "version: ")
	fmt.Printf("%sllama-server version: %s%s\n", ColorCyan, version, ColorReset)
	return path, nil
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

	if params.Background {
		return launchBackground(binary, args, config.Model, ctxSize, params.Port)
	}

	return launchForeground(binary, args)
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
