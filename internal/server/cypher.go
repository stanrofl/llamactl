package server

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"llamactl/internal/server/instance"
	"llamactl/internal/terminal"
)

// CypherParams configures launching the cypher harness against a local model server.
type CypherParams struct {
	Server    CLIParams
	Ephemeral bool
	Args      []string
}

// CypherExitError preserves the exit code returned by the cypher child process.
type CypherExitError struct {
	Code int
	Err  error
}

func (e *CypherExitError) Error() string {
	if e.Err != nil {
		return e.Err.Error()
	}
	return fmt.Sprintf("cypher exited with code %d", e.Code)
}

func (e *CypherExitError) Unwrap() error {
	return e.Err
}

type cypherRunnerDeps struct {
	findBinary      func() (string, error)
	listInstances   func() ([]InstanceInfo, error)
	checkPort       func(int) error
	lookupModel     func(int) string
	waitReady       func(port int, token string) error
	startServer     func(CLIParams) (LaunchResult, error)
	stopOwnedServer func(port int, token string) (bool, error)
	execCypher      func(binary string, args []string) error
}

// RunCypher ensures a model server is available on the configured port and launches cypher.
func RunCypher(params CypherParams) error {
	return runCypherWithDeps(params, cypherRunnerDeps{
		findBinary:      findCypherBinary,
		listInstances:   List,
		checkPort:       CheckPortAvailable,
		lookupModel:     instance.LookupModelName,
		waitReady:       WaitUntilReady,
		startServer:     run,
		stopOwnedServer: StopIfOwned,
		execCypher:      execCypherProcess,
	})
}

func runCypherWithDeps(params CypherParams, deps cypherRunnerDeps) error {
	binary, err := deps.findBinary()
	if err != nil {
		return err
	}
	if isCypherMetaCommand(params.Args) {
		return deps.execCypher(binary, params.Args)
	}

	port := params.Server.Port
	startedByUs := false
	fallbackModel := resolvedServerModel(params.Server)

	instances, _ := deps.listInstances()
	reused := false
	reusedContextSize := 0
	for _, inst := range instances {
		if inst.Port != port {
			continue
		}
		switch inst.Status {
		case "ready":
			reused = true
			reusedContextSize = inst.ContextSize
			if strings.TrimSpace(inst.Model) != "" {
				fallbackModel = strings.TrimSpace(inst.Model)
			}
			fmt.Printf("%sReusing ready %s server on port %d (PID %d).%s\n", terminal.ColorCyan, inst.Engine, port, inst.PID, terminal.ColorReset)
		case "not ready":
			reused = true
			reusedContextSize = inst.ContextSize
			if strings.TrimSpace(inst.Model) != "" {
				fallbackModel = strings.TrimSpace(inst.Model)
			}
			fmt.Printf("%sFound %s server on port %d (PID %d) not ready yet; waiting for it to become ready...%s\n", terminal.ColorCyan, inst.Engine, port, inst.PID, terminal.ColorReset)
			if err := deps.waitReady(port, inst.Token); err != nil {
				return err
			}
			fmt.Printf("%s%s server on port %d is ready.%s\n", terminal.ColorGreen, inst.Engine, port, terminal.ColorReset)
		case "stopping":
			return fmt.Errorf("managed %s server on port %d (PID %d) is currently stopping; wait for it to stop or use another --port", inst.Engine, port, inst.PID)
		default:
			continue
		}
		break
	}

	if !reused {
		if portErr := deps.checkPort(port); portErr != nil {
			if detected := strings.TrimSpace(deps.lookupModel(port)); detected != "" {
				reused = true
				fallbackModel = detected
				fmt.Printf("%sReusing OpenAI-compatible server already listening on port %d.%s\n", terminal.ColorCyan, port, terminal.ColorReset)
			} else {
				return portErr
			}
		}
	}

	var ownedLaunch LaunchResult
	if !reused {
		serverParams := params.Server
		serverParams.Verbose = false
		launch, err := deps.startServer(serverParams)
		if err != nil {
			if params.Ephemeral && launch.Token != "" && errors.Is(err, context.Canceled) {
				stopped, stopErr := deps.stopOwnedServer(port, launch.Token)
				if stopErr != nil {
					return errors.Join(err, fmt.Errorf("stop ephemeral server on port %d: %w", port, stopErr))
				}
				if !stopped {
					fmt.Printf("%sEphemeral server on port %d was already stopped or replaced; skipping cleanup.%s\n", terminal.ColorYellow, port, terminal.ColorReset)
				}
			}
			return err
		}
		ownedLaunch = launch
		startedByUs = true
	}

	cypherArgs := buildCypherArgs(params, deps.lookupModel(port), fallbackModel, reused, reusedContextSize)
	runErr := deps.execCypher(binary, cypherArgs)

	if params.Ephemeral && startedByUs {
		stopped, stopErr := deps.stopOwnedServer(port, ownedLaunch.Token)
		if stopErr != nil {
			var exitErr *CypherExitError
			if errors.As(runErr, &exitErr) {
				fmt.Fprintf(os.Stderr, "Warning: failed to stop ephemeral server on port %d: %v\n", port, stopErr)
				return runErr
			}
			return errors.Join(runErr, fmt.Errorf("stop ephemeral server on port %d: %w", port, stopErr))
		}
		if !stopped {
			fmt.Printf("%sEphemeral server on port %d was already stopped or replaced; skipping cleanup.%s\n", terminal.ColorYellow, port, terminal.ColorReset)
		}
	}

	return runErr
}

func resolvedServerModel(server CLIParams) string {
	if model := strings.TrimSpace(server.Model); model != "" {
		return model
	}
	if cfg, ok := modelConfigs[server.Type]; ok {
		return cfg.Model
	}
	return ""
}

func resolvedServerContextSize(server CLIParams) int {
	if server.ContextSize != nil && *server.ContextSize > 0 {
		return *server.ContextSize
	}
	if strings.TrimSpace(server.Model) == "" {
		if cfg, ok := modelConfigs[server.Type]; ok {
			return cfg.ContextSize
		}
	}
	return 0
}

func buildCypherArgs(params CypherParams, probedModel, fallbackModel string, reused bool, reusedContextSize int) []string {
	baseURL := fmt.Sprintf("http://127.0.0.1:%d/v1", params.Server.Port)
	args := []string{"--base-url", baseURL}

	model := strings.TrimSpace(probedModel)
	if model == "" {
		model = strings.TrimSpace(fallbackModel)
	}
	if model != "" {
		args = append(args, "--model", model)
	}

	if !hasCypherFlag(params.Args, "--context-window") {
		if params.Server.ContextSize != nil && *params.Server.ContextSize > 0 {
			args = append(args, "--context-window", strconv.Itoa(*params.Server.ContextSize))
		} else if reused {
			if reusedContextSize > 0 {
				args = append(args, "--context-window", strconv.Itoa(reusedContextSize))
			}
		} else if ctxSize := resolvedServerContextSize(params.Server); ctxSize > 0 {
			args = append(args, "--context-window", strconv.Itoa(ctxSize))
		}
	}

	if defaultChatModeProfile(params.Server) &&
		!hasCypherFlag(params.Args, "--mode") &&
		!hasCypherFlag(params.Args, "--preset") &&
		!hasCypherFlag(params.Args, "--resume") {
		args = append(args, "--mode", "chat")
	}

	return append(args, params.Args...)
}

func cypherFlagTakesValue(flag string) bool {
	switch flag {
	case "--config", "--base-url", "--model", "--context-window", "--mode", "--preset",
		"--root", "--system-prompt", "--max-iterations", "--command-timeout", "--sandbox", "--theme":
		return true
	default:
		return false
	}
}

func isCypherMetaCommand(args []string) bool {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			break
		}
		if arg == "--help" || arg == "-h" || arg == "--list-sessions" {
			return true
		}
		if cypherFlagTakesValue(arg) {
			i++
			continue
		}
		if arg == "--resume" && i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
			i++
		}
	}
	return false
}

func defaultChatModeProfile(server CLIParams) bool {
	if strings.TrimSpace(server.Model) != "" {
		return false
	}
	cfg, ok := modelConfigs[server.Type]
	return ok && cfg.CypherChatMode
}

func hasCypherFlag(args []string, flag string) bool {
	prefix := flag + "="
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			break
		}
		if arg == flag || strings.HasPrefix(arg, prefix) {
			return true
		}
		if cypherFlagTakesValue(arg) {
			i++
			continue
		}
		if arg == "--resume" && i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
			i++
		}
	}
	return false
}

func cypherBinaryName() string {
	if runtime.GOOS == "windows" {
		return "cypher.exe"
	}
	return "cypher"
}

func cypherBuildCommand() string {
	if runtime.GOOS == "windows" {
		return `.\build.ps1`
	}
	return "./build.sh"
}

func findCypherBinary() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		exe = ""
	}
	return resolveCypherBinary(exe, exec.LookPath)
}

func resolveCypherBinary(exePath string, lookPath func(string) (string, error)) (string, error) {
	name := cypherBinaryName()
	if exePath != "" {
		exeDir := filepath.Dir(exePath)
		for _, candidate := range []string{
			filepath.Join(exeDir, name),
			filepath.Join(exeDir, "cypher", "target", "release", name),
		} {
			if isExecutableFile(candidate) {
				return candidate, nil
			}
		}
	}
	if lookPath != nil {
		if path, err := lookPath(name); err == nil {
			return path, nil
		}
	}
	localRelease := filepath.Join("cypher", "target", "release", name)
	if isExecutableFile(localRelease) {
		if abs, err := filepath.Abs(localRelease); err == nil {
			return abs, nil
		}
		return localRelease, nil
	}
	return "", fmt.Errorf("cypher binary not found; build it with '%s' (or 'cargo install --path cypher')", cypherBuildCommand())
}

func isExecutableFile(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	if runtime.GOOS != "windows" && info.Mode().Perm()&0111 == 0 {
		return false
	}
	return true
}

func execCypherProcess(binary string, args []string) error {
	cmd := exec.Command(binary, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt)
	defer signal.Stop(sigCh)

	if err := cmd.Run(); err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return &CypherExitError{Code: exitErr.ExitCode(), Err: err}
		}
		return fmt.Errorf("failed to start cypher: %w", err)
	}
	return nil
}
