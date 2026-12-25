package instance

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"time"

	"llamactl/internal/engine"
	"llamactl/internal/terminal"
)

const (
	// healthProbeTimeout bounds live readiness probes during listing.
	healthProbeTimeout = time.Second
	// readyPollInterval controls how often startup and reuse waits poll readiness.
	readyPollInterval = time.Second
	// readyProgressInterval controls periodic progress output during long downloads or loads.
	readyProgressInterval = time.Minute
	// stopGracePeriod is how long Stop waits after SIGTERM before sending SIGKILL.
	stopGracePeriod       = 10 * time.Second
	splashStopGracePeriod = 20 * time.Second
	modelLookupTimeout    = time.Second
)

// HealthPathForEngine returns the engine-specific HTTP readiness endpoint path.
func HealthPathForEngine(e string) string {
	if normalizedEngine(e) == engine.Splash {
		return "/ready"
	}
	return "/health"
}

// LaunchResult identifies a background instance started by llamactl.
type LaunchResult struct {
	Port  int
	Token string
}

// LaunchOptions configures engine-specific background startup behavior.
type LaunchOptions struct {
	Engine     string
	HealthPath string
	Model      string
	CtxSize    int
	Port       int
}

func stopGracePeriodForEngine(e string) time.Duration {
	if normalizedEngine(e) == engine.Splash {
		return splashStopGracePeriod
	}
	return stopGracePeriod
}

func clientURL(port int) string {
	return fmt.Sprintf("http://127.0.0.1:%d", port)
}

// LookupModelName queries the server's /v1/models endpoint and returns the first model ID.
func LookupModelName(port int) string {
	return lookupModelNameAt(clientURL(port))
}

func lookupModelNameAt(baseURL string) string {
	client := &http.Client{Timeout: modelLookupTimeout}
	response, err := client.Get(baseURL + "/v1/models")
	if err != nil {
		return ""
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return ""
	}

	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&models); err != nil {
		return ""
	}
	for _, model := range models.Data {
		if name := strings.TrimSpace(model.ID); name != "" {
			return name
		}
	}
	return ""
}

// LaunchBackgroundWithOptions starts the configured engine detached from llamactl and waits until it is ready or has failed.
func LaunchBackgroundWithOptions(binary string, args []string, opts LaunchOptions) error {
	_, err := LaunchBackground(binary, args, opts)
	return err
}

// LaunchBackground starts the configured engine detached from llamactl, waits until it is ready or has failed, and returns its launch identity.
func LaunchBackground(binary string, args []string, opts LaunchOptions) (LaunchResult, error) {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	return launchBackgroundContext(ctx, binary, args, opts)
}

func launchBackgroundContext(ctx context.Context, binary string, args []string, opts LaunchOptions) (LaunchResult, error) {
	selectedEngine := normalizedEngine(opts.Engine)
	label := serverLabel(selectedEngine)
	healthPath := opts.HealthPath
	if healthPath == "" {
		healthPath = HealthPathForEngine(selectedEngine)
	}

	opts.Engine = selectedEngine
	launch, err := startBackgroundForEngine(binary, args, opts)
	if err != nil {
		return LaunchResult{}, err
	}
	fmt.Printf("%s%s started (PID: %d), waiting for it to become ready...%s\n", terminal.ColorGray, label, launch.state.PID, terminal.ColorReset)

	_, err = waitUntilReadyAt(ctx, clientURL(opts.Port), healthPath, label, launch.exited, 0)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			fmt.Printf("%sInterrupted while waiting for %s (PID: %d) to become ready; it will continue loading in the background.%s\n", terminal.ColorYellow, label, launch.state.PID, terminal.ColorReset)
			return LaunchResult{Port: launch.state.Port, Token: launch.state.Token}, fmt.Errorf("interrupted while waiting for %s on port %d to become ready: %w", label, opts.Port, err)
		}
		return LaunchResult{}, errors.Join(err, cleanupInstance(launch.ref()))
	}
	if err := verifyLaunch(launch.ref()); err != nil {
		return LaunchResult{}, err
	}
	fmt.Printf("%s%s is ready.%s\n", terminal.ColorGreen, label, terminal.ColorReset)

	// Print summary info
	fmt.Printf("\n%s  Engine:      %s%s\n", terminal.ColorCyan, selectedEngine, terminal.ColorReset)
	fmt.Printf("%s  Model:       %s%s\n", terminal.ColorCyan, opts.Model, terminal.ColorReset)
	if opts.CtxSize > 0 {
		fmt.Printf("%s  ContextSize: %d%s\n", terminal.ColorCyan, opts.CtxSize, terminal.ColorReset)
	} else {
		fmt.Printf("%s  ContextSize: %s default%s\n", terminal.ColorCyan, label, terminal.ColorReset)
	}
	fmt.Printf("%s  Port:        %d%s\n", terminal.ColorCyan, opts.Port, terminal.ColorReset)
	fmt.Printf("%s  Client:      %s%s\n", terminal.ColorCyan, clientURL(opts.Port), terminal.ColorReset)

	return LaunchResult{Port: launch.state.Port, Token: launch.state.Token}, nil
}

// WaitUntilReady blocks until the managed background instance on port reports ready, exits, is stopped/replaced, or is interrupted.
func WaitUntilReady(port int, expectedToken string) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	return waitUntilInstanceReady(ctx, port, expectedToken, readyPollInterval)
}

func waitUntilInstanceReady(ctx context.Context, port int, expectedToken string, pollInterval time.Duration) error {
	if err := validatePort(port); err != nil {
		return err
	}
	if pollInterval <= 0 {
		pollInterval = readyPollInterval
	}
	var hasInitial bool
	var initialPID int
	var initialToken string
	var initialIdentity processIdentity
	inspectWaitingInstance := func() (instanceState, error) {
		var state instanceState
		err := withStateLock(func(dir string) error {
			existing, err := findInstance(dir, port)
			if err != nil {
				return err
			}
			if existing == nil || (expectedToken != "" && existing.state.Token != expectedToken) {
				return fmt.Errorf("instance on port %d was stopped or replaced while waiting for readiness", port)
			}
			if existing.state.Status == "stopping" {
				return fmt.Errorf("instance on port %d is stopping", port)
			}
			matchedIdentity, err := matchingProcess(existing.state)
			if err != nil {
				if errors.Is(err, errProcessNotFound) {
					return fmt.Errorf("%s on port %d exited before becoming ready", serverLabel(existing.state.Engine), port)
				}
				return fmt.Errorf("inspect instance on port %d: %w", port, err)
			}
			if hasInitial {
				if existing.state.PID != initialPID || existing.state.Token != initialToken || !sameProcessIdentity(initialIdentity, matchedIdentity) {
					return fmt.Errorf("instance on port %d was stopped or replaced while waiting for readiness", port)
				}
			} else {
				hasInitial = true
				initialPID = existing.state.PID
				initialToken = existing.state.Token
				initialIdentity = matchedIdentity
			}
			state = existing.state
			return nil
		})
		return state, err
	}

	client := &http.Client{Timeout: 2 * time.Second}
	start := time.Now()
	lastProgress := start
	check := func() (bool, instanceState, error) {
		state, err := inspectWaitingInstance()
		if err != nil {
			return false, instanceState{}, err
		}
		if isHealthyAt(client, clientURL(port), HealthPathForEngine(state.Engine)) {
			verified, err := inspectWaitingInstance()
			if err != nil {
				return false, instanceState{}, err
			}
			return true, verified, nil
		}
		return false, state, nil
	}

	ready, state, err := check()
	if err != nil || ready {
		return err
	}

	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return fmt.Errorf("interrupted while waiting for %s on port %d to become ready: %w", serverLabel(state.Engine), port, ctx.Err())
		case <-ticker.C:
			ready, nextState, err := check()
			if err != nil || ready {
				return err
			}
			state = nextState
			if time.Since(lastProgress) >= readyProgressInterval {
				elapsed := time.Since(start).Round(time.Second)
				fmt.Printf("%sStill waiting for %s (PID: %d) to become ready (%s elapsed)...%s\n", terminal.ColorGray, serverLabel(state.Engine), state.PID, elapsed, terminal.ColorReset)
				lastProgress = time.Now()
			}
		}
	}
}

// waitUntilReadyAt polls healthPath until it returns OK, the process exits, ctx is canceled, or timeout (>0) elapses.
func waitUntilReadyAt(ctx context.Context, baseURL, healthPath, label string, exited <-chan error, timeout time.Duration) (bool, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	client := &http.Client{Timeout: 2 * time.Second}
	start := time.Now()
	lastProgress := start
	var deadline time.Time
	if timeout > 0 {
		deadline = start.Add(timeout)
	}

	checkExitOrCancel := func() (bool, error) {
		select {
		case err := <-exited:
			if err == nil {
				err = errors.New("exit status 0")
			}
			return false, fmt.Errorf("%s exited during startup: %w", label, err)
		case <-ctx.Done():
			return false, ctx.Err()
		default:
			return true, nil
		}
	}

	if ok, err := checkExitOrCancel(); !ok {
		return false, err
	}
	if isHealthyAt(client, baseURL, healthPath) {
		return true, nil
	}
	if !deadline.IsZero() && time.Now().After(deadline) {
		return false, nil
	}

	ticker := time.NewTicker(readyPollInterval)
	defer ticker.Stop()

	for {
		select {
		case err := <-exited:
			if err == nil {
				err = errors.New("exit status 0")
			}
			return false, fmt.Errorf("%s exited during startup: %w", label, err)
		case <-ctx.Done():
			return false, ctx.Err()
		case <-ticker.C:
			if isHealthyAt(client, baseURL, healthPath) {
				return true, nil
			}
			if !deadline.IsZero() && time.Now().After(deadline) {
				return false, nil
			}
			if time.Since(lastProgress) >= readyProgressInterval {
				elapsed := time.Since(start).Round(time.Second)
				fmt.Printf("%sStill waiting for %s to become ready (%s elapsed)...%s\n", terminal.ColorGray, label, elapsed, terminal.ColorReset)
				lastProgress = time.Now()
			}
		}
	}
}

func isHealthyAt(client *http.Client, baseURL, healthPath string) bool {
	resp, err := client.Get(baseURL + healthPath)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<16))
	return resp.StatusCode == http.StatusOK
}

// LaunchForegroundForEngine launches the specified engine in the foreground (blocking).
func LaunchForegroundForEngine(selectedEngine, binary string, args []string) error {
	label := serverLabel(selectedEngine)
	fmt.Printf("%sLaunching %s (foreground)...%s\n", terminal.ColorGray, label, terminal.ColorReset)

	cmd := exec.Command(binary, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to start %s: %w", label, err)
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, foregroundSignals()...)
	done := make(chan struct{})
	forwardDone := make(chan struct{})
	go func() {
		defer close(forwardDone)
		for {
			select {
			case sig := <-sigCh:
				forwardForegroundSignal(cmd.Process, sig)
			case <-done:
				return
			}
		}
	}()

	err := cmd.Wait()
	signal.Stop(sigCh)
	close(done)
	<-forwardDone

	if err != nil {
		exitErr, ok := err.(*exec.ExitError)
		if !ok {
			return fmt.Errorf("failed to start %s: %w", label, err)
		}
		if code := exitErr.ExitCode(); code >= 0 {
			return fmt.Errorf("%s exited with code %d", label, code)
		}
		return fmt.Errorf("%s was terminated by a signal", label)
	}

	return nil
}
