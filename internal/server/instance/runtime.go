package instance

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"time"

	"llamactl/internal/terminal"
)

const (
	// readyTimeout bounds how long a background launch waits for the model to load.
	readyTimeout = 5 * time.Minute
	// stopGracePeriod is how long Stop waits after SIGTERM before sending SIGKILL.
	stopGracePeriod       = 10 * time.Second
	splashStopGracePeriod = 20 * time.Second
	modelLookupTimeout    = time.Second
)

// LaunchOptions configures engine-specific background startup behavior.
type LaunchOptions struct {
	Engine     string
	HealthPath string
	Model      string
	CtxSize    int
	Port       int
}

func stopGracePeriodForEngine(engine string) time.Duration {
	if normalizedEngine(engine) == "splash" {
		return splashStopGracePeriod
	}
	return stopGracePeriod
}

func clientURL(port int) string {
	return fmt.Sprintf("http://localhost:%d", port)
}

// LookupModelName queries the server's /v1/models endpoint and returns the first model ID.
func LookupModelName(port int) string {
	return lookupModelNameAt(clientURL(port))
}

func lookupModelName(port int) string {
	return LookupModelName(port)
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

// LaunchBackground starts llama-server detached from llamactl and waits until it is ready or has failed.
func LaunchBackground(binary string, args []string, model string, ctxSize, port int) error {
	return LaunchBackgroundWithOptions(binary, args, LaunchOptions{
		Engine:     "llama.cpp",
		HealthPath: "/health",
		Model:      model,
		CtxSize:    ctxSize,
		Port:       port,
	})
}

// LaunchBackgroundWithOptions starts the configured engine detached from llamactl and waits until it is ready or has failed.
func LaunchBackgroundWithOptions(binary string, args []string, opts LaunchOptions) error {
	engine := normalizedEngine(opts.Engine)
	label := serverLabel(engine)
	healthPath := opts.HealthPath
	if healthPath == "" {
		healthPath = "/health"
	}

	launch, err := startBackgroundForEngine(binary, args, engine, opts.Model, opts.Port)
	if err != nil {
		return err
	}
	fmt.Printf("%s%s started (PID: %d), waiting for it to become ready...%s\n", terminal.ColorGray, label, launch.state.PID, terminal.ColorReset)

	ready, err := waitUntilReadyAt(clientURL(opts.Port), healthPath, label, launch.exited, readyTimeout)
	if err != nil {
		return errors.Join(
			fmt.Errorf("%w\nLast log lines (%s):\n%s", err, launch.logPath, tailFile(launch.logPath, 20)),
			cleanupInstance(launch.ref()),
		)
	}
	if err := verifyLaunch(launch.ref()); err != nil {
		return err
	}
	if ready {
		fmt.Printf("%s%s is ready.%s\n", terminal.ColorGreen, label, terminal.ColorReset)
	} else {
		fmt.Printf("%s%s is still loading after %s; progress is in %s%s\n", terminal.ColorYellow, label, readyTimeout, launch.logPath, terminal.ColorReset)
	}

	// Print summary info
	fmt.Printf("\n%s  Engine:      %s%s\n", terminal.ColorCyan, engine, terminal.ColorReset)
	fmt.Printf("%s  Model:       %s%s\n", terminal.ColorCyan, opts.Model, terminal.ColorReset)
	if opts.CtxSize > 0 {
		fmt.Printf("%s  ContextSize: %d%s\n", terminal.ColorCyan, opts.CtxSize, terminal.ColorReset)
	} else {
		fmt.Printf("%s  ContextSize: %s default%s\n", terminal.ColorCyan, label, terminal.ColorReset)
	}
	fmt.Printf("%s  Port:        %d%s\n", terminal.ColorCyan, opts.Port, terminal.ColorReset)
	fmt.Printf("%s  Client:      %s%s\n", terminal.ColorCyan, clientURL(opts.Port), terminal.ColorReset)
	fmt.Printf("%s  Log:         %s%s\n", terminal.ColorCyan, launch.logPath, terminal.ColorReset)

	return nil
}

// waitUntilReady polls the default health endpoint until it returns OK, the process exits, or the timeout passes.
func waitUntilReady(baseURL string, exited <-chan error, timeout time.Duration) (bool, error) {
	return waitUntilReadyAt(baseURL, "/health", "llama-server", exited, timeout)
}

// waitUntilReadyAt polls healthPath until it returns OK, the process exits, or the timeout passes.
func waitUntilReadyAt(baseURL, healthPath, label string, exited <-chan error, timeout time.Duration) (bool, error) {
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
			return false, fmt.Errorf("%s exited during startup: %w", label, err)
		case <-ticker.C:
			if isHealthyAt(client, baseURL, healthPath) {
				return true, nil
			}
			if time.Now().After(deadline) {
				return false, nil
			}
		}
	}
}

func isHealthy(client *http.Client, baseURL string) bool {
	return isHealthyAt(client, baseURL, "/health")
}

func isHealthyAt(client *http.Client, baseURL, healthPath string) bool {
	resp, err := client.Get(baseURL + healthPath)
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

// LaunchForeground launches llama-server in the foreground (blocking)
func LaunchForeground(binary string, args []string) error {
	return LaunchForegroundForEngine("llama.cpp", binary, args)
}

// LaunchForegroundForEngine launches the specified engine in the foreground (blocking).
func LaunchForegroundForEngine(engine, binary string, args []string) error {
	label := serverLabel(engine)
	fmt.Printf("%sLaunching %s (foreground)...%s\n", terminal.ColorGray, label, terminal.ColorReset)

	cmd := exec.Command(binary, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Run(); err != nil {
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
