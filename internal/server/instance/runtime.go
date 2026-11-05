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
	stopGracePeriod    = 10 * time.Second
	modelLookupTimeout = time.Second
)

func clientURL(port int) string {
	return fmt.Sprintf("http://localhost:%d", port)
}

func lookupModelName(port int) string {
	client := &http.Client{Timeout: modelLookupTimeout}
	response, err := client.Get(clientURL(port) + "/v1/models")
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

// launchBackground starts llama-server detached from llamactl and waits until it is ready or has failed.
func LaunchBackground(binary string, args []string, model string, ctxSize, port int) error {
	launch, err := startBackground(binary, args, model, port)
	if err != nil {
		return err
	}
	fmt.Printf("%sllama-server started (PID: %d), waiting for it to become ready...%s\n", terminal.ColorGray, launch.state.PID, terminal.ColorReset)

	ready, err := waitUntilReady(clientURL(port), launch.exited, readyTimeout)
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
		fmt.Printf("%sllama-server is ready.%s\n", terminal.ColorGreen, terminal.ColorReset)
	} else {
		fmt.Printf("%sllama-server is still loading after %s; progress is in %s%s\n", terminal.ColorYellow, readyTimeout, launch.logPath, terminal.ColorReset)
	}

	// Print summary info
	fmt.Printf("\n%s  Model:       %s%s\n", terminal.ColorCyan, model, terminal.ColorReset)
	if ctxSize > 0 {
		fmt.Printf("%s  ContextSize: %d%s\n", terminal.ColorCyan, ctxSize, terminal.ColorReset)
	} else {
		fmt.Printf("%s  ContextSize: llama-server default%s\n", terminal.ColorCyan, terminal.ColorReset)
	}
	fmt.Printf("%s  Port:        %d%s\n", terminal.ColorCyan, port, terminal.ColorReset)
	fmt.Printf("%s  Client:      %s%s\n", terminal.ColorCyan, clientURL(port), terminal.ColorReset)
	fmt.Printf("%s  Log:         %s%s\n", terminal.ColorCyan, launch.logPath, terminal.ColorReset)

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
func LaunchForeground(binary string, args []string) error {
	fmt.Printf("%sLaunching llama-server (foreground)...%s\n", terminal.ColorGray, terminal.ColorReset)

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
