package instance

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"llamactl/internal/terminal"
)

type backgroundLaunch struct {
	state  instanceState
	path   string
	exited <-chan error
}

func (launch backgroundLaunch) ref() instanceRef {
	return instanceRef{path: launch.path, state: launch.state}
}

func ensurePortAvailableLocked(dir string, port int) error {
	existing, err := findInstance(dir, port)
	if err != nil {
		return err
	}
	if existing != nil {
		if _, err := matchingProcess(existing.state); err == nil {
			return fmt.Errorf("a managed %s is already running on port %d (PID %d)", serverLabel(existing.state.Engine), port, existing.state.PID)
		} else if !errors.Is(err, errProcessNotFound) {
			return fmt.Errorf("inspect existing instance on port %d: %w", port, err)
		}
		if err := removeState(existing.path); err != nil {
			return err
		}
	}
	return CheckPortAvailable(port)
}

// CheckPortReadyForLaunch verifies under the state lock that no managed instance
// owns port (cleaning up stale state) and that port is available to bind.
func CheckPortReadyForLaunch(port int) error {
	if err := validatePort(port); err != nil {
		return err
	}
	return withStateLock(func(dir string) error {
		return ensurePortAvailableLocked(dir, port)
	})
}

func startBackgroundForEngine(binary string, args []string, opts LaunchOptions) (backgroundLaunch, error) {
	var launch backgroundLaunch
	if err := validatePort(opts.Port); err != nil {
		return launch, err
	}
	if opts.CtxSize < 0 {
		return launch, fmt.Errorf("context size %d must be non-negative", opts.CtxSize)
	}
	label := serverLabel(opts.Engine)
	err := withStateLock(func(dir string) error {
		if err := ensurePortAvailableLocked(dir, opts.Port); err != nil {
			return err
		}
		token, err := newLaunchToken()
		if err != nil {
			return err
		}
		path := instancePath(dir, opts.Port)
		cmd := exec.Command(binary, args...)
		configureBackgroundCommand(cmd)
		if err := cmd.Start(); err != nil {
			return fmt.Errorf("launch %s: %w", label, err)
		}
		rollback := func(cause error) error {
			if killErr := killLaunchedProcess(cmd); killErr != nil {
				return errors.Join(cause, fmt.Errorf("could not terminate child PID %d; it may still be running: %w", cmd.Process.Pid, killErr))
			}
			// Reap the child synchronously before returning so its PID is not leaked as a zombie.
			_ = cmd.Wait()
			return cause
		}
		// Keep the child unreaped until identity capture and state persistence finish so its PID cannot be reused.
		identity, err := inspectProcess(cmd.Process.Pid)
		if err != nil {
			return rollback(fmt.Errorf("capture %s identity: %w", label, err))
		}
		launch = backgroundLaunch{
			state: instanceState{
				Version: 1, Engine: normalizedEngine(opts.Engine), Port: opts.Port, Model: opts.Model, ContextSize: opts.CtxSize, PID: cmd.Process.Pid, Identity: identity,
				Token: token, Status: "running",
			},
			path: path,
		}
		if err := saveState(launch.ref()); err != nil {
			rollbackErr := rollback(err)
			_, inspectErr := matchingProcess(launch.state)
			if errors.Is(inspectErr, errProcessNotFound) {
				return errors.Join(rollbackErr, removeState(path))
			}
			if inspectErr != nil {
				return errors.Join(rollbackErr, fmt.Errorf("inspect child after failed rollback: %w", inspectErr))
			}
			return rollbackErr
		}
		exited := make(chan error, 1)
		go func() { exited <- cmd.Wait() }()
		launch.exited = exited
		return nil
	})
	return launch, err
}

func verifyLaunch(ref instanceRef) error {
	return withStateLock(func(string) error {
		current, err := ownedState(ref)
		if err != nil {
			return err
		}
		if current == nil || current.state.Status != "running" {
			return fmt.Errorf("instance on port %d was stopped or replaced during startup", ref.state.Port)
		}
		identity, err := matchingProcess(current.state)
		if err != nil {
			if errors.Is(err, errProcessNotFound) {
				return errors.Join(fmt.Errorf("instance on port %d exited during startup", ref.state.Port), removeState(ref.path))
			}
			return fmt.Errorf("verify startup identity: %w", err)
		}
		if identity != current.state.Identity {
			current.state.Identity = identity
			return saveState(*current)
		}
		return nil
	})
}

// Stop terminates only the managed background instance on port.
func Stop(port int) error {
	_, err := stopInstance(port, "")
	return err
}

// StopIfOwned terminates the managed background instance on port only if its launch token matches token.
// It returns (false, nil) when the instance is already gone, replaced, or its process has already exited.
func StopIfOwned(port int, token string) (bool, error) {
	if err := validatePort(port); err != nil {
		return false, err
	}
	token = strings.TrimSpace(token)
	if token == "" {
		return false, errors.New("launch identity token is required")
	}
	return stopInstance(port, token)
}

func stopInstance(port int, expectedToken string) (stopped bool, err error) {
	if err := validatePort(port); err != nil {
		return false, err
	}
	var ref instanceRef
	var shouldStop bool
	err = withStateLock(func(dir string) error {
		existing, err := findInstance(dir, port)
		if err != nil {
			return err
		}
		if existing == nil {
			if expectedToken != "" {
				return nil
			}
			return fmt.Errorf("no managed background instance found on port %d", port)
		}
		if expectedToken != "" && existing.state.Token != expectedToken {
			return nil
		}
		identity, err := matchingProcess(existing.state)
		if errors.Is(err, errProcessNotFound) {
			removeErr := removeState(existing.path)
			if expectedToken != "" {
				return removeErr
			}
			return errors.Join(fmt.Errorf("no running managed instance on port %d; removing stale state", port), removeErr)
		}
		if err != nil {
			return fmt.Errorf("inspect instance on port %d: %w", port, err)
		}
		if existing.state.Status == "stopping" {
			owner := existing.state.Stopper
			actual, err := inspectProcessForMatch(owner.PID, owner.Identity)
			if err == nil && sameProcessIdentity(owner.Identity, actual) {
				return fmt.Errorf("instance on port %d is already stopping", port)
			}
			if err != nil && !errors.Is(err, errProcessNotFound) {
				return fmt.Errorf("inspect previous stop operation: %w", err)
			}
		}
		if existing.state.Legacy {
			fmt.Printf("%sWarning: legacy instance on port %d has weaker PID-reuse verification; its original creation identity was not recorded.%s\n", terminal.ColorYellow, port, terminal.ColorReset)
		}
		if existing.state.Version == 0 {
			token, err := newLaunchToken()
			if err != nil {
				return err
			}
			existing.state.Version = 1
			existing.state.Token = token
			existing.state.Identity = identity
		}
		stopperIdentity, err := inspectProcess(os.Getpid())
		if err != nil {
			return fmt.Errorf("capture stop operation identity: %w", err)
		}
		existing.state.Status = "stopping"
		existing.state.Stopper = &processOwner{PID: os.Getpid(), Identity: stopperIdentity}
		if err := saveState(*existing); err != nil {
			return err
		}
		ref = *existing
		shouldStop = true
		label := serverLabel(ref.state.Engine)
		fmt.Printf("%sTerminating %s (PID: %d, Port: %d)...%s\n", terminal.ColorYellow, label, ref.state.PID, port, terminal.ColorReset)
		if err := terminateProcess(ref.state.PID, ref.state.Identity, false); err != nil && !errors.Is(err, errProcessNotFound) {
			existing.state.Status, existing.state.Stopper = "running", nil
			return errors.Join(fmt.Errorf("terminate instance: %w", err), saveState(*existing))
		}
		return nil
	})
	if err != nil {
		return false, err
	}
	if !shouldStop {
		return false, nil
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, resetStopping(ref))
		}
	}()
	label := serverLabel(ref.state.Engine)
	gracePeriod := stopGracePeriodForEngine(ref.state.Engine)
	exited, err := waitForInstanceExit(ref.state, gracePeriod)
	if err != nil {
		return false, err
	}
	if !exited {
		fmt.Printf("%s%s did not exit within %s, forcing termination.%s\n", terminal.ColorYellow, label, gracePeriod, terminal.ColorReset)
		if err := withStateLock(func(string) error {
			current, err := ownedState(ref)
			if err != nil || current == nil {
				return err
			}
			err = terminateProcess(ref.state.PID, ref.state.Identity, true)
			if errors.Is(err, errProcessNotFound) {
				return nil
			}
			return err
		}); err != nil {
			return false, fmt.Errorf("force termination: %w", err)
		}
		exited, err = waitForInstanceExit(ref.state, gracePeriod)
		if err != nil {
			return false, err
		}
		if !exited {
			return false, fmt.Errorf("process %d did not exit after forced termination", ref.state.PID)
		}
	}
	if err := cleanupInstance(ref); err != nil {
		return false, err
	}
	fmt.Printf("%s%s (PID: %d, Port: %d) terminated.%s\n", terminal.ColorGreen, label, ref.state.PID, port, terminal.ColorReset)
	return true, nil
}

func resetStopping(ref instanceRef) error {
	return withStateLock(func(string) error {
		current, err := ownedState(ref)
		if err != nil || current == nil {
			return err
		}
		current.state.Status, current.state.Stopper = "running", nil
		return saveState(*current)
	})
}

func waitForInstanceExit(state instanceState, timeout time.Duration) (bool, error) {
	deadline := time.Now().Add(timeout)
	for {
		_, err := matchingProcess(state)
		if errors.Is(err, errProcessNotFound) {
			return true, nil
		}
		if err != nil {
			return false, fmt.Errorf("inspect terminating process %d: %w", state.PID, err)
		}
		if time.Now().After(deadline) {
			return false, nil
		}
		time.Sleep(50 * time.Millisecond)
	}
}
