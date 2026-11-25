package instance

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"time"

	"llamactl/internal/terminal"
)

type backgroundLaunch struct {
	state   instanceState
	path    string
	logPath string
	exited  <-chan error
}

func (launch backgroundLaunch) ref() instanceRef {
	return instanceRef{path: launch.path, state: launch.state}
}

func startBackground(binary string, args []string, model string, port int) (backgroundLaunch, error) {
	return startBackgroundForEngine(binary, args, "", model, port)
}

func startBackgroundForEngine(binary string, args []string, engine, model string, port int) (backgroundLaunch, error) {
	var launch backgroundLaunch
	if err := validatePort(port); err != nil {
		return launch, err
	}
	label := serverLabel(engine)
	err := withStateLock(func(dir string) error {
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
		if err := CheckPortAvailable(port); err != nil {
			return err
		}
		token, err := newLaunchToken()
		if err != nil {
			return err
		}
		path, logPath := instancePaths(dir, port)
		log, err := os.OpenFile(logPath, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0600)
		if err != nil {
			return fmt.Errorf("create instance log: %w", err)
		}
		cmd := exec.Command(binary, args...)
		configureBackgroundCommand(cmd, log)
		startErr := cmd.Start()
		closeErr := log.Close()
		if startErr != nil {
			return errors.Join(fmt.Errorf("launch %s: %w", label, startErr), closeErr)
		}
		exited := make(chan error, 1)
		go func() { exited <- cmd.Wait() }()
		rollback := func(cause error) error {
			killErr := cmd.Process.Kill()
			if errors.Is(killErr, os.ErrProcessDone) {
				killErr = nil
			}
			if killErr != nil {
				return errors.Join(cause, fmt.Errorf("could not terminate child PID %d; it may still be running: %w", cmd.Process.Pid, killErr))
			}
			// Wait reaps the child. Its exit status is expected after rollback.
			<-exited
			return cause
		}
		if closeErr != nil {
			return rollback(fmt.Errorf("close parent log handle: %w", closeErr))
		}
		identity, err := inspectProcess(cmd.Process.Pid)
		if err != nil {
			return rollback(fmt.Errorf("capture %s identity: %w\nLast log lines (%s):\n%s", label, err, logPath, tailFile(logPath, 20)))
		}
		launch = backgroundLaunch{
			state: instanceState{
				Version: 1, Engine: normalizedEngine(engine), Port: port, Model: model, PID: cmd.Process.Pid, Identity: identity,
				Token: token, Status: "running",
			},
			path: path, logPath: logPath, exited: exited,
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
		if _, err := matchingProcess(current.state); err != nil {
			if errors.Is(err, errProcessNotFound) {
				return errors.Join(fmt.Errorf("instance on port %d exited during startup", ref.state.Port), removeState(ref.path))
			}
			return fmt.Errorf("verify startup identity: %w", err)
		}
		return nil
	})
}

// Stop terminates only the managed background instance on port.
func Stop(port int) (err error) {
	if err := validatePort(port); err != nil {
		return err
	}
	var ref instanceRef
	err = withStateLock(func(dir string) error {
		existing, err := findInstance(dir, port)
		if err != nil {
			return err
		}
		if existing == nil {
			return fmt.Errorf("no managed background instance found on port %d", port)
		}
		identity, err := matchingProcess(existing.state)
		if errors.Is(err, errProcessNotFound) {
			return errors.Join(fmt.Errorf("no running managed instance on port %d; removing stale state", port), removeState(existing.path))
		}
		if err != nil {
			return fmt.Errorf("inspect instance on port %d: %w", port, err)
		}
		if existing.state.Status == "stopping" {
			owner := existing.state.Stopper
			actual, err := inspectProcess(owner.PID)
			if err == nil && actual == owner.Identity {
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
		label := serverLabel(ref.state.Engine)
		fmt.Printf("%sTerminating %s (PID: %d, Port: %d)...%s\n", terminal.ColorYellow, label, ref.state.PID, port, terminal.ColorReset)
		if err := terminateProcess(ref.state.PID, ref.state.Identity, false); err != nil && !errors.Is(err, errProcessNotFound) {
			existing.state.Status, existing.state.Stopper = "running", nil
			return errors.Join(fmt.Errorf("terminate instance: %w", err), saveState(*existing))
		}
		return nil
	})
	if err != nil {
		return err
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
		return err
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
			return fmt.Errorf("force termination: %w", err)
		}
		exited, err = waitForInstanceExit(ref.state, gracePeriod)
		if err != nil {
			return err
		}
		if !exited {
			return fmt.Errorf("process %d did not exit after forced termination", ref.state.PID)
		}
	}
	if err := cleanupInstance(ref); err != nil {
		return err
	}
	fmt.Printf("%s%s (PID: %d, Port: %d) terminated.%s\n", terminal.ColorGreen, label, ref.state.PID, port, terminal.ColorReset)
	return nil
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
