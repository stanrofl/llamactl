//go:build !windows

package instance

import (
	"errors"
	"os"
	"os/exec"
	"syscall"

	"golang.org/x/sys/unix"
)

// configureBackgroundCommand detaches llama-server into its own session with stdio discarded.
func configureBackgroundCommand(cmd *exec.Cmd) {
	cmd.Stdin = nil
	cmd.Stdout = nil
	cmd.Stderr = nil
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}

func killLaunchedProcess(cmd *exec.Cmd) error {
	if cmd == nil || cmd.Process == nil {
		return nil
	}
	pid := cmd.Process.Pid
	if pgid, err := unix.Getpgid(pid); err == nil && pgid == pid {
		if killErr := unix.Kill(-pid, unix.SIGKILL); killErr != nil && !errors.Is(killErr, unix.ESRCH) {
			return killErr
		}
		return nil
	}
	err := cmd.Process.Kill()
	if errors.Is(err, os.ErrProcessDone) {
		return nil
	}
	return err
}

func foregroundSignals() []os.Signal {
	return []os.Signal{os.Interrupt, syscall.SIGTERM}
}

func forwardForegroundSignal(proc *os.Process, sig os.Signal) {
	if proc != nil {
		_ = proc.Signal(sig)
	}
}
