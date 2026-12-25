//go:build windows

package instance

import (
	"errors"
	"os"
	"os/exec"
	"syscall"
)

// configureBackgroundCommand hides the console window and discards llama-server stdio.
func configureBackgroundCommand(cmd *exec.Cmd) {
	cmd.Stdin = nil
	cmd.Stdout = nil
	cmd.Stderr = nil
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: 0x00000008,
	}
}

func killLaunchedProcess(cmd *exec.Cmd) error {
	if cmd == nil || cmd.Process == nil {
		return nil
	}
	err := cmd.Process.Kill()
	if errors.Is(err, os.ErrProcessDone) {
		return nil
	}
	return err
}

func foregroundSignals() []os.Signal {
	return []os.Signal{os.Interrupt}
}

func forwardForegroundSignal(proc *os.Process, sig os.Signal) {
	// Windows delivers console Ctrl+C to the process group and os.Process.Signal does not support os.Interrupt.
}
