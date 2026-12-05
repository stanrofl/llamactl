//go:build windows

package instance

import (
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
