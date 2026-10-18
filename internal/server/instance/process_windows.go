//go:build windows

package instance

import (
	"os"
	"os/exec"
	"syscall"
)

// configureBackgroundCommand hides the console window and sends llama-server output to logFile.
func configureBackgroundCommand(cmd *exec.Cmd, logFile *os.File) {
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: 0x00000008,
	}
}
