//go:build !windows

package instance

import (
	"os"
	"os/exec"
	"syscall"
)

// configureBackgroundCommand detaches llama-server into its own session with output sent to logFile.
func configureBackgroundCommand(cmd *exec.Cmd, logFile *os.File) {
	cmd.Stdin = nil
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}
