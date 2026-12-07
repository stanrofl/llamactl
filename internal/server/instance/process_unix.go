//go:build !windows

package instance

import (
	"os/exec"
	"syscall"
)

// configureBackgroundCommand detaches llama-server into its own session with stdio discarded.
func configureBackgroundCommand(cmd *exec.Cmd) {
	cmd.Stdin = nil
	cmd.Stdout = nil
	cmd.Stderr = nil
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}
