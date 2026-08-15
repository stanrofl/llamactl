//go:build !windows

package server

import "os/exec"

func configureBackgroundCommand(cmd *exec.Cmd) {
	cmd.Stdin = nil
	cmd.Stdout = nil
	cmd.Stderr = nil
}
