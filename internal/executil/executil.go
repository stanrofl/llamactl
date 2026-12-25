package executil

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"llamactl/internal/terminal"
)

type CommandRunner func(name string, args ...string) error
type CommandOutputRunner func(name string, args ...string) (string, error)
type PathLookup func(file string) (string, error)

func ExecuteCommand(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func ExecuteCommandOutput(name string, args ...string) (string, error) {
	output, err := exec.Command(name, args...).Output()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && len(exitErr.Stderr) > 0 {
			if len(output) == 0 {
				return string(exitErr.Stderr), err
			}
			return string(output) + "\n" + string(exitErr.Stderr), err
		}
	}
	return string(output), err
}

func RunCommand(runner CommandRunner, name string, args ...string) error {
	commandLine := strings.Join(append([]string{name}, args...), " ")
	fmt.Printf("%s> %s%s\n", terminal.ColorGray, commandLine, terminal.ColorReset)
	if err := runner(name, args...); err != nil {
		return fmt.Errorf("command %q failed: %w", commandLine, err)
	}
	return nil
}

func RunCommandOutput(runner CommandOutputRunner, name string, args ...string) (string, error) {
	commandLine := strings.Join(append([]string{name}, args...), " ")
	fmt.Printf("%s> %s%s\n", terminal.ColorGray, commandLine, terminal.ColorReset)
	output, err := runner(name, args...)
	if err != nil {
		if detail := strings.TrimSpace(output); detail != "" {
			return "", fmt.Errorf("command %q failed: %w: %s", commandLine, err, detail)
		}
		return "", fmt.Errorf("command %q failed: %w", commandLine, err)
	}
	return strings.TrimSpace(output), nil
}

func HomeDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("find home directory: %w", err)
	}
	if home == "" {
		return "", errors.New("home directory is not set")
	}
	return home, nil
}

func ValidateGitCheckout(repoDir, label string) error {
	info, err := os.Stat(repoDir)
	if err != nil {
		return fmt.Errorf("%s checkout not found at %s: %w", label, repoDir, err)
	}
	if !info.IsDir() {
		return fmt.Errorf("%s checkout path is not a directory: %s", label, repoDir)
	}
	if _, err := os.Stat(filepath.Join(repoDir, ".git")); err != nil {
		return fmt.Errorf("path is not a git checkout: %s", repoDir)
	}
	return nil
}

func ValidateRegularFile(path string) error {
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("not a regular file: %s", path)
	}
	return nil
}

func ResolveGitCommit(repoDir, commit, label string, runner CommandOutputRunner) (string, error) {
	resolved, err := RunCommandOutput(runner, "git", "-C", repoDir, "rev-parse", "--verify", "--end-of-options", commit+"^{commit}")
	if err != nil {
		return "", fmt.Errorf("resolve %s commit %q: %w", label, commit, err)
	}
	if resolved == "" {
		return "", fmt.Errorf("resolve %s commit %q: git returned an empty commit hash", label, commit)
	}
	return resolved, nil
}
