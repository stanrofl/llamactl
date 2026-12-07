package llamacpp

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"llamactl/internal/executil"
	"llamactl/internal/terminal"
)

type llamaPaths struct {
	workspaceDir string
	repoDir      string
	buildDir     string
	binDir       string
	serverBinary string
}

func llamaPathsForHome(home, goos string) llamaPaths {
	workspaceDir := filepath.Join(home, "workspace")
	repoDir := filepath.Join(workspaceDir, "llama.cpp")
	buildDir := filepath.Join(repoDir, "build")
	binDir := filepath.Join(buildDir, "bin")
	serverName := "llama-server"
	if goos == "windows" {
		serverName += ".exe"
	}
	return llamaPaths{
		workspaceDir: workspaceDir,
		repoDir:      repoDir,
		buildDir:     buildDir,
		binDir:       binDir,
		serverBinary: filepath.Join(binDir, serverName),
	}
}

func currentLlamaPaths() (llamaPaths, error) {
	home, err := executil.HomeDir()
	if err != nil {
		return llamaPaths{}, err
	}
	return llamaPathsForHome(home, runtime.GOOS), nil
}

func validateLlamaCheckout(repoDir string) error {
	return executil.ValidateGitCheckout(repoDir, "llama.cpp")
}

func validateServerBinary(path string) error {
	return executil.ValidateRegularFile(path)
}

func managedServerBinary() (string, error) {
	paths, err := currentLlamaPaths()
	if err != nil {
		return "", err
	}
	if err := validateServerBinary(paths.serverBinary); err != nil {
		return "", fmt.Errorf("llama-server is not installed at %s; run 'llamactl install': %w", paths.serverBinary, err)
	}
	return paths.serverBinary, nil
}

// IsInstalled reports whether a managed llama.cpp checkout and binary exist.
func IsInstalled() bool {
	paths, err := currentLlamaPaths()
	if err != nil {
		return false
	}
	if err := validateLlamaCheckout(paths.repoDir); err != nil {
		return false
	}
	return validateServerBinary(paths.serverBinary) == nil
}

func readServerVersion(serverBinary string) (string, error) {
	cmd := exec.Command(serverBinary, "--version")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(output)), nil
}

// LlamaServerVersion returns the full output of the managed llama-server --version command.
func LlamaServerVersion() (string, error) {
	serverBinary, err := managedServerBinary()
	if err != nil {
		return "", err
	}
	version, err := readServerVersion(serverBinary)
	if err != nil {
		return "", fmt.Errorf("could not retrieve llama-server version: %w", err)
	}
	return version, nil
}

// CheckServerInstalled returns the managed llama-server path and prints its version.
func CheckServerInstalled() (string, error) {
	serverBinary, err := managedServerBinary()
	if err != nil {
		return "", err
	}
	version, err := readServerVersion(serverBinary)
	if err != nil {
		fmt.Printf("%sWarning: could not retrieve llama-server version: %v%s\n", terminal.ColorYellow, err, terminal.ColorReset)
		return serverBinary, nil
	}

	// llama-server --version outputs "version: XXX (YYY)\nbuilt with ..." — take only the first line
	lines := strings.SplitN(version, "\n", 2)
	version = strings.TrimPrefix(lines[0], "version: ")
	fmt.Printf("%sllama-server version: %s%s\n", terminal.ColorCyan, version, terminal.ColorReset)
	return serverBinary, nil
}
