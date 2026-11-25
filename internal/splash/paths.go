package splash

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"llamactl/internal/terminal"
)

type splashPaths struct {
	workspaceDir   string
	repoDir        string
	venvDir        string
	pythonBinary   string
	launcherScript string
	engineBinary   string
	metallibFile   string
}

// IsSupportedPlatform reports whether the host OS and architecture can run Splash.
func IsSupportedPlatform() bool {
	return isSupportedPlatform(runtime.GOOS, runtime.GOARCH)
}

func isSupportedPlatform(goos, goarch string) bool {
	return goos == "darwin" && goarch == "arm64"
}

func splashPathsForHome(home string) splashPaths {
	workspaceDir := filepath.Join(home, "workspace")
	repoDir := filepath.Join(workspaceDir, "splash")
	venvDir := filepath.Join(repoDir, ".venv")
	return splashPaths{
		workspaceDir:   workspaceDir,
		repoDir:        repoDir,
		venvDir:        venvDir,
		pythonBinary:   filepath.Join(venvDir, "bin", "python"),
		launcherScript: filepath.Join(repoDir, "install", "launcher.py"),
		engineBinary:   filepath.Join(repoDir, "build", "splash"),
		metallibFile:   filepath.Join(repoDir, "build", "splash.metallib"),
	}
}

func currentSplashPaths() (splashPaths, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return splashPaths{}, fmt.Errorf("find home directory: %w", err)
	}
	if home == "" {
		return splashPaths{}, errors.New("home directory is not set")
	}
	return splashPathsForHome(home), nil
}

func validateSplashCheckout(repoDir string) error {
	info, err := os.Stat(repoDir)
	if err != nil {
		return fmt.Errorf("splash checkout not found at %s: %w", repoDir, err)
	}
	if !info.IsDir() {
		return fmt.Errorf("splash checkout path is not a directory: %s", repoDir)
	}
	if _, err := os.Stat(filepath.Join(repoDir, ".git")); err != nil {
		return fmt.Errorf("path is not a git checkout: %s", repoDir)
	}
	return nil
}

func validateRegularFile(path string) error {
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("not a regular file: %s", path)
	}
	return nil
}

func validateInstalledArtifacts(paths splashPaths) error {
	for _, check := range []struct {
		label string
		path  string
	}{
		{label: "Splash Python environment", path: paths.pythonBinary},
		{label: "Splash launcher", path: paths.launcherScript},
		{label: "Splash engine binary", path: paths.engineBinary},
		{label: "Splash Metal library", path: paths.metallibFile},
	} {
		if err := validateRegularFile(check.path); err != nil {
			return fmt.Errorf("%s is not installed at %s; run 'llamactl install --engine splash': %w", check.label, check.path, err)
		}
	}
	return nil
}

func managedLauncher() (string, string, splashPaths, error) {
	if !IsSupportedPlatform() {
		return "", "", splashPaths{}, fmt.Errorf("splash is only supported on Apple Silicon (darwin/arm64), not %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	paths, err := currentSplashPaths()
	if err != nil {
		return "", "", splashPaths{}, err
	}
	if err := validateInstalledArtifacts(paths); err != nil {
		return "", "", splashPaths{}, err
	}
	return paths.pythonBinary, paths.launcherScript, paths, nil
}

// IsInstalled reports whether a managed Splash build exists on this host.
func IsInstalled() bool {
	if !IsSupportedPlatform() {
		return false
	}
	paths, err := currentSplashPaths()
	if err != nil {
		return false
	}
	if err := validateSplashCheckout(paths.repoDir); err != nil {
		return false
	}
	return validateInstalledArtifacts(paths) == nil
}

func readSplashVersion(paths splashPaths) (string, error) {
	cmd := exec.Command(paths.pythonBinary, paths.launcherScript, "--version")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return "", err
	}
	version := strings.TrimSpace(string(output))
	if commitOut, gitErr := exec.Command("git", "-C", paths.repoDir, "rev-parse", "--short", "HEAD").CombinedOutput(); gitErr == nil {
		if commit := strings.TrimSpace(string(commitOut)); commit != "" {
			version = fmt.Sprintf("%s (%s)", version, commit)
		}
	}
	return version, nil
}

// Version returns the managed Splash version string.
func Version() (string, error) {
	_, _, paths, err := managedLauncher()
	if err != nil {
		return "", err
	}
	version, err := readSplashVersion(paths)
	if err != nil {
		return "", fmt.Errorf("could not retrieve splash version: %w", err)
	}
	return version, nil
}

// CheckServerInstalled returns the managed Python executable and launcher prefix args and prints Splash's version.
// Invoking the venv python directly avoids a /bin/sh -> python executable-change race during process inspection.
func CheckServerInstalled() (string, []string, error) {
	pythonBin, launcher, paths, err := managedLauncher()
	if err != nil {
		return "", nil, err
	}
	version, err := readSplashVersion(paths)
	if err != nil {
		fmt.Printf("%sWarning: could not retrieve splash version: %v%s\n", terminal.ColorYellow, err, terminal.ColorReset)
	} else {
		fmt.Printf("%ssplash version: %s%s\n", terminal.ColorCyan, version, terminal.ColorReset)
	}
	return pythonBin, []string{"-u", launcher}, nil
}
