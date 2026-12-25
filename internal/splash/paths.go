package splash

import (
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"llamactl/internal/executil"
	"llamactl/internal/terminal"
)

type installKind string

const (
	installKindSource   installKind = "source"
	installKindHomebrew installKind = "homebrew"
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

type homebrewSplashPaths struct {
	prefix         string
	libexecDir     string
	pythonBinary   string
	launcherScript string
	engineBinary   string
	metallibFile   string
	releaseFile    string
}

type splashInstallation struct {
	kind           installKind
	repoDir        string
	pythonBinary   string
	launcherScript string
	engineBinary   string
	metallibFile   string
	prefixArgs     []string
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

func homebrewSplashPathsForPrefix(prefix string) homebrewSplashPaths {
	libexecDir := filepath.Join(prefix, "opt", "splash", "libexec")
	return homebrewSplashPaths{
		prefix:         prefix,
		libexecDir:     libexecDir,
		pythonBinary:   filepath.Join(libexecDir, "python", "bin", "python3"),
		launcherScript: filepath.Join(libexecDir, "install", "launcher.py"),
		engineBinary:   filepath.Join(libexecDir, "engine", "splash"),
		metallibFile:   filepath.Join(libexecDir, "engine", "splash.metallib"),
		releaseFile:    filepath.Join(libexecDir, "release.json"),
	}
}

func currentSplashPaths() (splashPaths, error) {
	home, err := executil.HomeDir()
	if err != nil {
		return splashPaths{}, err
	}
	return splashPathsForHome(home), nil
}

func validateSplashCheckout(repoDir string) error {
	return executil.ValidateGitCheckout(repoDir, "splash")
}

func validateRegularFile(path string) error {
	return executil.ValidateRegularFile(path)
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

func validateHomebrewArtifacts(paths homebrewSplashPaths) error {
	for _, check := range []struct {
		label string
		path  string
	}{
		{label: "Splash Python runtime", path: paths.pythonBinary},
		{label: "Splash launcher", path: paths.launcherScript},
		{label: "Splash engine binary", path: paths.engineBinary},
		{label: "Splash Metal library", path: paths.metallibFile},
		{label: "Splash release metadata", path: paths.releaseFile},
	} {
		if err := validateRegularFile(check.path); err != nil {
			return fmt.Errorf("%s is not installed at %s; run 'llamactl install --engine splash': %w", check.label, check.path, err)
		}
	}
	return nil
}

func detectHomebrewPrefix(lookPath executil.PathLookup, outputRunner executil.CommandOutputRunner) (string, error) {
	if _, err := lookPath("brew"); err != nil {
		return "", err
	}
	output, err := outputRunner("brew", "--prefix")
	if err != nil {
		return "", err
	}
	prefix := strings.TrimSpace(output)
	if prefix == "" {
		return "", errors.New("brew --prefix returned an empty path")
	}
	return prefix, nil
}

func findInstalledSplash(paths splashPaths, goos, goarch string, lookPath executil.PathLookup, outputRunner executil.CommandOutputRunner) (splashInstallation, error) {
	if !isSupportedPlatform(goos, goarch) {
		return splashInstallation{}, fmt.Errorf("splash is only supported on Apple Silicon (darwin/arm64), not %s/%s", goos, goarch)
	}
	sourceCheckoutErr := validateSplashCheckout(paths.repoDir)
	sourceArtifactsErr := validateInstalledArtifacts(paths)
	if sourceCheckoutErr == nil && sourceArtifactsErr == nil {
		return splashInstallation{
			kind:           installKindSource,
			repoDir:        paths.repoDir,
			pythonBinary:   paths.pythonBinary,
			launcherScript: paths.launcherScript,
			engineBinary:   paths.engineBinary,
			metallibFile:   paths.metallibFile,
			prefixArgs:     []string{"-u", paths.launcherScript},
		}, nil
	}
	if prefix, err := detectHomebrewPrefix(lookPath, outputRunner); err == nil {
		brewPaths := homebrewSplashPathsForPrefix(prefix)
		if validateHomebrewArtifacts(brewPaths) == nil {
			return splashInstallation{
				kind:           installKindHomebrew,
				pythonBinary:   brewPaths.pythonBinary,
				launcherScript: brewPaths.launcherScript,
				engineBinary:   brewPaths.engineBinary,
				metallibFile:   brewPaths.metallibFile,
				// Pass -B so launcher.py sets PYTHONDONTWRITEBYTECODE=1 and does not write into Homebrew's Cellar.
				prefixArgs: []string{"-B", "-u", brewPaths.launcherScript},
			}, nil
		}
	}
	if sourceArtifactsErr != nil {
		return splashInstallation{}, sourceArtifactsErr
	}
	return splashInstallation{}, fmt.Errorf("splash source checkout is incomplete; run 'llamactl install --engine splash': %w", sourceCheckoutErr)
}

func managedInstallation() (splashInstallation, error) {
	paths, err := currentSplashPaths()
	if err != nil {
		return splashInstallation{}, err
	}
	return findInstalledSplash(paths, runtime.GOOS, runtime.GOARCH, exec.LookPath, executil.ExecuteCommandOutput)
}

// IsInstalled reports whether a managed Splash build (source or Homebrew) exists on this host.
func IsInstalled() bool {
	if !IsSupportedPlatform() {
		return false
	}
	_, err := managedInstallation()
	return err == nil
}

func splashVersionArgs(inst splashInstallation) []string {
	if len(inst.prefixArgs) > 0 {
		return append(append([]string(nil), inst.prefixArgs...), "--version")
	}
	if inst.kind == installKindHomebrew {
		return []string{"-B", inst.launcherScript, "--version"}
	}
	return []string{inst.launcherScript, "--version"}
}

func readSplashVersion(inst splashInstallation) (string, error) {
	cmd := exec.Command(inst.pythonBinary, splashVersionArgs(inst)...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		return "", err
	}
	version := strings.TrimSpace(string(output))
	switch inst.kind {
	case installKindSource:
		if inst.repoDir != "" {
			if commitOut, gitErr := exec.Command("git", "-C", inst.repoDir, "rev-parse", "--short", "HEAD").Output(); gitErr == nil {
				if commit := strings.TrimSpace(string(commitOut)); commit != "" {
					version = fmt.Sprintf("%s (%s)", version, commit)
				}
			}
		}
	case installKindHomebrew:
		version = fmt.Sprintf("%s (homebrew)", version)
	}
	return version, nil
}

// Version returns the managed Splash version string.
func Version() (string, error) {
	inst, err := managedInstallation()
	if err != nil {
		return "", err
	}
	version, err := readSplashVersion(inst)
	if err != nil {
		return "", fmt.Errorf("could not retrieve splash version: %w", err)
	}
	return version, nil
}

func resolveParentDirSymlinks(path string) string {
	dir, err := filepath.EvalSymlinks(filepath.Dir(path))
	if err != nil {
		return path
	}
	return filepath.Join(filepath.Clean(dir), filepath.Base(path))
}

func resolvedLaunchTarget(inst splashInstallation) (string, []string) {
	pythonBinary := resolveParentDirSymlinks(inst.pythonBinary)
	launcherScript := resolveParentDirSymlinks(inst.launcherScript)
	prefixArgs := append([]string(nil), inst.prefixArgs...)
	for index, arg := range prefixArgs {
		if arg == inst.launcherScript {
			prefixArgs[index] = launcherScript
		}
	}
	return pythonBinary, prefixArgs
}

// CheckServerInstalled returns the managed Python executable and launcher prefix args and prints Splash's version.
// Invoking the python runtime directly avoids a /bin/sh -> python executable-change race during process inspection.
func CheckServerInstalled() (string, []string, error) {
	inst, err := managedInstallation()
	if err != nil {
		return "", nil, err
	}
	version, err := readSplashVersion(inst)
	if err != nil {
		fmt.Printf("%sWarning: could not retrieve splash version: %v%s\n", terminal.ColorYellow, err, terminal.ColorReset)
	} else {
		fmt.Printf("%ssplash version: %s%s\n", terminal.ColorCyan, version, terminal.ColorReset)
	}
	binary, prefixArgs := resolvedLaunchTarget(inst)
	return binary, prefixArgs, nil
}
