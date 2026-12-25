package splash

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"

	"llamactl/internal/executil"
	"llamactl/internal/terminal"
)

const (
	splashRepositoryURL = "https://github.com/incoai/splash.git"
	splashBranch        = "main"
	splashBrewFormula   = "incoai/tap/splash"
)

type sourceBuildPlan struct {
	envArgs   []string
	buildArgs []string
}

func sourceBuildPlanForPlatform(goos, goarch string, paths splashPaths) (sourceBuildPlan, error) {
	if !isSupportedPlatform(goos, goarch) {
		return sourceBuildPlan{}, fmt.Errorf("building splash is only supported on Apple Silicon (darwin/arm64), not %s/%s", goos, goarch)
	}
	return sourceBuildPlan{
		envArgs: []string{
			"-C", paths.repoDir,
			"platform-check",
			"install-environment",
		},
		buildArgs: []string{
			"-C", paths.repoDir,
			"-j4",
			"all",
		},
	}, nil
}

func checkSourceBuildTooling(lookPath executil.PathLookup, outputRunner executil.CommandOutputRunner) string {
	if _, err := lookPath("xcrun"); err != nil {
		return "Xcode with Metal tools is required (missing xcrun)"
	}
	for _, tool := range []string{"clang++", "metal", "metallib"} {
		if _, err := outputRunner("xcrun", "-sdk", "macosx", "-f", tool); err != nil {
			return fmt.Sprintf("Xcode with Metal tools is required (missing %s)", tool)
		}
	}
	if _, err := lookPath("make"); err != nil {
		return "make is required to build Splash from source"
	}
	pythonFound := false
	for _, candidate := range []string{"python3.13", "python3", "python3.12", "python3.14"} {
		if _, err := lookPath(candidate); err != nil {
			continue
		}
		if _, err := outputRunner(candidate, "-c", "import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 15)))"); err == nil {
			pythonFound = true
			break
		}
	}
	if !pythonFound {
		return "Python 3.12, 3.13, or 3.14 is required to build Splash from source"
	}
	return ""
}

func buildSplash(paths splashPaths, goos, goarch string, runner executil.CommandRunner) error {
	plan, err := sourceBuildPlanForPlatform(goos, goarch, paths)
	if err != nil {
		return err
	}
	fmt.Printf("%sSetting up Splash Python environment...%s\n", terminal.ColorBlue, terminal.ColorReset)
	if err := executil.RunCommand(runner, "make", plan.envArgs...); err != nil {
		return fmt.Errorf("prepare splash environment: %w", err)
	}
	fmt.Printf("%sBuilding Splash Metal engine...%s\n", terminal.ColorBlue, terminal.ColorReset)
	if err := executil.RunCommand(runner, "make", plan.buildArgs...); err != nil {
		return fmt.Errorf("build splash: %w", err)
	}
	if err := validateInstalledArtifacts(paths); err != nil {
		return fmt.Errorf("splash build completed but required artifacts were not found: %w", err)
	}
	return nil
}

func installSplashHomebrew(missingReason string, runner executil.CommandRunner, outputRunner executil.CommandOutputRunner, lookPath executil.PathLookup) error {
	if _, err := lookPath("brew"); err != nil {
		return fmt.Errorf("%s, and Homebrew ('brew') was not found for fallback installation", missingReason)
	}
	fmt.Printf("%s%s; falling back to Homebrew (%s)...%s\n", terminal.ColorYellow, missingReason, splashBrewFormula, terminal.ColorReset)
	if err := executil.RunCommand(runner, "brew", "install", splashBrewFormula); err != nil {
		return fmt.Errorf("install splash via Homebrew: %w", err)
	}
	prefix, err := detectHomebrewPrefix(lookPath, outputRunner)
	if err != nil {
		return fmt.Errorf("locate Homebrew prefix after splash install: %w", err)
	}
	brewPaths := homebrewSplashPathsForPrefix(prefix)
	if err := validateHomebrewArtifacts(brewPaths); err != nil {
		return fmt.Errorf("Homebrew splash installation is incomplete: %w", err)
	}
	fmt.Printf("%ssplash installed successfully via Homebrew.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}

// Install installs Splash from source on Apple Silicon, falling back to Homebrew if build tooling is insufficient.
func Install() error {
	paths, err := currentSplashPaths()
	if err != nil {
		return err
	}
	return installSplashWithTooling(paths, runtime.GOOS, runtime.GOARCH, executil.ExecuteCommand, executil.ExecuteCommandOutput, exec.LookPath)
}

func installSplashWithTooling(paths splashPaths, goos, goarch string, runner executil.CommandRunner, outputRunner executil.CommandOutputRunner, lookPath executil.PathLookup) error {
	if _, err := sourceBuildPlanForPlatform(goos, goarch, paths); err != nil {
		return err
	}
	if missingReason := checkSourceBuildTooling(lookPath, outputRunner); missingReason != "" {
		return installSplashHomebrew(missingReason, runner, outputRunner, lookPath)
	}
	if err := os.MkdirAll(paths.workspaceDir, 0755); err != nil {
		return fmt.Errorf("create workspace directory %s: %w", paths.workspaceDir, err)
	}

	if _, err := os.Stat(paths.repoDir); errors.Is(err, os.ErrNotExist) {
		fmt.Printf("%sCloning splash into %s...%s\n", terminal.ColorBlue, paths.repoDir, terminal.ColorReset)
		if err := executil.RunCommand(runner, "git", "clone", "--branch", splashBranch, "--single-branch", splashRepositoryURL, paths.repoDir); err != nil {
			return fmt.Errorf("clone splash: %w", err)
		}
	} else if err != nil {
		return fmt.Errorf("inspect splash checkout %s: %w", paths.repoDir, err)
	}
	if err := validateSplashCheckout(paths.repoDir); err != nil {
		return err
	}
	if err := executil.RunCommand(runner, "git", "-C", paths.repoDir, "switch", splashBranch); err != nil {
		return fmt.Errorf("switch splash to %s: %w", splashBranch, err)
	}
	if err := buildSplash(paths, goos, goarch, runner); err != nil {
		return err
	}
	fmt.Printf("%ssplash installed successfully.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}

// Update rebuilds Splash from main or the requested commit/tag, or upgrades the Homebrew installation.
func Update(commit string) error {
	paths, err := currentSplashPaths()
	if err != nil {
		return err
	}
	return updateSplashWithTooling(paths, runtime.GOOS, runtime.GOARCH, commit, executil.ExecuteCommand, executil.ExecuteCommandOutput, exec.LookPath)
}

func updateSplashWithTarget(paths splashPaths, goos, goarch, commit string, runner executil.CommandRunner, outputRunner executil.CommandOutputRunner) error {
	return updateSplashWithState(
		paths,
		goos,
		goarch,
		commit,
		runner,
		outputRunner,
		func(file string) (string, error) {
			if file == "brew" {
				return "", errors.New("not found")
			}
			return "/usr/bin/" + file, nil
		},
		func(executil.PathLookup, executil.CommandOutputRunner) string { return "" },
	)
}

func updateSplashWithTooling(paths splashPaths, goos, goarch, commit string, runner executil.CommandRunner, outputRunner executil.CommandOutputRunner, lookPath executil.PathLookup) error {
	return updateSplashWithState(paths, goos, goarch, commit, runner, outputRunner, lookPath, checkSourceBuildTooling)
}

func updateSplashWithState(paths splashPaths, goos, goarch, commit string, runner executil.CommandRunner, outputRunner executil.CommandOutputRunner, lookPath executil.PathLookup, checkTooling func(executil.PathLookup, executil.CommandOutputRunner) string) error {
	commit = strings.TrimSpace(commit)

	if _, err := sourceBuildPlanForPlatform(goos, goarch, paths); err != nil {
		return err
	}

	sourceInstalled := validateSplashCheckout(paths.repoDir) == nil && validateInstalledArtifacts(paths) == nil
	var brewPaths homebrewSplashPaths
	brewInstalled := false
	if prefix, err := detectHomebrewPrefix(lookPath, outputRunner); err == nil {
		candidate := homebrewSplashPathsForPrefix(prefix)
		if validateHomebrewArtifacts(candidate) == nil {
			brewPaths = candidate
			brewInstalled = true
		}
	}

	if !sourceInstalled && !brewInstalled {
		if err := validateSplashCheckout(paths.repoDir); err != nil {
			return fmt.Errorf("splash is not installed; run 'llamactl install --engine splash': %w", err)
		}
		return validateInstalledArtifacts(paths)
	}

	if sourceInstalled {
		if missingReason := checkTooling(lookPath, outputRunner); missingReason != "" {
			if commit != "" {
				return fmt.Errorf("cannot update splash to commit %q: %s", commit, missingReason)
			}
			if brewInstalled {
				return fmt.Errorf("cannot rebuild active source splash installation at %s: %s (install the missing build tools or remove the source checkout to use Homebrew splash)", paths.repoDir, missingReason)
			}
			return fmt.Errorf("cannot rebuild splash from source: %s", missingReason)
		}

		if commit == "" {
			fmt.Printf("%sUpdating splash on %s...%s\n", terminal.ColorBlue, splashBranch, terminal.ColorReset)
			if err := executil.RunCommand(runner, "git", "-C", paths.repoDir, "switch", splashBranch); err != nil {
				return fmt.Errorf("switch splash to %s: %w", splashBranch, err)
			}
			if err := executil.RunCommand(runner, "git", "-C", paths.repoDir, "pull", "--ff-only", "origin", splashBranch); err != nil {
				return fmt.Errorf("pull splash %s: %w", splashBranch, err)
			}
		} else {
			fmt.Printf("%sFetching splash %s history...%s\n", terminal.ColorBlue, splashBranch, terminal.ColorReset)
			if err := executil.RunCommand(runner, "git", "-C", paths.repoDir, "fetch", "--tags", "origin", splashBranch); err != nil {
				return fmt.Errorf("fetch splash %s: %w", splashBranch, err)
			}
			resolvedCommit, err := executil.ResolveGitCommit(paths.repoDir, commit, "splash", outputRunner)
			if err != nil {
				return err
			}
			fmt.Printf("%sUsing splash commit %s%s\n", terminal.ColorCyan, resolvedCommit, terminal.ColorReset)
			if err := executil.RunCommand(runner, "git", "-C", paths.repoDir, "switch", "--detach", resolvedCommit); err != nil {
				return fmt.Errorf("check out splash commit %s: %w", resolvedCommit, err)
			}
		}
		if err := buildSplash(paths, goos, goarch, runner); err != nil {
			return err
		}
		fmt.Printf("%ssplash update complete.%s\n", terminal.ColorGreen, terminal.ColorReset)
		return nil
	}

	if commit != "" {
		return errors.New("updating splash to a specific --commit requires a source installation (Homebrew only tracks releases)")
	}
	fmt.Printf("%sUpdating splash via Homebrew (%s)...%s\n", terminal.ColorBlue, splashBrewFormula, terminal.ColorReset)
	return updateSplashHomebrew(brewPaths, runner)
}

func updateSplashHomebrew(brewPaths homebrewSplashPaths, runner executil.CommandRunner) error {
	if err := executil.RunCommand(runner, "brew", "upgrade", splashBrewFormula); err != nil {
		return fmt.Errorf("upgrade splash via Homebrew: %w", err)
	}
	if err := validateHomebrewArtifacts(brewPaths); err != nil {
		return fmt.Errorf("Homebrew splash upgrade is incomplete: %w", err)
	}
	fmt.Printf("%ssplash update complete.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}
