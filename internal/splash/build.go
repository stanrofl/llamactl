package splash

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"

	"llamactl/internal/terminal"
)

const splashRepositoryURL = "https://github.com/incoai/splash.git"
const splashBranch = "main"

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

type commandRunner func(name string, args ...string) error
type commandOutputRunner func(name string, args ...string) (string, error)

func executeCommand(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func executeCommandOutput(name string, args ...string) (string, error) {
	output, err := exec.Command(name, args...).CombinedOutput()
	return string(output), err
}

func runCommand(runner commandRunner, name string, args ...string) error {
	commandLine := strings.Join(append([]string{name}, args...), " ")
	fmt.Printf("%s> %s%s\n", terminal.ColorGray, commandLine, terminal.ColorReset)
	if err := runner(name, args...); err != nil {
		return fmt.Errorf("command %q failed: %w", commandLine, err)
	}
	return nil
}

func runCommandOutput(runner commandOutputRunner, name string, args ...string) (string, error) {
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

func buildSplash(paths splashPaths, goos, goarch string, runner commandRunner) error {
	plan, err := sourceBuildPlanForPlatform(goos, goarch, paths)
	if err != nil {
		return err
	}
	fmt.Printf("%sSetting up Splash Python environment...%s\n", terminal.ColorBlue, terminal.ColorReset)
	if err := runCommand(runner, "make", plan.envArgs...); err != nil {
		return fmt.Errorf("prepare splash environment: %w", err)
	}
	fmt.Printf("%sBuilding Splash Metal engine...%s\n", terminal.ColorBlue, terminal.ColorReset)
	if err := runCommand(runner, "make", plan.buildArgs...); err != nil {
		return fmt.Errorf("build splash: %w", err)
	}
	if err := validateInstalledArtifacts(paths); err != nil {
		return fmt.Errorf("splash build completed but required artifacts were not found: %w", err)
	}
	return nil
}

// Install clones Splash into the managed workspace and builds it from source.
func Install() error {
	paths, err := currentSplashPaths()
	if err != nil {
		return err
	}
	return installSplash(paths, runtime.GOOS, runtime.GOARCH, executeCommand)
}

func installSplash(paths splashPaths, goos, goarch string, runner commandRunner) error {
	if _, err := sourceBuildPlanForPlatform(goos, goarch, paths); err != nil {
		return err
	}
	if err := os.MkdirAll(paths.workspaceDir, 0755); err != nil {
		return fmt.Errorf("create workspace directory %s: %w", paths.workspaceDir, err)
	}

	if _, err := os.Stat(paths.repoDir); errors.Is(err, os.ErrNotExist) {
		fmt.Printf("%sCloning splash into %s...%s\n", terminal.ColorBlue, paths.repoDir, terminal.ColorReset)
		if err := runCommand(runner, "git", "clone", "--branch", splashBranch, "--single-branch", splashRepositoryURL, paths.repoDir); err != nil {
			return fmt.Errorf("clone splash: %w", err)
		}
	} else if err != nil {
		return fmt.Errorf("inspect splash checkout %s: %w", paths.repoDir, err)
	}
	if err := validateSplashCheckout(paths.repoDir); err != nil {
		return err
	}
	if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", splashBranch); err != nil {
		return fmt.Errorf("switch splash to %s: %w", splashBranch, err)
	}
	if err := buildSplash(paths, goos, goarch, runner); err != nil {
		return err
	}
	fmt.Printf("%ssplash installed successfully.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}

// Update rebuilds Splash from main or the requested commit/tag.
func Update(commit string) error {
	paths, err := currentSplashPaths()
	if err != nil {
		return err
	}
	return updateSplashWithTarget(paths, runtime.GOOS, runtime.GOARCH, commit, executeCommand, executeCommandOutput)
}

func updateSplash(paths splashPaths, goos, goarch string, runner commandRunner) error {
	return updateSplashWithTarget(paths, goos, goarch, "", runner, executeCommandOutput)
}

func updateSplashWithTarget(paths splashPaths, goos, goarch, commit string, runner commandRunner, outputRunner commandOutputRunner) error {
	commit = strings.TrimSpace(commit)

	if _, err := sourceBuildPlanForPlatform(goos, goarch, paths); err != nil {
		return err
	}
	if err := validateSplashCheckout(paths.repoDir); err != nil {
		return fmt.Errorf("splash is not installed; run 'llamactl install --engine splash': %w", err)
	}
	if err := validateInstalledArtifacts(paths); err != nil {
		return err
	}

	if commit == "" {
		fmt.Printf("%sUpdating splash on %s...%s\n", terminal.ColorBlue, splashBranch, terminal.ColorReset)
		if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", splashBranch); err != nil {
			return fmt.Errorf("switch splash to %s: %w", splashBranch, err)
		}
		if err := runCommand(runner, "git", "-C", paths.repoDir, "pull", "--ff-only", "origin", splashBranch); err != nil {
			return fmt.Errorf("pull splash %s: %w", splashBranch, err)
		}
	} else {
		fmt.Printf("%sFetching splash %s history...%s\n", terminal.ColorBlue, splashBranch, terminal.ColorReset)
		if err := runCommand(runner, "git", "-C", paths.repoDir, "fetch", "--tags", "origin", splashBranch); err != nil {
			return fmt.Errorf("fetch splash %s: %w", splashBranch, err)
		}
		resolvedCommit, err := resolveCommit(paths.repoDir, commit, outputRunner)
		if err != nil {
			return err
		}
		fmt.Printf("%sUsing splash commit %s%s\n", terminal.ColorCyan, resolvedCommit, terminal.ColorReset)
		if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", "--detach", resolvedCommit); err != nil {
			return fmt.Errorf("check out splash commit %s: %w", resolvedCommit, err)
		}
	}
	if err := buildSplash(paths, goos, goarch, runner); err != nil {
		return err
	}
	fmt.Printf("%ssplash update complete.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}

func resolveCommit(repoDir, commit string, runner commandOutputRunner) (string, error) {
	resolved, err := runCommandOutput(runner, "git", "-C", repoDir, "rev-parse", "--verify", "--end-of-options", commit+"^{commit}")
	if err != nil {
		return "", fmt.Errorf("resolve splash commit %q: %w", commit, err)
	}
	if resolved == "" {
		return "", fmt.Errorf("resolve splash commit %q: git returned an empty commit hash", commit)
	}
	return resolved, nil
}
