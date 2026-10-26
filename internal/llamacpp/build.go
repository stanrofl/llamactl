package llamacpp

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

const llamaCppRepositoryURL = "https://github.com/ggerganov/llama.cpp.git"
const llamaCppBranch = "master"

type sourceBuildPlan struct {
	configureArgs []string
	buildArgs     []string
}

func sourceBuildPlanForOS(goos string, paths llamaPaths) (sourceBuildPlan, error) {
	backendFlag := ""
	switch goos {
	case "darwin":
		backendFlag = "-DGGML_METAL=ON"
	case "windows", "linux":
		backendFlag = "-DGGML_CUDA=ON"
	default:
		return sourceBuildPlan{}, fmt.Errorf("building llama.cpp is not supported on %s", goos)
	}
	return sourceBuildPlan{
		configureArgs: []string{
			"-U", "OPENSSL_INCLUDE_DIR",
			"-U", "OPENSSL_*_LIBRARY",
			"-U", "LIB_EAY_LIBRARY_*",
			"-U", "SSL_EAY_LIBRARY_*",
			"-S", paths.repoDir,
			"-B", paths.buildDir,
			"-DCMAKE_BUILD_TYPE=Release",
			"-DLLAMA_BUILD_SERVER=ON",
			"-DLLAMA_OPENSSL=ON",
			"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=" + paths.binDir,
			"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=" + paths.binDir,
			backendFlag,
		},
		buildArgs: []string{
			"--build", paths.buildDir,
			"--config", "Release",
			"--target", "llama-server",
			"--parallel",
		},
	}, nil
}

type commandRunner func(name string, args ...string) error

const opensslCheckCMakeLists = `cmake_minimum_required(VERSION 3.14)
project(llamactl_openssl_check NONE)
find_package(OpenSSL 3.0 QUIET COMPONENTS SSL)
if(NOT OpenSSL_FOUND)
    message(FATAL_ERROR "OpenSSL 3.0+ development files not found")
endif()
`

func checkOpenSSLDevelopmentFiles(runner commandRunner) error {
	dir, err := os.MkdirTemp("", "llamactl-openssl-check-")
	if err != nil {
		return fmt.Errorf("prepare OpenSSL check: %w", err)
	}
	defer os.RemoveAll(dir)

	projectPath := filepath.Join(dir, "CMakeLists.txt")
	if err := os.WriteFile(projectPath, []byte(opensslCheckCMakeLists), 0600); err != nil {
		return fmt.Errorf("write OpenSSL check project: %w", err)
	}

	if err := runCommand(runner, "cmake", "-S", dir, "-B", filepath.Join(dir, "build")); err != nil {
		return fmt.Errorf("OpenSSL 3.0 or newer development files are required for llama.cpp HTTPS support; install them or make them discoverable to CMake: %w", err)
	}
	return nil
}

func executeCommand(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func runCommand(runner commandRunner, name string, args ...string) error {
	commandLine := strings.Join(append([]string{name}, args...), " ")
	fmt.Printf("%s> %s%s\n", terminal.ColorGray, commandLine, terminal.ColorReset)
	if err := runner(name, args...); err != nil {
		return fmt.Errorf("command %q failed: %w", commandLine, err)
	}
	return nil
}

func buildLlamaServer(paths llamaPaths, goos string, runner commandRunner) error {
	plan, err := sourceBuildPlanForOS(goos, paths)
	if err != nil {
		return err
	}
	fmt.Printf("%sConfiguring llama.cpp for %s...%s\n", terminal.ColorBlue, goos, terminal.ColorReset)
	if err := runCommand(runner, "cmake", plan.configureArgs...); err != nil {
		return fmt.Errorf("configure llama.cpp: %w", err)
	}
	if err := runCommand(runner, "cmake", plan.buildArgs...); err != nil {
		return fmt.Errorf("build llama-server: %w", err)
	}
	if err := validateServerBinary(paths.serverBinary); err != nil {
		return fmt.Errorf("llama-server build completed but binary was not found at %s: %w", paths.serverBinary, err)
	}
	return nil
}

// Install clones llama.cpp into the managed workspace and builds llama-server.
func Install() error {
	paths, err := currentLlamaPaths()
	if err != nil {
		return err
	}
	return installLlamaCPP(paths, runtime.GOOS, executeCommand)
}

func installLlamaCPP(paths llamaPaths, goos string, runner commandRunner) error {
	if _, err := sourceBuildPlanForOS(goos, paths); err != nil {
		return err
	}
	if err := checkOpenSSLDevelopmentFiles(runner); err != nil {
		return err
	}
	if err := os.MkdirAll(paths.workspaceDir, 0755); err != nil {
		return fmt.Errorf("create workspace directory %s: %w", paths.workspaceDir, err)
	}

	if _, err := os.Stat(paths.repoDir); errors.Is(err, os.ErrNotExist) {
		fmt.Printf("%sCloning llama.cpp into %s...%s\n", terminal.ColorBlue, paths.repoDir, terminal.ColorReset)
		if err := runCommand(runner, "git", "clone", "--branch", llamaCppBranch, "--single-branch", llamaCppRepositoryURL, paths.repoDir); err != nil {
			return fmt.Errorf("clone llama.cpp: %w", err)
		}
	} else if err != nil {
		return fmt.Errorf("inspect llama.cpp checkout %s: %w", paths.repoDir, err)
	}
	if err := validateLlamaCheckout(paths.repoDir); err != nil {
		return err
	}
	if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", llamaCppBranch); err != nil {
		return fmt.Errorf("switch llama.cpp to %s: %w", llamaCppBranch, err)
	}
	if err := buildLlamaServer(paths, goos, runner); err != nil {
		return err
	}
	fmt.Printf("%sllama.cpp installed successfully.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}

// Update fast-forwards the managed master branch and rebuilds llama-server.
func Update() error {
	paths, err := currentLlamaPaths()
	if err != nil {
		return err
	}
	return updateLlamaCPP(paths, runtime.GOOS, executeCommand)
}

func updateLlamaCPP(paths llamaPaths, goos string, runner commandRunner) error {
	if _, err := sourceBuildPlanForOS(goos, paths); err != nil {
		return err
	}
	if err := validateLlamaCheckout(paths.repoDir); err != nil {
		return fmt.Errorf("llama.cpp is not installed; run 'llamactl install': %w", err)
	}
	if err := validateServerBinary(paths.serverBinary); err != nil {
		return fmt.Errorf("llama-server is not installed at %s; run 'llamactl install': %w", paths.serverBinary, err)
	}
	if err := checkOpenSSLDevelopmentFiles(runner); err != nil {
		return err
	}

	fmt.Printf("%sUpdating llama.cpp on %s...%s\n", terminal.ColorBlue, llamaCppBranch, terminal.ColorReset)
	if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", llamaCppBranch); err != nil {
		return fmt.Errorf("switch llama.cpp to %s: %w", llamaCppBranch, err)
	}
	if err := runCommand(runner, "git", "-C", paths.repoDir, "pull", "--ff-only", "origin", llamaCppBranch); err != nil {
		return fmt.Errorf("pull llama.cpp %s: %w", llamaCppBranch, err)
	}
	if err := buildLlamaServer(paths, goos, runner); err != nil {
		return err
	}
	fmt.Printf("%sllama.cpp update complete.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}
