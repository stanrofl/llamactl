package llamacpp

import (
	"errors"
	"fmt"
	"math/bits"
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
type commandOutputRunner func(name string, args ...string) (string, error)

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

// Update rebuilds llama-server from master or the requested commit/build number.
func Update(commit string, buildNumber *int) error {
	paths, err := currentLlamaPaths()
	if err != nil {
		return err
	}
	return updateLlamaCPPWithTarget(paths, runtime.GOOS, commit, buildNumber, executeCommand, executeCommandOutput)
}

func updateLlamaCPP(paths llamaPaths, goos string, runner commandRunner) error {
	return updateLlamaCPPWithTarget(paths, goos, "", nil, runner, executeCommandOutput)
}

func updateLlamaCPPWithTarget(paths llamaPaths, goos, commit string, buildNumber *int, runner commandRunner, outputRunner commandOutputRunner) error {
	commit = strings.TrimSpace(commit)
	if commit != "" && buildNumber != nil {
		return errors.New("update accepts either a commit hash or a build number, not both")
	}
	if buildNumber != nil && *buildNumber < 1 {
		return errors.New("llama.cpp build number must be greater than zero")
	}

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

	if commit == "" && buildNumber == nil {
		fmt.Printf("%sUpdating llama.cpp on %s...%s\n", terminal.ColorBlue, llamaCppBranch, terminal.ColorReset)
		if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", llamaCppBranch); err != nil {
			return fmt.Errorf("switch llama.cpp to %s: %w", llamaCppBranch, err)
		}
		if err := runCommand(runner, "git", "-C", paths.repoDir, "pull", "--ff-only", "origin", llamaCppBranch); err != nil {
			return fmt.Errorf("pull llama.cpp %s: %w", llamaCppBranch, err)
		}
	} else {
		fmt.Printf("%sFetching llama.cpp %s history...%s\n", terminal.ColorBlue, llamaCppBranch, terminal.ColorReset)
		if err := runCommand(runner, "git", "-C", paths.repoDir, "fetch", "--no-tags", "origin", llamaCppBranch); err != nil {
			return fmt.Errorf("fetch llama.cpp %s: %w", llamaCppBranch, err)
		}

		var resolvedCommit string
		var err error
		if buildNumber != nil {
			resolvedCommit, err = resolveBuildNumberCommit(paths.repoDir, *buildNumber, outputRunner)
		} else {
			resolvedCommit, err = resolveCommit(paths.repoDir, commit, outputRunner)
		}
		if err != nil {
			return err
		}
		if buildNumber != nil {
			fmt.Printf("%sllama.cpp build %d resolves to commit %s%s\n", terminal.ColorCyan, *buildNumber, resolvedCommit, terminal.ColorReset)
		} else {
			fmt.Printf("%sUsing llama.cpp commit %s%s\n", terminal.ColorCyan, resolvedCommit, terminal.ColorReset)
		}
		if err := runCommand(runner, "git", "-C", paths.repoDir, "switch", "--detach", resolvedCommit); err != nil {
			return fmt.Errorf("check out llama.cpp commit %s: %w", resolvedCommit, err)
		}
	}
	if err := buildLlamaServer(paths, goos, runner); err != nil {
		return err
	}
	fmt.Printf("%sllama.cpp update complete.%s\n", terminal.ColorGreen, terminal.ColorReset)
	return nil
}

func resolveCommit(repoDir, commit string, runner commandOutputRunner) (string, error) {
	resolved, err := runCommandOutput(runner, "git", "-C", repoDir, "rev-parse", "--verify", "--end-of-options", commit+"^{commit}")
	if err != nil {
		return "", fmt.Errorf("resolve llama.cpp commit %q: %w", commit, err)
	}
	if resolved == "" {
		return "", fmt.Errorf("resolve llama.cpp commit %q: git returned an empty commit hash", commit)
	}
	return resolved, nil
}

func resolveBuildNumberCommit(repoDir string, buildNumber int, runner commandOutputRunner) (string, error) {
	if buildNumber < 1 {
		return "", errors.New("llama.cpp build number must be greater than zero")
	}

	graph, err := runCommandOutput(runner, "git", "-C", repoDir, "rev-list", "--parents", "--topo-order", "--reverse", "FETCH_HEAD")
	if err != nil {
		return "", fmt.Errorf("list commits on origin/%s: %w", llamaCppBranch, err)
	}

	type commitNode struct {
		sha     string
		parents []string
	}
	var commits []commitNode
	indices := make(map[string]int)
	for _, line := range strings.Split(graph, "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		if _, exists := indices[fields[0]]; exists {
			return "", fmt.Errorf("duplicate commit %s in llama.cpp history", fields[0])
		}
		indices[fields[0]] = len(commits)
		commits = append(commits, commitNode{sha: fields[0], parents: fields[1:]})
	}
	if len(commits) == 0 {
		return "", fmt.Errorf("no commits found on origin/%s", llamaCppBranch)
	}

	wordCount := (len(commits) + 63) / 64
	ancestors := make([][]uint64, len(commits))
	var matches []string
	for index, commit := range commits {
		set := make([]uint64, wordCount)
		for _, parent := range commit.parents {
			parentIndex, ok := indices[parent]
			if !ok || parentIndex >= index {
				return "", fmt.Errorf("invalid topological order in llama.cpp history at commit %s", commit.sha)
			}
			for wordIndex, word := range ancestors[parentIndex] {
				set[wordIndex] |= word
			}
		}
		set[index/64] |= uint64(1) << uint(index%64)
		count := 0
		for _, word := range set {
			count += bits.OnesCount64(word)
		}
		if count == buildNumber {
			matches = append(matches, commit.sha)
		}
		ancestors[index] = set
	}

	switch len(matches) {
	case 0:
		return "", fmt.Errorf("llama.cpp build number %d was not found on origin/%s history", buildNumber, llamaCppBranch)
	case 1:
		return matches[0], nil
	default:
		return "", fmt.Errorf("llama.cpp build number %d is ambiguous on origin/%s history (%s)", buildNumber, llamaCppBranch, strings.Join(matches, ", "))
	}
}
