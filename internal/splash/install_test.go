package splash

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestSplashPathsForHome(t *testing.T) {
	paths := splashPathsForHome("/home/user")
	if paths.repoDir != filepath.Join("/home/user", "workspace", "splash") {
		t.Fatalf("unexpected repo path: %s", paths.repoDir)
	}
	if paths.pythonBinary != filepath.Join(paths.repoDir, ".venv", "bin", "python") {
		t.Fatalf("unexpected python path: %s", paths.pythonBinary)
	}
	if paths.launcherScript != filepath.Join(paths.repoDir, "install", "launcher.py") {
		t.Fatalf("unexpected launcher path: %s", paths.launcherScript)
	}
	if paths.engineBinary != filepath.Join(paths.repoDir, "build", "splash") {
		t.Fatalf("unexpected engine path: %s", paths.engineBinary)
	}
	if paths.metallibFile != filepath.Join(paths.repoDir, "build", "splash.metallib") {
		t.Fatalf("unexpected metallib path: %s", paths.metallibFile)
	}
}

func TestSourceBuildPlanForPlatform(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	plan, err := sourceBuildPlanForPlatform("darwin", "arm64", paths)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(plan.envArgs, []string{"-C", paths.repoDir, "platform-check", "install-environment"}) {
		t.Fatalf("unexpected env args: %v", plan.envArgs)
	}
	if !reflect.DeepEqual(plan.buildArgs, []string{"-C", paths.repoDir, "-j4", "all"}) {
		t.Fatalf("unexpected build args: %v", plan.buildArgs)
	}

	for _, unsupported := range []struct {
		goos   string
		goarch string
	}{
		{goos: "darwin", goarch: "amd64"},
		{goos: "linux", goarch: "amd64"},
		{goos: "windows", goarch: "amd64"},
	} {
		if _, err := sourceBuildPlanForPlatform(unsupported.goos, unsupported.goarch, paths); err == nil {
			t.Errorf("expected %s/%s to be rejected", unsupported.goos, unsupported.goarch)
		}
	}
}

type commandInvocation struct {
	name string
	args []string
}

func createMockSplashArtifacts(t *testing.T, paths splashPaths) {
	t.Helper()
	for _, file := range []string{paths.pythonBinary, paths.launcherScript, paths.engineBinary, paths.metallibFile} {
		if err := os.MkdirAll(filepath.Dir(file), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, []byte("mock"), 0755); err != nil {
			t.Fatal(err)
		}
	}
}

func TestInstallSplashClonesAndBuilds(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		if name == "git" && len(args) > 0 && args[0] == "clone" {
			return os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755)
		}
		if name == "make" && len(args) > 0 && args[len(args)-1] == "all" {
			createMockSplashArtifacts(t, paths)
		}
		return nil
	}
	if err := installSplash(paths, "darwin", "arm64", runner); err != nil {
		t.Fatal(err)
	}
	plan, err := sourceBuildPlanForPlatform("darwin", "arm64", paths)
	if err != nil {
		t.Fatal(err)
	}
	want := []commandInvocation{
		{name: "git", args: []string{"clone", "--branch", "main", "--single-branch", splashRepositoryURL, paths.repoDir}},
		{name: "git", args: []string{"-C", paths.repoDir, "switch", "main"}},
		{name: "make", args: plan.envArgs},
		{name: "make", args: plan.buildArgs},
	}
	if !reflect.DeepEqual(commands, want) {
		t.Fatalf("commands = %#v, want %#v", commands, want)
	}
}

func TestUpdateSplashPullsMainAndRebuilds(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	createMockSplashArtifacts(t, paths)

	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		return nil
	}
	if err := updateSplash(paths, "darwin", "arm64", runner); err != nil {
		t.Fatal(err)
	}
	plan, err := sourceBuildPlanForPlatform("darwin", "arm64", paths)
	if err != nil {
		t.Fatal(err)
	}
	want := []commandInvocation{
		{name: "git", args: []string{"-C", paths.repoDir, "switch", "main"}},
		{name: "git", args: []string{"-C", paths.repoDir, "pull", "--ff-only", "origin", "main"}},
		{name: "make", args: plan.envArgs},
		{name: "make", args: plan.buildArgs},
	}
	if !reflect.DeepEqual(commands, want) {
		t.Fatalf("commands = %#v, want %#v", commands, want)
	}
}

func TestUpdateSplashSwitchesToSelectedCommitAndRebuilds(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	createMockSplashArtifacts(t, paths)

	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		return nil
	}
	var outputCommands []commandInvocation
	outputRunner := func(name string, args ...string) (string, error) {
		outputCommands = append(outputCommands, commandInvocation{name: name, args: append([]string(nil), args...)})
		return "resolved-sha\n", nil
	}

	if err := updateSplashWithTarget(paths, "darwin", "arm64", "abc123", runner, outputRunner); err != nil {
		t.Fatal(err)
	}
	plan, err := sourceBuildPlanForPlatform("darwin", "arm64", paths)
	if err != nil {
		t.Fatal(err)
	}
	wantCommands := []commandInvocation{
		{name: "git", args: []string{"-C", paths.repoDir, "fetch", "--tags", "origin", "main"}},
		{name: "git", args: []string{"-C", paths.repoDir, "switch", "--detach", "resolved-sha"}},
		{name: "make", args: plan.envArgs},
		{name: "make", args: plan.buildArgs},
	}
	if !reflect.DeepEqual(commands, wantCommands) {
		t.Fatalf("commands = %#v, want %#v", commands, wantCommands)
	}
	wantOutput := []commandInvocation{
		{name: "git", args: []string{"-C", paths.repoDir, "rev-parse", "--verify", "--end-of-options", "abc123^{commit}"}},
	}
	if !reflect.DeepEqual(outputCommands, wantOutput) {
		t.Fatalf("output commands = %#v, want %#v", outputCommands, wantOutput)
	}
}

func TestUpdateSplashRequiresInstalledArtifacts(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	var commandCount int
	runner := func(string, ...string) error {
		commandCount++
		return nil
	}
	err := updateSplash(paths, "darwin", "arm64", runner)
	if err == nil || !strings.Contains(err.Error(), "llamactl install --engine splash") {
		t.Fatalf("expected missing artifact error, got %v", err)
	}
	if commandCount != 0 {
		t.Fatalf("expected no commands before missing-artifact error, got %d", commandCount)
	}
}
