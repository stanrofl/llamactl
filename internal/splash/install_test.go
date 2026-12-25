package splash

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"llamactl/internal/executil"
)

func installSplashForTest(paths splashPaths, goos, goarch string, runner executil.CommandRunner) error {
	return installSplashWithTooling(
		paths,
		goos,
		goarch,
		runner,
		func(string, ...string) (string, error) { return "", nil },
		func(file string) (string, error) { return "/usr/bin/" + file, nil },
	)
}

func updateSplashForTest(paths splashPaths, goos, goarch string, runner executil.CommandRunner) error {
	return updateSplashWithTarget(paths, goos, goarch, "", runner, executil.ExecuteCommandOutput)
}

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
	if err := installSplashForTest(paths, "darwin", "arm64", runner); err != nil {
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
	if err := updateSplashForTest(paths, "darwin", "arm64", runner); err != nil {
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

func createMockHomebrewArtifacts(t *testing.T, prefix string) homebrewSplashPaths {
	t.Helper()
	brewPaths := homebrewSplashPathsForPrefix(prefix)
	for _, file := range []string{
		brewPaths.pythonBinary,
		brewPaths.launcherScript,
		brewPaths.engineBinary,
		brewPaths.metallibFile,
		brewPaths.releaseFile,
	} {
		if err := os.MkdirAll(filepath.Dir(file), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, []byte("mock"), 0755); err != nil {
			t.Fatal(err)
		}
	}
	return brewPaths
}

func TestInstallSplashFallsBackToHomebrewWhenMetalMissing(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	brewPrefix := t.TempDir()

	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		if name == "brew" && reflect.DeepEqual(args, []string{"install", splashBrewFormula}) {
			createMockHomebrewArtifacts(t, brewPrefix)
		}
		return nil
	}
	lookPath := func(file string) (string, error) {
		return "/opt/homebrew/bin/" + file, nil
	}
	outputRunner := func(name string, args ...string) (string, error) {
		if name == "xcrun" && len(args) >= 4 && args[3] == "metal" {
			return "", errors.New("missing metal")
		}
		if name == "brew" && reflect.DeepEqual(args, []string{"--prefix"}) {
			return brewPrefix + "\n", nil
		}
		return "", nil
	}

	if err := installSplashWithTooling(paths, "darwin", "arm64", runner, outputRunner, lookPath); err != nil {
		t.Fatal(err)
	}
	want := []commandInvocation{
		{name: "brew", args: []string{"install", splashBrewFormula}},
	}
	if !reflect.DeepEqual(commands, want) {
		t.Fatalf("commands = %#v, want %#v", commands, want)
	}
	if _, err := os.Stat(paths.repoDir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("did not expect git clone when falling back to Homebrew: stat err=%v", err)
	}
}

func TestInstallSplashFallsBackToHomebrewWhenPythonUnsupported(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	brewPrefix := t.TempDir()

	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		if name == "brew" {
			createMockHomebrewArtifacts(t, brewPrefix)
		}
		return nil
	}
	lookPath := func(file string) (string, error) {
		return "/usr/bin/" + file, nil
	}
	outputRunner := func(name string, args ...string) (string, error) {
		if strings.HasPrefix(name, "python3") {
			return "", errors.New("python 3.9 unsupported")
		}
		if name == "brew" && reflect.DeepEqual(args, []string{"--prefix"}) {
			return brewPrefix, nil
		}
		return "", nil
	}

	if err := installSplashWithTooling(paths, "darwin", "arm64", runner, outputRunner, lookPath); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(commands, []commandInvocation{{name: "brew", args: []string{"install", splashBrewFormula}}}) {
		t.Fatalf("commands = %#v, want brew install", commands)
	}
}

func TestInstallSplashFailsWhenToolingAndBrewMissing(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	lookPath := func(file string) (string, error) {
		if file == "brew" {
			return "", errors.New("brew missing")
		}
		return "/usr/bin/" + file, nil
	}
	outputRunner := func(name string, args ...string) (string, error) {
		if name == "xcrun" && len(args) >= 4 && args[3] == "metal" {
			return "", errors.New("missing metal")
		}
		return "", nil
	}

	err := installSplashWithTooling(paths, "darwin", "arm64", func(string, ...string) error { return nil }, outputRunner, lookPath)
	if err == nil || !strings.Contains(err.Error(), "missing metal") || !strings.Contains(err.Error(), "Homebrew") {
		t.Fatalf("expected missing tooling and Homebrew error, got %v", err)
	}
}

func TestFindInstalledSplashPrefersSourceAndFallsBackToHomebrew(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	brewPrefix := t.TempDir()
	brewPaths := createMockHomebrewArtifacts(t, brewPrefix)

	// An incomplete source clone (without built artifacts) should fall back to Homebrew.
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	lookPath := func(file string) (string, error) { return "/opt/homebrew/bin/" + file, nil }
	outputRunner := func(name string, args ...string) (string, error) {
		if name == "brew" && reflect.DeepEqual(args, []string{"--prefix"}) {
			return brewPrefix, nil
		}
		return "", nil
	}

	inst, err := findInstalledSplash(paths, "darwin", "arm64", lookPath, outputRunner)
	if err != nil {
		t.Fatal(err)
	}
	if inst.kind != installKindHomebrew || inst.pythonBinary != brewPaths.pythonBinary {
		t.Fatalf("expected homebrew installation, got %+v", inst)
	}
	if !reflect.DeepEqual(inst.prefixArgs, []string{"-B", "-u", brewPaths.launcherScript}) {
		t.Fatalf("unexpected homebrew prefix args: %v", inst.prefixArgs)
	}

	// Once source artifacts are complete, source takes precedence.
	createMockSplashArtifacts(t, paths)
	inst, err = findInstalledSplash(paths, "darwin", "arm64", lookPath, outputRunner)
	if err != nil {
		t.Fatal(err)
	}
	if inst.kind != installKindSource || inst.pythonBinary != paths.pythonBinary {
		t.Fatalf("expected source installation, got %+v", inst)
	}
	if !reflect.DeepEqual(inst.prefixArgs, []string{"-u", paths.launcherScript}) {
		t.Fatalf("unexpected source prefix args: %v", inst.prefixArgs)
	}
}

func TestUpdateSplashUpgradesHomebrewInstallation(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	brewPrefix := t.TempDir()
	createMockHomebrewArtifacts(t, brewPrefix)

	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		return nil
	}
	lookPath := func(file string) (string, error) { return "/opt/homebrew/bin/" + file, nil }
	outputRunner := func(name string, args ...string) (string, error) {
		if name == "brew" && reflect.DeepEqual(args, []string{"--prefix"}) {
			return brewPrefix, nil
		}
		return "", nil
	}

	if err := updateSplashWithTooling(paths, "darwin", "arm64", "", runner, outputRunner, lookPath); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(commands, []commandInvocation{{name: "brew", args: []string{"upgrade", splashBrewFormula}}}) {
		t.Fatalf("commands = %#v, want brew upgrade", commands)
	}

	if err := updateSplashWithTooling(paths, "darwin", "arm64", "abc123", runner, outputRunner, lookPath); err == nil || !strings.Contains(err.Error(), "source installation") {
		t.Fatalf("expected --commit to fail for Homebrew install, got %v", err)
	}
}

func TestUpdateSplashErrorsWhenSourceShadowsHomebrewWithoutTooling(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	for _, artifact := range []string{paths.pythonBinary, paths.launcherScript, paths.engineBinary, paths.metallibFile} {
		if err := os.MkdirAll(filepath.Dir(artifact), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(artifact, []byte("mock"), 0755); err != nil {
			t.Fatal(err)
		}
	}
	brewPrefix := t.TempDir()
	createMockHomebrewArtifacts(t, brewPrefix)

	var commands int
	runner := func(string, ...string) error {
		commands++
		return nil
	}
	lookPath := func(file string) (string, error) { return "/opt/homebrew/bin/" + file, nil }
	outputRunner := func(name string, args ...string) (string, error) {
		if name == "brew" && reflect.DeepEqual(args, []string{"--prefix"}) {
			return brewPrefix, nil
		}
		return "", nil
	}
	err := updateSplashWithState(paths, "darwin", "arm64", "", runner, outputRunner, lookPath, func(executil.PathLookup, executil.CommandOutputRunner) string {
		return "missing Xcode tools"
	})
	if err == nil || !strings.Contains(err.Error(), paths.repoDir) {
		t.Fatalf("expected error referencing source checkout %s, got %v", paths.repoDir, err)
	}
	if commands != 0 {
		t.Fatalf("expected no brew upgrade command when source shadows Homebrew, got %d", commands)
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
	err := updateSplashForTest(paths, "darwin", "arm64", runner)
	if err == nil || !strings.Contains(err.Error(), "llamactl install --engine splash") {
		t.Fatalf("expected missing artifact error, got %v", err)
	}
	if commandCount != 0 {
		t.Fatalf("expected no commands before missing-artifact error, got %d", commandCount)
	}
}

func TestResolvedLaunchTargetResolvesParentDirSymlink(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Splash is Apple Silicon only and os.Symlink requires elevated privileges on Windows")
	}
	root := t.TempDir()
	cellarDir := filepath.Join(root, "Cellar", "splash", "1.7.8")
	optLink := filepath.Join(root, "opt", "splash")
	if err := os.MkdirAll(filepath.Dir(optLink), 0755); err != nil {
		t.Fatal(err)
	}
	realPython := filepath.Join(cellarDir, "libexec", "python", "bin", "python3.13")
	if err := os.MkdirAll(filepath.Dir(realPython), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(realPython, []byte("mock"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("python3.13", filepath.Join(filepath.Dir(realPython), "python3")); err != nil {
		t.Fatal(err)
	}
	launcher := filepath.Join(cellarDir, "libexec", "install", "launcher.py")
	if err := os.MkdirAll(filepath.Dir(launcher), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(launcher, []byte("mock"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(cellarDir, optLink); err != nil {
		t.Fatal(err)
	}

	optPython := filepath.Join(optLink, "libexec", "python", "bin", "python3")
	optLauncher := filepath.Join(optLink, "libexec", "install", "launcher.py")
	inst := splashInstallation{
		kind:           installKindHomebrew,
		pythonBinary:   optPython,
		launcherScript: optLauncher,
		prefixArgs:     []string{"-B", "-u", optLauncher},
	}

	gotBinary, gotArgs := resolvedLaunchTarget(inst)
	resolvedCellar, err := filepath.EvalSymlinks(cellarDir)
	if err != nil {
		t.Fatal(err)
	}
	wantBinary := filepath.Join(resolvedCellar, "libexec", "python", "bin", "python3")
	wantLauncher := filepath.Join(resolvedCellar, "libexec", "install", "launcher.py")
	if gotBinary != wantBinary {
		t.Fatalf("binary = %q, want %q", gotBinary, wantBinary)
	}
	if !reflect.DeepEqual(gotArgs, []string{"-B", "-u", wantLauncher}) {
		t.Fatalf("prefixArgs = %v, want %v", gotArgs, []string{"-B", "-u", wantLauncher})
	}
}

func TestFindInstalledSplashRejectsArtifactsWithoutGitCheckout(t *testing.T) {
	paths := splashPathsForHome(t.TempDir())
	for _, artifact := range []string{paths.pythonBinary, paths.launcherScript, paths.engineBinary, paths.metallibFile} {
		if err := os.MkdirAll(filepath.Dir(artifact), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(artifact, []byte("mock"), 0755); err != nil {
			t.Fatal(err)
		}
	}

	inst, err := findInstalledSplash(
		paths,
		"darwin",
		"arm64",
		func(string) (string, error) { return "", errors.New("not found") },
		func(string, ...string) (string, error) { return "", errors.New("not found") },
	)
	if err == nil {
		t.Fatalf("expected error when .git checkout is missing, got inst=%+v", inst)
	}
	if inst.pythonBinary != "" {
		t.Fatalf("expected empty installation on error, got %+v", inst)
	}
}

func TestSplashVersionArgsUsesDashBForHomebrew(t *testing.T) {
	brewWithPrefix := splashInstallation{
		kind:           installKindHomebrew,
		launcherScript: "/opt/homebrew/opt/splash/launcher.py",
		prefixArgs:     []string{"-B", "-u", "/opt/homebrew/opt/splash/launcher.py"},
	}
	if got, want := splashVersionArgs(brewWithPrefix), []string{"-B", "-u", "/opt/homebrew/opt/splash/launcher.py", "--version"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("splashVersionArgs(brewWithPrefix) = %v, want %v", got, want)
	}

	brewNoPrefix := splashInstallation{
		kind:           installKindHomebrew,
		launcherScript: "/opt/homebrew/opt/splash/launcher.py",
	}
	if got, want := splashVersionArgs(brewNoPrefix), []string{"-B", "/opt/homebrew/opt/splash/launcher.py", "--version"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("splashVersionArgs(brewNoPrefix) = %v, want %v", got, want)
	}

	source := splashInstallation{
		kind:           installKindSource,
		launcherScript: "/tmp/splash/launcher.py",
	}
	if got, want := splashVersionArgs(source), []string{"/tmp/splash/launcher.py", "--version"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("splashVersionArgs(source) = %v, want %v", got, want)
	}
}
