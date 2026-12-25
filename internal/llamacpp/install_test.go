package llamacpp

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"llamactl/internal/executil"
)

func stubBackendDetector(hasGPU bool, vulkanErr, cudaErr error) backendDetector {
	return backendDetector{
		hasGPU:           func(string) bool { return hasGPU },
		checkVulkanSDK:   func() error { return vulkanErr },
		checkCUDAToolkit: func() error { return cudaErr },
	}
}

func updateLlamaCPPForTest(paths llamaPaths, goos string, runner executil.CommandRunner) error {
	goarch := "amd64"
	if goos == "darwin" {
		goarch = "arm64"
	}
	return updateLlamaCPPWithTarget(paths, goos, goarch, "", "", nil, runner, executil.ExecuteCommandOutput, stubBackendDetector(true, nil, nil))
}

func TestLlamaPathsForHome(t *testing.T) {
	paths := llamaPathsForHome("/home/user", "linux")
	if paths.repoDir != filepath.Join("/home/user", "workspace", "llama.cpp") {
		t.Fatalf("unexpected repo path: %s", paths.repoDir)
	}
	if paths.serverBinary != filepath.Join(paths.repoDir, "build", "bin", "llama-server") {
		t.Fatalf("unexpected server path: %s", paths.serverBinary)
	}
	windowsPaths := llamaPathsForHome(`C:\Users\user`, "windows")
	if filepath.Base(windowsPaths.serverBinary) != "llama-server.exe" {
		t.Fatalf("unexpected Windows server name: %s", windowsPaths.serverBinary)
	}
}

func TestSourceBuildPlanForBackend(t *testing.T) {
	tests := []struct {
		name      string
		goos      string
		backend   string
		wantMetal string
		wantCUDA  string
		wantVulk  string
	}{
		{name: "darwin metal", goos: "darwin", backend: BackendMetal, wantMetal: "ON", wantCUDA: "OFF", wantVulk: "OFF"},
		{name: "darwin cpu", goos: "darwin", backend: BackendCPU, wantMetal: "OFF", wantCUDA: "OFF", wantVulk: "OFF"},
		{name: "linux vulkan", goos: "linux", backend: BackendVulkan, wantMetal: "OFF", wantCUDA: "OFF", wantVulk: "ON"},
		{name: "linux cuda", goos: "linux", backend: BackendCUDA, wantMetal: "OFF", wantCUDA: "ON", wantVulk: "OFF"},
		{name: "linux cpu", goos: "linux", backend: BackendCPU, wantMetal: "OFF", wantCUDA: "OFF", wantVulk: "OFF"},
		{name: "windows vulkan", goos: "windows", backend: BackendVulkan, wantMetal: "OFF", wantCUDA: "OFF", wantVulk: "ON"},
		{name: "windows cuda", goos: "windows", backend: BackendCUDA, wantMetal: "OFF", wantCUDA: "ON", wantVulk: "OFF"},
		{name: "windows cpu", goos: "windows", backend: BackendCPU, wantMetal: "OFF", wantCUDA: "OFF", wantVulk: "OFF"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			paths := llamaPathsForHome(t.TempDir(), test.goos)
			plan, err := sourceBuildPlanForBackend(test.goos, test.backend, paths)
			if err != nil {
				t.Fatal(err)
			}
			for _, wantFlag := range []string{
				"-DGGML_METAL=" + test.wantMetal,
				"-DGGML_CUDA=" + test.wantCUDA,
				"-DGGML_VULKAN=" + test.wantVulk,
			} {
				if !hasArg(plan.configureArgs, wantFlag) {
					t.Errorf("configure args %v do not include %s", plan.configureArgs, wantFlag)
				}
			}
			if !hasArg(plan.configureArgs, "-DLLAMA_OPENSSL=ON") {
				t.Fatalf("configure args %v do not enable OpenSSL", plan.configureArgs)
			}
			for _, cacheVariable := range []string{
				"OPENSSL_INCLUDE_DIR",
				"OPENSSL_*_LIBRARY",
				"LIB_EAY_LIBRARY_*",
				"SSL_EAY_LIBRARY_*",
			} {
				if !hasArgPair(plan.configureArgs, "-U", cacheVariable) {
					t.Errorf("configure args %v do not refresh cached OpenSSL variable %s", plan.configureArgs, cacheVariable)
				}
			}
			if !reflect.DeepEqual(plan.buildArgs, []string{"--build", paths.buildDir, "--config", "Release", "--target", "llama-server", "--parallel"}) {
				t.Fatalf("unexpected build args: %v", plan.buildArgs)
			}
		})
	}
	if _, err := sourceBuildPlanForBackend("freebsd", BackendCPU, llamaPaths{}); err == nil {
		t.Fatal("expected unsupported OS to be rejected")
	}
	if _, err := sourceBuildPlanForBackend("linux", BackendMetal, llamaPaths{}); err == nil {
		t.Fatal("expected metal on linux to be rejected")
	}
	if _, err := sourceBuildPlanForBackend("darwin", BackendCUDA, llamaPaths{}); err == nil {
		t.Fatal("expected cuda on darwin to be rejected")
	}
	if _, err := sourceBuildPlanForBackend("darwin", BackendVulkan, llamaPaths{}); err == nil {
		t.Fatal("expected vulkan on darwin to be rejected")
	}
	if _, err := sourceBuildPlanForBackend("linux", "bogus", llamaPaths{}); err == nil {
		t.Fatal("expected unknown backend to be rejected")
	}
}

func TestResolveBackendMatrix(t *testing.T) {
	sdkErr := errors.New("sdk missing")
	tests := []struct {
		name      string
		goos      string
		goarch    string
		requested string
		hasGPU    bool
		vulkanErr error
		cudaErr   error
		want      string
		wantErr   bool
	}{
		{name: "auto darwin arm64 uses metal", goos: "darwin", goarch: "arm64", requested: "", want: BackendMetal},
		{name: "auto darwin amd64 uses cpu", goos: "darwin", goarch: "amd64", requested: "auto", want: BackendCPU},
		{name: "auto linux gpu with vulkan sdk", goos: "linux", goarch: "amd64", requested: "", hasGPU: true, want: BackendVulkan},
		{name: "auto windows gpu with vulkan sdk", goos: "windows", goarch: "amd64", requested: "auto", hasGPU: true, want: BackendVulkan},
		{name: "auto linux gpu without vulkan sdk falls back to cpu", goos: "linux", goarch: "amd64", requested: "", hasGPU: true, vulkanErr: sdkErr, want: BackendCPU},
		{name: "auto windows gpu without vulkan sdk falls back to cpu", goos: "windows", goarch: "amd64", requested: "", hasGPU: true, vulkanErr: sdkErr, want: BackendCPU},
		{name: "auto linux without gpu uses cpu", goos: "linux", goarch: "amd64", requested: "", hasGPU: false, want: BackendCPU},
		{name: "auto windows without gpu uses cpu", goos: "windows", goarch: "amd64", requested: "", hasGPU: false, want: BackendCPU},
		{name: "explicit cuda succeeds when toolkit available", goos: "linux", goarch: "amd64", requested: BackendCUDA, want: BackendCUDA},
		{name: "explicit cuda fails when toolkit missing", goos: "windows", goarch: "amd64", requested: BackendCUDA, cudaErr: sdkErr, wantErr: true},
		{name: "explicit vulkan succeeds when sdk available", goos: "linux", goarch: "amd64", requested: BackendVulkan, want: BackendVulkan},
		{name: "explicit vulkan fails when sdk missing", goos: "linux", goarch: "amd64", requested: BackendVulkan, vulkanErr: sdkErr, wantErr: true},
		{name: "explicit cpu always succeeds", goos: "linux", goarch: "amd64", requested: BackendCPU, hasGPU: true, want: BackendCPU},
		{name: "metal rejected on linux", goos: "linux", goarch: "amd64", requested: BackendMetal, wantErr: true},
		{name: "cuda rejected on darwin", goos: "darwin", goarch: "arm64", requested: BackendCUDA, wantErr: true},
		{name: "vulkan rejected on darwin", goos: "darwin", goarch: "arm64", requested: BackendVulkan, wantErr: true},
		{name: "unknown backend rejected", goos: "linux", goarch: "amd64", requested: "rocm", wantErr: true},
		{name: "unsupported os rejected", goos: "freebsd", goarch: "amd64", requested: BackendAuto, wantErr: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := resolveBackend(test.goos, test.goarch, test.requested, stubBackendDetector(test.hasGPU, test.vulkanErr, test.cudaErr))
			if test.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != test.want {
				t.Fatalf("resolveBackend() = %q, want %q", got, test.want)
			}
		})
	}
}

func TestReadCachedBackend(t *testing.T) {
	tests := []struct {
		name    string
		content string
		missing bool
		want    string
	}{
		{name: "missing file", missing: true, want: ""},
		{name: "empty file", content: "", want: ""},
		{name: "partial cache without ggml flags", content: "CMAKE_BUILD_TYPE:STRING=Release\n", want: ""},
		{name: "cuda on", content: "# comment\nGGML_CUDA:BOOL=ON\nGGML_VULKAN:BOOL=OFF\n", want: BackendCUDA},
		{name: "vulkan on", content: "GGML_CUDA:BOOL=OFF\nGGML_VULKAN:BOOL=ON\n", want: BackendVulkan},
		{name: "metal on", content: "GGML_METAL:BOOL=TRUE\n", want: BackendMetal},
		{name: "all off is cpu", content: "GGML_CUDA:BOOL=OFF\nGGML_VULKAN:BOOL=OFF\nGGML_METAL:BOOL=OFF\n", want: BackendCPU},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			dir := t.TempDir()
			if !test.missing {
				if err := os.WriteFile(filepath.Join(dir, "CMakeCache.txt"), []byte(test.content), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if got := readCachedBackend(dir); got != test.want {
				t.Fatalf("readCachedBackend() = %q, want %q", got, test.want)
			}
		})
	}
}

func TestVulkanAndCUDACMakeProbes(t *testing.T) {
	var seenVulkan string
	vulkanRunner := func(name string, args ...string) (string, error) {
		data, err := os.ReadFile(filepath.Join(args[1], "CMakeLists.txt"))
		if err != nil {
			t.Fatalf("read vulkan CMakeLists.txt: %v", err)
		}
		seenVulkan = string(data)
		return "", nil
	}
	if err := checkVulkanSDKWithRunner(vulkanRunner); err != nil {
		t.Fatalf("checkVulkanSDKWithRunner failed: %v", err)
	}
	if !strings.Contains(seenVulkan, "find_package(Vulkan QUIET)") || !strings.Contains(seenVulkan, "glslc") {
		t.Fatalf("unexpected Vulkan probe CMakeLists.txt: %q", seenVulkan)
	}
	if strings.Contains(seenVulkan, "COMPONENTS glslc") {
		t.Fatalf("Vulkan probe should not use COMPONENTS glslc (requires CMake 3.24+): %q", seenVulkan)
	}

	var seenCUDA string
	cudaRunner := func(name string, args ...string) (string, error) {
		data, err := os.ReadFile(filepath.Join(args[1], "CMakeLists.txt"))
		if err != nil {
			t.Fatalf("read cuda CMakeLists.txt: %v", err)
		}
		seenCUDA = string(data)
		return "", nil
	}
	if err := checkCUDAToolkitWithRunner(cudaRunner); err != nil {
		t.Fatalf("checkCUDAToolkitWithRunner failed: %v", err)
	}
	if !strings.Contains(seenCUDA, "find_package(CUDAToolkit QUIET)") {
		t.Fatalf("unexpected CUDA probe CMakeLists.txt: %q", seenCUDA)
	}

	failingRunner := func(name string, args ...string) (string, error) {
		return "CMake Error: Vulkan glslc shader compiler not found\n", errors.New("exit status 1")
	}
	err := checkVulkanSDKWithRunner(failingRunner)
	if err == nil || !strings.Contains(err.Error(), "Vulkan glslc shader compiler not found") {
		t.Fatalf("expected CMake diagnostic output in error, got %v", err)
	}
}

func TestGPUOutputHelpers(t *testing.T) {
	if !vulkanSummaryHasHardwareGPU("deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n") {
		t.Fatal("expected discrete GPU to be detected")
	}
	if vulkanSummaryHasHardwareGPU("deviceType = PHYSICAL_DEVICE_TYPE_CPU\n") {
		t.Fatal("did not expect llvmpipe CPU device to count as GPU")
	}
	if !windowsVideoControllersHaveGPU("NVIDIA GeForce RTX 4090\n") {
		t.Fatal("expected NVIDIA controller to be detected")
	}
	if !windowsVideoControllersHaveGPU("AMD Radeon RX 7900 XTX\n") {
		t.Fatal("expected AMD controller to be detected")
	}
	if windowsVideoControllersHaveGPU("Microsoft Basic Display Adapter\n") {
		t.Fatal("did not expect basic display adapter to count as GPU")
	}
}

type commandInvocation struct {
	name string
	args []string
}

func assertOpenSSLProbe(t *testing.T, command commandInvocation) {
	t.Helper()
	if command.name != "cmake" || len(command.args) != 4 || command.args[0] != "-S" || command.args[2] != "-B" || filepath.Dir(command.args[3]) != command.args[1] {
		t.Fatalf("unexpected OpenSSL check command: %#v", command)
	}
}

func TestInstallLlamaCPPClonesAndBuilds(t *testing.T) {
	paths := llamaPathsForHome(t.TempDir(), "linux")
	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		if name == "git" && len(args) > 0 && args[0] == "clone" {
			return os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755)
		}
		if name == "cmake" && len(args) > 0 && args[0] == "--build" {
			if err := os.MkdirAll(paths.binDir, 0755); err != nil {
				return err
			}
			return os.WriteFile(paths.serverBinary, []byte("binary"), 0755)
		}
		return nil
	}
	if err := installLlamaCPP(paths, "linux", "amd64", "", runner, stubBackendDetector(true, nil, nil)); err != nil {
		t.Fatal(err)
	}
	plan, err := sourceBuildPlanForBackend("linux", BackendVulkan, paths)
	if err != nil {
		t.Fatal(err)
	}
	want := []commandInvocation{
		{name: "git", args: []string{"clone", "--branch", "master", "--single-branch", "https://github.com/ggerganov/llama.cpp.git", paths.repoDir}},
		{name: "git", args: []string{"-C", paths.repoDir, "switch", "master"}},
		{name: "cmake", args: plan.configureArgs},
		{name: "cmake", args: plan.buildArgs},
	}
	if len(commands) != len(want)+1 {
		t.Fatalf("commands = %#v, want OpenSSL check followed by %#v", commands, want)
	}
	assertOpenSSLProbe(t, commands[0])
	if !reflect.DeepEqual(commands[1:], want) {
		t.Fatalf("commands after OpenSSL check = %#v, want %#v", commands[1:], want)
	}
}

func TestUpdateLlamaCPPPullsMasterAndRebuilds(t *testing.T) {
	paths := llamaPathsForHome(t.TempDir(), "darwin")
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(paths.binDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.serverBinary, []byte("binary"), 0755); err != nil {
		t.Fatal(err)
	}
	var commands []commandInvocation
	runner := func(name string, args ...string) error {
		commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
		return nil
	}
	if err := updateLlamaCPPForTest(paths, "darwin", runner); err != nil {
		t.Fatal(err)
	}
	plan, err := sourceBuildPlanForBackend("darwin", BackendMetal, paths)
	if err != nil {
		t.Fatal(err)
	}
	want := []commandInvocation{
		{name: "git", args: []string{"-C", paths.repoDir, "switch", "master"}},
		{name: "git", args: []string{"-C", paths.repoDir, "pull", "--ff-only", "origin", "master"}},
		{name: "cmake", args: plan.configureArgs},
		{name: "cmake", args: plan.buildArgs},
	}
	if len(commands) != len(want)+1 {
		t.Fatalf("commands = %#v, want OpenSSL check followed by %#v", commands, want)
	}
	assertOpenSSLProbe(t, commands[0])
	if !reflect.DeepEqual(commands[1:], want) {
		t.Fatalf("commands after OpenSSL check = %#v, want %#v", commands[1:], want)
	}
}

func TestResolveBuildNumberCommit(t *testing.T) {
	graph := "a\nb a\nc a\nd b c\ne d\n"
	tests := []struct {
		name        string
		buildNumber int
		wantCommit  string
		wantError   string
	}{
		{name: "unique", buildNumber: 4, wantCommit: "d"},
		{name: "missing", buildNumber: 3, wantError: "was not found"},
		{name: "ambiguous", buildNumber: 2, wantError: "is ambiguous"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			runner := func(name string, args ...string) (string, error) {
				if name != "git" || !reflect.DeepEqual(args, []string{"-C", "/repo", "rev-list", "--parents", "--topo-order", "--reverse", "FETCH_HEAD"}) {
					t.Fatalf("unexpected command: %s %v", name, args)
				}
				return graph, nil
			}

			commit, err := resolveBuildNumberCommit("/repo", test.buildNumber, runner)
			if test.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), test.wantError) {
					t.Fatalf("expected error containing %q, got %q", test.wantError, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if commit != test.wantCommit {
				t.Fatalf("commit = %q, want %q", commit, test.wantCommit)
			}
		})
	}
}

func TestUpdateLlamaCPPSwitchesToSelectedRevisionAndRebuilds(t *testing.T) {
	graph := "a\nb a\nc a\nd b c\ne d\n"
	tests := []struct {
		name           string
		commit         string
		buildNumber    int
		useBuildNumber bool
		resolvedCommit string
	}{
		{name: "commit", commit: "abc123", resolvedCommit: "resolved-sha"},
		{name: "build", buildNumber: 4, useBuildNumber: true, resolvedCommit: "d"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			paths := llamaPathsForHome(t.TempDir(), "darwin")
			if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
				t.Fatal(err)
			}
			if err := os.MkdirAll(paths.binDir, 0755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(paths.serverBinary, []byte("binary"), 0755); err != nil {
				t.Fatal(err)
			}

			var commands []commandInvocation
			runner := func(name string, args ...string) error {
				commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
				return nil
			}
			var outputCommands []commandInvocation
			outputRunner := func(name string, args ...string) (string, error) {
				outputCommands = append(outputCommands, commandInvocation{name: name, args: append([]string(nil), args...)})
				if test.useBuildNumber {
					return graph, nil
				}
				return test.resolvedCommit + "\n", nil
			}

			var buildNumber *int
			if test.useBuildNumber {
				buildNumber = &test.buildNumber
			}
			if err := updateLlamaCPPWithTarget(paths, "darwin", "arm64", "", test.commit, buildNumber, runner, outputRunner, stubBackendDetector(false, nil, nil)); err != nil {
				t.Fatal(err)
			}

			plan, err := sourceBuildPlanForBackend("darwin", BackendMetal, paths)
			if err != nil {
				t.Fatal(err)
			}
			wantCommands := []commandInvocation{
				{name: "git", args: []string{"-C", paths.repoDir, "fetch", "--no-tags", "origin", "master"}},
				{name: "git", args: []string{"-C", paths.repoDir, "switch", "--detach", test.resolvedCommit}},
				{name: "cmake", args: plan.configureArgs},
				{name: "cmake", args: plan.buildArgs},
			}
			if len(commands) != len(wantCommands)+1 {
				t.Fatalf("commands = %#v, want OpenSSL check followed by %#v", commands, wantCommands)
			}
			assertOpenSSLProbe(t, commands[0])
			if !reflect.DeepEqual(commands[1:], wantCommands) {
				t.Fatalf("commands after OpenSSL check = %#v, want %#v", commands[1:], wantCommands)
			}

			wantOutputCommand := commandInvocation{name: "git", args: []string{"-C", paths.repoDir, "rev-parse", "--verify", "--end-of-options", test.commit + "^{commit}"}}
			if test.useBuildNumber {
				wantOutputCommand = commandInvocation{name: "git", args: []string{"-C", paths.repoDir, "rev-list", "--parents", "--topo-order", "--reverse", "FETCH_HEAD"}}
			}
			if !reflect.DeepEqual(outputCommands, []commandInvocation{wantOutputCommand}) {
				t.Fatalf("output commands = %#v, want %#v", outputCommands, []commandInvocation{wantOutputCommand})
			}
		})
	}
}

func TestUpdateLlamaCPPPreservesOrSwitchesCachedBackend(t *testing.T) {
	tests := []struct {
		name        string
		cache       string
		requested   string
		wantBackend string
	}{
		{name: "preserves cached cuda when backend omitted", cache: "GGML_CUDA:BOOL=ON\n", requested: "", wantBackend: BackendCUDA},
		{name: "switches cached cuda to vulkan explicitly", cache: "GGML_CUDA:BOOL=ON\n", requested: BackendVulkan, wantBackend: BackendVulkan},
		{name: "switches cached vulkan to cpu explicitly", cache: "GGML_VULKAN:BOOL=ON\n", requested: BackendCPU, wantBackend: BackendCPU},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			paths := llamaPathsForHome(t.TempDir(), "linux")
			if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
				t.Fatal(err)
			}
			if err := os.MkdirAll(paths.binDir, 0755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(paths.buildDir, "CMakeCache.txt"), []byte(test.cache), 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(paths.serverBinary, []byte("binary"), 0755); err != nil {
				t.Fatal(err)
			}

			var commands []commandInvocation
			runner := func(name string, args ...string) error {
				commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
				return nil
			}
			err := updateLlamaCPPWithTarget(paths, "linux", "amd64", test.requested, "", nil, runner, executil.ExecuteCommandOutput, stubBackendDetector(true, nil, nil))
			if err != nil {
				t.Fatal(err)
			}
			plan, err := sourceBuildPlanForBackend("linux", test.wantBackend, paths)
			if err != nil {
				t.Fatal(err)
			}
			want := []commandInvocation{
				{name: "git", args: []string{"-C", paths.repoDir, "switch", "master"}},
				{name: "git", args: []string{"-C", paths.repoDir, "pull", "--ff-only", "origin", "master"}},
				{name: "cmake", args: plan.configureArgs},
				{name: "cmake", args: plan.buildArgs},
			}
			if len(commands) != len(want)+1 || !reflect.DeepEqual(commands[1:], want) {
				t.Fatalf("commands after OpenSSL check = %#v, want %#v", commands[1:], want)
			}
		})
	}
}

func TestInstallAndUpdateCheckOpenSSLBeforeGit(t *testing.T) {
	tests := []struct {
		name    string
		prepare func(*testing.T, llamaPaths)
		run     func(llamaPaths, string, executil.CommandRunner) error
	}{
		{
			name: "install",
			run: func(paths llamaPaths, goos string, runner executil.CommandRunner) error {
				return installLlamaCPP(paths, goos, "amd64", BackendCPU, runner, stubBackendDetector(false, nil, nil))
			},
		},
		{
			name: "update",
			prepare: func(t *testing.T, paths llamaPaths) {
				t.Helper()
				if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll(paths.binDir, 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(paths.serverBinary, []byte("binary"), 0755); err != nil {
					t.Fatal(err)
				}
			},
			run: updateLlamaCPPForTest,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			paths := llamaPathsForHome(t.TempDir(), "linux")
			if test.prepare != nil {
				test.prepare(t, paths)
			}
			var commands []commandInvocation
			runner := func(name string, args ...string) error {
				commands = append(commands, commandInvocation{name: name, args: append([]string(nil), args...)})
				return errors.New("OpenSSL unavailable")
			}

			err := test.run(paths, "linux", runner)
			if err == nil || !strings.Contains(err.Error(), "OpenSSL 3.0 or newer development files are required") {
				t.Fatalf("expected missing OpenSSL error, got %v", err)
			}
			if len(commands) != 1 {
				t.Fatalf("expected only the OpenSSL check before failure, got %#v", commands)
			}
			assertOpenSSLProbe(t, commands[0])
		})
	}
}

func TestOpenSSLCheckProjectEnablesCLanguage(t *testing.T) {
	var seenCMakeLists string
	runner := func(name string, args ...string) error {
		if name != "cmake" || len(args) != 4 || args[0] != "-S" || args[2] != "-B" {
			t.Fatalf("unexpected cmake invocation: %s %v", name, args)
		}
		data, err := os.ReadFile(filepath.Join(args[1], "CMakeLists.txt"))
		if err != nil {
			t.Fatalf("read CMakeLists.txt: %v", err)
		}
		seenCMakeLists = string(data)
		return nil
	}

	if err := checkOpenSSLDevelopmentFiles(runner); err != nil {
		t.Fatalf("checkOpenSSLDevelopmentFiles failed: %v", err)
	}
	if !strings.Contains(seenCMakeLists, "project(llamactl_openssl_check LANGUAGES C)") {
		t.Fatalf("CMakeLists.txt does not enable C language: %q", seenCMakeLists)
	}
	if strings.Contains(seenCMakeLists, "NONE") {
		t.Fatalf("CMakeLists.txt still uses NONE: %q", seenCMakeLists)
	}
	if !strings.Contains(seenCMakeLists, "find_package(OpenSSL 3.0 QUIET COMPONENTS SSL)") {
		t.Fatalf("CMakeLists.txt missing find_package(OpenSSL): %q", seenCMakeLists)
	}
}

func TestUpdateLlamaCPPRequiresManagedServer(t *testing.T) {
	paths := llamaPathsForHome(t.TempDir(), "linux")
	if err := os.MkdirAll(filepath.Join(paths.repoDir, ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	var commandCount int
	runner := func(string, ...string) error {
		commandCount++
		return nil
	}
	if err := updateLlamaCPPForTest(paths, "linux", runner); err == nil || !strings.Contains(err.Error(), "llama-server is not installed") {
		t.Fatalf("expected missing server error, got %v", err)
	}
	if commandCount != 0 {
		t.Fatalf("expected no commands before missing-server error, got %d", commandCount)
	}
}

func hasArg(args []string, expected string) bool {
	for _, arg := range args {
		if arg == expected {
			return true
		}
	}
	return false
}

func hasArgPair(args []string, expectedFlag, expectedValue string) bool {
	for index := 0; index+1 < len(args); index++ {
		if args[index] == expectedFlag && args[index+1] == expectedValue {
			return true
		}
	}
	return false
}
