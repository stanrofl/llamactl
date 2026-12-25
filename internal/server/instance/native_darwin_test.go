package instance

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestNativeDarwinExitedProcess(t *testing.T) {
	for i := 0; i < 20; i++ {
		cmd := exec.Command("/bin/sh", "-c", "printf 'ready\\n'; read line")
		input, err := cmd.StdinPipe()
		if err != nil {
			t.Fatal(err)
		}
		output, err := cmd.StdoutPipe()
		if err != nil {
			t.Fatal(err)
		}
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		func() {
			defer cmd.Wait()
			defer input.Close()
			if _, err := bufio.NewReader(output).ReadString('\n'); err != nil {
				t.Fatal(err)
			}
			if _, err := inspectProcess(cmd.Process.Pid); err != nil {
				t.Fatal(err)
			}
			input.Close()
			deadline := time.Now().Add(time.Second)
			for time.Now().Before(deadline) {
				_, err := inspectProcess(cmd.Process.Pid)
				if errors.Is(err, errProcessNotFound) {
					return
				}
				if err != nil {
					t.Errorf("exit inspection returned a query error instead of absence: %v", err)
					return
				}
			}
			t.Error("exited child was not detected")
		}()
	}
}

func TestNativeDarwinRelativeSelfExecutable(t *testing.T) {
	if os.Getenv("LLAMACTL_TEST_RELATIVE_SELF") != "" {
		identity, err := inspectProcess(os.Getpid())
		if err != nil {
			t.Fatal(err)
		}
		if !filepath.IsAbs(identity.Executable) {
			t.Fatalf("relative executable identity: %q", identity.Executable)
		}
		return
	}

	dir, err := os.MkdirTemp(".", ".llamactl-relative-executable-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "llamactl")
	if err := os.Symlink(executable, link); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command("./"+filepath.Join(filepath.Base(dir), "llamactl"), "-test.run=^TestNativeDarwinRelativeSelfExecutable$")
	cmd.Env = append(os.Environ(), "LLAMACTL_TEST_RELATIVE_SELF=1")
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("inspect self when launched via relative path: %v\n%s", err, output)
	}
}

func TestNativeDarwinRelativeSiblingHelper(t *testing.T) {
	if os.Getenv("LLAMACTL_TEST_RELATIVE_SIBLING") == "" {
		return
	}
	identity, err := inspectProcess(os.Getpid())
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err := json.NewEncoder(os.Stdout).Encode(identity); err != nil {
		os.Exit(1)
	}
	_, _ = io.Copy(io.Discard, os.Stdin)
}

func TestNativeDarwinRelativeSiblingExecutable(t *testing.T) {
	dir, err := os.MkdirTemp(".", ".llamactl-relative-sibling-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "llamactl")
	if err := os.Symlink(executable, link); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command("./"+filepath.Join(filepath.Base(dir), "llamactl"), "-test.run=^TestNativeDarwinRelativeSiblingHelper$")
	cmd.Env = append(os.Environ(), "LLAMACTL_TEST_RELATIVE_SIBLING=1")
	input, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	output, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = input.Close()
		_ = cmd.Wait()
	}()

	line, err := bufio.NewReader(output).ReadBytes('\n')
	if err != nil {
		t.Fatal(err)
	}
	var childIdentity processIdentity
	if err := json.Unmarshal(line, &childIdentity); err != nil {
		t.Fatal(err)
	}

	matched, err := inspectProcessForMatch(cmd.Process.Pid, childIdentity)
	if err != nil {
		t.Fatalf("inspectProcessForMatch failed for relative sibling: %v", err)
	}
	if !sameProcessIdentity(childIdentity, matched) {
		t.Fatalf("identity mismatch: got %+v, want %+v", matched, childIdentity)
	}

	wrong := childIdentity
	wrong.Executable = "/usr/bin/unrelated"
	wrong.ExecPath = "/usr/bin/unrelated"
	if _, err := inspectProcessForMatch(cmd.Process.Pid, wrong); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("expected errProcessNotFound for mismatched executable, got %v", err)
	}
}

func TestNativeDarwinLegacyPIDReusedByPID1(t *testing.T) {
	_, err := matchingProcess(instanceState{Version: 0, PID: 1, Port: 8080, Legacy: true})
	if !errors.Is(err, errProcessNotFound) {
		t.Fatalf("expected legacy PID 1 (launchd) to return errProcessNotFound, got %v", err)
	}
}

func TestNativeDarwinShortProcArgsRechecksExit(t *testing.T) {
	for _, raw := range [][]byte{{}, {1, 2, 3, 4}, {1, 0, 0, 0, 0}, {1, 0, 0, 0, 'a'}} {
		_, parseErr := parseDarwinProcArgsExecutable(raw)
		if parseErr == nil {
			t.Fatalf("expected parse error for %v", raw)
		}
		err := processExecutableQueryError(999, "100:000000", parseErr, func(int) (string, error) {
			return "", errProcessNotFound
		})
		if !errors.Is(err, errProcessNotFound) {
			t.Fatalf("expected errProcessNotFound when process exited, got %v", err)
		}
	}
}

func TestNativeDarwinWaitStdinHelper(t *testing.T) {
	if os.Getenv("LLAMACTL_TEST_WAIT_STDIN") == "" {
		return
	}
	fmt.Println("ready")
	_, _ = io.Copy(io.Discard, os.Stdin)
}

func TestNativeDarwinSymlinkUpdatePreservesMatchAndTerminates(t *testing.T) {
	root := t.TempDir()
	v1Dir := filepath.Join(root, "Cellar", "splash", "0.1.0")
	v2Dir := filepath.Join(root, "Cellar", "splash", "0.2.0")
	optLink := filepath.Join(root, "opt", "splash")
	if err := os.MkdirAll(filepath.Dir(optLink), 0755); err != nil {
		t.Fatal(err)
	}
	v1Bin := filepath.Join(v1Dir, "libexec", "python", "bin", "python3.13")
	copyTestBinary(t, v1Bin)
	if err := os.Symlink("python3.13", filepath.Join(filepath.Dir(v1Bin), "python3")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(v1Dir, optLink); err != nil {
		t.Fatal(err)
	}

	launchPath := filepath.Join(optLink, "libexec", "python", "bin", "python3")
	cmd := exec.Command(launchPath, "-test.run=^TestNativeDarwinWaitStdinHelper$")
	cmd.Env = append(os.Environ(), "LLAMACTL_TEST_WAIT_STDIN=1")
	input, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	output, err := cmd.StdoutPipe()
	if err != nil {
		input.Close()
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		input.Close()
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	waited := false
	t.Cleanup(func() {
		input.Close()
		if !waited {
			_ = cmd.Process.Kill()
			<-exited
		}
	})
	if _, err := bufio.NewReader(output).ReadString('\n'); err != nil {
		t.Fatal(err)
	}

	initialIdentity, err := inspectProcess(cmd.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	if initialIdentity.ExecPath != filepath.Clean(launchPath) {
		t.Fatalf("ExecPath = %q, want %q", initialIdentity.ExecPath, filepath.Clean(launchPath))
	}
	state := instanceState{
		Version:  1,
		Engine:   "splash",
		Port:     8888,
		PID:      cmd.Process.Pid,
		Identity: initialIdentity,
	}

	// Simulate upgrading splash: install 0.2.0, repoint opt/splash, delete 0.1.0.
	v2Bin := filepath.Join(v2Dir, "libexec", "python", "bin", "python3.14")
	copyTestBinary(t, v2Bin)
	if err := os.Symlink("python3.14", filepath.Join(filepath.Dir(v2Bin), "python3")); err != nil {
		t.Fatal(err)
	}
	nextLink := optLink + ".next"
	if err := os.Symlink(v2Dir, nextLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(nextLink, optLink); err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(v1Dir); err != nil {
		t.Fatal(err)
	}

	if _, err := matchingProcess(state); err != nil {
		t.Fatalf("matchingProcess failed after symlink upgrade: %v", err)
	}

	// Also ensure removing the symlink path entirely falls back cleanly instead of failing.
	if err := os.RemoveAll(optLink); err != nil {
		t.Fatal(err)
	}
	if _, err := matchingProcess(state); err != nil {
		t.Fatalf("matchingProcess failed after symlink removal: %v", err)
	}

	if err := terminateProcess(cmd.Process.Pid, initialIdentity, false); err != nil {
		t.Fatalf("terminateProcess failed after splash update: %v", err)
	}
	select {
	case <-exited:
		waited = true
	case <-time.After(5 * time.Second):
		t.Fatal("child process did not exit after terminateProcess")
	}
}

func TestNativeDarwinExecveHelper(t *testing.T) {
	execTarget := os.Getenv("LLAMACTL_TEST_EXECVE_TARGET")
	if execTarget == "" {
		return
	}
	port := os.Getenv("LLAMACTL_TEST_EXECVE_PORT")
	args := append([]string{execTarget}, helperArgs("server", mustAtoi(t, port), "splash-execve")...)
	env := filteredEnv(os.Environ(), "LLAMACTL_TEST_EXECVE_TARGET", "LLAMACTL_TEST_EXECVE_PORT")
	if err := syscall.Exec(execTarget, args, env); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func mustAtoi(t *testing.T, value string) int {
	t.Helper()
	var n int
	if _, err := fmt.Sscan(value, &n); err != nil {
		t.Fatal(err)
	}
	return n
}

func filteredEnv(env []string, drop ...string) []string {
	result := make([]string, 0, len(env))
	for _, entry := range env {
		skip := false
		for _, prefix := range drop {
			if len(entry) > len(prefix) && entry[:len(prefix)] == prefix && entry[len(prefix)] == '=' {
				skip = true
				break
			}
		}
		if !skip {
			result = append(result, entry)
		}
	}
	return result
}

func TestNativeDarwinStopAfterExecveAndSymlinkedUpdate(t *testing.T) {
	useTempHome(t)
	root := t.TempDir()
	v1Dir := filepath.Join(root, "Cellar", "splash", "1.7.7")
	v2Dir := filepath.Join(root, "Cellar", "splash", "1.7.8")
	optLink := filepath.Join(root, "opt", "splash")
	if err := os.MkdirAll(filepath.Dir(optLink), 0755); err != nil {
		t.Fatal(err)
	}
	v1Bin := filepath.Join(v1Dir, "libexec", "python", "bin", "python3.13")
	copyTestBinary(t, v1Bin)
	v1Symlink := filepath.Join(filepath.Dir(v1Bin), "python3")
	if err := os.Symlink("python3.13", v1Symlink); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(v1Dir, optLink); err != nil {
		t.Fatal(err)
	}

	resolvedV1Symlink, err := filepath.EvalSymlinks(filepath.Dir(v1Symlink))
	if err != nil {
		t.Fatal(err)
	}
	execTarget := filepath.Join(resolvedV1Symlink, "python3")

	port := freeTestPort(t)
	t.Setenv("LLAMACTL_TEST_EXECVE_TARGET", execTarget)
	t.Setenv("LLAMACTL_TEST_EXECVE_PORT", fmt.Sprintf("%d", port))

	launchBinary := filepath.Join(optLink, "libexec", "python", "bin", "python3")
	launch, err := startBackgroundForEngine(launchBinary, []string{"-test.run=^TestNativeDarwinExecveHelper$"}, LaunchOptions{Engine: "splash", Model: "org/model", Port: port})
	if err != nil {
		t.Fatal(err)
	}
	registerProcessCleanup(t, launch.state)
	ready, err := waitUntilReadyAt(context.Background(), clientURL(port), "/ready", "splash", launch.exited, 10*time.Second)
	if err != nil || !ready {
		t.Fatalf("helper did not become ready: ready=%t err=%v", ready, err)
	}
	if err := verifyLaunch(launch.ref()); err != nil {
		t.Fatalf("verifyLaunch failed: %v", err)
	}

	v2Bin := filepath.Join(v2Dir, "libexec", "python", "bin", "python3.13")
	copyTestBinary(t, v2Bin)
	if err := os.Symlink("python3.13", filepath.Join(filepath.Dir(v2Bin), "python3")); err != nil {
		t.Fatal(err)
	}
	nextLink := optLink + ".next"
	if err := os.Symlink(v2Dir, nextLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(nextLink, optLink); err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(v1Dir); err != nil {
		t.Fatal(err)
	}

	instances, err := List()
	if err != nil || len(instances) != 1 || instances[0].Status != "ready" {
		t.Fatalf("expected ready splash instance after execve + upgrade, got %+v, err=%v", instances, err)
	}
	if err := Stop(port); err != nil {
		t.Fatalf("Stop failed after execve + upgrade: %v", err)
	}
	if _, err := matchingProcess(launch.state); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("process survived Stop after execve + upgrade: %v", err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("Stop left instance state behind")
	}
}

func TestNativeDarwinReusedPrivilegedPIDReportsNotFound(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	token, err := newLaunchToken()
	if err != nil {
		t.Fatal(err)
	}
	state := instanceState{
		Version: 1,
		Engine:  "llama.cpp",
		Port:    port,
		Model:   "org/model",
		PID:     1,
		Identity: processIdentity{
			Executable: "/usr/local/bin/llama-server",
			Started:    "1:000000",
		},
		Token:  token,
		Status: "running",
	}
	if _, err := matchingProcess(state); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("matchingProcess(PID 1) = %v, want errProcessNotFound", err)
	}

	dir, err := stateDir()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := saveState(instanceRef{path: instancePath(dir, port), state: state}); err != nil {
		t.Fatal(err)
	}

	instances, err := List()
	if err != nil {
		t.Fatalf("List returned error for reused privileged PID: %v", err)
	}
	if len(instances) != 1 || instances[0].Status != "stale" {
		t.Fatalf("List = %+v, want 1 stale instance", instances)
	}

	stopErr := Stop(port)
	if stopErr == nil || !strings.Contains(stopErr.Error(), "removing stale state") {
		t.Fatalf("Stop(port) = %v, want removing stale state", stopErr)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("Stop did not clean up stale state file")
	}
}
