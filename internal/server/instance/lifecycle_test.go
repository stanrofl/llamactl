package instance

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

func helperArgs(mode string, port int, marker string) []string {
	return []string{"-test.run=^TestLifecycleHelperProcess$", "--", mode, strconv.Itoa(port), marker}
}

func TestLifecycleHelperProcess(t *testing.T) {
	var args []string
	for index, arg := range os.Args {
		if arg == "--" {
			args = os.Args[index+1:]
			break
		}
	}
	if len(args) == 0 {
		return
	}
	if len(args) != 3 {
		os.Exit(2)
	}
	port, err := strconv.Atoi(args[1])
	if err != nil {
		os.Exit(2)
	}
	switch args[0] {
	case "server", "loading", "delayed", "resist":
		if args[0] == "resist" {
			signal.Ignore(syscall.SIGTERM)
		}
		listener, err := net.Listen("tcp4", fmt.Sprintf("127.0.0.1:%d", port))
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Println(args[2])
		var probes atomic.Int32
		handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/health" && r.URL.Path != "/ready" {
				http.NotFound(w, r)
			} else if args[0] == "loading" {
				w.WriteHeader(http.StatusServiceUnavailable)
			} else if args[0] == "delayed" && probes.Add(1) < 3 {
				w.WriteHeader(http.StatusServiceUnavailable)
			} else {
				w.WriteHeader(http.StatusOK)
			}
		})
		if err := http.Serve(listener, handler); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	case "launch":
		binary, err := os.Executable()
		if err != nil {
			os.Exit(1)
		}
		launch, err := startBackgroundForEngine(binary, helperArgs("server", port, args[2]), LaunchOptions{Port: port})
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if err := json.NewEncoder(os.Stdout).Encode(launch.state); err != nil {
			os.Exit(1)
		}
		ready, err := waitUntilReadyAt(context.Background(), clientURL(port), "/health", "llama-server", launch.exited, 10*time.Second)
		if err != nil || !ready {
			fmt.Fprintf(os.Stderr, "startup failed: ready=%t err=%v\n", ready, err)
			os.Exit(1)
		}
		os.Exit(0)
	case "stop":
		if err := Stop(port); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	case "exit":
		fmt.Println("early exit diagnostic")
		os.Exit(12)
	default:
		os.Exit(2)
	}
}

func freeTestPort(t *testing.T) int {
	t.Helper()
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := listener.Addr().(*net.TCPAddr).Port
	if err := listener.Close(); err != nil {
		t.Fatal(err)
	}
	return port
}

func testBinary(t *testing.T) string {
	t.Helper()
	binary, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	return binary
}

func copyTestBinary(t *testing.T, dest string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(dest), 0755); err != nil {
		t.Fatal(err)
	}
	source, err := os.Open(testBinary(t))
	if err != nil {
		t.Fatal(err)
	}
	target, err := os.OpenFile(dest, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0700)
	if err != nil {
		source.Close()
		t.Fatal(err)
	}
	_, copyErr := io.Copy(target, source)
	if err := errors.Join(copyErr, source.Close(), target.Close()); err != nil {
		t.Fatal(err)
	}
}

func registerProcessCleanup(t *testing.T, state instanceState) {
	t.Helper()
	t.Cleanup(func() {
		if err := terminateProcess(state.PID, state.Identity, true); err != nil && !errors.Is(err, errProcessNotFound) {
			t.Errorf("clean up helper PID %d: %v", state.PID, err)
		}
		if gone, err := waitForInstanceExit(state, 5*time.Second); err != nil || !gone {
			t.Errorf("helper PID %d still running: gone=%t err=%v", state.PID, gone, err)
		}
	})
}

func startTestServer(t *testing.T, binary, mode string, port int, marker string) backgroundLaunch {
	t.Helper()
	launch, err := startBackgroundForEngine(binary, helperArgs(mode, port, marker), LaunchOptions{Port: port})
	if err != nil {
		t.Fatal(err)
	}
	registerProcessCleanup(t, launch.state)
	if mode == "server" {
		ready, err := waitUntilReadyAt(context.Background(), clientURL(port), "/health", "llama-server", launch.exited, 10*time.Second)
		if err != nil || !ready {
			t.Fatalf("helper did not start: ready=%t err=%v", ready, err)
		}
	}
	return launch
}

func readTestInstance(t *testing.T, port int) *instanceRef {
	t.Helper()
	var ref *instanceRef
	if err := withStateLock(func(dir string) (err error) {
		ref, err = findInstance(dir, port)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	return ref
}

func TestBackgroundInstancesHaveIndependentState(t *testing.T) {
	useTempHome(t)
	firstPort := freeTestPort(t)
	first := startTestServer(t, testBinary(t), "server", firstPort, "first-instance")
	secondPort := freeTestPort(t)
	second := startTestServer(t, testBinary(t), "server", secondPort, "second-instance")
	if first.path == second.path {
		t.Fatal("instances share state paths")
	}
	for _, launch := range []backgroundLaunch{first, second} {
		if got := readTestInstance(t, launch.state.Port); got == nil || got.state.Token != launch.state.Token {
			t.Fatalf("missing independent state for port %d: %+v", launch.state.Port, got)
		}
	}
	if err := Stop(firstPort); err != nil {
		t.Fatal(err)
	}
	if ref := readTestInstance(t, firstPort); ref != nil {
		t.Fatal("stopped instance retained state")
	}
	if _, err := matchingProcess(second.state); err != nil {
		t.Fatalf("stopping first instance affected second: %v", err)
	}
	if err := Stop(freeTestPort(t)); err == nil {
		t.Fatal("stop for an unmanaged port should fail")
	}
	if _, err := matchingProcess(second.state); err != nil {
		t.Fatalf("missing-port stop affected second instance: %v", err)
	}
	if err := Stop(secondPort); err != nil {
		t.Fatal(err)
	}
}

func TestConcurrentBackgroundLaunchesAcrossProcesses(t *testing.T) {
	for _, samePort := range []bool{false, true} {
		t.Run(fmt.Sprintf("same-port=%t", samePort), func(t *testing.T) {
			useTempHome(t)
			firstPort := freeTestPort(t)
			secondPort := firstPort
			if !samePort {
				for secondPort == firstPort {
					secondPort = freeTestPort(t)
				}
			}
			ports := []int{firstPort, secondPort}
			markers := []string{"alpha", "beta"}
			commands := make([]*exec.Cmd, 2)
			stdout := make([]bytes.Buffer, 2)
			stderr := make([]bytes.Buffer, 2)
			for index := range commands {
				command := exec.Command(testBinary(t), helperArgs("launch", ports[index], markers[index])...)
				command.Stdout, command.Stderr = &stdout[index], &stderr[index]
				if err := command.Start(); err != nil {
					t.Fatal(err)
				}
				commands[index] = command
				t.Cleanup(func() {
					if command.ProcessState == nil {
						if err := command.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
							t.Errorf("terminate launcher helper: %v", err)
						}
						_ = command.Wait()
					}
				})
			}
			var successes int
			for index, command := range commands {
				err := command.Wait()
				if stdout[index].Len() > 0 {
					var state instanceState
					if decodeErr := json.Unmarshal(stdout[index].Bytes(), &state); decodeErr != nil {
						t.Fatalf("invalid helper state: %s: %v", stdout[index].String(), decodeErr)
					}
					registerProcessCleanup(t, state)
				}
				if err == nil {
					successes++
				} else if !samePort || !strings.Contains(stderr[index].String(), "already running") {
					t.Fatalf("unexpected helper failure: %v\n%s", err, stderr[index].String())
				}
			}
			wantSuccesses := 2
			if samePort {
				wantSuccesses = 1
			}
			if successes != wantSuccesses {
				t.Fatalf("got %d successful launches, want %d", successes, wantSuccesses)
			}
			if samePort {
				ref := readTestInstance(t, firstPort)
				if ref == nil {
					t.Fatal("winner is untracked")
				}
				if err := Stop(firstPort); err != nil {
					t.Fatal(err)
				}
			} else {
				for _, port := range ports {
					if ref := readTestInstance(t, port); ref == nil {
						t.Fatalf("port %d is untracked", port)
					}
					if err := Stop(port); err != nil {
						t.Fatal(err)
					}
				}
			}
		})
	}
}

func TestStopDuringStartupAndOldWaiterCannotRemoveReplacement(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	first := startTestServer(t, testBinary(t), "loading", port, "loading")
	if err := Stop(port); err != nil {
		t.Fatal(err)
	}
	if ready, err := waitUntilReadyAt(context.Background(), clientURL(port), "/health", "llama-server", first.exited, 5*time.Second); err == nil || ready {
		t.Fatalf("startup waiter should observe the stopped child: ready=%t err=%v", ready, err)
	}
	replacement := startTestServer(t, testBinary(t), "server", port, "replacement")
	if err := cleanupInstance(first.ref()); err != nil {
		t.Fatal(err)
	}
	if ref := readTestInstance(t, port); ref == nil || ref.state.Token != replacement.state.Token {
		t.Fatal("old waiter deleted replacement state")
	}
	if err := verifyLaunch(first.ref()); err == nil {
		t.Fatal("old launch should not report the replacement as ready")
	}
	if err := Stop(port); err != nil {
		t.Fatal(err)
	}
}

func TestStopIdentityMismatchDoesNotSignalReplacement(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	launch := startTestServer(t, testBinary(t), "server", port, "keep-alive")
	stale := launch.ref()
	stale.state.Identity.Started += "-different"
	if err := withStateLock(func(string) error { return saveState(stale) }); err != nil {
		t.Fatal(err)
	}
	if err := Stop(port); err == nil {
		t.Fatal("stale identity should report a missing managed process")
	}
	if _, err := matchingProcess(launch.state); err != nil {
		t.Fatalf("identity mismatch signaled replacement: %v", err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("confirmed stale state should be removed")
	}
}

func TestFailedBackgroundLaunchAndEarlyExitCleanupState(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	if _, err := startBackgroundForEngine(filepath.Join(t.TempDir(), "missing"), nil, LaunchOptions{Port: port}); err == nil {
		t.Fatal("missing executable should fail")
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("failed spawn left state")
	}
	err := LaunchBackgroundWithOptions(testBinary(t), helperArgs("exit", port, ""), LaunchOptions{
		Model: "test",
		Port:  port,
	})
	if err == nil || !strings.Contains(err.Error(), "exited during startup") {
		t.Fatalf("expected early-exit error, got %v", err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("early exit left state")
	}
}

func TestStartBackgroundDeferredWaitReapsEarlyExit(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	launch, err := startBackgroundForEngine(testBinary(t), helperArgs("exit", port, ""), LaunchOptions{Port: port})
	if err != nil {
		if ref := readTestInstance(t, port); ref != nil {
			t.Fatalf("failed start left state after error %v", err)
		}
		return
	}
	select {
	case waitErr := <-launch.exited:
		if waitErr == nil {
			t.Fatal("expected non-zero exit error from helper")
		}
	case <-time.After(5 * time.Second):
		_ = terminateProcess(launch.state.PID, launch.state.Identity, true)
		t.Fatal("timed out waiting for early-exit helper to be reaped")
	}
	if err := cleanupInstance(launch.ref()); err != nil {
		t.Fatalf("cleanup failed: %v", err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("early exit left state after cleanup")
	}
}

func TestCheckPortReadyForLaunchDetectsLoadingInstanceAndCleansStaleState(t *testing.T) {
	home := useTempHome(t)
	port := freeTestPort(t)
	selfIdentity, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	token, err := newLaunchToken()
	if err != nil {
		t.Fatal(err)
	}
	statePath := instancePath(filepath.Join(home, ".llamactl"), port)
	ref := instanceRef{
		path: statePath,
		state: instanceState{
			Version:  1,
			Engine:   "llama.cpp",
			Port:     port,
			PID:      os.Getpid(),
			Identity: selfIdentity,
			Token:    token,
			Status:   "running",
		},
	}
	if err := withStateLock(func(string) error { return saveState(ref) }); err != nil {
		t.Fatal(err)
	}

	if err := CheckPortReadyForLaunch(port); err == nil || !strings.Contains(err.Error(), "already running") {
		t.Fatalf("expected already running error for loading managed instance, got %v", err)
	}

	ref.state.Identity.Started = "stale-start-time"
	if err := withStateLock(func(string) error { return saveState(ref) }); err != nil {
		t.Fatal(err)
	}
	if err := CheckPortReadyForLaunch(port); err != nil {
		t.Fatalf("expected stale state to be cleaned and port available, got %v", err)
	}
	if got := readTestInstance(t, port); got != nil {
		t.Fatalf("expected stale state file to be removed, got %+v", got)
	}
}

func TestLegacyInstanceIsPortMatched(t *testing.T) {
	for _, legacyPort := range []int{8888, freeTestPort(t)} {
		t.Run(strconv.Itoa(legacyPort), func(t *testing.T) {
			home := useTempHome(t)
			binary := filepath.Join(t.TempDir(), "llama-server")
			if os.PathSeparator == '\\' {
				binary += ".exe"
			}
			source, err := os.Open(testBinary(t))
			if err != nil {
				t.Fatal(err)
			}
			target, err := os.OpenFile(binary, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0700)
			if err != nil {
				source.Close()
				t.Fatal(err)
			}
			_, copyErr := io.Copy(target, source)
			if err := errors.Join(copyErr, source.Close(), target.Close()); err != nil {
				t.Fatal(err)
			}
			// An unused legacy port avoids depending on port 8888 being free on
			// a shared host; legacy routing uses the stored port, not a listener.
			actualPort := freeTestPort(t)
			cmd := exec.Command(binary, helperArgs("server", actualPort, "legacy")...)
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			go func() { _ = cmd.Wait() }()
			identity, err := inspectProcess(cmd.Process.Pid)
			if err != nil {
				t.Fatal(err)
			}
			legacyState := instanceState{Version: 1, PID: cmd.Process.Pid, Identity: identity}
			registerProcessCleanup(t, legacyState)
			dir := filepath.Join(home, ".llamactl")
			if err := os.MkdirAll(dir, 0700); err != nil {
				t.Fatal(err)
			}
			legacyPath := filepath.Join(dir, pidFileName)
			if err := os.WriteFile(legacyPath, fmt.Appendf(nil, "%d\n%d", cmd.Process.Pid, legacyPort), 0600); err != nil {
				t.Fatal(err)
			}
			otherPort := freeTestPort(t)
			for otherPort == legacyPort || otherPort == actualPort {
				otherPort = freeTestPort(t)
			}
			modern := startTestServer(t, testBinary(t), "server", otherPort, "modern")
			wrongPort := freeTestPort(t)
			for wrongPort == legacyPort || wrongPort == otherPort {
				wrongPort = freeTestPort(t)
			}
			if err := Stop(wrongPort); err == nil {
				t.Fatal("wrong-port stop should not select legacy instance")
			}
			if _, err := matchingProcess(legacyState); err != nil {
				t.Fatalf("wrong-port stop affected legacy instance: %v", err)
			}
			stop := exec.Command(testBinary(t), helperArgs("stop", legacyPort, "")...)
			output, err := stop.CombinedOutput()
			if err != nil || !strings.Contains(string(output), "weaker PID-reuse verification") {
				t.Fatalf("legacy stop should warn and succeed: %v\n%s", err, output)
			}
			if _, err := os.Stat(legacyPath); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("legacy state not removed: %v", err)
			}
			if _, err := matchingProcess(modern.state); err != nil {
				t.Fatalf("legacy stop affected modern instance: %v", err)
			}
			if err := Stop(otherPort); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestStoppingStateAndAbandonedStopRecovery(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	launch := startTestServer(t, testBinary(t), "server", port, "stopping")
	ownerIdentity, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	ref := launch.ref()
	ref.state.Status = "stopping"
	ref.state.Stopper = &processOwner{PID: os.Getpid(), Identity: ownerIdentity}
	if err := withStateLock(func(string) error { return saveState(ref) }); err != nil {
		t.Fatal(err)
	}
	if err := Stop(port); err == nil || !strings.Contains(err.Error(), "already stopping") {
		t.Fatalf("simultaneous stop must report in progress: %v", err)
	}
	ref.state.Stopper.Identity.Started += "-previous-process"
	if err := withStateLock(func(string) error { return saveState(ref) }); err != nil {
		t.Fatal(err)
	}
	if err := Stop(port); err != nil {
		t.Fatalf("abandoned stop should be recoverable: %v", err)
	}
}

func TestSimultaneousStopsAcrossProcesses(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	launch := startTestServer(t, testBinary(t), "server", port, "simultaneous-stop")
	var commands [2]*exec.Cmd
	var output [2]bytes.Buffer
	for index := range commands {
		command := exec.Command(testBinary(t), helperArgs("stop", port, "")...)
		command.Stdout, command.Stderr = &output[index], &output[index]
		if err := command.Start(); err != nil {
			t.Fatal(err)
		}
		commands[index] = command
	}
	successes := 0
	for index, command := range commands {
		if err := command.Wait(); err == nil {
			successes++
		} else {
			text := output[index].String()
			if !strings.Contains(text, "already stopping") &&
				!strings.Contains(text, "no running managed instance") &&
				!strings.Contains(text, "no managed background instance") {
				t.Fatalf("unexpected simultaneous stop failure: %v\n%s", err, text)
			}
		}
	}
	if successes != 1 {
		t.Fatalf("expected exactly one completed stop, got %d", successes)
	}
	if _, err := matchingProcess(launch.state); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("instance survived simultaneous stops: %v", err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("simultaneous stops left state")
	}
}

func TestStaleStateRecovery(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	first := startTestServer(t, testBinary(t), "server", port, "old")
	if err := terminateProcess(first.state.PID, first.state.Identity, true); err != nil {
		t.Fatal(err)
	}
	select {
	case <-first.exited:
	case <-time.After(5 * time.Second):
		t.Fatal("helper was not reaped")
	}
	if gone, err := waitForInstanceExit(first.state, 5*time.Second); err != nil || !gone {
		t.Fatalf("helper did not exit: gone=%t err=%v", gone, err)
	}
	replacement := startTestServer(t, testBinary(t), "server", port, "new")
	if replacement.state.Token == first.state.Token {
		t.Fatal("replacement reused old launch identity")
	}
	if err := Stop(port); err != nil {
		t.Fatal(err)
	}
}

func TestStopForcesTerminationWhenGracefulSignalIsIgnored(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	launch := startTestServer(t, testBinary(t), "resist", port, "ignore-graceful-stop")
	if ready, err := waitUntilReadyAt(context.Background(), clientURL(port), "/health", "llama-server", launch.exited, 10*time.Second); err != nil || !ready {
		t.Fatalf("helper did not become ready: ready=%t err=%v", ready, err)
	}
	if err := Stop(port); err != nil {
		t.Fatalf("forced termination failed: %v", err)
	}
	if _, err := matchingProcess(launch.state); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("helper survived forced termination: %v", err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("forced termination left state")
	}
}

func TestStopAfterSymlinkedExecutableUpdate(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlinked running-binary replacement test is Unix-only")
	}
	useTempHome(t)
	root := t.TempDir()
	v1Dir := filepath.Join(root, "v1")
	v2Dir := filepath.Join(root, "v2")
	currentLink := filepath.Join(root, "current")
	if err := os.MkdirAll(v1Dir, 0755); err != nil {
		t.Fatal(err)
	}
	v1Bin := filepath.Join(v1Dir, "python3.13")
	copyTestBinary(t, v1Bin)
	if err := os.Symlink("python3.13", filepath.Join(v1Dir, "python3")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(v1Dir, currentLink); err != nil {
		t.Fatal(err)
	}

	port := freeTestPort(t)
	launchBinary := filepath.Join(currentLink, "python3")
	launch, err := startBackgroundForEngine(launchBinary, helperArgs("server", port, "splash-update"), LaunchOptions{Engine: "splash", Model: "org/model", Port: port})
	if err != nil {
		t.Fatal(err)
	}
	registerProcessCleanup(t, launch.state)
	ready, err := waitUntilReadyAt(context.Background(), clientURL(port), "/ready", "splash", launch.exited, 10*time.Second)
	if err != nil || !ready {
		t.Fatalf("helper did not become ready: ready=%t err=%v", ready, err)
	}

	v2Bin := filepath.Join(v2Dir, "python3.14")
	copyTestBinary(t, v2Bin)
	if err := os.Symlink("python3.14", filepath.Join(v2Dir, "python3")); err != nil {
		t.Fatal(err)
	}
	nextLink := currentLink + ".next"
	if err := os.Symlink(v2Dir, nextLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(nextLink, currentLink); err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(v1Dir); err != nil {
		t.Fatal(err)
	}

	instances, err := List()
	if err != nil || len(instances) != 1 || instances[0].Status != "ready" {
		t.Fatalf("expected ready splash instance after update, got %+v, err=%v", instances, err)
	}
	if err := Stop(port); err != nil {
		t.Fatalf("Stop failed after symlinked executable update: %v", err)
	}
	if _, err := matchingProcess(launch.state); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("process survived Stop after update: %v", err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("Stop left instance state behind")
	}
}

func TestStopIfOwnedVerifiesLaunchToken(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	first := startTestServer(t, testBinary(t), "server", port, "first")

	stopped, err := StopIfOwned(port, "00000000000000000000000000000000")
	if err != nil || stopped {
		t.Fatalf("expected non-matching token to skip stop, got stopped=%t err=%v", stopped, err)
	}
	if _, err := matchingProcess(first.state); err != nil {
		t.Fatalf("non-matching token affected running server: %v", err)
	}

	if err := Stop(port); err != nil {
		t.Fatal(err)
	}
	select {
	case <-first.exited:
	case <-time.After(5 * time.Second):
		t.Fatal("first helper was not reaped")
	}
	replacement := startTestServer(t, testBinary(t), "server", port, "replacement")
	stopped, err = StopIfOwned(port, first.state.Token)
	if err != nil || stopped {
		t.Fatalf("expected stale token to skip replacement, got stopped=%t err=%v", stopped, err)
	}
	if _, err := matchingProcess(replacement.state); err != nil {
		t.Fatalf("stale token terminated replacement: %v", err)
	}
	if ref := readTestInstance(t, port); ref == nil || ref.state.Token != replacement.state.Token {
		t.Fatalf("stale token altered replacement state: %+v", ref)
	}

	stopped, err = StopIfOwned(port, replacement.state.Token)
	if err != nil || !stopped {
		t.Fatalf("expected matching token to stop replacement, got stopped=%t err=%v", stopped, err)
	}
	select {
	case <-replacement.exited:
	case <-time.After(5 * time.Second):
		t.Fatal("replacement helper was not reaped")
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("owned stop left state behind")
	}

	stopped, err = StopIfOwned(port, replacement.state.Token)
	if err != nil || stopped {
		t.Fatalf("expected already-stopped instance to return (false, nil), got stopped=%t err=%v", stopped, err)
	}

	stale := startTestServer(t, testBinary(t), "server", port, "stale-owned")
	if err := terminateProcess(stale.state.PID, stale.state.Identity, true); err != nil {
		t.Fatal(err)
	}
	select {
	case <-stale.exited:
	case <-time.After(5 * time.Second):
		t.Fatal("stale helper was not reaped")
	}
	if gone, err := waitForInstanceExit(stale.state, 5*time.Second); err != nil || !gone {
		t.Fatalf("stale helper did not exit: gone=%t err=%v", gone, err)
	}
	stopped, err = StopIfOwned(port, stale.state.Token)
	if err != nil || stopped {
		t.Fatalf("expected stale owned process to return (false, nil), got stopped=%t err=%v", stopped, err)
	}
	if ref := readTestInstance(t, port); ref != nil {
		t.Fatal("stale owned state was not removed")
	}

	if _, err := StopIfOwned(port, "   "); err == nil {
		t.Fatal("expected empty token to be rejected")
	}
}

func TestLaunchBackgroundContextWaitsAndPreservesStateOnCancel(t *testing.T) {
	useTempHome(t)
	port := freeTestPort(t)
	res, err := launchBackgroundContext(context.Background(), testBinary(t), helperArgs("delayed", port, "delayed-ready"), LaunchOptions{
		Model: "test",
		Port:  port,
	})
	if err != nil || res.Port != port || res.Token == "" {
		t.Fatalf("expected delayed launch to succeed, got res=%+v err=%v", res, err)
	}
	if err := Stop(port); err != nil {
		t.Fatal(err)
	}

	cancelPort := freeTestPort(t)
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(150 * time.Millisecond)
		cancel()
	}()
	canceledRes, err := launchBackgroundContext(ctx, testBinary(t), helperArgs("loading", cancelPort, "still-loading"), LaunchOptions{
		Model: "test",
		Port:  cancelPort,
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if canceledRes.Port != cancelPort || canceledRes.Token == "" {
		t.Fatalf("expected launch identity to be returned on cancel, got %+v", canceledRes)
	}
	ref := readTestInstance(t, cancelPort)
	if ref == nil || ref.state.Token != canceledRes.Token {
		t.Fatalf("expected instance state to be preserved on cancel, got %+v", ref)
	}
	t.Cleanup(func() {
		_, _ = StopIfOwned(cancelPort, canceledRes.Token)
	})
}

func TestWaitUntilInstanceReadyStates(t *testing.T) {
	useTempHome(t)

	// Transitions from 503 to 200.
	port := freeTestPort(t)
	delayed := startTestServer(t, testBinary(t), "delayed", port, "delayed-wait")
	if err := waitUntilInstanceReady(context.Background(), port, delayed.state.Token, 25*time.Millisecond); err != nil {
		t.Fatalf("expected delayed server to become ready, got %v", err)
	}
	if err := Stop(port); err != nil {
		t.Fatal(err)
	}

	// Token mismatch fails fast.
	loadingPort := freeTestPort(t)
	loading := startTestServer(t, testBinary(t), "loading", loadingPort, "loading-wait")
	if err := waitUntilInstanceReady(context.Background(), loadingPort, "wrong-token", 25*time.Millisecond); err == nil {
		t.Fatal("expected token mismatch to fail")
	}

	// Context cancel fails cleanly while leaving process intact.
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(100 * time.Millisecond)
		cancel()
	}()
	if err := waitUntilInstanceReady(ctx, loadingPort, loading.state.Token, 25*time.Millisecond); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}

	// Stopping state fails fast.
	ref := loading.ref()
	ownerIdentity, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	ref.state.Status = "stopping"
	ref.state.Stopper = &processOwner{PID: os.Getpid(), Identity: ownerIdentity}
	if err := withStateLock(func(string) error { return saveState(ref) }); err != nil {
		t.Fatal(err)
	}
	if err := waitUntilInstanceReady(context.Background(), loadingPort, loading.state.Token, 25*time.Millisecond); err == nil || !strings.Contains(err.Error(), "stopping") {
		t.Fatalf("expected stopping error, got %v", err)
	}

	// Exited process fails fast.
	if err := terminateProcess(loading.state.PID, loading.state.Identity, true); err != nil {
		t.Fatal(err)
	}
	select {
	case <-loading.exited:
	case <-time.After(5 * time.Second):
		t.Fatal("loading helper was not reaped")
	}
	ref.state.Status = "running"
	ref.state.Stopper = nil
	if err := withStateLock(func(string) error { return saveState(ref) }); err != nil {
		t.Fatal(err)
	}
	if err := waitUntilInstanceReady(context.Background(), loadingPort, loading.state.Token, 25*time.Millisecond); err == nil || !strings.Contains(err.Error(), "exited") {
		t.Fatalf("expected exited error, got %v", err)
	}
}

func TestWaitUntilInstanceReadyDetectsReplacementWithEmptyToken(t *testing.T) {
	home := useTempHome(t)
	port := freeTestPort(t)
	stateDirPath := filepath.Join(home, ".llamactl")
	if err := os.MkdirAll(stateDirPath, 0700); err != nil {
		t.Fatal(err)
	}

	// Copy the test binary as "llama-server" so legacy Version 0 matching recognizes it.
	fakeBinary := filepath.Join(t.TempDir(), "llama-server")
	copyTestBinary(t, fakeBinary)
	loading := startTestServer(t, fakeBinary, "loading", port, "legacy-1")
	t.Cleanup(func() {
		_ = terminateProcess(loading.state.PID, loading.state.Identity, true)
		<-loading.exited
	})
	// Replace the v1 state record with a legacy two-line PID file (Version 0, empty Token).
	if err := removeState(loading.path); err != nil {
		t.Fatal(err)
	}
	legacyPath := filepath.Join(stateDirPath, pidFileName)
	if err := os.WriteFile(legacyPath, []byte(fmt.Sprintf("%d\n%d\n", loading.state.PID, port)), 0600); err != nil {
		t.Fatal(err)
	}

	// Start a separate replacement process and swap the legacy PID file while waiting.
	replacement := startTestServer(t, fakeBinary, "loading", freeTestPort(t), "legacy-2")
	t.Cleanup(func() {
		_ = terminateProcess(replacement.state.PID, replacement.state.Identity, true)
		<-replacement.exited
	})
	go func() {
		time.Sleep(80 * time.Millisecond)
		_ = withStateLock(func(string) error {
			return os.WriteFile(legacyPath, []byte(fmt.Sprintf("%d\n%d\n", replacement.state.PID, port)), 0600)
		})
	}()

	err := waitUntilInstanceReady(context.Background(), port, "", 25*time.Millisecond)
	if err == nil || !strings.Contains(err.Error(), "stopped or replaced") {
		t.Fatalf("expected stopped or replaced error for empty-token wait, got %v", err)
	}
}
