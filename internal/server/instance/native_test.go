//go:build darwin || linux || windows

package instance

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func nativeTestDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp(".", ".native-test-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(dir); err != nil {
			t.Error(err)
		}
	})
	absolute, err := filepath.Abs(dir)
	if err != nil {
		t.Fatal(err)
	}
	return absolute
}

func TestNativeInspectSelf(t *testing.T) {
	first, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	if !filepath.IsAbs(first.Executable) || first.Started == "" {
		t.Fatalf("incomplete identity: %+v", first)
	}
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	executable, err = filepath.EvalSymlinks(executable)
	if err != nil {
		t.Fatal(err)
	}
	executable = filepath.Clean(executable)
	if filepath.Separator == '\\' {
		executable = strings.ToLower(executable)
	}
	if first.Executable != executable {
		t.Fatalf("noncanonical executable: got %q, want %q", first.Executable, executable)
	}
	second, err := inspectProcess(os.Getpid())
	if err != nil || first != second {
		t.Fatalf("unstable identity: %+v, %+v, %v", first, second, err)
	}
	// Both mismatches must fail without ever signaling this test process.
	for _, force := range []bool{false, true} {
		expected := first
		expected.Started += "-different"
		if err := terminateProcess(os.Getpid(), expected, force); !errors.Is(err, errProcessNotFound) {
			t.Fatalf("creation mismatch: %v", err)
		}
		expected = first
		expected.Executable += "-different"
		if expected.ExecPath != "" {
			expected.ExecPath += "-different"
		}
		if err := terminateProcess(os.Getpid(), expected, force); !errors.Is(err, errProcessNotFound) {
			t.Fatalf("executable mismatch: %v", err)
		}
	}
}

func TestNativeInvalidPID(t *testing.T) {
	for _, pid := range []int{-1, 0} {
		if _, err := inspectProcess(pid); err == nil || errors.Is(err, errProcessNotFound) {
			t.Fatalf("invalid PID %d must be an explicit error: %v", pid, err)
		}
	}
}

func TestNativeInspectGone(t *testing.T) {
	cmd := exec.Command(os.Args[0], "-test.run=^$")
	if err := cmd.Run(); err != nil {
		t.Fatal(err)
	}
	if _, err := inspectProcess(cmd.Process.Pid); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("exited process must be absent: %v", err)
	}
}

func TestNativeLockHelperProcess(t *testing.T) {
	path := os.Getenv("LLAMACTL_NATIVE_LOCK_HELPER")
	if path == "" {
		return
	}
	if _, err := acquireStateLock(path); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	fmt.Println("locked")
	_, _ = io.Copy(io.Discard, os.Stdin)
	// Deliberately exit without unlocking to exercise OS-owned lock release.
	os.Exit(0)
}

func TestNativeStateLock(t *testing.T) {
	path := filepath.Join(nativeTestDir(t), "state.lock")
	unlock, err := acquireStateLock(path)
	if err != nil {
		t.Fatal(err)
	}
	defer unlock()
	cmd := exec.Command(os.Args[0], "-test.run=^TestNativeLockHelperProcess$")
	cmd.Env = append(os.Environ(), "LLAMACTL_NATIVE_LOCK_HELPER="+path)
	input, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	output, err := cmd.StdoutPipe()
	if err != nil {
		input.Close()
		t.Fatal(err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		input.Close()
		t.Fatal(err)
	}
	waited := false
	defer func() {
		unlock()
		input.Close()
		if !waited {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
		}
	}()
	acquired := make(chan error, 1)
	go func() {
		line, err := bufio.NewReader(output).ReadString('\n')
		if err == nil && strings.TrimSpace(line) != "locked" {
			err = fmt.Errorf("unexpected helper output %q", line)
		}
		acquired <- err
	}()
	select {
	case err := <-acquired:
		t.Fatalf("helper did not block on held lock: %v", err)
	case <-time.After(150 * time.Millisecond):
	}
	if err := unlock(); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-acquired:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("helper failed to acquire released lock")
	}
	if err := input.Close(); err != nil {
		t.Fatal(err)
	}
	err = cmd.Wait()
	waited = true
	if err != nil {
		t.Fatal(err)
	}
	// The pathname must survive both unlock and process exit.
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
	released := make(chan error, 1)
	go func() {
		unlock, err := acquireStateLock(path)
		if err == nil {
			err = unlock()
		}
		released <- err
	}()
	select {
	case err := <-released:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("process exit did not release state lock")
	}
}

func TestNativeReplaceStateFile(t *testing.T) {
	dir := nativeTestDir(t)
	from, to := filepath.Join(dir, "new"), filepath.Join(dir, "state")
	if err := os.WriteFile(to, []byte("old"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(from, []byte("new"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := replaceStateFile(from, to); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(to)
	if err != nil || string(data) != "new" {
		t.Fatalf("replacement content %q: %v", data, err)
	}
	if _, err := os.Stat(from); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("replacement source remains: %v", err)
	}
	if err := replaceStateFile(from, to); err == nil {
		t.Fatal("missing source replacement succeeded")
	}
	data, err = os.ReadFile(to)
	if err != nil || string(data) != "new" {
		t.Fatalf("failed replacement changed destination %q: %v", data, err)
	}
}
