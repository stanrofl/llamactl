//go:build darwin || linux

package instance

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func TestNativeExecutableQueryErrorForLiveProcess(t *testing.T) {
	identity, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	queryErr := os.ErrPermission
	inspectStart := func(pid int) (string, error) {
		identity, err := inspectProcess(pid)
		return identity.Started, err
	}
	err = processExecutableQueryError(os.Getpid(), identity.Started, queryErr, inspectStart)
	if !errors.Is(err, queryErr) || errors.Is(err, errProcessNotFound) {
		t.Fatalf("confirmed live process query error was not preserved: %v", err)
	}
}

func TestNativeExecutableQueryErrorRecheck(t *testing.T) {
	queryErr := errors.New("executable query failure")
	for _, test := range []struct {
		name      string
		after     string
		recheck   error
		wantError error
	}{
		{name: "same", after: "original", wantError: queryErr},
		{name: "replacement", after: "replacement", wantError: errProcessNotFound},
		{name: "gone", recheck: errProcessNotFound, wantError: errProcessNotFound},
		{name: "query error", recheck: os.ErrPermission, wantError: queryErr},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := processExecutableQueryError(os.Getpid(), "original", queryErr, func(int) (string, error) {
				return test.after, test.recheck
			})
			if !errors.Is(err, test.wantError) {
				t.Fatalf("got %v, want %v", err, test.wantError)
			}
			if test.wantError == queryErr && errors.Is(err, errProcessNotFound) {
				t.Fatalf("query error incorrectly classified as absent: %v", err)
			}
		})
	}
}

func TestLaunchForegroundSurvivesSIGINT(t *testing.T) {
	if scriptPath := os.Getenv("LLAMACTL_TEST_FOREGROUND_SIGINT_SCRIPT"); scriptPath != "" {
		if err := LaunchForegroundForEngine("llama.cpp", scriptPath, nil); err != nil {
			fmt.Fprintf(os.Stderr, "LaunchForegroundForEngine failed: %v\n", err)
			os.Exit(2)
		}
		fmt.Println("foreground-returned")
		os.Exit(0)
	}

	scriptPath := filepath.Join(t.TempDir(), "fake-server.sh")
	script := "#!/bin/sh\ntrap 'printf child-graceful\\\\n; exit 0' INT\nprintf 'ready\\n'\nwhile :; do sleep 1; done\n"
	if err := os.WriteFile(scriptPath, []byte(script), 0755); err != nil {
		t.Fatal(err)
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(exe, "-test.run=^TestLaunchForegroundSurvivesSIGINT$")
	cmd.Env = append(os.Environ(), "LLAMACTL_TEST_FOREGROUND_SIGINT_SCRIPT="+scriptPath)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}

	exited := make(chan error, 1)
	done := false
	t.Cleanup(func() {
		if !done && cmd.Process != nil {
			_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
			<-exited
		}
	})

	readyCh := make(chan string, 1)
	restCh := make(chan string, 1)
	go func() {
		reader := bufio.NewReader(stdout)
		for {
			line, readErr := reader.ReadString('\n')
			if readErr != nil {
				readyCh <- ""
				restCh <- ""
				return
			}
			if line == "ready\n" {
				readyCh <- line
				break
			}
		}
		tail, _ := io.ReadAll(reader)
		restCh <- string(tail)
	}()
	go func() {
		exited <- cmd.Wait()
	}()

	select {
	case line := <-readyCh:
		if line != "ready\n" {
			t.Fatalf("expected ready line, got %q (stderr: %s)", line, stderr.String())
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for fake server readiness (stderr: %s)", stderr.String())
	}

	if err := syscall.Kill(-cmd.Process.Pid, syscall.SIGINT); err != nil {
		t.Fatalf("send SIGINT to process group: %v", err)
	}

	select {
	case waitErr := <-exited:
		done = true
		if waitErr != nil {
			t.Fatalf("helper failed after SIGINT: %v\nstderr: %s", waitErr, stderr.String())
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("helper did not exit after SIGINT (stderr: %s)", stderr.String())
	}

	tail := <-restCh
	if !bytes.Contains([]byte(tail), []byte("child-graceful")) || !bytes.Contains([]byte(tail), []byte("foreground-returned")) {
		t.Fatalf("unexpected output after SIGINT: %q (stderr: %s)", tail, stderr.String())
	}
}

func TestNativeUnixForceTerminateKillsProcessGroup(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "grandchild.pid")
	cmd := exec.Command("/bin/sh", "-c", "trap '' TERM; sleep 60 & echo $! > \"$1\"; printf 'ready\\n'; wait", "sh", pidFile)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	waited := false
	grandchildPID := 0
	t.Cleanup(func() {
		if grandchildPID > 0 {
			_ = unix.Kill(grandchildPID, unix.SIGKILL)
		}
		if !waited && cmd.Process != nil {
			_ = unix.Kill(-cmd.Process.Pid, unix.SIGKILL)
			<-exited
		}
	})

	line, err := bufio.NewReader(stdout).ReadString('\n')
	if err != nil || line != "ready\n" {
		t.Fatalf("expected ready line, got %q (err=%v)", line, err)
	}
	pidBytes, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatal(err)
	}
	grandchildPID, err = strconv.Atoi(strings.TrimSpace(string(pidBytes)))
	if err != nil || grandchildPID <= 0 {
		t.Fatalf("invalid grandchild PID %q: %v", string(pidBytes), err)
	}

	identity, err := inspectProcess(cmd.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	if err := terminateProcess(cmd.Process.Pid, identity, true); err != nil {
		t.Fatalf("terminateProcess force failed: %v", err)
	}

	select {
	case <-exited:
		waited = true
	case <-time.After(3 * time.Second):
		t.Fatal("leader process did not exit after force terminateProcess")
	}

	deadline := time.Now().Add(3 * time.Second)
	for {
		err := unix.Kill(grandchildPID, 0)
		if errors.Is(err, unix.ESRCH) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("grandchild PID %d survived force terminateProcess (kill 0 err=%v)", grandchildPID, err)
		}
		time.Sleep(25 * time.Millisecond)
	}

	// Non-leader child (no Setsid) must still be killed individually without signaling the test PGID.
	nonLeader := exec.Command("/bin/sh", "-c", "printf 'ready\\n'; sleep 60")
	nlOut, err := nonLeader.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := nonLeader.Start(); err != nil {
		t.Fatal(err)
	}
	nlExited := make(chan error, 1)
	go func() { nlExited <- nonLeader.Wait() }()
	nlWaited := false
	t.Cleanup(func() {
		if !nlWaited && nonLeader.Process != nil {
			_ = nonLeader.Process.Kill()
			<-nlExited
		}
	})
	if line, err := bufio.NewReader(nlOut).ReadString('\n'); err != nil || line != "ready\n" {
		t.Fatalf("non-leader ready failed: %q, %v", line, err)
	}
	nlIdentity, err := inspectProcess(nonLeader.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	if err := terminateProcess(nonLeader.Process.Pid, nlIdentity, true); err != nil {
		t.Fatalf("terminateProcess on non-leader failed: %v", err)
	}
	select {
	case <-nlExited:
		nlWaited = true
	case <-time.After(3 * time.Second):
		t.Fatal("non-leader process did not exit after force terminateProcess")
	}
}

func TestLaunchForegroundForwardsSIGTERMToChild(t *testing.T) {
	if scriptPath := os.Getenv("LLAMACTL_TEST_FOREGROUND_SIGTERM_SCRIPT"); scriptPath != "" {
		if err := LaunchForegroundForEngine("llama.cpp", scriptPath, nil); err != nil {
			fmt.Fprintf(os.Stderr, "LaunchForegroundForEngine failed: %v\n", err)
			os.Exit(2)
		}
		os.Exit(0)
	}

	dir := t.TempDir()
	pidFile := filepath.Join(dir, "child.pid")
	scriptPath := filepath.Join(dir, "fake-server.sh")
	script := fmt.Sprintf("#!/bin/sh\necho $$ > '%s'\ntrap 'exit 0' TERM\nprintf 'ready\\n'\nsleep 60 &\nchild=$!\ntrap 'kill $child 2>/dev/null || true; exit 0' TERM\nwait $child\n", pidFile)
	if err := os.WriteFile(scriptPath, []byte(script), 0755); err != nil {
		t.Fatal(err)
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(exe, "-test.run=^TestLaunchForegroundForwardsSIGTERMToChild$")
	cmd.Env = append(os.Environ(), "LLAMACTL_TEST_FOREGROUND_SIGTERM_SCRIPT="+scriptPath)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	t.Cleanup(func() {
		if cmd.Process != nil {
			_ = unix.Kill(-cmd.Process.Pid, unix.SIGKILL)
		}
	})

	reader := bufio.NewReader(stdout)
	for {
		line, err := reader.ReadString('\n')
		if err != nil {
			t.Fatalf("failed reading ready line: %v", err)
		}
		if strings.TrimSpace(line) == "ready" {
			break
		}
	}
	rawPID, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatal(err)
	}
	childPID, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
	if err != nil || childPID <= 0 {
		t.Fatalf("invalid child PID %q: %v", string(rawPID), err)
	}

	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-exited:
		if err != nil {
			t.Fatalf("foreground helper exited with error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("foreground helper did not exit after SIGTERM")
	}

	deadline := time.Now().Add(2 * time.Second)
	for {
		err := unix.Kill(childPID, 0)
		if errors.Is(err, unix.ESRCH) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("child PID %d survived SIGTERM forwarded by LaunchForegroundForEngine (kill 0 err=%v)", childPID, err)
		}
		time.Sleep(25 * time.Millisecond)
	}
}
