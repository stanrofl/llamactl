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
	"syscall"
	"testing"
	"time"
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
