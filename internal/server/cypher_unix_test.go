//go:build !windows

package server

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

func TestExecCypherProcessSurvivesSIGINTForEphemeralCleanup(t *testing.T) {
	if scriptPath := os.Getenv("LLAMACTL_TEST_CYPHER_SIGINT_SCRIPT"); scriptPath != "" {
		stopped := false
		err := runCypherWithDeps(CypherParams{
			Server:    CLIParams{Type: "agentic", Port: 8888},
			Ephemeral: true,
		}, cypherRunnerDeps{
			findBinary:    func() (string, error) { return scriptPath, nil },
			listInstances: func() ([]InstanceInfo, error) { return nil, nil },
			checkPort:     func(int) error { return nil },
			lookupModel:   func(int) string { return "org/model" },
			startServer: func(p CLIParams) (LaunchResult, error) { return LaunchResult{Port: p.Port, Token: "sigint-token"}, nil },
			stopOwnedServer: func(port int, token string) (bool, error) {
				stopped = true
				fmt.Println("ephemeral-stopped")
				return true, nil
			},
			execCypher: execCypherProcess,
		})
		var exitErr *CypherExitError
		if !errors.As(err, &exitErr) || exitErr.Code != 130 {
			fmt.Fprintf(os.Stderr, "unexpected runCypherWithDeps err: %v\n", err)
			os.Exit(2)
		}
		if !stopped {
			fmt.Fprintln(os.Stderr, "ephemeral server was not stopped")
			os.Exit(3)
		}
		os.Exit(0)
	}

	scriptPath := filepath.Join(t.TempDir(), "fake-cypher.sh")
	script := "#!/bin/sh\ntrap 'exit 130' INT\nprintf 'ready\\n'\nwhile :; do sleep 1; done\n"
	if err := os.WriteFile(scriptPath, []byte(script), 0755); err != nil {
		t.Fatal(err)
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(exe, "-test.run=^TestExecCypherProcessSurvivesSIGINTForEphemeralCleanup$")
	cmd.Env = append(os.Environ(), "LLAMACTL_TEST_CYPHER_SIGINT_SCRIPT="+scriptPath)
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
		line, readErr := reader.ReadString('\n')
		if readErr != nil {
			readyCh <- ""
			restCh <- ""
			return
		}
		readyCh <- line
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
		t.Fatalf("timed out waiting for fake cypher readiness (stderr: %s)", stderr.String())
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
	if !bytes.Contains([]byte(tail), []byte("ephemeral-stopped")) {
		t.Fatalf("expected ephemeral-stopped in output, got %q (stderr: %s)", tail, stderr.String())
	}
}
