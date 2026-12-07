package instance

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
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
