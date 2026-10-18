package instance

import (
	"bufio"
	"errors"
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
