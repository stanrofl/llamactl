package server

import (
	"bufio"
	"errors"
	"os/exec"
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
