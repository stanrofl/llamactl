package executil

import (
	"fmt"
	"os"
	"strings"
	"testing"
)

func TestHelperProcess(t *testing.T) {
	mode := os.Getenv("EXECUTIL_TEST_HELPER")
	if mode == "" {
		return
	}
	switch mode {
	case "warn-and-succeed":
		fmt.Fprintln(os.Stderr, "Warning: harmless warning")
		fmt.Fprintln(os.Stdout, "/opt/homebrew")
		os.Exit(0)
	case "fail-with-stderr":
		fmt.Fprintln(os.Stderr, "fatal: bad revision")
		os.Exit(1)
	default:
		os.Exit(2)
	}
}

func TestExecuteCommandOutputSeparatesStdoutAndStderr(t *testing.T) {
	t.Setenv("EXECUTIL_TEST_HELPER", "warn-and-succeed")
	output, err := ExecuteCommandOutput(os.Args[0], "-test.run=^TestHelperProcess$")
	if err != nil {
		t.Fatalf("expected exit 0, got %v (output=%q)", err, output)
	}
	if strings.Contains(output, "Warning:") {
		t.Fatalf("expected stderr warning to be excluded on success, got %q", output)
	}
	if strings.TrimSpace(output) != "/opt/homebrew" {
		t.Fatalf("expected stdout /opt/homebrew, got %q", output)
	}
}

func TestExecuteCommandOutputPreservesStderrOnError(t *testing.T) {
	t.Setenv("EXECUTIL_TEST_HELPER", "fail-with-stderr")
	output, err := ExecuteCommandOutput(os.Args[0], "-test.run=^TestHelperProcess$")
	if err == nil {
		t.Fatal("expected non-zero exit error")
	}
	if !strings.Contains(output, "fatal: bad revision") {
		t.Fatalf("expected stderr in ExecuteCommandOutput result, got %q", output)
	}

	_, runErr := RunCommandOutput(ExecuteCommandOutput, os.Args[0], "-test.run=^TestHelperProcess$")
	if runErr == nil || !strings.Contains(runErr.Error(), "fatal: bad revision") {
		t.Fatalf("expected stderr in RunCommandOutput error, got %v", runErr)
	}
}
