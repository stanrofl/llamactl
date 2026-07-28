package server

import (
	"strconv"
	"strings"
	"testing"
)

func TestBuildArgsBindsToLocalhost(t *testing.T) {
	args := buildArgs("model", 4096, 0.7, 8888, "", 20, 0.0)
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "--host 127.0.0.1") {
		t.Fatalf("expected localhost binding in args: %s", joined)
	}
	if strings.Contains(joined, "--host 0.0.0.0") {
		t.Fatalf("unexpected public binding in args: %s", joined)
	}
}

func TestBuildArgsCanDisableReasoning(t *testing.T) {
	args := buildArgsWithReasoning("model", 4096, 0.7, 8888, "", 20, 0.0, true)
	for index := range args {
		if args[index] == "--reasoning" && index+1 < len(args) && args[index+1] == "off" {
			return
		}
	}
	t.Fatalf("expected reasoning-off arguments: %v", args)
}

func TestBuildArgsIncludesPort(t *testing.T) {
	args := buildArgs("model", 4096, 0.7, 9000, "", 20, 0.0)
	for index := range args {
		if args[index] == "--port" && index+1 < len(args) && args[index+1] == strconv.Itoa(9000) {
			return
		}
	}
	t.Fatalf("expected port argument: %v", args)
}
