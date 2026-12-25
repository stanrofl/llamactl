package instance

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"golang.org/x/sys/unix"
)

func TestNativeParseLinuxProcessStat(t *testing.T) {
	for _, command := range []string{"simple", "with spaces", "with (nested) ) parentheses"} {
		for _, state := range []string{"S", "Z", "X", "x"} {
			stat := fmt.Sprintf("123 (%s) %s %s 12345 0", command, state, strings.Repeat("0 ", 18))
			started, dead, err := parseLinuxProcessStat([]byte(stat))
			if err != nil || started != "12345" || dead != (state != "S") {
				t.Fatalf("%q: started=%q, dead=%v, err=%v", stat, started, dead, err)
			}

		}
	}
	for _, stat := range []string{
		"", "123 missing", "123 () S", "123 (bad) S " + strings.Repeat("0 ", 18) + "-1",
	} {
		if _, _, err := parseLinuxProcessStat([]byte(stat)); err == nil {
			t.Fatalf("invalid stat accepted: %q", stat)
		}
	}
	stat := "123 (exiting) R " + strings.Repeat("0 ", 5) + "4 " + strings.Repeat("0 ", 12) + "12345"
	if started, dead, err := parseLinuxProcessStat([]byte(stat)); err != nil || started != "12345" || !dead {
		t.Fatalf("exiting process not detected: started=%q, dead=%v, err=%v", started, dead, err)
	}
}

func TestNativeLinuxStartToken(t *testing.T) {
	const firstBoot = "bc3ff1a2-6fce-499d-9ea4-b9e24e9d0697"
	const nextBoot = "bc3ff1a2-6fce-499d-9ea4-b9e24e9d0698"
	token, err := linuxStartToken([]byte(firstBoot+"\n"), "12345")
	if err != nil || token != firstBoot+":12345" {
		t.Fatalf("unexpected token %q: %v", token, err)
	}
	other, err := linuxStartToken([]byte(nextBoot), "12345")
	if err != nil || other == token {
		t.Fatalf("same PID/start ticks across boots must differ: %q, %q, %v", token, other, err)
	}
	for _, invalid := range []string{"", "invalid", strings.ReplaceAll(firstBoot, "-", "0"), "zc3ff1a2-6fce-499d-9ea4-b9e24e9d0697"} {
		if _, err := linuxStartToken([]byte(invalid), "12345"); err == nil {
			t.Fatalf("invalid boot ID accepted: %q", invalid)
		}
	}
}

func TestNativeLinuxNormalizeExecutablePath(t *testing.T) {
	tests := []struct {
		raw  string
		want string
	}{
		{raw: "/usr/local/bin/llama-server", want: "/usr/local/bin/llama-server"},
		{raw: "/home/user/workspace/llama.cpp/build/bin/llama-server (deleted)", want: "/home/user/workspace/llama.cpp/build/bin/llama-server"},
		{raw: "/opt/splash/0.1.0//python3 (deleted)", want: "/opt/splash/0.1.0/python3"},
		{raw: "relative/llama-server (deleted)", want: "relative/llama-server"},
		{raw: " (deleted)", want: ""},
		{raw: "", want: ""},
	}
	for _, test := range tests {
		if got := normalizeLinuxExecutablePath(test.raw); got != test.want {
			t.Errorf("normalizeLinuxExecutablePath(%q) = %q, want %q", test.raw, got, test.want)
		}
	}
}

func TestNativeLinuxInspectForMatchSkipsExeOnStartTimeMismatch(t *testing.T) {
	exeCalled := false
	expected := processIdentity{
		Executable: "/usr/local/bin/llama-server",
		Started:    "bc3ff1a2-6fce-499d-9ea4-b9e24e9d0697:100",
	}
	_, err := inspectLinuxProcess(1, expected,
		func(int) (string, error) {
			return "bc3ff1a2-6fce-499d-9ea4-b9e24e9d0697:200", nil
		},
		func(int) (string, error) {
			exeCalled = true
			return "", os.ErrPermission
		},
	)
	if !errors.Is(err, errProcessNotFound) {
		t.Fatalf("got err = %v, want errProcessNotFound", err)
	}
	if exeCalled {
		t.Fatal("readExe should not be called when start time does not match")
	}
}

func TestNativeLinuxClassifyStatErrorAndLegacyCommFallback(t *testing.T) {
	cases := []struct {
		name     string
		killErr  error
		procOK   bool
		wantGone bool
	}{
		{name: "esrch", killErr: unix.ESRCH, procOK: true, wantGone: true},
		{name: "eperm hidepid=2", killErr: unix.EPERM, procOK: true, wantGone: true},
		{name: "pid reuse with proc mounted", killErr: nil, procOK: true, wantGone: true},
		{name: "proc unavailable", killErr: nil, procOK: false, wantGone: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := classifyLinuxStatError(
				42,
				os.ErrNotExist,
				func(int) error { return tc.killErr },
				func() bool { return tc.procOK },
			)
			if got := errors.Is(err, errProcessNotFound); got != tc.wantGone {
				t.Fatalf("classifyLinuxStatError() = %v (isNotFound=%v), want %v", err, got, tc.wantGone)
			}
		})
	}

	readStart := func(int) (string, error) { return "boot:100", nil }
	readExePerm := func(int) (string, error) { return "", unix.EACCES }

	if _, err := inspectLinuxProcessWithComm(1, processIdentity{}, readStart, readExePerm, func(int) (string, error) {
		return "systemd", nil
	}); !errors.Is(err, errProcessNotFound) {
		t.Fatalf("expected legacy reuse by systemd to return errProcessNotFound, got %v", err)
	}

	if _, err := inspectLinuxProcessWithComm(1, processIdentity{}, readStart, readExePerm, func(int) (string, error) {
		return "llama-server", nil
	}); err == nil || errors.Is(err, errProcessNotFound) {
		t.Fatalf("expected permission error for inaccessible llama-server, got %v", err)
	}
}
