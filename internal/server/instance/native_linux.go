package instance

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

func inspectProcess(pid int) (processIdentity, error) {
	return inspectProcessForMatch(pid, processIdentity{})
}

func inspectProcessForMatch(pid int, expected processIdentity) (processIdentity, error) {
	return inspectLinuxProcessWithComm(
		pid,
		expected,
		linuxProcessStart,
		func(pid int) (string, error) {
			return os.Readlink(fmt.Sprintf("/proc/%d/exe", pid))
		},
		func(pid int) (string, error) {
			data, err := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
			return strings.TrimSpace(string(data)), err
		},
	)
}

func inspectLinuxProcess(pid int, expected processIdentity, readStart func(int) (string, error), readExe func(int) (string, error)) (processIdentity, error) {
	return inspectLinuxProcessWithComm(pid, expected, readStart, readExe, nil)
}

func inspectLinuxProcessWithComm(pid int, expected processIdentity, readStart func(int) (string, error), readExe func(int) (string, error), readComm func(int) (string, error)) (processIdentity, error) {
	if pid <= 0 {
		return processIdentity{}, fmt.Errorf("invalid process ID %d", pid)
	}
	started, err := readStart(pid)
	if err != nil {
		return processIdentity{}, err
	}
	if expected.Started != "" && started != expected.Started {
		return processIdentity{}, fmt.Errorf("process %d start time changed: %w", pid, errProcessNotFound)
	}
	executable, err := readExe(pid)
	if err != nil {
		if expected.Started == "" && expected.Executable == "" && readComm != nil &&
			(errors.Is(err, os.ErrPermission) || errors.Is(err, unix.EACCES) || errors.Is(err, unix.EPERM)) {
			if comm, commErr := readComm(pid); commErr == nil && comm != "" && !isLlamaServerProcessName(comm) {
				return processIdentity{}, fmt.Errorf("process %d reused by %s: %w", pid, comm, errProcessNotFound)
			}
		}
		// A live zombie also loses its exe link; distinguish it from a query failure.
		return processIdentity{}, processExecutableQueryError(pid, started, err, readStart)
	}
	executable = normalizeLinuxExecutablePath(executable)
	if !filepath.IsAbs(executable) {
		return processIdentity{}, fmt.Errorf("non-absolute executable for process %d: %q", pid, executable)
	}
	after, err := readStart(pid)
	if err != nil {
		return processIdentity{}, err
	}
	if started != after {
		return processIdentity{}, fmt.Errorf("process %d was replaced: %w", pid, errProcessNotFound)
	}
	// /proc/PID/exe resolves the executable itself, rather than the invocation symlink.
	return processIdentity{Executable: executable, Started: started}, nil
}

func normalizeLinuxExecutablePath(raw string) string {
	cleaned := strings.TrimSuffix(raw, " (deleted)")
	if cleaned == "" {
		return ""
	}
	return filepath.Clean(cleaned)
}

func classifyLinuxStatError(pid int, err error, killZero func(int) error, procAvailable func() bool) error {
	if errors.Is(err, os.ErrNotExist) {
		killErr := killZero(pid)
		if errors.Is(killErr, unix.ESRCH) || errors.Is(killErr, unix.EPERM) || (killErr == nil && procAvailable()) {
			return fmt.Errorf("process %d: %w", pid, errProcessNotFound)
		}
	}
	return fmt.Errorf("query process %d stat: %w", pid, err)
}

func linuxProcessStart(pid int) (string, error) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return "", classifyLinuxStatError(
			pid,
			err,
			func(p int) error { return unix.Kill(p, 0) },
			func() bool {
				_, statErr := os.Stat("/proc/self/stat")
				return statErr == nil
			},
		)
	}
	started, dead, err := parseLinuxProcessStat(data)
	if err != nil {
		return "", fmt.Errorf("parse process %d stat: %w", pid, err)
	}
	if dead {
		return "", fmt.Errorf("process %d is dead: %w", pid, errProcessNotFound)
	}
	bootID, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return "", fmt.Errorf("query Linux boot ID: %w", err)
	}
	return linuxStartToken(bootID, started)
}

func linuxStartToken(bootID []byte, ticks string) (string, error) {
	id := strings.ToLower(strings.TrimSpace(string(bootID)))
	if len(id) != 36 {
		return "", errors.New("invalid Linux boot ID length")
	}
	for i, char := range id {
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if char != '-' {
				return "", errors.New("invalid Linux boot ID separator")
			}
		} else if !(char >= '0' && char <= '9' || char >= 'a' && char <= 'f') {
			return "", errors.New("invalid Linux boot ID hexadecimal digit")
		}
	}
	return id + ":" + ticks, nil
}

func parseLinuxProcessStat(data []byte) (started string, dead bool, err error) {
	// comm can contain spaces and parentheses; the last ')' terminates field 2.
	open, close := bytes.IndexByte(data, '('), bytes.LastIndexByte(data, ')')
	if open < 0 || close <= open {
		return "", false, errors.New("missing process command delimiters")
	}
	fields := strings.Fields(string(data[close+1:]))
	if len(fields) < 20 || len(fields[0]) != 1 {
		return "", false, errors.New("incomplete process stat")
	}
	ticks, err := strconv.ParseUint(fields[19], 10, 64)
	if err != nil {
		return "", false, fmt.Errorf("invalid start ticks: %w", err)
	}
	flags, err := strconv.ParseUint(fields[6], 10, 64)
	if err != nil {
		return "", false, fmt.Errorf("invalid process flags: %w", err)
	}
	// PF_EXITING precedes the zombie state and the removal of /proc/PID/exe.
	const exiting = 0x00000004
	dead = fields[0] == "Z" || fields[0] == "X" || fields[0] == "x" || flags&exiting != 0
	return strconv.FormatUint(ticks, 10), dead, nil
}
