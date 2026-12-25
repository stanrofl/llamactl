package instance

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

func inspectProcess(pid int) (processIdentity, error) {
	return inspectProcessForMatch(pid, processIdentity{})
}

func inspectProcessForMatch(pid int, expected processIdentity) (processIdentity, error) {
	if pid <= 0 {
		return processIdentity{}, fmt.Errorf("invalid process ID %d", pid)
	}
	started, comm, err := darwinProcessInfo(pid)
	if err != nil {
		return processIdentity{}, err
	}
	if expected.Started != "" && started != expected.Started {
		return processIdentity{}, fmt.Errorf("process %d start time changed: %w", pid, errProcessNotFound)
	}
	var executable string
	if pid == os.Getpid() {
		// kern.procargs2 can preserve the relative path used to invoke this
		// process (for example, "./llamactl"). Go resolves it against the
		// process's initial working directory in os.Executable.
		executable, err = os.Executable()
		if err != nil {
			return processIdentity{}, fmt.Errorf("query executable for current process: %w", err)
		}
	} else {
		args, err := unix.SysctlRaw("kern.procargs2", pid)
		if err != nil {
			if expected.Started == "" && expected.Executable == "" &&
				(errors.Is(err, unix.EPERM) || errors.Is(err, unix.EACCES) || errors.Is(err, unix.EINVAL) || errors.Is(err, os.ErrPermission)) &&
				comm != "" && !isLlamaServerProcessName(comm) {
				return processIdentity{}, fmt.Errorf("process %d reused by %s: %w", pid, comm, errProcessNotFound)
			}
			return processIdentity{}, processExecutableQueryError(pid, started, err, darwinProcessStart)
		}
		// KERN_PROCARGS2 starts with an int32 argc followed by the executable path.
		executable, err = parseDarwinProcArgsExecutable(args)
		if err != nil {
			return processIdentity{}, processExecutableQueryError(pid, started, err, darwinProcessStart)
		}
	}
	if !filepath.IsAbs(executable) {
		if expected.Started != "" {
			if !darwinRelativeExecMatchesExpected(executable, expected) {
				return processIdentity{}, fmt.Errorf("process %d executable mismatch: %w", pid, errProcessNotFound)
			}
			after, err := darwinProcessStart(pid)
			if err != nil {
				return processIdentity{}, err
			}
			if started != after {
				return processIdentity{}, fmt.Errorf("process %d was replaced: %w", pid, errProcessNotFound)
			}
			return processIdentity{Executable: expected.Executable, ExecPath: expected.ExecPath, Started: started}, nil
		}
		return processIdentity{}, fmt.Errorf("non-absolute executable for process %d: %q", pid, executable)
	}
	execPath := filepath.Clean(executable)
	resolved, err := filepath.EvalSymlinks(execPath)
	if err != nil {
		// An updated or uninstalled package can move or remove the target after launch
		// while the running process still retains its original exec path and start time.
		if !errors.Is(err, os.ErrNotExist) && !errors.Is(err, unix.ENOTDIR) {
			return processIdentity{}, fmt.Errorf("resolve executable for process %d: %w", pid, err)
		}
		resolved = execPath
	}
	after, err := darwinProcessStart(pid)
	if err != nil {
		return processIdentity{}, err
	}
	if started != after {
		return processIdentity{}, fmt.Errorf("process %d was replaced: %w", pid, errProcessNotFound)
	}
	return processIdentity{Executable: filepath.Clean(resolved), ExecPath: execPath, Started: started}, nil
}

func parseDarwinProcArgsExecutable(args []byte) (string, error) {
	if len(args) < 5 {
		return "", errors.New("short executable query")
	}
	end := bytes.IndexByte(args[4:], 0)
	if end <= 0 {
		return "", errors.New("invalid executable query")
	}
	return string(args[4 : 4+end]), nil
}

func darwinRelativeExecMatchesExpected(relPath string, expected processIdentity) bool {
	cleaned := filepath.Clean(relPath)
	parts := strings.Split(cleaned, string(filepath.Separator))
	for len(parts) > 0 && parts[0] == ".." {
		parts = parts[1:]
	}
	suffix := strings.Join(parts, string(filepath.Separator))
	if suffix == "" || suffix == "." {
		return false
	}
	tail := string(filepath.Separator) + suffix
	return (expected.ExecPath != "" && strings.HasSuffix(expected.ExecPath, tail)) ||
		(expected.Executable != "" && strings.HasSuffix(expected.Executable, tail))
}

func darwinProcessStart(pid int) (string, error) {
	started, _, err := darwinProcessInfo(pid)
	return started, err
}

func darwinProcessInfo(pid int) (started, comm string, err error) {
	// The slice API distinguishes a missing PID (an empty result) from query errors.
	procs, err := unix.SysctlKinfoProcSlice("kern.proc.pid", pid)
	if err != nil {
		if errors.Is(err, unix.ESRCH) {
			return "", "", fmt.Errorf("process %d: %w", pid, errProcessNotFound)
		}
		return "", "", fmt.Errorf("query process %d: %w", pid, err)
	}
	if len(procs) == 0 {
		return "", "", fmt.Errorf("process %d: %w", pid, errProcessNotFound)
	}
	if len(procs) != 1 || int(procs[0].Proc.P_pid) != pid {
		return "", "", fmt.Errorf("unexpected process query result for %d", pid)
	}
	const zombie = 5 // Darwin's SZOMB process state.
	if procs[0].Proc.P_stat == zombie {
		return "", "", fmt.Errorf("process %d is a zombie: %w", pid, errProcessNotFound)
	}
	// P_WEXIT is set before SZOMB, when executable queries can already fail.
	const exiting = 0x00002000
	if procs[0].Proc.P_flag&exiting != 0 {
		return "", "", fmt.Errorf("process %d is exiting: %w", pid, errProcessNotFound)
	}
	rawComm := procs[0].Proc.P_comm[:]
	if nul := bytes.IndexByte(rawComm, 0); nul >= 0 {
		rawComm = rawComm[:nul]
	}
	start := procs[0].Proc.P_starttime
	return fmt.Sprintf("%d:%06d", start.Sec, start.Usec), strings.TrimSpace(string(rawComm)), nil
}
