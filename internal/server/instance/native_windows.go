package instance

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"unsafe"

	"golang.org/x/sys/windows"
)

func openNativeProcess(pid int, access uint32) (windows.Handle, error) {
	if pid <= 0 || uint64(pid) > uint64(^uint32(0)) {
		return 0, fmt.Errorf("invalid process ID %d", pid)
	}
	handle, err := windows.OpenProcess(access, false, uint32(pid))
	if err != nil {
		if errors.Is(err, windows.ERROR_INVALID_PARAMETER) {
			return 0, fmt.Errorf("process %d: %w", pid, errProcessNotFound)
		}
		return 0, fmt.Errorf("open process %d: %w", pid, err)
	}
	return handle, nil
}

func nativeProcessAlive(handle windows.Handle) error {
	status, err := windows.WaitForSingleObject(handle, 0)
	if err != nil {
		return fmt.Errorf("query process status: %w", err)
	}
	switch status {
	case windows.WAIT_OBJECT_0:
		return errProcessNotFound
	case uint32(windows.WAIT_TIMEOUT):
		return nil
	default:
		return fmt.Errorf("unexpected process wait status %#x", status)
	}
}

func inspectNativeProcess(handle windows.Handle) (processIdentity, error) {
	if err := nativeProcessAlive(handle); err != nil {
		return processIdentity{}, err
	}
	var created, exited, kernel, user windows.Filetime
	if err := windows.GetProcessTimes(handle, &created, &exited, &kernel, &user); err != nil {
		return processIdentity{}, fmt.Errorf("query process creation time: %w", err)
	}
	path := make([]uint16, 32768)
	size := uint32(len(path))
	if err := windows.QueryFullProcessImageName(handle, 0, &path[0], &size); err != nil {
		if statusErr := nativeProcessAlive(handle); errors.Is(statusErr, errProcessNotFound) {
			return processIdentity{}, statusErr
		}
		return processIdentity{}, fmt.Errorf("query process executable: %w", err)
	}
	execPath := filepath.Clean(windows.UTF16ToString(path[:size]))
	if !filepath.IsAbs(execPath) {
		return processIdentity{}, fmt.Errorf("non-absolute process executable: %q", execPath)
	}
	resolved, err := filepath.EvalSymlinks(execPath)
	if err != nil {
		// A running binary or symlink can be renamed or deleted after launch while
		// QueryFullProcessImageName still reports its original creation path.
		if !errors.Is(err, os.ErrNotExist) &&
			!errors.Is(err, windows.ERROR_FILE_NOT_FOUND) &&
			!errors.Is(err, windows.ERROR_PATH_NOT_FOUND) {
			return processIdentity{}, fmt.Errorf("resolve process executable: %w", err)
		}
		resolved = execPath
	}
	if !filepath.IsAbs(resolved) {
		return processIdentity{}, fmt.Errorf("non-absolute process executable: %q", resolved)
	}
	if err := nativeProcessAlive(handle); err != nil {
		return processIdentity{}, err
	}
	return processIdentity{
		Executable: strings.ToLower(filepath.Clean(resolved)),
		ExecPath:   strings.ToLower(execPath),
		Started:    fmt.Sprintf("%08x%08x", created.HighDateTime, created.LowDateTime),
	}, nil
}

func inspectProcess(pid int) (processIdentity, error) {
	return inspectProcessForMatch(pid, processIdentity{})
}

func inspectProcessForMatch(pid int, expected processIdentity) (processIdentity, error) {
	handle, err := openNativeProcess(pid, windows.PROCESS_QUERY_LIMITED_INFORMATION|windows.SYNCHRONIZE)
	if err != nil {
		return processIdentity{}, classifyWindowsOpenError(pid, expected, err)
	}
	defer windows.CloseHandle(handle)
	return inspectNativeProcess(handle)
}

func classifyWindowsOpenError(pid int, expected processIdentity, openErr error) error {
	if errors.Is(openErr, windows.ERROR_ACCESS_DENIED) {
		exeName, found, snapErr := windowsSnapshotExeName(pid)
		if snapErr == nil {
			if !found {
				return fmt.Errorf("process %d: %w", pid, errProcessNotFound)
			}
			if expected.Executable != "" {
				if !strings.EqualFold(exeName, filepath.Base(expected.Executable)) {
					return fmt.Errorf("process %d reused by %s: %w", pid, exeName, errProcessNotFound)
				}
			} else if !isLlamaServerProcessName(exeName) {
				return fmt.Errorf("process %d reused by %s: %w", pid, exeName, errProcessNotFound)
			}
		}
	}
	return openErr
}

func windowsSnapshotExeName(pid int) (string, bool, error) {
	if pid <= 0 || uint64(pid) > uint64(^uint32(0)) {
		return "", false, fmt.Errorf("invalid process ID %d", pid)
	}
	snapshot, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return "", false, err
	}
	defer windows.CloseHandle(snapshot)

	var entry windows.ProcessEntry32
	entry.Size = uint32(unsafe.Sizeof(entry))
	if err := windows.Process32First(snapshot, &entry); err != nil {
		if errors.Is(err, windows.ERROR_NO_MORE_FILES) {
			return "", false, nil
		}
		return "", false, err
	}
	target := uint32(pid)
	for {
		if entry.ProcessID == target {
			return windows.UTF16ToString(entry.ExeFile[:]), true, nil
		}
		if err := windows.Process32Next(snapshot, &entry); err != nil {
			if errors.Is(err, windows.ERROR_NO_MORE_FILES) {
				return "", false, nil
			}
			return "", false, err
		}
	}
}

func terminateProcess(pid int, expected processIdentity, force bool) error {
	handle, err := openNativeProcess(pid, windows.PROCESS_QUERY_LIMITED_INFORMATION|windows.SYNCHRONIZE|windows.PROCESS_TERMINATE)
	if err != nil {
		return classifyWindowsOpenError(pid, expected, err)
	}
	defer windows.CloseHandle(handle)
	actual, err := inspectNativeProcess(handle)
	if err != nil {
		return err
	}
	if !sameProcessIdentity(expected, actual) {
		return fmt.Errorf("process %d identity changed: %w", pid, errProcessNotFound)
	}
	// The same handle binds inspection and termination to one process object.
	if err := windows.TerminateProcess(handle, 1); err != nil {
		if statusErr := nativeProcessAlive(handle); errors.Is(statusErr, errProcessNotFound) {
			return statusErr
		}
		return fmt.Errorf("terminate process %d: %w", pid, err)
	}
	return nil
}

func acquireStateLock(path string) (func() error, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	handle, err := windows.CreateFile(name, windows.GENERIC_READ|windows.GENERIC_WRITE,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE, nil, windows.OPEN_ALWAYS,
		windows.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		return nil, fmt.Errorf("open state lock: %w", err)
	}
	var overlapped windows.Overlapped
	if err := windows.LockFileEx(handle, windows.LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &overlapped); err != nil {
		windows.CloseHandle(handle)
		return nil, fmt.Errorf("acquire state lock: %w", err)
	}
	var once sync.Once
	var unlockErr error
	return func() error {
		once.Do(func() {
			unlockErr = errors.Join(windows.UnlockFileEx(handle, 0, 1, 0, &overlapped), windows.CloseHandle(handle))
		})
		return unlockErr
	}, nil
}

func replaceStateFile(from, to string) error {
	source, err := windows.UTF16PtrFromString(from)
	if err != nil {
		return err
	}
	target, err := windows.UTF16PtrFromString(to)
	if err != nil {
		return err
	}
	return windows.MoveFileEx(source, target, windows.MOVEFILE_REPLACE_EXISTING|windows.MOVEFILE_WRITE_THROUGH)
}
