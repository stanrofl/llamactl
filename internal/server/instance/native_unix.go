//go:build darwin || linux

package instance

import (
	"errors"
	"fmt"
	"os"
	"sync"

	"golang.org/x/sys/unix"
)

func processExecutableQueryError(pid int, started string, queryErr error, processStart func(int) (string, error)) error {
	after, err := processStart(pid)
	if errors.Is(err, errProcessNotFound) {
		return err
	}
	if err == nil && after != started {
		return fmt.Errorf("process %d was replaced: %w", pid, errProcessNotFound)
	}
	return fmt.Errorf("query executable for process %d: %w", pid, queryErr)
}

func terminateProcess(pid int, expected processIdentity, force bool) error {
	actual, err := inspectProcessForMatch(pid, expected)
	if err != nil {
		return err
	}
	if !sameProcessIdentity(expected, actual) {
		return fmt.Errorf("process %d identity changed: %w", pid, errProcessNotFound)
	}
	target := pid
	signal := unix.SIGTERM
	if force {
		signal = unix.SIGKILL
		if pgid, pgidErr := unix.Getpgid(pid); pgidErr == nil && pgid == pid {
			target = -pid
		}
	}
	if err := unix.Kill(target, signal); err != nil {
		if errors.Is(err, unix.ESRCH) {
			return fmt.Errorf("signal process %d: %w", pid, errProcessNotFound)
		}
		return fmt.Errorf("signal process %d: %w", pid, err)
	}
	return nil
}

func acquireStateLock(path string) (func() error, error) {
	fd, err := unix.Open(path, unix.O_CREAT|unix.O_RDWR|unix.O_CLOEXEC, 0600)
	if err != nil {
		return nil, fmt.Errorf("open state lock: %w", err)
	}
	for {
		err = unix.Flock(fd, unix.LOCK_EX)
		if !errors.Is(err, unix.EINTR) {
			break
		}
	}
	if err != nil {
		unix.Close(fd)
		return nil, fmt.Errorf("acquire state lock: %w", err)
	}
	var once sync.Once
	var unlockErr error
	return func() error {
		once.Do(func() {
			unlockErr = errors.Join(unix.Flock(fd, unix.LOCK_UN), unix.Close(fd))
		})
		return unlockErr
	}, nil
}

func replaceStateFile(from, to string) error {
	return os.Rename(from, to)
}
