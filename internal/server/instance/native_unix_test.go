//go:build darwin || linux

package instance

import (
	"errors"
	"os"
	"testing"
)

func TestNativeExecutableQueryErrorForLiveProcess(t *testing.T) {
	identity, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	queryErr := os.ErrPermission
	inspectStart := func(pid int) (string, error) {
		identity, err := inspectProcess(pid)
		return identity.Started, err
	}
	err = processExecutableQueryError(os.Getpid(), identity.Started, queryErr, inspectStart)
	if !errors.Is(err, queryErr) || errors.Is(err, errProcessNotFound) {
		t.Fatalf("confirmed live process query error was not preserved: %v", err)
	}
}

func TestNativeExecutableQueryErrorRecheck(t *testing.T) {
	queryErr := errors.New("executable query failure")
	for _, test := range []struct {
		name      string
		after     string
		recheck   error
		wantError error
	}{
		{name: "same", after: "original", wantError: queryErr},
		{name: "replacement", after: "replacement", wantError: errProcessNotFound},
		{name: "gone", recheck: errProcessNotFound, wantError: errProcessNotFound},
		{name: "query error", recheck: os.ErrPermission, wantError: queryErr},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := processExecutableQueryError(os.Getpid(), "original", queryErr, func(int) (string, error) {
				return test.after, test.recheck
			})
			if !errors.Is(err, test.wantError) {
				t.Fatalf("got %v, want %v", err, test.wantError)
			}
			if test.wantError == queryErr && errors.Is(err, errProcessNotFound) {
				t.Fatalf("query error incorrectly classified as absent: %v", err)
			}
		})
	}
}
