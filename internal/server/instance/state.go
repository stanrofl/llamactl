package instance

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"llamactl/internal/engine"
)

const (
	pidFileName = "llama-server.pid"
)

var errProcessNotFound = errors.New("process no longer exists or identity has changed")

type processIdentity struct {
	Executable string `json:"executable"`
	ExecPath   string `json:"exec_path,omitempty"`
	Started    string `json:"started"`
}

type processOwner struct {
	PID      int             `json:"pid"`
	Identity processIdentity `json:"identity"`
}

type instanceState struct {
	Version     int             `json:"version"`
	Engine      string          `json:"engine,omitempty"`
	Port        int             `json:"port"`
	Model       string          `json:"model,omitempty"`
	ContextSize int             `json:"context_size,omitempty"`
	PID         int             `json:"pid"`
	Identity    processIdentity `json:"identity"`
	Token       string          `json:"token"`
	Status      string          `json:"status"`
	Legacy      bool            `json:"legacy,omitempty"`
	Stopper     *processOwner   `json:"stopper,omitempty"`
}

type instanceRef struct {
	path  string
	state instanceState
}

func instancePath(dir string, port int) string {
	return filepath.Join(dir, fmt.Sprintf("llama-server-%d.json", port))
}

func validatePort(port int) error {
	if port < 1 || port > 65535 {
		return fmt.Errorf("port %d must be between 1 and 65535", port)
	}
	return nil
}

func newLaunchToken() (string, error) {
	var token [16]byte
	if _, err := rand.Read(token[:]); err != nil {
		return "", fmt.Errorf("generate launch identity: %w", err)
	}
	return hex.EncodeToString(token[:]), nil
}

func validIdentity(identity processIdentity) bool {
	if !filepath.IsAbs(identity.Executable) || identity.Started == "" {
		return false
	}
	return identity.ExecPath == "" || filepath.IsAbs(identity.ExecPath)
}

func sameProcessIdentity(expected, actual processIdentity) bool {
	if expected.Started == "" || actual.Started != expected.Started {
		return false
	}
	if actual.Executable == expected.Executable {
		return true
	}
	return expected.ExecPath != "" && actual.ExecPath == expected.ExecPath
}

func validEngine(e string) bool {
	return e == "" || engine.IsSupported(e)
}

func normalizedEngine(e string) string {
	if e == "" {
		return engine.LlamaCPP
	}
	return e
}

func serverLabel(e string) string {
	if normalizedEngine(e) == engine.Splash {
		return "splash"
	}
	return "llama-server"
}

func decodeState(data []byte, port int) (instanceState, error) {
	var state instanceState
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&state); err != nil {
		return state, fmt.Errorf("invalid instance state: %w", err)
	}
	var extra interface{}
	if err := decoder.Decode(&extra); err != io.EOF {
		return state, errors.New("invalid instance state: trailing data")
	}
	token, err := hex.DecodeString(state.Token)
	if state.Version != 1 || !validEngine(state.Engine) || state.Port != port || validatePort(state.Port) != nil ||
		state.ContextSize < 0 ||
		state.PID < 1 || !validIdentity(state.Identity) || err != nil || len(token) != 16 ||
		(state.Status != "running" && state.Status != "stopping") ||
		(state.Status == "stopping" && (state.Stopper == nil || state.Stopper.PID < 1 || !validIdentity(state.Stopper.Identity))) ||
		(state.Status == "running" && state.Stopper != nil) {
		return state, errors.New("invalid instance state: unsupported version or inconsistent fields")
	}
	return state, nil
}

// withStateLock serializes metadata changes, never readiness or termination waits.
func withStateLock(action func(dir string) error) (err error) {
	dir, err := stateDir()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("create state directory: %w", err)
	}
	unlock, err := acquireStateLock(filepath.Join(dir, "state.lock"))
	if err != nil {
		return fmt.Errorf("lock instance state: %w", err)
	}
	defer func() {
		if unlockErr := unlock(); unlockErr != nil {
			err = errors.Join(err, fmt.Errorf("unlock instance state: %w", unlockErr))
		}
	}()
	return action(dir)
}

func readState(path string, port int) (*instanceRef, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read state %s: %w", path, err)
	}
	state, err := decodeState(data, port)
	if err != nil {
		return nil, fmt.Errorf("%s: %w; inspect the file before removing it", path, err)
	}
	return &instanceRef{path: path, state: state}, nil
}

func readLegacyState(dir string) (*instanceRef, error) {
	path := filepath.Join(dir, pidFileName)
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read legacy state %s: %w", path, err)
	}
	// A legacy stop records its current identity here, explicitly retaining its
	// weaker provenance, so interrupted stops can be retried safely.
	if bytes.HasPrefix(bytes.TrimSpace(data), []byte("{")) {
		var header struct {
			Port int `json:"port"`
		}
		if err := json.Unmarshal(data, &header); err != nil {
			return nil, fmt.Errorf("invalid legacy state %s: %w", path, err)
		}
		state, err := decodeState(data, header.Port)
		if err != nil {
			return nil, fmt.Errorf("invalid legacy state %s: %w", path, err)
		}
		if !state.Legacy {
			return nil, fmt.Errorf("invalid legacy state %s: missing legacy provenance", path)
		}
		return &instanceRef{path: path, state: state}, nil
	}
	pid, port, err := parsePIDFile(data)
	if err != nil {
		return nil, fmt.Errorf("invalid legacy state %s: %w; inspect the file before removing it", path, err)
	}
	return &instanceRef{path: path, state: instanceState{PID: pid, Port: port, Legacy: true}}, nil
}

func findInstance(dir string, port int) (*instanceRef, error) {
	path := instancePath(dir, port)
	current, err := readState(path, port)
	if err != nil {
		return nil, err
	}
	legacy, err := readLegacyState(dir)
	if err != nil {
		return nil, err
	}
	if legacy != nil && legacy.state.Port == port {
		if current != nil {
			return nil, fmt.Errorf("conflicting legacy and per-port state for port %d; inspect both records before retrying", port)
		}
		return legacy, nil
	}
	return current, nil
}

func saveState(ref instanceRef) (err error) {
	data, err := json.Marshal(ref.state)
	if err != nil {
		return fmt.Errorf("encode instance state: %w", err)
	}
	if _, err := decodeState(data, ref.state.Port); err != nil {
		return err
	}
	file, err := os.CreateTemp(filepath.Dir(ref.path), ".llamactl-state-")
	if err != nil {
		return fmt.Errorf("prepare instance state: %w", err)
	}
	tempPath := file.Name()
	defer func() {
		if removeErr := os.Remove(tempPath); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
			err = errors.Join(err, fmt.Errorf("remove temporary state: %w", removeErr))
		}
	}()
	_, writeErr := file.Write(append(data, '\n'))
	err = errors.Join(writeErr, file.Close())
	if err != nil {
		return fmt.Errorf("write instance state: %w", err)
	}
	if err := replaceStateFile(tempPath, ref.path); err != nil {
		return fmt.Errorf("publish instance state: %w", err)
	}
	return nil
}

func removeState(path string) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove instance state %s: %w", path, err)
	}
	return nil
}

func ownedState(ref instanceRef) (*instanceRef, error) {
	current, err := readState(ref.path, ref.state.Port)
	if err != nil || current == nil {
		return current, err
	}
	if current.state.Token != ref.state.Token {
		return nil, nil
	}
	return current, nil
}

func cleanupInstance(ref instanceRef) error {
	return withStateLock(func(string) error {
		current, err := ownedState(ref)
		if err != nil || current == nil {
			return err
		}
		return removeState(ref.path)
	})
}

func matchingProcess(state instanceState) (processIdentity, error) {
	identity, err := inspectProcessForMatch(state.PID, state.Identity)
	if err != nil {
		return processIdentity{}, err
	}
	if state.Version == 0 {
		if !isLlamaServerProcessName(identity.Executable) {
			return processIdentity{}, errProcessNotFound
		}
	} else if !sameProcessIdentity(state.Identity, identity) {
		return processIdentity{}, errProcessNotFound
	}
	return identity, nil
}

func stateDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("could not locate home directory: %w", err)
	}
	return filepath.Join(home, ".llamactl"), nil
}

func isLlamaServerProcessName(name string) bool {
	name = filepath.Base(strings.TrimSpace(name))
	return strings.EqualFold(name, "llama-server.exe") || strings.EqualFold(name, "llama-server")
}

// parsePIDFile reads the two-line state written before multi-instance support.
func parsePIDFile(data []byte) (int, int, error) {
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 2 {
		return 0, 0, fmt.Errorf("invalid PID file format")
	}
	pid, err := strconv.Atoi(strings.TrimSpace(lines[0]))
	if err != nil {
		return 0, 0, fmt.Errorf("invalid PID in file: %w", err)
	}
	if pid < 1 {
		return 0, 0, fmt.Errorf("invalid PID in file: must be greater than zero")
	}
	port, err := strconv.Atoi(strings.TrimSpace(lines[1]))
	if err != nil {
		return 0, 0, fmt.Errorf("invalid port in PID file: %w", err)
	}
	if port < 1 || port > 65535 {
		return 0, 0, fmt.Errorf("invalid port in PID file: must be between 1 and 65535")
	}
	return pid, port, nil
}
