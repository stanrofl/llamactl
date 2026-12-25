package instance

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
	"time"
)

func TestCheckPortAvailableRejectsInvalidPort(t *testing.T) {
	for _, port := range []int{0, 65536} {
		if err := CheckPortAvailable(port); err == nil {
			t.Errorf("expected invalid port %d to be rejected", port)
		}
	}
}

func TestParsePIDFileValidatesState(t *testing.T) {
	pid, port, err := parsePIDFile([]byte("123\n8888"))
	if err != nil || pid != 123 || port != 8888 {
		t.Fatalf("expected valid PID state, got pid=%d port=%d err=%v", pid, port, err)
	}

	for _, data := range []string{"0\n8888", "123\n0", "123\n65536", "123\n8888\nextra"} {
		if _, _, err := parsePIDFile([]byte(data)); err == nil {
			t.Errorf("expected invalid PID state %q to be rejected", data)
		}
	}
}

func TestIsLlamaServerProcessName(t *testing.T) {
	for _, name := range []string{"llama-server", "llama-server.exe", "LLAMA-SERVER.EXE"} {
		if !isLlamaServerProcessName(name) {
			t.Errorf("expected process name %q to be recognized", name)
		}
	}
	if isLlamaServerProcessName("other-process") {
		t.Fatal("unexpected process name match")
	}
}

// useTempHome points the home directory at a temporary folder so tests never touch the real state directory.
func useTempHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	return home
}

func TestStopRemovesStalePIDFile(t *testing.T) {
	home := useTempHome(t)
	dir := filepath.Join(home, ".llamactl")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, pidFileName)
	if err := os.WriteFile(path, []byte(strconv.Itoa(os.Getpid())+"\n8888"), 0600); err != nil {
		t.Fatal(err)
	}

	if err := Stop(8888); err == nil {
		t.Fatal("expected Stop to report a stale PID")
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected stale PID file to be removed, stat err=%v", err)
	}
}

func TestStopWithoutStateReportsMissingInstance(t *testing.T) {
	useTempHome(t)
	if err := Stop(8888); err == nil {
		t.Fatal("expected Stop to fail when no PID file exists")
	}
}

func TestWaitUntilReadySucceedsOnHealthyServer(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			http.NotFound(w, r)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	ready, err := waitUntilReadyAt(context.Background(), server.URL, "/health", "llama-server", make(chan error), 5*time.Second)
	if err != nil || !ready {
		t.Fatalf("expected ready server, got ready=%t err=%v", ready, err)
	}
}

func TestWaitUntilReadyAtCustomEndpoint(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
		case "/ready":
			w.WriteHeader(http.StatusServiceUnavailable)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	ready, err := waitUntilReadyAt(context.Background(), server.URL, "/ready", "splash", make(chan error), 100*time.Millisecond)
	if err != nil || ready {
		t.Fatalf("expected /ready 503 to keep waiting even when /health is 200, got ready=%t err=%v", ready, err)
	}
}

func TestWaitUntilReadyReportsEarlyExit(t *testing.T) {
	exited := make(chan error, 1)
	exited <- errors.New("boom")

	ready, err := waitUntilReadyAt(context.Background(), "http://127.0.0.1:1", "/health", "llama-server", exited, 5*time.Second)
	if err == nil || ready {
		t.Fatalf("expected early exit to be reported, got ready=%t err=%v", ready, err)
	}
}

func TestWaitUntilReadyTimesOut(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer server.Close()

	ready, err := waitUntilReadyAt(context.Background(), server.URL, "/health", "llama-server", make(chan error), 100*time.Millisecond)
	if err != nil || ready {
		t.Fatalf("expected timeout without error, got ready=%t err=%v", ready, err)
	}
}

func TestWaitUntilReadyUnboundedWaitsAndCancels(t *testing.T) {
	var attempts atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if attempts.Add(1) < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	ready, err := waitUntilReadyAt(context.Background(), server.URL, "/health", "llama-server", make(chan error), 0)
	if err != nil || !ready {
		t.Fatalf("expected unbounded wait to succeed after 503s, got ready=%t err=%v", ready, err)
	}
	if attempts.Load() < 3 {
		t.Fatalf("expected at least 3 health probes, got %d", attempts.Load())
	}

	alwaysLoading := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer alwaysLoading.Close()

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(150 * time.Millisecond)
		cancel()
	}()
	ready, err = waitUntilReadyAt(ctx, alwaysLoading.URL, "/health", "llama-server", make(chan error), 0)
	if ready || !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got ready=%t err=%v", ready, err)
	}
}

func TestClientURLUsesIPv4Loopback(t *testing.T) {
	if got := clientURL(8080); got != "http://127.0.0.1:8080" {
		t.Fatalf("expected http://127.0.0.1:8080, got %q", got)
	}

	v4Listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen tcp4: %v", err)
	}
	defer v4Listener.Close()
	port := v4Listener.Addr().(*net.TCPAddr).Port

	v4Server := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})}
	defer v4Server.Close()
	go func() { _ = v4Server.Serve(v4Listener) }()

	// If IPv6 loopback is available on the same port, ensure a failing decoy cannot hijack clientURL.
	v6Listener, err := net.Listen("tcp6", fmt.Sprintf("[::1]:%d", port))
	if err == nil {
		defer v6Listener.Close()
		v6Server := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
		})}
		defer v6Server.Close()
		go func() { _ = v6Server.Serve(v6Listener) }()
	}

	client := &http.Client{Timeout: 2 * time.Second}
	if !isHealthyAt(client, clientURL(port), "/health") {
		t.Fatalf("expected clientURL(%d) to probe IPv4 loopback server", port)
	}
}

func TestIsHealthyAtReusesKeepAliveConnection(t *testing.T) {
	var newConns atomic.Int32
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":{"message":"loading model"}}`))
	}))
	server.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			newConns.Add(1)
		}
	}
	server.Start()
	defer server.Close()

	client := &http.Client{Timeout: 2 * time.Second}
	for i := 0; i < 3; i++ {
		if isHealthyAt(client, server.URL, "/health") {
			t.Fatal("expected 503 response to report unhealthy")
		}
	}
	if got := newConns.Load(); got != 1 {
		t.Fatalf("expected 1 reused TCP connection across 3 health probes, got %d", got)
	}
}
