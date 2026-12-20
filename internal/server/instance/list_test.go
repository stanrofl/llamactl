package instance

import (
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestListManagedInstancesByPortAndStatus(t *testing.T) {
	home := useTempHome(t)
	dir := filepath.Join(home, ".llamactl")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}

	readyServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/ready" {
			w.WriteHeader(http.StatusOK)
			return
		}
		http.NotFound(w, r)
	}))
	defer readyServer.Close()
	_, readyPortText, err := net.SplitHostPort(readyServer.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	readyPort, err := strconv.Atoi(readyPortText)
	if err != nil {
		t.Fatal(err)
	}

	stale := testState(t, 7000)
	stale.Identity.Started += "-replaced"
	ready := testState(t, readyPort)
	ready.Engine = "splash"
	ready.Model = "org/running-model:Q4_K_M"
	ready.ContextSize = 65536
	notReadyPort := freeTestPort(t)
	for notReadyPort == readyPort || notReadyPort == 6000 || notReadyPort == 7000 || notReadyPort == 8000 || notReadyPort == 12000 {
		notReadyPort = freeTestPort(t)
	}
	notReady := testState(t, notReadyPort)
	notReady.Model = "org/loading-model:Q4_K_M"
	stopping := testState(t, 12000)
	stopping.Status = "stopping"
	ownerIdentity, err := inspectProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	stopping.Stopper = &processOwner{PID: os.Getpid(), Identity: ownerIdentity}
	for _, state := range []instanceState{stale, ready, notReady, stopping} {
		path := instancePath(dir, state.Port)
		if err := saveState(instanceRef{path: path, state: state}); err != nil {
			t.Fatal(err)
		}
	}

	legacyPath := filepath.Join(dir, pidFileName)
	legacyData := []byte("123\n8000")
	if err := os.WriteFile(legacyPath, legacyData, 0600); err != nil {
		t.Fatal(err)
	}
	corruptPath := instancePath(dir, 6000)
	corruptData := []byte("not-json")
	if err := os.WriteFile(corruptPath, corruptData, 0600); err != nil {
		t.Fatal(err)
	}

	instances, err := List()
	if err == nil || !strings.Contains(err.Error(), corruptPath) {
		t.Fatalf("corrupt state should be reported: %v", err)
	}
	if len(instances) != 6 {
		t.Fatalf("expected six state records, got %+v", instances)
	}

	want := []struct {
		port        int
		engine      string
		model       string
		contextSize int
		status      string
		legacy      bool
	}{
		{port: 6000, status: "unknown"},
		{port: 7000, engine: "llama.cpp", status: "stale"},
		{port: 8000, engine: "llama.cpp", status: "stale", legacy: true},
		{port: 12000, engine: "llama.cpp", status: "stopping"},
		{port: readyPort, engine: "splash", model: "org/running-model:Q4_K_M", contextSize: 65536, status: "ready"},
		{port: notReadyPort, engine: "llama.cpp", model: "org/loading-model:Q4_K_M", status: "not ready"},
	}
	// Sort expectations by port since ephemeral ports may appear in any order relative to 12000.
	for i := 0; i < len(want); i++ {
		for j := i + 1; j < len(want); j++ {
			if want[j].port < want[i].port {
				want[i], want[j] = want[j], want[i]
			}
		}
	}
	for index, expected := range want {
		actual := instances[index]
		if actual.Port != expected.port || actual.Engine != expected.engine || actual.Model != expected.model || actual.ContextSize != expected.contextSize || actual.Status != expected.status || actual.Legacy != expected.legacy {
			t.Errorf("instance %d = %+v, want port=%d engine=%q model=%q contextSize=%d status=%s legacy=%t", index, actual, expected.port, expected.engine, expected.model, expected.contextSize, expected.status, expected.legacy)
		}
		if expected.status == "unknown" && actual.Problem == "" {
			t.Errorf("unknown instance %d has no diagnostic: %+v", index, actual)
		}
	}

	if got, err := os.ReadFile(legacyPath); err != nil || string(got) != string(legacyData) {
		t.Fatalf("list changed legacy state: %q, %v", got, err)
	}
	if got, err := os.ReadFile(corruptPath); err != nil || string(got) != string(corruptData) {
		t.Fatalf("list changed corrupt state: %q, %v", got, err)
	}
}

func TestListResolvesModelFromServerForOldState(t *testing.T) {
	home := useTempHome(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"org/model:Q4_K_M"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	_, portText, err := net.SplitHostPort(server.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.Atoi(portText)
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(home, ".llamactl")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	statePath := instancePath(dir, port)
	if err := saveState(instanceRef{path: statePath, state: testState(t, port)}); err != nil {
		t.Fatal(err)
	}

	instances, err := List()
	if err != nil || len(instances) != 1 {
		t.Fatalf("expected one listed instance, got %+v, %v", instances, err)
	}
	if instances[0].Model != "org/model:Q4_K_M" {
		t.Fatalf("model = %q, want endpoint model name", instances[0].Model)
	}
}

func TestListReportsConflictingState(t *testing.T) {
	home := useTempHome(t)
	dir := filepath.Join(home, ".llamactl")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	const port = 9100
	statePath := instancePath(dir, port)
	state := testState(t, port)
	if err := saveState(instanceRef{path: statePath, state: state}); err != nil {
		t.Fatal(err)
	}
	legacyPath := filepath.Join(dir, pidFileName)
	if err := os.WriteFile(legacyPath, []byte("123\n9100"), 0600); err != nil {
		t.Fatal(err)
	}

	instances, err := List()
	if err == nil || !strings.Contains(err.Error(), "conflicting state") {
		t.Fatalf("conflicting records should be reported: %v", err)
	}
	if len(instances) != 2 {
		t.Fatalf("expected both conflicting records, got %+v", instances)
	}
	for _, instance := range instances {
		if instance.Status != "unknown" || !strings.Contains(instance.Problem, "conflicting state") {
			t.Errorf("conflict was not reflected in entry: %+v", instance)
		}
	}
}

func TestListWithNoInstances(t *testing.T) {
	useTempHome(t)
	instances, err := List()
	if err != nil || len(instances) != 0 {
		t.Fatalf("expected an empty successful listing, got %+v, %v", instances, err)
	}
}
