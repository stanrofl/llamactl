package instance

import (
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"llamactl/internal/engine"
)

type InstanceInfo struct {
	Port        int
	Engine      string
	Model       string
	ContextSize int
	PID         int
	Token       string
	Status      string
	StatePath   string
	Legacy      bool
	Problem     string
}

// List returns managed background instances in port order without changing state.
func List() ([]InstanceInfo, error) {
	var instances []InstanceInfo
	var issues []error
	err := withStateLock(func(dir string) error {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return fmt.Errorf("read instance state directory: %w", err)
		}

		byPort := make(map[int][]int)
		addRecord := func(ref *instanceRef, statePath string, port int, legacy bool) {
			info := InstanceInfo{
				Port: port, StatePath: statePath, Legacy: legacy,
				Status: "unknown",
			}
			if legacy {
				info.Engine = engine.LlamaCPP
			}
			if ref != nil {
				info.Engine = normalizedEngine(ref.state.Engine)
				info.PID = ref.state.PID
				info.Model = ref.state.Model
				info.ContextSize = ref.state.ContextSize
				info.Token = ref.state.Token
				info.Legacy = ref.state.Legacy
				_, processErr := matchingProcess(ref.state)
				switch {
				case errors.Is(processErr, errProcessNotFound):
					info.Status = "stale"
				case processErr != nil:
					info.Problem = fmt.Sprintf("inspect process %d: %v", ref.state.PID, processErr)
					issues = append(issues, fmt.Errorf("%s: %s", statePath, info.Problem))
				case ref.state.Status == "stopping":
					info.Status = "stopping"
				default:
					info.Status = "not ready"
				}
			}
			instances = append(instances, info)
			if port > 0 {
				byPort[port] = append(byPort[port], len(instances)-1)
			}
		}

		for _, entry := range entries {
			name := entry.Name()
			if name == pidFileName {
				continue
			}
			if !strings.HasPrefix(name, "llama-server-") || !strings.HasSuffix(name, ".json") {
				continue
			}
			portText := strings.TrimSuffix(strings.TrimPrefix(name, "llama-server-"), ".json")
			port, parseErr := strconv.Atoi(portText)
			if parseErr != nil || strconv.Itoa(port) != portText || validatePort(port) != nil {
				path := filepath.Join(dir, name)
				problem := fmt.Errorf("%s: invalid per-port state filename", path)
				issues = append(issues, problem)
				addRecord(nil, path, 0, false)
				instances[len(instances)-1].Problem = problem.Error()
				continue
			}
			statePath := instancePath(dir, port)
			ref, readErr := readState(statePath, port)
			if readErr != nil {
				issues = append(issues, readErr)
				addRecord(nil, statePath, port, false)
				instances[len(instances)-1].Problem = readErr.Error()
				continue
			}
			if ref == nil {
				problem := fmt.Errorf("%s: state disappeared during listing", statePath)
				issues = append(issues, problem)
				addRecord(nil, statePath, port, false)
				instances[len(instances)-1].Problem = problem.Error()
				continue
			}
			addRecord(ref, statePath, port, false)
		}

		legacyPath := filepath.Join(dir, pidFileName)
		legacy, legacyErr := readLegacyState(dir)
		if legacyErr != nil {
			problem := fmt.Errorf("%s: %w", legacyPath, legacyErr)
			issues = append(issues, problem)
			addRecord(nil, legacyPath, 0, true)
			instances[len(instances)-1].Problem = problem.Error()
		} else if legacy != nil {
			addRecord(legacy, legacyPath, legacy.state.Port, true)
		}

		for port, indexes := range byPort {
			if len(indexes) < 2 {
				continue
			}
			problem := fmt.Sprintf("conflicting state records for port %d", port)
			issues = append(issues, errors.New(problem))
			for _, index := range indexes {
				instances[index].Status = "unknown"
				if instances[index].Problem == "" {
					instances[index].Problem = problem
				}
			}
		}
		return nil
	})
	if err != nil {
		return instances, err
	}
	healthClient := &http.Client{Timeout: healthProbeTimeout}
	for index := range instances {
		if instances[index].Status != "not ready" {
			continue
		}
		if isHealthyAt(healthClient, clientURL(instances[index].Port), HealthPathForEngine(instances[index].Engine)) {
			instances[index].Status = "ready"
		}
	}
	for index := range instances {
		if instances[index].Model != "" || (instances[index].Status != "ready" && instances[index].Status != "stopping") {
			continue
		}
		instances[index].Model = LookupModelName(instances[index].Port)
	}

	sort.Slice(instances, func(i, j int) bool {
		if instances[i].Port != instances[j].Port {
			return instances[i].Port < instances[j].Port
		}
		return instances[i].StatePath < instances[j].StatePath
	})
	return instances, errors.Join(issues...)
}
