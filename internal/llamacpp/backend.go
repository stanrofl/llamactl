package llamacpp

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"llamactl/internal/executil"
	"llamactl/internal/terminal"
)

const (
	BackendAuto   = "auto"
	BackendMetal  = "metal"
	BackendVulkan = "vulkan"
	BackendCUDA   = "cuda"
	BackendCPU    = "cpu"
)

// SupportedBackends returns the supported llama.cpp backend selectors in stable order.
func SupportedBackends() []string {
	return []string{BackendAuto, BackendMetal, BackendVulkan, BackendCUDA, BackendCPU}
}

// IsSupportedBackend reports whether name is a recognized llama.cpp backend selector.
func IsSupportedBackend(name string) bool {
	switch name {
	case BackendAuto, BackendMetal, BackendVulkan, BackendCUDA, BackendCPU:
		return true
	default:
		return false
	}
}

type backendDetector struct {
	hasGPU           func(goos string) bool
	checkVulkanSDK   func() error
	checkCUDAToolkit func() error
}

const vulkanCheckCMakeLists = `cmake_minimum_required(VERSION 3.14)
project(llamactl_vulkan_check LANGUAGES C)
find_package(Vulkan QUIET)
if(NOT Vulkan_FOUND)
    message(FATAL_ERROR "Vulkan SDK development files not found")
endif()
if(NOT Vulkan_GLSLC_EXECUTABLE)
    find_program(Vulkan_GLSLC_EXECUTABLE NAMES glslc)
endif()
if(NOT Vulkan_GLSLC_EXECUTABLE)
    message(FATAL_ERROR "Vulkan glslc shader compiler not found")
endif()
`

const cudaCheckCMakeLists = `cmake_minimum_required(VERSION 3.17)
project(llamactl_cuda_check LANGUAGES C)
find_package(CUDAToolkit QUIET)
if(NOT CUDAToolkit_FOUND)
    message(FATAL_ERROR "CUDA Toolkit not found")
endif()
`

func runCMakeProbe(label, cmakeLists string, outputRunner executil.CommandOutputRunner) error {
	dir, err := os.MkdirTemp("", "llamactl-"+label+"-check-")
	if err != nil {
		return fmt.Errorf("prepare %s check: %w", label, err)
	}
	defer os.RemoveAll(dir)

	projectPath := filepath.Join(dir, "CMakeLists.txt")
	if err := os.WriteFile(projectPath, []byte(cmakeLists), 0600); err != nil {
		return fmt.Errorf("write %s check project: %w", label, err)
	}

	if output, err := outputRunner("cmake", "-S", dir, "-B", filepath.Join(dir, "build")); err != nil {
		if detail := strings.TrimSpace(output); detail != "" {
			return fmt.Errorf("%s check failed: %w: %s", label, err, detail)
		}
		return fmt.Errorf("%s check failed: %w", label, err)
	}
	return nil
}

func checkVulkanSDKWithRunner(outputRunner executil.CommandOutputRunner) error {
	return runCMakeProbe("vulkan", vulkanCheckCMakeLists, outputRunner)
}

func checkCUDAToolkitWithRunner(outputRunner executil.CommandOutputRunner) error {
	return runCMakeProbe("cuda", cudaCheckCMakeLists, outputRunner)
}

func hasNonCPUVulkanDevice(outputRunner executil.CommandOutputRunner) bool {
	output, err := outputRunner("vulkaninfo", "--summary")
	if err != nil {
		return false
	}
	return vulkanSummaryHasHardwareGPU(output)
}

func vulkanSummaryHasHardwareGPU(output string) bool {
	for _, line := range strings.Split(output, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "deviceType") {
			continue
		}
		if strings.Contains(trimmed, "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU") ||
			strings.Contains(trimmed, "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU") ||
			strings.Contains(trimmed, "PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU") {
			return true
		}
	}
	return false
}

func hasSupportedLinuxGPU(outputRunner executil.CommandOutputRunner) bool {
	matches, err := filepath.Glob("/sys/class/drm/card*/device/vendor")
	if err == nil {
		for _, path := range matches {
			data, readErr := os.ReadFile(path)
			if readErr != nil {
				continue
			}
			switch strings.ToLower(strings.TrimSpace(string(data))) {
			case "0x10de", "0x1002", "0x8086":
				return true
			}
		}
	}
	if _, err := os.Stat("/dev/nvidia0"); err == nil {
		return true
	}
	if _, err := outputRunner("nvidia-smi", "-L"); err == nil {
		return true
	}
	return hasNonCPUVulkanDevice(outputRunner)
}

func windowsVideoControllersHaveGPU(output string) bool {
	for _, line := range strings.Split(output, "\n") {
		lower := strings.ToLower(strings.TrimSpace(line))
		if lower == "" {
			continue
		}
		if strings.Contains(lower, "microsoft basic") || strings.Contains(lower, "virtual") || strings.Contains(lower, "remote") {
			continue
		}
		if strings.Contains(lower, "nvidia") ||
			strings.Contains(lower, "amd") ||
			strings.Contains(lower, "radeon") ||
			strings.Contains(lower, "intel") {
			return true
		}
	}
	return false
}

func hasSupportedWindowsGPU(outputRunner executil.CommandOutputRunner) bool {
	if output, err := outputRunner("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"); err == nil {
		if windowsVideoControllersHaveGPU(output) {
			return true
		}
	}
	return hasNonCPUVulkanDevice(outputRunner)
}

func defaultBackendDetector(outputRunner executil.CommandOutputRunner) backendDetector {
	return backendDetector{
		hasGPU: func(goos string) bool {
			switch goos {
			case "linux":
				return hasSupportedLinuxGPU(outputRunner)
			case "windows":
				return hasSupportedWindowsGPU(outputRunner)
			default:
				return false
			}
		},
		checkVulkanSDK: func() error {
			return checkVulkanSDKWithRunner(outputRunner)
		},
		checkCUDAToolkit: func() error {
			return checkCUDAToolkitWithRunner(outputRunner)
		},
	}
}

func resolveBackend(goos, goarch, requested string, detector backendDetector) (string, error) {
	switch goos {
	case "darwin", "linux", "windows":
	default:
		return "", fmt.Errorf("building llama.cpp is not supported on %s", goos)
	}

	requested = strings.TrimSpace(requested)
	if requested == "" {
		requested = BackendAuto
	}
	if !IsSupportedBackend(requested) {
		return "", fmt.Errorf("invalid llama.cpp backend %q. Must be one of: %s", requested, strings.Join(SupportedBackends(), ", "))
	}

	switch requested {
	case BackendAuto:
		if goos == "darwin" {
			if goarch == "arm64" {
				return BackendMetal, nil
			}
			fmt.Printf("%sNon-Apple Silicon macOS detected (%s/%s); building llama.cpp for CPU.%s\n", terminal.ColorYellow, goos, goarch, terminal.ColorReset)
			return BackendCPU, nil
		}
		if detector.hasGPU(goos) {
			if err := detector.checkVulkanSDK(); err == nil {
				fmt.Printf("%sDetected GPU and Vulkan SDK; building llama.cpp with Vulkan (pass --backend cuda for NVIDIA CUDA).%s\n", terminal.ColorCyan, terminal.ColorReset)
				return BackendVulkan, nil
			}
			fmt.Printf("%sDetected GPU, but the Vulkan SDK (development files and glslc) was not found; falling back to a CPU-only build. Install the Vulkan SDK or pass --backend cuda for NVIDIA CUDA.%s\n", terminal.ColorYellow, terminal.ColorReset)
			return BackendCPU, nil
		}
		fmt.Printf("%sNo supported GPU detected; building llama.cpp for CPU.%s\n", terminal.ColorYellow, terminal.ColorReset)
		return BackendCPU, nil

	case BackendMetal:
		if goos != "darwin" {
			return "", fmt.Errorf("backend %q is only supported on macOS, not %s", BackendMetal, goos)
		}
		return BackendMetal, nil

	case BackendVulkan:
		if goos != "linux" && goos != "windows" {
			return "", fmt.Errorf("backend %q is only supported on Linux and Windows, not %s", BackendVulkan, goos)
		}
		if err := detector.checkVulkanSDK(); err != nil {
			return "", fmt.Errorf("Vulkan SDK (development files and glslc) is required for --backend vulkan; install it and ensure CMake can find it: %w", err)
		}
		return BackendVulkan, nil

	case BackendCUDA:
		if goos != "linux" && goos != "windows" {
			return "", fmt.Errorf("backend %q is only supported on Linux and Windows, not %s", BackendCUDA, goos)
		}
		if err := detector.checkCUDAToolkit(); err != nil {
			return "", fmt.Errorf("CUDA Toolkit is required for --backend cuda; install it and ensure CMake can find it: %w", err)
		}
		return BackendCUDA, nil

	case BackendCPU:
		return BackendCPU, nil

	default:
		return "", fmt.Errorf("invalid llama.cpp backend %q. Must be one of: %s", requested, strings.Join(SupportedBackends(), ", "))
	}
}

func isCMakeBoolTrue(value string) bool {
	switch strings.ToUpper(strings.TrimSpace(value)) {
	case "ON", "1", "TRUE", "YES":
		return true
	default:
		return false
	}
}

func readCachedBackend(buildDir string) string {
	data, err := os.ReadFile(filepath.Join(buildDir, "CMakeCache.txt"))
	if err != nil {
		return ""
	}
	var metalOn, cudaOn, vulkanOn, sawBackendFlag bool
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "//") {
			continue
		}
		key, val, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		name, _, _ := strings.Cut(key, ":")
		switch name {
		case "GGML_CUDA":
			cudaOn = isCMakeBoolTrue(val)
			sawBackendFlag = true
		case "GGML_VULKAN":
			vulkanOn = isCMakeBoolTrue(val)
			sawBackendFlag = true
		case "GGML_METAL":
			metalOn = isCMakeBoolTrue(val)
			sawBackendFlag = true
		}
	}
	if !sawBackendFlag {
		return ""
	}
	switch {
	case cudaOn:
		return BackendCUDA
	case vulkanOn:
		return BackendVulkan
	case metalOn:
		return BackendMetal
	default:
		return BackendCPU
	}
}

// InstalledBackend reports the backend configured in the managed llama.cpp CMakeCache.txt,
// or an empty string if the cache is missing or unreadable.
func InstalledBackend() string {
	paths, err := currentLlamaPaths()
	if err != nil {
		return ""
	}
	return readCachedBackend(paths.buildDir)
}
