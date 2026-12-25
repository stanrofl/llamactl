package server

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"llamactl/internal/terminal"
)

func appendLoraArg(args []string, lora string) []string {
	if lora == "" {
		return args
	}
	fmt.Printf("%sUsing LoRA adapter: %s%s\n", terminal.ColorBlue, lora, terminal.ColorReset)
	return append(args, "--lora", lora)
}

func validateLoraForEngine(selectedEngine, lora string) error {
	lora = strings.TrimSpace(lora)
	if lora == "" {
		return nil
	}

	switch selectedEngine {
	case EngineLlamaCPP:
		info, err := os.Stat(lora)
		if err == nil {
			if info.IsDir() {
				if isRegularFile(filepath.Join(lora, "adapter_config.json")) {
					return fmt.Errorf("--lora %q is a PEFT adapter directory (supported by splash); llama.cpp requires a local .gguf LoRA file", lora)
				}
				return fmt.Errorf("--lora %q is a directory; llama.cpp requires a local .gguf LoRA file", lora)
			}
			if !info.Mode().IsRegular() {
				return fmt.Errorf("--lora %q is not a regular .gguf file", lora)
			}
			if !strings.EqualFold(filepath.Ext(lora), ".gguf") {
				return fmt.Errorf("--lora %q must be a .gguf file for llama.cpp", lora)
			}
			return nil
		}
		if !isNonExistingOrInvalidHFStat(lora, err) {
			return fmt.Errorf("inspect --lora %q: %w", lora, err)
		}
		if looksLikeHuggingFaceRef(lora) {
			return fmt.Errorf("--lora %q looks like a Hugging Face repository reference; llama.cpp only supports local .gguf LoRA files (use --engine splash or download a .gguf LoRA locally)", lora)
		}
		if ext := filepath.Ext(lora); ext != "" && !strings.EqualFold(ext, ".gguf") {
			return fmt.Errorf("--lora %q was not found and must be a local .gguf file for llama.cpp", lora)
		}
		return fmt.Errorf("--lora file not found: %s (llama.cpp requires a local .gguf LoRA file)", lora)

	case EngineSplash:
		if strings.EqualFold(filepath.Ext(lora), ".gguf") {
			return fmt.Errorf("--lora %q is a GGUF LoRA file (only supported by llama.cpp); splash requires a PEFT adapter directory (containing adapter_config.json) or Hugging Face repo (org/repo[:subpath])", lora)
		}
		info, err := os.Stat(lora)
		if err == nil {
			if info.IsDir() {
				if isRegularFile(filepath.Join(lora, "adapter_config.json")) {
					return nil
				}
				return fmt.Errorf("--lora %q is missing adapter_config.json; splash requires a PEFT adapter directory", lora)
			}
			return fmt.Errorf("--lora %q is a file, not a PEFT adapter directory; pass the directory containing adapter_config.json for splash", lora)
		}
		if !isNonExistingOrInvalidHFStat(lora, err) {
			return fmt.Errorf("inspect --lora %q: %w", lora, err)
		}
		if looksLikeHuggingFaceRef(lora) {
			return nil
		}
		return fmt.Errorf("--lora %q was not found as a local PEFT directory and is not a valid Hugging Face repo reference (org/repo[:subpath]) for splash", lora)

	default:
		return fmt.Errorf("unsupported engine: %s", selectedEngine)
	}
}

func isNonExistingOrInvalidHFStat(lora string, err error) bool {
	if errors.Is(err, os.ErrNotExist) {
		return true
	}
	if errors.Is(err, os.ErrPermission) {
		return false
	}
	return looksLikeHuggingFaceRef(lora)
}

func looksLikeHuggingFaceRef(value string) bool {
	if value == "" || filepath.IsAbs(value) {
		return false
	}
	if strings.HasPrefix(value, "/") || strings.HasPrefix(value, "\\") || strings.HasPrefix(value, ".") || strings.HasPrefix(value, "~") {
		return false
	}
	if strings.ContainsRune(value, '\\') || strings.IndexFunc(value, unicode.IsSpace) >= 0 {
		return false
	}
	parts := strings.Split(value, ":")
	if len(parts) > 2 {
		return false
	}
	repoPart := parts[0]
	if len(parts) == 2 {
		subpath := parts[1]
		if subpath == "" || strings.HasPrefix(subpath, "/") || strings.HasSuffix(subpath, "/") {
			return false
		}
		for _, segment := range strings.Split(subpath, "/") {
			if !isValidHFSegment(segment) {
				return false
			}
		}
	}
	repoSegments := strings.Split(repoPart, "/")
	if len(repoSegments) != 2 {
		return false
	}
	return isValidHFSegment(repoSegments[0]) && isValidHFSegment(repoSegments[1])
}

func isValidHFSegment(segment string) bool {
	if segment == "" || segment == "." || segment == ".." {
		return false
	}
	for i := 0; i < len(segment); i++ {
		c := segment[i]
		isAlpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		isDigit := c >= '0' && c <= '9'
		if !isAlpha && !isDigit && c != '.' && c != '_' && c != '-' {
			return false
		}
	}
	return true
}

func isRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}
