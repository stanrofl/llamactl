package server

import (
	"fmt"
	"strconv"

	"llamactl/internal/llamacpp"
	"llamactl/internal/terminal"
)

const defaultLlamaCacheType = "q8_0"

func deviceForBackend(backend string) string {
	switch backend {
	case llamacpp.BackendMetal:
		return "MTL0"
	case llamacpp.BackendCUDA:
		return "CUDA0"
	case llamacpp.BackendVulkan:
		return "Vulkan0"
	default:
		return ""
	}
}

func buildArgsWithReasoning(template string, disableReasoning bool) []string {
	return buildArgsWithCacheAndReasoning(template, disableReasoning, defaultLlamaCacheType, defaultLlamaCacheType, "")
}

func buildArgsWithCacheAndReasoning(template string, disableReasoning bool, cacheTypeK, cacheTypeV, backend string) []string {
	if cacheTypeK == "" {
		cacheTypeK = defaultLlamaCacheType
	}
	if cacheTypeV == "" {
		cacheTypeV = defaultLlamaCacheType
	}

	args := []string{
		"--batch-size", "512",
		"--ubatch-size", "512",
	}
	if backend != llamacpp.BackendCPU {
		args = append(args, "--gpu-layers", "all")
	}
	args = append(args,
		"--flash-attn", "on",
		"--host", "0.0.0.0",
		"--cache-type-k", cacheTypeK,
		"--cache-type-v", cacheTypeV,
		"--no-warmup",
		"--parallel", "1",
		"--fit", "off",
	)

	if disableReasoning {
		args = append(args, "--reasoning", "off")
	}

	if template != "" {
		fmt.Printf("%sUsing custom chat template: %s%s\n", terminal.ColorBlue, template, terminal.ColorReset)
		args = append(args, "--chat-template-file", template)
	}

	return args
}

func buildArgsForModel(model, template string, disableReasoning bool, backend string) []string {
	return buildArgsForModelWithCache(model, template, disableReasoning, defaultLlamaCacheType, defaultLlamaCacheType, backend)
}

func buildArgsForModelWithCache(model, template string, disableReasoning bool, cacheTypeK, cacheTypeV, backend string) []string {
	args := []string{"-hf", model}
	args = append(args, buildArgsWithCacheAndReasoning(template, disableReasoning, cacheTypeK, cacheTypeV, backend)...)
	if device := deviceForBackend(backend); device != "" {
		args = append(args, "--device", device)
	}
	return args
}

func buildArgsForCustomModel(model string, ctxSize *int, temp *float64, port int, template, lora string, disableReasoning, multimodal bool, backend string) []string {
	args := buildArgsForModel(model, template, disableReasoning, backend)
	args = appendLoraArg(args, lora)
	args = append(args, "--load-mode", "mlock")
	if !multimodal {
		args = append(args, "--no-mmproj")
	}
	if ctxSize != nil {
		args = append(args, "--ctx-size", strconv.Itoa(*ctxSize))
	}
	if temp != nil {
		args = append(args, "--temp", formatFloat(*temp))
	}
	return append(args, "--port", strconv.Itoa(port))
}

func buildArgsForConfig(config ModelConfig, ctxSize int, temp float64, port int, template, lora string, disableReasoning, multimodal bool, backend string) []string {
	args := buildArgsForModelWithCache(config.Model, template, disableReasoning, config.CacheTypeK, config.CacheTypeV, backend)
	args = appendLoraArg(args, lora)
	if config.LoadMode != "" {
		args = append(args, "--load-mode", config.LoadMode)
	}
	if config.LazyMode != "" {
		args = append(args, "--lazy-mode", config.LazyMode)
	}
	if !multimodal {
		args = append(args, "--no-mmproj")
	}
	switch config.SpecDecode {
	case "MTP":
		args = append(args, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2")
	case "DFlash":
		args = append(args, "--spec-type", "draft-dflash", "--spec-draft-n-max", "15")
	case "DFlash2":
		args = append(args, "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15")
	}
	if config.SDModel != "" {
		args = append(args, "--spec-draft-hf", config.SDModel)
	}
	args = append(args,
		"--ctx-size", strconv.Itoa(ctxSize),
		"--temp", formatFloat(temp),
		"--port", strconv.Itoa(port),
	)
	if config.TopK != nil {
		args = append(args, "--top-k", strconv.Itoa(*config.TopK))
	}
	if config.TopP != nil {
		args = append(args, "--top-p", formatFloat(*config.TopP))
	}
	if config.MinP != nil {
		args = append(args, "--min-p", formatFloat(*config.MinP))
	}
	if config.RepeatPen != nil {
		args = append(args, "--repeat-penalty", formatFloat(*config.RepeatPen))
	}

	args = appendOptionalFloatArg(args, "--dry-base", config.DryBase)
	args = appendOptionalFloatArg(args, "--dry-multiplier", config.DryMulti)
	return args
}

func appendOptionalFloatArg(args []string, flag string, value float64) []string {
	if value == 0 {
		return args
	}
	return append(args, flag, formatFloat(value))
}
