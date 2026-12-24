package server

import (
	"fmt"
	"strconv"

	"llamactl/internal/terminal"
)

func buildSplashBaseArgs(model string, port int, template, lora string, disableReasoning, multimodal bool) []string {
	args := []string{
		"serve",
		"--model", model,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(port),
		"--idle-release", "off",
	}
	if !multimodal {
		args = append(args, "--language-only")
	}
	if disableReasoning {
		args = append(args, "--reasoning-effort", "none")
	}
	if template != "" {
		fmt.Printf("%sUsing custom chat template: %s%s\n", terminal.ColorBlue, template, terminal.ColorReset)
		args = append(args, "--chat-template-file", template)
	}
	args = appendLoraArg(args, lora)
	return args
}

func buildSplashArgsForCustomModel(model string, ctxSize *int, temp *float64, port int, template, lora string, disableReasoning, multimodal bool) []string {
	args := buildSplashBaseArgs(model, port, template, lora, disableReasoning, multimodal)
	if ctxSize != nil {
		args = append(args, "--max-context", strconv.Itoa(*ctxSize))
	}
	if temp != nil {
		args = append(args, "--sampling-default", "temperature="+formatFloat(*temp))
	}
	return args
}

func buildSplashArgsForConfig(config ModelConfig, ctxSize int, temp float64, port int, template, lora string, disableReasoning, multimodal bool) []string {
	args := buildSplashBaseArgs(config.Model, port, template, lora, disableReasoning, multimodal)
	if ctxSize > 0 {
		args = append(args, "--max-context", strconv.Itoa(ctxSize))
	}
	args = append(args, "--sampling-default", "temperature="+formatFloat(temp))
	if config.TopK != nil {
		args = append(args, "--sampling-default", "top_k="+strconv.Itoa(*config.TopK))
	}
	if config.TopP != nil {
		args = append(args, "--sampling-default", "top_p="+formatFloat(*config.TopP))
	}
	if config.MinP != nil {
		args = append(args, "--sampling-default", "min_p="+formatFloat(*config.MinP))
	}
	if config.RepeatPen != nil {
		args = append(args, "--sampling-default", "repetition_penalty="+formatFloat(*config.RepeatPen))
	}
	if config.Splash != nil {
		if config.Splash.KVFormat != "" {
			args = append(args, "--kv-format", config.Splash.KVFormat)
		}
		if config.Splash.CachedStates != "" {
			args = append(args, "--cached-states", config.Splash.CachedStates)
		}
		if config.Splash.Activations != "" {
			args = append(args, "--activations", config.Splash.Activations)
		}
		if config.Splash.DisableANE {
			args = append(args, "--disable-ane")
		}
	}
	return args
}
