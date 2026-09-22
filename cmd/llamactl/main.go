package main

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"llamactl/internal/server"
)

// version is set at build time via -ldflags -X main.version=<value>
var version = "dev"

func printUsage() {
	fmt.Println(`Usage: llamactl [<type>] [options]

Commands:
	<type>    Start a preset model server (general, agentic, thinking, creative, rp)
	stop      Terminate a running background server

Options:
	--model <name>       Hugging Face model name using generic server defaults
	--template <path>    Path to custom Jinja chat template
	--port <number>      Port to run the server on (default: 8888)
	--ctx <number>       Context size to override the default
	--temp <number>      Sampling temperature
	--multimodal         Enable multimodal model support
	--disable-reasoning  Disable model reasoning
	--background         Launch server in the background
	--update             Check for and install llama.cpp updates (standalone or before launch)
	--help               Show this help message
	--version            Show version information`)
}

func main() {
	// Check for --help or --version anywhere in args
	for _, arg := range os.Args[1:] {
		if arg == "--help" {
			printUsage()
			os.Exit(0)
		}
		if arg == "--version" {
			fmt.Printf("llamactl version %s\n", version)
			os.Exit(0)
		}
	}

	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	if isUpdateOnlyCommand(os.Args[1:]) {
		server.Update()
		return
	}

	args := os.Args[1:]
	modelType, optionStart := parseModelCommand(args)

	// Handle stop command
	if modelType == "stop" {
		if err := server.Stop(); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		os.Exit(0)
	}

	var templatePath *string
	modelName := ""
	port := 8888
	var ctxSize *int
	var temperature *float64
	background := false
	multimodal := false
	disableReasoning := false
	update := false

	// Parse remaining arguments
	for i := optionStart; i < len(args); i++ {
		switch args[i] {
		case "--model":
			if i+1 < len(args) && !strings.HasPrefix(args[i+1], "--") {
				modelName = strings.TrimSpace(args[i+1])
				if modelName == "" {
					fmt.Fprintf(os.Stderr, "Error: --model requires a name argument\n")
					os.Exit(1)
				}
				i++
			} else {
				fmt.Fprintf(os.Stderr, "Error: --model requires a name argument\n")
				os.Exit(1)
			}
		case "--template":
			if i+1 < len(args) {
				val := args[i+1]
				templatePath = &val
				i++
			} else {
				fmt.Fprintf(os.Stderr, "Error: --template requires a path argument\n")
				os.Exit(1)
			}
		case "--port":
			if i+1 < len(args) {
				var err error
				port, err = parseInt(args[i+1])
				if err != nil {
					fmt.Fprintf(os.Stderr, "Error: --port requires a valid integer: %v\n", err)
					os.Exit(1)
				}
				i++
			} else {
				fmt.Fprintf(os.Stderr, "Error: --port requires a number argument\n")
				os.Exit(1)
			}
		case "--ctx":
			if i+1 < len(args) {
				var err error
				val, err := parseInt(args[i+1])
				if err != nil {
					fmt.Fprintf(os.Stderr, "Error: --ctx requires a valid integer: %v\n", err)
					os.Exit(1)
				}
				ctxSize = &val
				i++
			} else {
				fmt.Fprintf(os.Stderr, "Error: --ctx requires a number argument\n")
				os.Exit(1)
			}
		case "--temp":
			if i+1 < len(args) {
				var err error
				val, err := parseFloat(args[i+1])
				if err != nil {
					fmt.Fprintf(os.Stderr, "Error: --temp requires a valid number: %v\n", err)
					os.Exit(1)
				}
				temperature = &val
				i++
			} else {
				fmt.Fprintf(os.Stderr, "Error: --temp requires a number argument\n")
				os.Exit(1)
			}
		case "--background":
			background = true
		case "--multimodal":
			multimodal = true
		case "--disable-reasoning":
			disableReasoning = true
		case "--update":
			update = true
		default:
			fmt.Fprintf(os.Stderr, "Error: unknown option '%s'\n", args[i])
			printUsage()
			os.Exit(1)
		}
	}

	if port < 1 || port > 65535 {
		fmt.Fprintf(os.Stderr, "Error: --port must be between 1 and 65535\n")
		os.Exit(1)
	}
	if ctxSize != nil && *ctxSize < 1 {
		fmt.Fprintf(os.Stderr, "Error: --ctx must be greater than zero\n")
		os.Exit(1)
	}
	if temperature != nil && (math.IsNaN(*temperature) || math.IsInf(*temperature, 0) || *temperature < 0) {
		fmt.Fprintf(os.Stderr, "Error: --temp must be a finite, non-negative number\n")
		os.Exit(1)
	}

	// Validate model type
	if !server.IsSupportedModelType(modelType) {
		fmt.Fprintf(os.Stderr, "Error: invalid model type '%s'. Must be one of: %s\n", modelType, strings.Join(server.SupportedModelTypes(), ", "))
		os.Exit(1)
	}

	// Validate template path before invoking external tools.
	if templatePath != nil && !fileExists(*templatePath) {
		fmt.Fprintf(os.Stderr, "Error: custom template path not found or not a regular file: %s\n", *templatePath)
		os.Exit(1)
	}

	// Check that llama-server is installed after validating local command input.
	if _, err := server.CheckServerInstalled(); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}

	// Build CLI params
	params := server.CLIParams{
		Type:             modelType,
		Model:            modelName,
		Port:             port,
		ContextSize:      ctxSize,
		Temperature:      temperature,
		Background:       background,
		TemplatePath:     templatePath,
		Multimodal:       multimodal,
		DisableReasoning: disableReasoning,
		Update:           update,
		Version:          version,
	}

	// Run server
	if err := server.Run(params); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func parseInt(s string) (int, error) {
	return strconv.Atoi(s)
}

func parseFloat(s string) (float64, error) {
	return strconv.ParseFloat(s, 64)
}

func isUpdateOnlyCommand(args []string) bool {
	return len(args) == 1 && args[0] == "--update"
}

func parseModelCommand(args []string) (string, int) {
	if len(args) == 0 || strings.HasPrefix(args[0], "--") {
		return "general", 0
	}
	return args[0], 1
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}
