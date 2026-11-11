package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strings"

	"llamactl/internal/server"
)

// version is set at build time via -ldflags -X main.version=<value>
var version = "dev"

const defaultProfile = "va"

func printUsage() {
	fmt.Println(`Usage: llamactl [<type>] [options]
	llamactl help
	llamactl version
	llamactl stop [--port <number>]
	llamactl list
	llamactl install
	llamactl update [--commit <sha> | --build <number>]

Commands:
	help      Show this help message
	version   Show version information
	<type>    Start a preset model server (agentic, rp, thinking, va, writing)
	stop      Terminate the background server on --port (default: 8888)
	list      List tracked background server instances
	install   Clone and build llama.cpp from source
	update    Update and rebuild llama.cpp from master or a specific revision

Options:
	--model <name>       Hugging Face model name using generic server defaults
	--template <path>    Path to custom Jinja chat template
	--port <number>      Port to start or stop (default: 8888)
	--ctx <number>       Context size to override the default
	--temp <number>      Sampling temperature
	--multimodal         Enable multimodal model support
  	--disable-reasoning  Disable model reasoning
	--verbose            Run llama-server with its default console output mode`)
}

type cliOptions struct {
	profile          string
	profileGiven     bool
	model            string
	updateCommit     string
	updateBuild      int
	updateBuildSet   bool
	templatePath     string
	port             int
	ctxSize          int
	temperature      float64
	verbose          bool
	multimodal       bool
	disableReasoning bool
	explicit         map[string]bool
}

// isSet reports whether the named option was passed explicitly.
func (o cliOptions) isSet(name string) bool {
	return o.explicit[name]
}

// parseArgs parses and validates the command line, accepting the profile before or after options.
func parseArgs(args []string) (cliOptions, error) {
	var opts cliOptions
	if len(args) > 0 && (args[0] == "help" || args[0] == "version") {
		if len(args) > 1 {
			return opts, fmt.Errorf("'%s' cannot be combined with other arguments", args[0])
		}
		opts.profile = args[0]
		return opts, nil
	}
	if len(args) > 0 && args[0] == "list" {
		if len(args) > 1 {
			return opts, errors.New("'list' cannot be combined with other arguments")
		}
		opts.profile = "list"
		return opts, nil
	}
	if len(args) > 0 && args[0] == "install" {
		if len(args) > 1 {
			return opts, errors.New("'install' cannot be combined with other arguments")
		}
		opts.profile = "install"
		return opts, nil
	}
	if len(args) > 0 && args[0] == "update" {
		return parseUpdateArgs(args[1:])
	}

	fs := flag.NewFlagSet("llamactl", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.model, "model", "", "")
	fs.StringVar(&opts.templatePath, "template", "", "")
	fs.IntVar(&opts.port, "port", 8888, "")
	fs.IntVar(&opts.ctxSize, "ctx", 0, "")
	fs.Float64Var(&opts.temperature, "temp", 0, "")
	fs.BoolVar(&opts.verbose, "verbose", false, "")
	fs.BoolVar(&opts.multimodal, "multimodal", false, "")
	fs.BoolVar(&opts.disableReasoning, "disable-reasoning", false, "")

	// The flag package stops at the first positional argument, so parsing resumes after it.
	remaining := args
	for {
		if err := fs.Parse(remaining); err != nil {
			return opts, err
		}
		rest := fs.Args()
		if len(rest) == 0 {
			break
		}
		if opts.profileGiven {
			return opts, fmt.Errorf("unexpected argument '%s'", rest[0])
		}
		if rest[0] == "help" || rest[0] == "version" {
			return opts, fmt.Errorf("'%s' cannot be combined with other arguments", rest[0])
		}
		if rest[0] == "install" {
			return opts, errors.New("'install' cannot be combined with other arguments")
		}
		if rest[0] == "update" {
			return opts, errors.New("'update' cannot be combined with other arguments")
		}
		if rest[0] == "list" {
			return opts, errors.New("'list' cannot be combined with other arguments")
		}
		opts.profile, opts.profileGiven = rest[0], true
		remaining = rest[1:]
	}

	opts.explicit = map[string]bool{}
	fs.Visit(func(f *flag.Flag) { opts.explicit[f.Name] = true })

	if !opts.profileGiven {
		opts.profile = defaultProfile
	}
	if opts.port < 1 || opts.port > 65535 {
		return opts, errors.New("--port must be between 1 and 65535")
	}
	if opts.profile == "stop" {
		for name := range opts.explicit {
			if name != "port" {
				return opts, fmt.Errorf("'stop' cannot be combined with --%s", name)
			}
		}
		return opts, nil
	}
	opts.model = strings.TrimSpace(opts.model)
	if opts.isSet("model") && opts.model == "" {
		return opts, errors.New("--model requires a name argument")
	}
	if opts.model != "" && opts.profileGiven {
		return opts, fmt.Errorf("profile '%s' cannot be combined with --model", opts.profile)
	}
	if !server.IsSupportedModelType(opts.profile) {
		return opts, fmt.Errorf("invalid model type '%s'. Must be one of: %s", opts.profile, strings.Join(server.SupportedModelTypes(), ", "))
	}
	if opts.isSet("ctx") && opts.ctxSize < 1 {
		return opts, errors.New("--ctx must be greater than zero")
	}
	if opts.isSet("temp") && (math.IsNaN(opts.temperature) || math.IsInf(opts.temperature, 0) || opts.temperature < 0) {
		return opts, errors.New("--temp must be a finite, non-negative number")
	}
	if opts.isSet("template") && !fileExists(opts.templatePath) {
		return opts, fmt.Errorf("custom template path not found or not a regular file: %s", opts.templatePath)
	}
	return opts, nil
}

func parseUpdateArgs(args []string) (cliOptions, error) {
	opts := cliOptions{profile: "update"}
	fs := flag.NewFlagSet("llamactl update", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.updateCommit, "commit", "", "")
	fs.IntVar(&opts.updateBuild, "build", 0, "")
	if err := fs.Parse(args); err != nil {
		return opts, err
	}
	if remaining := fs.Args(); len(remaining) > 0 {
		return opts, fmt.Errorf("unexpected argument '%s' for update", remaining[0])
	}

	commitSet, buildSet := false, false
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "commit":
			commitSet = true
		case "build":
			buildSet = true
		}
	})
	if commitSet && buildSet {
		return opts, errors.New("update accepts either --commit or --build, not both")
	}
	if commitSet {
		opts.updateCommit = strings.TrimSpace(opts.updateCommit)
		if opts.updateCommit == "" {
			return opts, errors.New("--commit requires a commit hash")
		}
	}
	if buildSet {
		opts.updateBuildSet = true
		if opts.updateBuild < 1 {
			return opts, errors.New("--build must be greater than zero")
		}
	}

	return opts, nil
}

func main() {
	args := os.Args[1:]
	if len(args) == 0 {
		printUsage()
		os.Exit(1)
	}

	opts, err := parseArgs(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		fmt.Fprintln(os.Stderr, "Run 'llamactl help' for usage.")
		os.Exit(1)
	}

	if opts.profile == "help" {
		printUsage()
		return
	}

	if opts.profile == "version" {
		printVersion(os.Stdout, server.LlamaServerVersion)
		return
	}

	if opts.profile == "install" {
		if err := server.Install(); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		return
	}

	if opts.profile == "update" {
		var buildNumber *int
		if opts.updateBuildSet {
			buildNumber = &opts.updateBuild
		}
		if err := server.Update(opts.updateCommit, buildNumber); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		return
	}

	if opts.profile == "list" {
		instances, err := server.List()
		if len(instances) > 0 {
			if printErr := printInstanceList(os.Stdout, instances); printErr != nil {
				fmt.Fprintf(os.Stderr, "Error: could not print instance list: %v\n", printErr)
				os.Exit(1)
			}
		} else if err == nil {
			fmt.Println("No managed background instances.")
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		return
	}

	if opts.profile == "stop" {
		if err := server.Stop(opts.port); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		os.Exit(0)
	}

	var ctxSize *int
	if opts.isSet("ctx") {
		ctxSize = &opts.ctxSize
	}
	var temperature *float64
	if opts.isSet("temp") {
		temperature = &opts.temperature
	}
	var templatePath *string
	if opts.isSet("template") {
		templatePath = &opts.templatePath
	}

	params := server.CLIParams{
		Type:             opts.profile,
		Model:            opts.model,
		Port:             opts.port,
		ContextSize:      ctxSize,
		Temperature:      temperature,
		Verbose:          opts.verbose,
		TemplatePath:     templatePath,
		Multimodal:       opts.multimodal,
		DisableReasoning: opts.disableReasoning,
		Version:          version,
	}

	if err := server.Run(params); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func printVersion(output io.Writer, getServerVersion func() (string, error)) {
	fmt.Fprintf(output, "llamactl version %s\n\n", version)
	serverVersion, err := getServerVersion()
	if err != nil {
		fmt.Fprintln(output, err)
		return
	}
	lines := strings.SplitN(serverVersion, "\n", 2)
	fmt.Fprintf(output, "llama-server version: %s\n", strings.TrimPrefix(lines[0], "version: "))
	if len(lines) > 1 {
		fmt.Fprintln(output, lines[1])
	}
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func printInstanceList(output io.Writer, instances []server.InstanceInfo) error {
	if len(instances) == 0 {
		return nil
	}
	if _, err := fmt.Fprintln(output, "PORT\tMODEL\tPID\tSTATUS\tLOG"); err != nil {
		return err
	}
	for _, instance := range instances {
		model := strings.Join(strings.Fields(instance.Model), " ")
		if model == "" {
			model = "-"
		}
		status := instance.Status
		if instance.Legacy {
			status += " (legacy)"
		}
		if _, err := fmt.Fprintf(output, "%d\t%s\t%d\t%s\t%s\n", instance.Port, model, instance.PID, status, instance.LogPath); err != nil {
			return err
		}
		if instance.Problem != "" {
			if _, err := fmt.Fprintf(output, "  ! %s\n", instance.Problem); err != nil {
				return err
			}
		}
	}
	return nil
}
