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
	llamactl cypher [<type>] [options] [-- <cypher-args...>]
	llamactl help
	llamactl version
	llamactl stop [--port <number>]
	llamactl list
	llamactl install [--engine <name>]
	llamactl update [--engine <name>] [--commit <sha> | --build <number>]

Commands:
	help      Show this help message
	version   Show version information
	<type>    Start a preset model server (agentic, rp, thinking, va, writing)
	cypher    Launch cypher against a local server (default: agentic; writing/rp/va use chat mode)
	stop      Terminate the background server on --port (default: 8888)
	list      List tracked background server instances
	install   Clone and build managed inference engines from source
	update    Update and rebuild a managed engine from its default branch or a specific revision

Options:
	--engine <name>      Inference engine override (llama.cpp, splash; install/update also accept all)
	--model <name>       Hugging Face model name using generic server defaults
	--template <path>    Path to custom Jinja chat template
	--port <number>      Port to start or stop (default: 8888)
	--ctx <number>       Context size to override the default
	--temp <number>      Sampling temperature
	--multimodal         Enable multimodal model support
	--disable-reasoning  Disable model reasoning
	--ephemeral          Stop the server when cypher exits (if started by this command)
	--verbose            Run the inference server with its default console output mode`)
}

type cliOptions struct {
	profile          string
	profileGiven     bool
	cypherMode       bool
	ephemeral        bool
	cypherArgs       []string
	engine           string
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
		return parseInstallArgs(args[1:])
	}
	if len(args) > 0 && args[0] == "update" {
		return parseUpdateArgs(args[1:])
	}
	if len(args) > 0 && args[0] == "cypher" {
		return parseCypherArgs(args[1:])
	}

	fs := flag.NewFlagSet("llamactl", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.engine, "engine", "", "")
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
		if rest[0] == "cypher" {
			return opts, errors.New("'cypher' must be the first argument")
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
	opts.engine = strings.TrimSpace(opts.engine)
	if opts.isSet("engine") && !server.IsSupportedEngine(opts.engine) {
		return opts, fmt.Errorf("invalid engine '%s'. Must be one of: %s", opts.engine, strings.Join(server.SupportedEngines(), ", "))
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

func parseCypherArgs(args []string) (cliOptions, error) {
	opts := cliOptions{cypherMode: true}
	ctlArgs := args
	for i, arg := range args {
		if arg == "--" {
			ctlArgs = args[:i]
			opts.cypherArgs = append([]string(nil), args[i+1:]...)
			break
		}
	}

	fs := flag.NewFlagSet("llamactl cypher", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.engine, "engine", "", "")
	fs.StringVar(&opts.model, "model", "", "")
	fs.StringVar(&opts.templatePath, "template", "", "")
	fs.IntVar(&opts.port, "port", 8888, "")
	fs.IntVar(&opts.ctxSize, "ctx", 0, "")
	fs.Float64Var(&opts.temperature, "temp", 0, "")
	fs.BoolVar(&opts.verbose, "verbose", false, "")
	fs.BoolVar(&opts.multimodal, "multimodal", false, "")
	fs.BoolVar(&opts.disableReasoning, "disable-reasoning", false, "")
	fs.BoolVar(&opts.ephemeral, "ephemeral", false, "")

	remaining := ctlArgs
	for {
		if err := fs.Parse(remaining); err != nil {
			return opts, err
		}
		rest := fs.Args()
		if len(rest) == 0 {
			break
		}
		if opts.profileGiven {
			return opts, fmt.Errorf("unexpected argument '%s' (pass cypher arguments after '--')", rest[0])
		}
		opts.profile, opts.profileGiven = rest[0], true
		remaining = rest[1:]
	}

	opts.explicit = map[string]bool{}
	fs.Visit(func(f *flag.Flag) { opts.explicit[f.Name] = true })

	if !opts.profileGiven {
		opts.profile = "agentic"
	}
	if opts.verbose {
		return opts, errors.New("'cypher' runs in the foreground and cannot be combined with --verbose")
	}
	if opts.port < 1 || opts.port > 65535 {
		return opts, errors.New("--port must be between 1 and 65535")
	}
	opts.engine = strings.TrimSpace(opts.engine)
	if opts.isSet("engine") && !server.IsSupportedEngine(opts.engine) {
		return opts, fmt.Errorf("invalid engine '%s'. Must be one of: %s", opts.engine, strings.Join(server.SupportedEngines(), ", "))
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

func parseInstallArgs(args []string) (cliOptions, error) {
	opts := cliOptions{profile: "install"}
	fs := flag.NewFlagSet("llamactl install", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.engine, "engine", "", "")
	if err := fs.Parse(args); err != nil {
		return opts, err
	}
	if remaining := fs.Args(); len(remaining) > 0 {
		return opts, fmt.Errorf("unexpected argument '%s' for install", remaining[0])
	}
	engineSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "engine" {
			engineSet = true
		}
	})
	opts.engine = strings.TrimSpace(opts.engine)
	if engineSet && !isValidManagementEngine(opts.engine) {
		return opts, fmt.Errorf("invalid engine '%s'. Must be one of: %s, all", opts.engine, strings.Join(server.SupportedEngines(), ", "))
	}
	return opts, nil
}

func isValidManagementEngine(engine string) bool {
	return engine == "all" || server.IsSupportedEngine(engine)
}

func parseUpdateArgs(args []string) (cliOptions, error) {
	opts := cliOptions{profile: "update"}
	fs := flag.NewFlagSet("llamactl update", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.engine, "engine", "", "")
	fs.StringVar(&opts.updateCommit, "commit", "", "")
	fs.IntVar(&opts.updateBuild, "build", 0, "")
	if err := fs.Parse(args); err != nil {
		return opts, err
	}
	if remaining := fs.Args(); len(remaining) > 0 {
		return opts, fmt.Errorf("unexpected argument '%s' for update", remaining[0])
	}

	engineSet, commitSet, buildSet := false, false, false
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "engine":
			engineSet = true
		case "commit":
			commitSet = true
		case "build":
			buildSet = true
		}
	})
	opts.engine = strings.TrimSpace(opts.engine)
	if engineSet && !isValidManagementEngine(opts.engine) {
		return opts, fmt.Errorf("invalid engine '%s'. Must be one of: %s, all", opts.engine, strings.Join(server.SupportedEngines(), ", "))
	}
	if commitSet && buildSet {
		return opts, errors.New("update accepts either --commit or --build, not both")
	}
	if commitSet {
		opts.updateCommit = strings.TrimSpace(opts.updateCommit)
		if opts.updateCommit == "" {
			return opts, errors.New("--commit requires a commit hash")
		}
		if opts.engine == "all" {
			return opts, errors.New("--commit cannot be combined with --engine all")
		}
	}
	if buildSet {
		opts.updateBuildSet = true
		if opts.updateBuild < 1 {
			return opts, errors.New("--build must be greater than zero")
		}
		if opts.engine != "" && opts.engine != server.EngineLlamaCPP {
			return opts, fmt.Errorf("--build is only supported when updating %s", server.EngineLlamaCPP)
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
		printAllVersions(os.Stdout, server.LlamaServerVersion, server.SplashVersion, server.SplashSupported)
		return
	}

	if opts.profile == "install" {
		if err := server.Install(opts.engine); err != nil {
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
		if err := server.Update(opts.engine, opts.updateCommit, buildNumber); err != nil {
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
		Engine:           opts.engine,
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

	if opts.cypherMode {
		err := server.RunCypher(server.CypherParams{
			Server:    params,
			Ephemeral: opts.ephemeral,
			Args:      opts.cypherArgs,
		})
		if err != nil {
			var exitErr *server.CypherExitError
			if errors.As(err, &exitErr) {
				code := exitErr.Code
				if code < 0 {
					code = 1
				}
				os.Exit(code)
			}
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		return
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

func printAllVersions(output io.Writer, getServerVersion, getSplashVersion func() (string, error), splashSupported func() bool) {
	printVersion(output, getServerVersion)
	if !splashSupported() {
		return
	}
	splashVersion, err := getSplashVersion()
	if err != nil {
		fmt.Fprintf(output, "\n%s\n", err)
		return
	}
	fmt.Fprintf(output, "\nsplash version: %s\n", splashVersion)
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func printInstanceList(output io.Writer, instances []server.InstanceInfo) error {
	if len(instances) == 0 {
		return nil
	}
	if _, err := fmt.Fprintln(output, "PORT\tENGINE\tMODEL\tPID\tSTATUS\tLOG"); err != nil {
		return err
	}
	for _, instance := range instances {
		engine := instance.Engine
		if engine == "" {
			engine = "-"
		}
		model := strings.Join(strings.Fields(instance.Model), " ")
		if model == "" {
			model = "-"
		}
		status := instance.Status
		if instance.Legacy {
			status += " (legacy)"
		}
		if _, err := fmt.Fprintf(output, "%d\t%s\t%s\t%d\t%s\t%s\n", instance.Port, engine, model, instance.PID, status, instance.LogPath); err != nil {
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
