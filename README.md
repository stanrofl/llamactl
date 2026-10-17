# llamactl

A CLI tool for launching and managing [llama.cpp](https://github.com/ggerganov/llama.cpp) with pre-configured model profiles.

Use a preset profile, or launch a Hugging Face model with generic server defaults:

```powershell
llamactl --model org/model-name
```

Custom models do not inherit a preset's context, sampling, MTP, repetition, or DRY settings. Use `--ctx` or `--temp` for explicit overrides.

## Usage

```sh
# Background server using the default profile (general)
llamactl general

# Named profile (general, agentic, thinking, creative, rp), background by default
llamactl creative --port 9000

# Run with llama-server's console output
llamactl thinking --verbose

# Stop the background server
llamactl stop

# Clone and build the managed llama.cpp server
llamactl install

# Update and rebuild the managed llama.cpp server
llamactl update
```

Options can appear before or after the profile name. `--flag=value` is also accepted. A profile cannot be combined with `--model`.

Run `llamactl --help` for the full option list.

### llama.cpp installation

`llamactl install` clones llama.cpp to `~/workspace/llama.cpp` and builds its managed `llama-server`. `llamactl update` requires that managed server to exist, fast-forwards the checkout's `master` branch, and rebuilds it. Server launches use this managed binary; a system-wide `llama-server` installation is not required.

The build enables Metal on macOS and CUDA on Windows and Linux. Install Git, CMake, and the platform's C/C++ build tools first. Windows and Linux also require the CUDA toolkit; macOS requires the Xcode command-line tools. OpenSSL 3.0+ development files are required for Hugging Face HTTPS access; `install` and `update` check that CMake can find them before changing the llama.cpp checkout. If OpenSSL is installed outside the default search paths, set `CMAKE_PREFIX_PATH` for the command.

### Background mode

- By default, the server is detached from the terminal and keeps running after `llamactl` exits. Use `--verbose` to run it attached to the terminal with console output.
- `llamactl` waits up to 5 minutes for the model to load. If the server exits during startup, the last log lines are printed.
- Server output is written to `~/.llamactl/llama-server.log`.
- The PID and port are stored in `~/.llamactl/llama-server.pid`. Only one background server can run at a time.

### Stopping

- macOS and Linux: `llamactl stop` sends SIGTERM and waits up to 10 seconds before sending SIGKILL.
- Windows: `llamactl stop` always force-terminates the process tree (`taskkill /F /T`), so the server gets no chance to shut down cleanly.

### Network access

The server always listens on `0.0.0.0`, so it is reachable from other machines on the network. There is no authentication. Use it only on trusted networks.

### Hardware devices

The GPU device is fixed per platform: `MTL0` on macOS and `CUDA0` on Windows and Linux.

### Output and version

- Set `NO_COLOR` to disable colored output. Colors are also disabled when output is not a terminal.
- The version is taken from `git describe` at build time, or a timestamp if git is unavailable. Run `llamactl --version` to see it.


## Build

### Windows (PowerShell)

```powershell
# Build the binary
.\build.ps1

# Build to a custom output directory
.\build.ps1 -OutDir .\bin
```

### Linux and macOS (POSIX shell)

```sh
# Build the binary
./build.sh

# Build to a custom output directory
./build.sh --out-dir ./bin
```
