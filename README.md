# llamactl

A CLI tool for installing, updating, and running [llama.cpp](https://github.com/ggerganov/llama.cpp) (`llama-server`) and [Splash](https://github.com/incoai/splash) (`splash`) with preset model profiles or custom Hugging Face models, and launching [`cypher`](./cypher/README.md) against managed servers.

## Quickstart

Requires Go 1.21+, Rust (stable, `edition = "2021"`), Git, CMake, a C/C++ toolchain, Metal or CUDA, and OpenSSL 3.0+ (see [Build & Install](./docs/build-and-install.md#prerequisites) for full platform and Splash requirements).

1. **Build `llamactl` and `cypher`:**

   ```sh
   # macOS and Linux (pass --release to install both into $HOME/bin)
   ./build.sh
   ```

   ```powershell
   # Windows PowerShell (pass -Release to install both into $HOME/bin)
   .\build.ps1
   ```

2. **Install the inference engines:**

   ```sh
   llamactl install
   ```

3. **Start a server or launch `cypher`:**

   ```sh
   # Start the voice profile in the background (default port: 8888)
   llamactl voice

   # Stop the background server
   llamactl stop

   # Or launch cypher (reuses a running server or starts the agentic profile)
   llamactl cypher
   ```

## Documentation

- [Build & Install](./docs/build-and-install.md) — Prerequisites, build scripts, and `llamactl install` / `update` workflows
- [Usage & Options](./docs/usage.md) — CLI synopsis, preset profiles, options, examples, and multi-instance management
- [Cypher](./cypher/README.md) — Standalone OpenAI-compatible terminal coding agent included in this repository
