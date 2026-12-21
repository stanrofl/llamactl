# llamactl

A CLI tool for installing, updating, and running [llama.cpp](https://github.com/ggerganov/llama.cpp) (`llama-server`) and [Splash](https://github.com/incoai/splash) (`splash`) with preset model profiles or custom Hugging Face models, and launching [`cypher`](./cypher/README.md) against managed servers.

## Quickstart

- **Building `llamactl` & `cypher`:** Go 1.21+ and stable Rust (`edition = "2021"`). On Windows, MSVC C++ build tools are also required by Rust's linker.
- **Installing `llama.cpp` (`llamactl install`):** Git, CMake, a C/C++ toolchain, and OpenSSL 3.0+ development files. The GPU backend is auto-detected (Metal on Apple Silicon, Vulkan on Windows/Linux when a GPU and Vulkan SDK are present, CPU fallback otherwise; pass `--backend cuda` for NVIDIA CUDA).

See [Build & Install](./docs/build.md#prerequisites) for full platform and Splash requirements.

1. **Build `llamactl` and `cypher`:**

   ```sh
   # macOS and Linux (pass --release to install both into $HOME/bin)
   ./build.sh
   ```

   ```powershell
   # Windows PowerShell (pass -Release to install both into %LOCALAPPDATA%\Programs\llamactl)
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

- [Build & Install](./docs/build.md) — Prerequisites, build scripts, and `llamactl install` / `update` workflows
- [Usage & Options](./docs/usage.md) — CLI synopsis, preset profiles, options, examples, and multi-instance management
- [Cypher](./cypher/README.md) — Standalone OpenAI-compatible terminal coding agent included in this repository
