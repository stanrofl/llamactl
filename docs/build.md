# Build & Install

## Prerequisites

### Building `llamactl` & `cypher`

- **Go 1.21+** (to build `llamactl`)
- **Rust toolchain** (stable Rust, `edition = "2021"`, via [rustup](https://rustup.rs/), to build `cypher`)
- **Windows linker:** Visual Studio C++ build tools (required by Cargo when building `cypher` on Windows)

### Running `cypher` (agent mode)

- **macOS / Linux:** `bash`
- **Windows:** PowerShell 7 (`pwsh`) on `PATH` (Windows PowerShell 5.1 works for `build.ps1`, but not for `cypher`'s shell tool)

### Installing `llama.cpp` (`llamactl install`)

- **Git**, **CMake**, and a **C/C++ toolchain** (Xcode Command Line Tools on macOS, Visual Studio C++ build tools on Windows, GCC/Clang on Linux)
- **OpenSSL 3.0+ development files** (required for `llama.cpp` Hugging Face HTTPS downloads; set `CMAKE_PREFIX_PATH` if installed in a non-standard path)
- **GPU backend (auto-detected by default):**
  - **Apple Silicon (`darwin/arm64`):** Metal (included with Xcode Command Line Tools)
  - **Windows / Linux:** Defaults to **Vulkan** when a supported GPU (NVIDIA, AMD, or Intel) and the **Vulkan SDK** (`Vulkan` development files + `glslc`) are detected; otherwise falls back to **CPU**
  - **NVIDIA CUDA (opt-in):** Requires the CUDA Toolkit; pass `--backend cuda` to `llamactl install` or `llamactl update`
  - **Intel macOS (`darwin/amd64`):** CPU

### Splash (Apple Silicon only)

- **macOS 26.4+ on Apple Silicon (`darwin/arm64`).** Building from source requires full Xcode with Metal tools (`metal` / `metallib`) and **Python 3.12, 3.13, or 3.14**; when source build tooling is missing, `llamactl` automatically falls back to Homebrew (`incoai/tap/splash`).

## Build `llamactl` & `cypher`

Both scripts compile `llamactl` and a release `cypher` binary together. Pass `--release` (Unix) or `-Release` (Windows) to install both into the per-user release directory (`$HOME/bin` on macOS/Linux, `%LOCALAPPDATA%\Programs\llamactl` on Windows). If that directory is not yet on your `PATH`, the script prints the command to add it.

**macOS and Linux:**

```sh
./build.sh
# Or build and install to $HOME/bin:
./build.sh --release
```

**Windows (PowerShell):**

```powershell
.\build.ps1
# Or build and install to %LOCALAPPDATA%\Programs\llamactl:
.\build.ps1 -Release
```

For standalone `cypher` build options and cross-compilation aliases, see [Cypher Building & Compiling](../cypher/docs/build.md).

## Install & Update Inference Engines

Clone and build the managed inference engines (`~/workspace/llama.cpp` and, on Apple Silicon, `~/workspace/splash`, falling back to `brew install incoai/tap/splash` if Xcode Metal tools or Python 3.12–3.14 are unavailable):

```sh
llamactl install
# Or install a single engine:
llamactl install --engine llama.cpp
llamactl install --engine splash
# Or choose an explicit llama.cpp backend (auto, metal, vulkan, cuda, cpu):
llamactl install --backend cuda
llamactl install --backend cpu
```

To pull the latest default branch (`master` for `llama.cpp`, `main` for `splash`) and rebuild (or upgrade a Homebrew Splash installation via `brew upgrade`):

```sh
llamactl update
llamactl update --engine splash
llamactl update --engine llama.cpp
# When --backend is omitted, llamactl update preserves the backend recorded in CMakeCache.txt.
# Pass --backend to switch backends:
llamactl update --backend vulkan
```

To rebuild a specific revision, select a commit hash (either engine) or `llama.cpp` build number:

```sh
llamactl update --commit 7aca0d2ea8d92b56911233b822db01f9fbb1ae50
llamactl update --build 11913
llamactl update --engine splash --commit <sha-or-tag>
```

These selectors apply to that update only (when `--engine` is omitted, `--commit` and `--build` target `llama.cpp`; `--commit` cannot be combined with `--engine all`, and `--commit` with `--engine splash` requires a source installation). A later bare `llamactl update` returns to tracking the engine's default branch (`master` / `main`). `llama.cpp` build numbers are resolved against all commits reachable from fetched `master` history; a missing or ambiguous number is rejected.

---

See also: [README](../README.md) · [Usage & Options](./usage.md)
