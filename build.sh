#!/bin/sh

set -eu

usage() {
    printf '%s\n' \
        'Usage: ./build.sh [--release] [--with-cypher]' \
        '  --release      Write binaries to $HOME/bin' \
        '  --with-cypher  Also build the optional cypher coding agent (requires Rust/Cargo)'
}

release=0
with_cypher=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --release)
            release=1
            ;;
        --with-cypher)
            with_cypher=1
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            printf '%s\n' "Error: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

project_root=$(CDPATH= cd "$(dirname "$0")" && pwd)
if [ "$release" -eq 1 ]; then
    if [ -z "${HOME:-}" ]; then
        printf '%s\n' 'Error: HOME is not set; cannot determine the release directory.' >&2
        exit 1
    fi
    resolved_out_dir=$HOME/bin
else
    resolved_out_dir=$project_root
fi
output_path=$resolved_out_dir/llamactl

printf '%s\n' '========================================' '  llamactl Build Script' '========================================'

if ! go_version=$(go version 2>&1); then
    printf '%s\n' 'Error: Go is not installed or not in PATH.' >&2
    exit 1
fi
printf 'Go: %s\n' "$go_version"

# Identify the build by its local build time and the current commit.
build_time=$(date +%Y%m%d%H%M)
commit_hash=""
if command -v git >/dev/null 2>&1; then
    commit_hash=$(cd "$project_root" && git rev-parse --verify HEAD 2>/dev/null) || commit_hash=""
fi
if [ -n "$commit_hash" ]; then
    commit_hash=$(printf '%s\n' "$commit_hash" | cut -c 1-8)
else
    commit_hash=unknown
fi
version=$build_time-$commit_hash

ldflags="-X main.version=$version"
printf '%s\n' 'Building binary...'

mkdir -p "$resolved_out_dir"
printf 'Running: go build -o %s -ldflags %s ./cmd/llamactl\n' "$output_path" "$ldflags"
printf 'Version: %s\n' "$version"
if ! (cd "$project_root" && go build -o "$output_path" -ldflags "$ldflags" ./cmd/llamactl); then
    printf '%s\n' 'Build failed.' >&2
    exit 1
fi

printf '\n%s\n' 'Build successful!'
printf 'Binary: %s\n' "$output_path"

if [ "$with_cypher" -eq 1 ]; then
    printf '\n%s\n' 'Building cypher...'
    if ! cargo_version=$(cargo --version 2>&1); then
        printf '%s\n' 'Error: Cargo is not installed or not in PATH (required for --with-cypher).' >&2
        exit 1
    fi
    printf 'Cargo: %s\n' "$cargo_version"
    if ! cargo build --release --manifest-path "$project_root/cypher/Cargo.toml"; then
        printf '%s\n' 'cypher build failed.' >&2
        exit 1
    fi
    if [ "$release" -eq 1 ]; then
        cypher_out="$resolved_out_dir/cypher"
        cp "$project_root/cypher/target/release/cypher" "$cypher_out"
        chmod +x "$cypher_out"
        printf 'Cypher binary: %s\n' "$cypher_out"
    else
        printf 'Cypher binary: %s\n' "$project_root/cypher/target/release/cypher"
    fi
fi
