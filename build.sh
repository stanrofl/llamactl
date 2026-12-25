#!/bin/sh

set -eu

usage() {
    printf '%s\n' \
        'Usage: ./build.sh [--release]' \
        '  --release  Write binaries to $HOME/bin'
}

release=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --release)
            release=1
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

if ! cargo_version=$(cargo --version 2>&1); then
    printf '%s\n' 'Error: Cargo is not installed or not in PATH.' >&2
    exit 1
fi
printf 'Cargo: %s\n' "$cargo_version"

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
printf '%s\n' 'Building llamactl...'

mkdir -p "$resolved_out_dir"
llamactl_tmp=""
cypher_tmp=""
cleanup_staged() {
    [ -n "$llamactl_tmp" ] && rm -f "$llamactl_tmp"
    [ -n "$cypher_tmp" ] && rm -f "$cypher_tmp"
}
trap cleanup_staged EXIT INT TERM

if [ "$release" -eq 1 ]; then
    llamactl_build_path="$resolved_out_dir/.llamactl.tmp.$$"
    llamactl_tmp="$llamactl_build_path"
else
    llamactl_build_path="$output_path"
fi

printf 'Running: go build -o %s -ldflags %s ./cmd/llamactl\n' "$llamactl_build_path" "$ldflags"
printf 'Version: %s\n' "$version"
if ! (cd "$project_root" && go build -o "$llamactl_build_path" -ldflags "$ldflags" ./cmd/llamactl); then
    printf '%s\n' 'llamactl build failed.' >&2
    exit 1
fi

cypher_target_dir="$project_root/cypher/target"
cypher_built="$cypher_target_dir/release/cypher"
printf '\n%s\n' 'Building cypher...'
printf 'Running: cargo build --release --locked --manifest-path %s --target-dir %s\n' "$project_root/cypher/Cargo.toml" "$cypher_target_dir"
if ! cargo build --release --locked --manifest-path "$project_root/cypher/Cargo.toml" --target-dir "$cypher_target_dir"; then
    printf '%s\n' 'cypher build failed.' >&2
    exit 1
fi

if [ "$release" -eq 1 ]; then
    cypher_out="$resolved_out_dir/cypher"
    cypher_tmp="$resolved_out_dir/.cypher.tmp.$$"
    cp "$cypher_built" "$cypher_tmp"
    chmod +x "$cypher_tmp"
    mv -f "$llamactl_tmp" "$output_path"
    llamactl_tmp=""
    mv -f "$cypher_tmp" "$cypher_out"
    cypher_tmp=""
else
    cypher_out="$cypher_built"
fi

path_has_dir() {
    target=$1
    while [ "$target" != "/" ] && [ "${target%/}" != "$target" ]; do
        target=${target%/}
    done
    remaining=${PATH:-}
    while :; do
        case "$remaining" in
            *:*)
                entry=${remaining%%:*}
                remaining=${remaining#*:}
                has_more=1
                ;;
            *)
                entry=$remaining
                remaining=""
                has_more=0
                ;;
        esac
        while [ "$entry" != "/" ] && [ "${entry%/}" != "$entry" ]; do
            entry=${entry%/}
        done
        if [ -n "$entry" ] && [ "$entry" = "$target" ]; then
            return 0
        fi
        if [ "$has_more" -eq 0 ]; then
            break
        fi
    done
    return 1
}

printf '\n%s\n' 'Build successful!'
printf 'llamactl binary: %s\n' "$output_path"
printf 'cypher binary:   %s\n' "$cypher_out"

if [ "$release" -eq 1 ] && ! path_has_dir "$resolved_out_dir"; then
    printf '\n%s\n' "Note: $resolved_out_dir is not in your PATH."
    printf '%s\n' 'To run llamactl and cypher from anywhere, add this line to your shell profile (for example ~/.zshrc or ~/.bashrc):'
    printf '  export PATH="$HOME/bin:$PATH"\n'
fi
