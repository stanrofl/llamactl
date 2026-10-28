#!/bin/sh

set -eu

usage() {
    printf '%s\n' \
        'Usage: ./build.sh [--out-dir DIR]' \
        '  --out-dir DIR   Write the binary to DIR (relative to the current directory)'
}

out_dir=

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out-dir|-OutDir)
            if [ "$#" -lt 2 ]; then
                printf '%s\n' "Error: $1 requires a directory." >&2
                usage >&2
                exit 2
            fi
            out_dir=$2
            shift
            ;;
        --out-dir=*)
            out_dir=${1#*=}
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
if [ -n "$out_dir" ]; then
    case "$out_dir" in
        /*) resolved_out_dir=$out_dir ;;
        *) resolved_out_dir=$PWD/$out_dir ;;
    esac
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
build_time=$(date +%m%d%Y-%H%M)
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
