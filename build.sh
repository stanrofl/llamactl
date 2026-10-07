#!/bin/sh

set -eu

usage() {
    printf '%s\n' \
        'Usage: ./build.sh [--release] [--clean] [--out-dir DIR]' \
        '  --release       Build a stripped release binary' \
        '  --clean         Remove build artifacts' \
        '  --out-dir DIR   Write the binary to DIR (relative to the current directory)'
}

release=false
clean=false
out_dir=

while [ "$#" -gt 0 ]; do
    case "$1" in
        --release|-release)
            release=true
            ;;
        --clean|-clean)
            clean=true
            ;;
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

if [ "$clean" = true ]; then
    printf '%s\n' 'Cleaning build artifacts...'
    for artifact in "$output_path" "$project_root/llamactl" "$project_root/llamactl.exe"; do
        if [ -f "$artifact" ]; then
            rm -f "$artifact"
            printf 'Removed: %s\n' "$artifact"
        fi
    done
    printf '%s\n' 'Clean complete.'
    exit 0
fi

# Prefer the git tag/commit; fall back to a timestamp when git or the repository is unavailable.
version=""
if command -v git >/dev/null 2>&1; then
    version=$(cd "$project_root" && git describe --tags --always --dirty 2>/dev/null) || version=""
fi
if [ -z "$version" ]; then
    version=$(date +%y%m%d%H%M)
fi

ldflags="-X main.version=$version"
if [ "$release" = true ]; then
    ldflags="$ldflags -s -w"
    printf '%s\n' 'Building release binary (stripped)...'
else
    printf '%s\n' 'Building debug binary...'
fi

mkdir -p "$resolved_out_dir"
printf 'Running: go build -o %s -ldflags %s ./cmd/llamactl\n' "$output_path" "$ldflags"
printf 'Version: %s\n' "$version"
if ! (cd "$project_root" && go build -o "$output_path" -ldflags "$ldflags" ./cmd/llamactl); then
    printf '%s\n' 'Build failed.' >&2
    exit 1
fi

printf '\n%s\n' 'Build successful!'
printf 'Binary: %s\n' "$output_path"
