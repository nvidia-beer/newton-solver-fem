#!/usr/bin/env bash
# Discover local examples from the installed source tree.
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package=$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["name"].replace("-", "_"))' "$project_dir/pyproject.toml")

# Listing/help should also work before dependencies or GPU drivers are installed.
if [[ ${1:-} == --list || ${1:-} == --help || ${1:-} == -h ]]; then
    exec python3 "$project_dir/src/$package/examples/__main__.py" "$@"
fi

# Torch, the extra "train", is added for a run that names --train-steps, with which soft_baymax_neural trains.
extras=(--extra examples)
[[ " $* " != *" --train-steps"[=\ ]* ]] || extras+=(--extra train)
exec uv run --project "$project_dir" --locked "${extras[@]}" python -m "$package.examples" "$@"
