#!/usr/bin/env bash
# Discover local examples from the installed source tree.
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=(python3)
# The system Python on macOS may be older than tomllib, even with the project's Python managed by uv.
if ! python3 -c 'import tomllib' >/dev/null 2>&1; then
    python=(uv run --no-project --python 3.12 python)
fi
package=$("${python[@]}" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["name"].replace("-", "_"))' "$project_dir/pyproject.toml")

# Listing/help should also work before dependencies or GPU drivers are installed.
if [[ ${1:-} == --list || ${1:-} == --help || ${1:-} == -h ]]; then
    exec "${python[@]}" "$project_dir/src/$package/examples/__main__.py" "$@"
fi

# Before anything is installed the launcher names the chosen example, one line each: its name, its mode, the
# extras it needs beyond "examples" and the arguments of the answers to the questions of the menu.
selection=$("${python[@]}" "$project_dir/src/$package/examples/__main__.py" --select "$@")
[[ -n $selection ]] || exit 0
selection_lines=()
while IFS= read -r line; do selection_lines+=("$line"); done <<< "$selection"
(($#)) || set -- "${selection_lines[0]}" "${selection_lines[@]:3}"
extras=(--extra examples)
for extra in ${selection_lines[2]:-}; do extras+=(--extra "$extra"); done
# Torch, the extra "train", is also added for a run that names --train-steps, with which soft_baymax_neural trains.
[[ " $* " != *" --train-steps"[=\ ]* ]] || extras+=(--extra train)
previous=
for argument in "$@"; do
    [[ $argument != -- ]] || break
    if [[ $argument == --metal-physics || $argument == --network=metal || ( $previous == --network && $argument == metal ) ]]; then
        extras+=(--extra metal)
        break
    fi
    previous=$argument
done
exec uv run --project "$project_dir" --locked "${extras[@]}" python -m "$package.examples" "$@"
