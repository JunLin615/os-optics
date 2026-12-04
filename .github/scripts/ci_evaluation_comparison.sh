#!/usr/bin/env bash
set -euo pipefail

fail() {
    printf '### %s\n\n%s\n' "$1" "$2" | tee -a "$GITHUB_STEP_SUMMARY"
    exit 2
}

# The first parent is the exact base included in GitHub's trial-merge commit; EVALUATION_BASE overrides it.
base=$(git rev-parse --verify "${EVALUATION_BASE:-HEAD^1}^{commit}")
candidate=$(git rev-parse HEAD)
printf '## Engine evaluation comparison\n\n- Base: `%s`\n- Trial merge: `%s`\n\n' \
    "$base" "$candidate" >> "$GITHUB_STEP_SUMMARY"

work=$(mktemp -d "$RUNNER_TEMP/evaluation-comparison.XXXXXX")
interpreter=$(command -v python)
base_source="$work/base-source"
mkdir "$base_source"
git archive "$base" | tar -xf - -C "$base_source"
python -m build --wheel --no-isolation --outdir "$work/base-wheel" "$base_source" ||
    fail "Wheel preparation failed" "Could not build the base wheel from $base."

install_wheel() {
    local label=$1 source=$2 environment=$3
    shift 3
    if ! UV_PROJECT_ENVIRONMENT="$environment" uv sync --locked --no-install-project --python "$interpreter" --project "$source" ||
       ! uv pip install --python "$environment/bin/python" --no-deps "$@"; then
        fail "Wheel installation failed" "Could not prepare the $label environment. See the job log."
    fi
}

check_dependencies() {
    local environment=$1 status=0
    uv pip check --python "$environment/bin/python" || status=$?
    if (( status > 1 )); then
        fail "Dependency validation failed" "uv pip check exited $status. See the job log."
    fi
    return "$status"
}

base_wheel=("$work/base-wheel"/os_optics-*.whl)
head_wheel=(dist/os_optics-*.whl)
base_env="$work/base"
head_env="$work/head"
install_wheel "base wheel with the base lock" "$base_source" "$base_env" "${base_wheel[@]}"
check_dependencies "$base_env" ||
    fail "Wheel installation failed" "The base wheel has unsatisfied dependencies under its own lock."
install_wheel "head wheel with the head lock" . "$head_env" "${head_wheel[@]}"
check_dependencies "$head_env" ||
    fail "Wheel installation failed" "The head wheel has unsatisfied dependencies under its own lock."
echo "Both wheels passed dependency checks under their own locks." >> "$GITHUB_STEP_SUMMARY"

shared_lock="head"
install_wheel "base wheel with the head lock" . "$work/base-on-head" "${base_wheel[@]}"
if check_dependencies "$work/base-on-head"; then
    base_env="$work/base-on-head"
else
    # A dependency dropped by head may still be required by base, so try the base lock too.
    install_wheel "head wheel with the base lock" "$base_source" "$work/head-on-base" "${head_wheel[@]}"
    check_dependencies "$work/head-on-base" ||
        fail "Incomparable dependency environments" "Neither checked-in lock satisfies both wheels. Timings were not collected."
    head_env="$work/head-on-base"
    shared_lock="base"
fi
printf '\nShared dependency lock: **%s**.\n\n' "$shared_lock" >> "$GITHUB_STEP_SUMMARY"

result=0
"$head_env/bin/python" benchmarks/bench_evaluation.py --compare "$base_env/bin/python" \
    --markdown "$work/comparison.md" || result=$?
if [[ -f "$work/comparison.md" ]]; then
    cat "$work/comparison.md" >> "$GITHUB_STEP_SUMMARY"
else
    echo "Comparison exited with status $result before writing a report." >> "$GITHUB_STEP_SUMMARY"
fi
exit "$result"
