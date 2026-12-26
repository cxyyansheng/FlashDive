#!/usr/bin/env bash
# Keep all network-facing control on localhost. Do not activate system Python globally.
set -eu
if [[ $# -eq 0 ]]; then
    set -- --workspace --review-ready
fi
cd "$(dirname "$0")"
ROOT="$(pwd)"
export PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
if [ -f "$ROOT/generated/head128.safetensors" ]; then
    export SKY_PROPOSAL="${SKY_PROPOSAL-$ROOT/generated/head128.safetensors}"
fi
if [ -n "${SKY_PROPOSAL:-}" ]; then
    PLAN="$(dirname "$SKY_PROPOSAL")/trees.json"
    if [ -f "$PLAN" ]; then
        export SKY_BRANCH_PLAN="${SKY_BRANCH_PLAN-$PLAN}"
    fi
else
    unset SKY_BRANCH_PLAN
fi
export SKY_BRANCH_SIZE="${SKY_BRANCH_SIZE:-24}" SKY_BRANCH_ATTENTION="${SKY_BRANCH_ATTENTION:-bmm}"
export SKY_EXACT_SCREEN="${SKY_EXACT_SCREEN:-1}"
export SKY_SHARED_REQUEST="${SKY_SHARED_REQUEST:-1}"
export SKY_EARLY_SEND="${SKY_EARLY_SEND:-1}"
export SKY_PRIME_SCREEN="${SKY_PRIME_SCREEN:-1}"
export SKY_ALIGN_PROJECTIONS="${SKY_ALIGN_PROJECTIONS:-1}"
export SKY_LINK_LINES="${SKY_LINK_LINES:-1}"
export SKY_PRESENT_CHECK="${SKY_PRESENT_CHECK:-1}"
export SKY_HOVER_GUARD="${SKY_HOVER_GUARD:-1}"
export SKY_EARLY_REFUSAL="${SKY_EARLY_REFUSAL:-1}"
export SKY_STATIC_ASSETS="${SKY_STATIC_ASSETS:-1}"
export SKY_PHOTO_ZOOM="${SKY_PHOTO_ZOOM:-1}"
if [[ "${1:-}" == "--check" ]]; then
    shift
    exec "${SKY_CLIENT:-python3}" -u "$ROOT/diagnostics.py" "$@"
fi
for opt in "$@"; do
    if [[ "$opt" == "--workspace" || "$opt" == "--verify-device" || "$opt" == "--practice" || "$opt" == "--app" || "$opt" == "--app="* ]]; then
        exec dbus-run-session -- "${SKY_CLIENT:-python3}" -u "$ROOT/start.py" "$@"
    fi
done
exec "${SKY_CLIENT:-python3}" -u "$ROOT/start.py" "$@"
