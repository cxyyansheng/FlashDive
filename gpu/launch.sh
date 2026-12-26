#!/usr/bin/env bash
# Explicit size selector. Use the same serving and safety path on all checkpoints.
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
unset SKY_EARLY8 SKY_EARLY32 SKY_EARLY_STYLE SKY_MULTI_TRIAL
case "${1:-4}" in
    32-fast)
        size=32
        lab="$ROOT/generated"
        if ! (cd "$lab" && sha256sum -c --quiet - <<'CHECKSUMS'
f2de9268e7a34fa8394a6ecb5cf3137da84ea83bf99de493df0ac2fb33a2a56c  pointer32/cut53.safetensors
c295542253fb4c1092cd208e3c02a699c66c9bd5e3a7918c9982324996f86460  pointer32/heads.json
7e36e7816b9c62697f5444fa62241829212a9fd248120c48adf4c386ba0a97a1  new32/head128.safetensors
3ccbb2569a8382789be37e816b3138d26b76d9a34f7ca813959e77bcbddbe714  new32/trees.json
CHECKSUMS
        ); then
            echo "32B trial heads unavailable. Use bash gpu/launch.sh 32" >&2
            exit 2
        fi
        export SKY_EARLY32=1 SKY_POINTER_TRIAL=pointer32 SKY_CUT_LAYER=53 SKY_TRIAL_EDGE=672
        export SKY_LIVE_PRECISION=bf16 SKY_BRANCH_SIZE=24 SKY_POINT_STYLE=default SKY_EARLY_STYLE=stock
        export SKY_HISTORY_EDGE=512 SKY_FIT_HISTORY=1 SKY_EARLY_HISTORY=1
        export SKY_PROPOSAL="$lab/new32/head128.safetensors" SKY_BRANCH_PLAN="$lab/new32/trees.json"
        cd "$ROOT/.."
        ;;
    8-last)
        size=8
        export SKY_POINT_STYLE=json SKY_LIVE_PRECISION=bf16
        export SKY_RETRY_PLAIN=1 SKY_LAST_RETRY=1
        export SKY_REVIEW_RECEIPTS=1 SKY_FIT_HISTORY=1 SKY_EARLY_HISTORY=1
        ;;
    8-fast|8-three)
        if [ "$1" = 8-three ]; then export SKY_MULTI_TRIAL=1; fi
        size=8
        lab="$ROOT/generated"
        if ! (cd "$lab" && sha256sum -c --quiet - <<'CHECKSUMS'
a4dd87a485432433a875681b86d47bfd524eeeff6202b566eb263ac0ac77349a  pointer8/cut25.safetensors
978ad5ed0a465606bcfd4a74e53222b8f12d5d8dae20a0da78e52d8038acc102  pointer8/heads.json
1f4d5044c710758ebe032ce45c9e2edb032587d6fb5e22ea4210f76098004a1f  new8/head128.safetensors
8d1f6ceccde399932a4ddf6b591a612701c46ccdd1c67d47f1d711227f27db6c  new8/trees.json
CHECKSUMS
        ); then
            echo "8B trial heads unavailable. Use bash gpu/launch.sh 8" >&2
            exit 2
        fi
        export SKY_EARLY8=1 SKY_POINTER_TRIAL=pointer8 SKY_CUT_LAYER=25 SKY_TRIAL_EDGE=672
        export SKY_LIVE_PRECISION=bf16 SKY_BRANCH_SIZE=24 SKY_POINT_STYLE=json
        export SKY_HISTORY_EDGE=512 SKY_FIT_HISTORY=1 SKY_EARLY_HISTORY=1
        export SKY_PROPOSAL="$lab/new8/head128.safetensors" SKY_BRANCH_PLAN="$lab/new8/trees.json"
        cd "$ROOT/.."
        ;;
    4|8|32) size="${1:-4}" ;;
    *) printf '%s\n' "Usage: bash launch.sh [4|8|32|8-fast|8-three|8-last|32-fast] [--stream] [--voice] [start.sh options]" >&2; exit 2 ;;
esac
if (($#)); then shift; fi
while [ "${1:-}" = "--stream" ] || [ "${1:-}" = "--voice" ]; do
    if [ "$1" = "--voice" ]; then
        export SKY_VOICE=1
    fi
    export SKY_FOLLOW=1 SKY_SHARED_REQUEST=1
    shift
done
export SKY_MODEL="${SKY_MODEL:-$ROOT/../models/GUI-Owl-1.5-${size}B-Instruct}"
if [ ! -f "$SKY_MODEL/config.json" ]; then
    printf 'Checkpoint missing: %s\n' "$SKY_MODEL" >&2
    exit 1
fi
if [ "$size" = 8 ]; then
    export SKY_POINT_STYLE="${SKY_POINT_STYLE:-json}"
fi
if [ "$size" != 4 ]; then
    export SKY_LIVE_PRECISION="${SKY_LIVE_PRECISION:-bf16}"
    for candidate in "$ROOT/generated/${size}B" "$ROOT/generated/new${size}"; do
        if [ -s "$candidate/head128.safetensors" ] && [ -s "$candidate/trees.json" ]; then
            export SKY_PROPOSAL="${SKY_PROPOSAL-$candidate/head128.safetensors}"
            break
        fi
    done
    # Explicitly empty disables 4B autoselection. Without a trained head, always verify greedily.
    export SKY_PROPOSAL="${SKY_PROPOSAL-}"
fi
"${SKY_CLIENT:-python3}" -I -B "$ROOT/checkpoint.py" "$size" "$SKY_MODEL"
exec bash "$ROOT/start.sh" "$@"
