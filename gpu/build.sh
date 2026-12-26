#!/usr/bin/env bash
# Compile native helpers in a private directory. Leave existing libraries in place on a build failure.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
tmpdir="$(mktemp -d ./.compile.XXXXXXXX)"
cleanup() {
    for name in receipt.so bgr_jpeg.so patch_match.so; do
        if [[ -f "$tmpdir/$name" ]]; then unlink "$tmpdir/$name"; fi
    done
    rmdir "$tmpdir"
}
trap cleanup EXIT
cc -std=c11 -O2 -fPIC -shared -o "$tmpdir/receipt.so" receipt.c
cc -O3 -fPIC -shared -o "$tmpdir/bgr_jpeg.so" bgr_jpeg.c -l:libX11.so.6 -ljpeg
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared -o "$tmpdir/patch_match.so" patch_match.c
for name in receipt.so bgr_jpeg.so patch_match.so; do
    mv -f -- "$tmpdir/$name" "./$name"
done
printf '%s\n' '已编译原生回执、快速采屏和局部位移模块。'
