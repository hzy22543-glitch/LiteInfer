#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-trace}
case "$mode" in trace|index|toy|real) ;; *) echo "模式可选 trace、index、toy、real" >&2; exit 2;; esac
run=${RUN:-$PWD/runs/repro}
mkdir -p "$run"
out=$(mktemp -d "$run/kv.XXXXXX")
echo "本次目录 $out"
exec > >(tee "$out/check.log") 2>&1
flags=(-O2 -std=c++17 -arch="${CUDA_ARCH:-sm_89}")
if [[ "$mode" == trace || "$mode" == real ]]; then
    # 从同一份参考投影重跑 RoPE，避免读到过期输出。
    nvcc "${flags[@]}" labs/rope_practice.cu -o "$out/rope"
    "$out/rope" real "$run/ref" "$out" > "$out/rope.log" || { cat "$out/rope.log"; exit 1; }
fi
nvcc "${flags[@]}" labs/kv_practice.cu -o "$out/kv"
"$out/kv" "$mode" "$run/ref" "$out"
