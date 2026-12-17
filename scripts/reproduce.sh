#!/usr/bin/env bash
# Fresh run only. Input tensors for each stage come from this run.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-full}
case "$mode" in quick|full) ;; *) echo "Usage: bash scripts/reproduce.sh [quick|full]" >&2; exit 2;; esac
export MODEL=${MODEL:-$PWD/models/Qwen2.5-1.5B-Instruct}
export PYTHON=${PYTHON:-python3}
export CUDA_ARCH=${CUDA_ARCH:-sm_89}
[[ -s "$MODEL/model.safetensors" ]] || { echo "Set MODEL to the local Qwen2.5-1.5B-Instruct directory" >&2; exit 1; }
for cmd in nvcc g++ "$PYTHON"; do command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }; done
mkdir -p runs
export RUN=${RUN:-$(mktemp -d "$PWD/runs/exp01.XXXXXX")}
mkdir -p "$RUN"
RUN=$(realpath "$RUN")
echo "RUN=$RUN"
mkdir "$RUN/logs"
"$PYTHON" -B labs/reference.py "$MODEL" "$RUN/ref" --trace-layer0 > "$RUN/logs/reference.json"

stage() {
    local name=$1
    shift
    echo "===== $name ====="
    bash "$@" 2>&1 | tee "$RUN/logs/$name.txt"
    local dir
    dir=$(sed -n '1s/^[^ ]* //p' "$RUN/logs/$name.txt")
    [[ -d "$dir" && "$dir" == "$RUN/"* ]] || { echo "Missing output for $name" >&2; exit 1; }
    ln -s "$(basename "$dir")" "$RUN/$name"
}
if [[ "$mode" == full ]]; then
    stage io labs/check_embedding.sh
    stage rms labs/check_rms.sh
    for p in q k v; do stage "linear_$p" labs/check_linear.sh full "$p"; done
    stage rope labs/check_rope.sh real
    stage kv labs/check_kv.sh real
    export KV_DIR="$RUN/kv" EAGER_DIR="$RUN/eager" REAL_DIR="$RUN/real" RESIDUAL_DIR="$RUN/residual"
    stage real labs/check_attention.sh real
    stage eager labs/check_attention.sh eager
    stage residual labs/check_residual.sh chain
    stage ffn labs/check_ffn.sh chain
    stage layer labs/check_layer.sh compare
fi
stage model labs/check_model.sh all
if [[ "$mode" == full ]]; then stage smoke labs/check_model.sh smoke; fi
echo "PASS $mode  RUN=$RUN"
