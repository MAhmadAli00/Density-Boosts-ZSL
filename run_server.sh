#!/usr/bin/env bash
# First launch: fresh directory only. Resume is a separate explicit command.
set -Eeuo pipefail
trap 'status=$?; printf "\nISSUE HAI — RUN DID NOT COMPLETE SUCCESSFULLY (exit %s).\n" "$status" >&2; exit "$status"' ERR
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="$PWD/.venv_v9/bin/python"
if [[ ! -x "$py" ]]; then printf 'ISSUE HAI: run bash setup.sh gpu first.\n' >&2; exit 1; fi
csv="${1:-/path/to/your/feature_vectors_syscallsbinders_frequency_5_Cat.csv}"
out="${2:-$PWD/runs/V9_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
extra=()
if [[ "${V9_ALLOW_CPU:-0}" == 1 ]]; then extra+=(--allow-cpu); fi
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_DETERMINISTIC_OPS=1
export TF_ENABLE_ONEDNN_OPTS=0
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
printf 'Dataset: %s\nResults: %s\n' "$csv" "$out"
printf 'If interrupted, resume using: bash resume_server.sh %q %q\n' "$out" "$csv"
printf 'Five seeds, six 2/2 splits, 150 neural fits, 450 primary evaluations.\n'
"$py" -u run_v9.py --csv "$csv" --out "$out" "${extra[@]}"
