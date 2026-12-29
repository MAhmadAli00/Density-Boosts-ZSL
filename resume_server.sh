#!/usr/bin/env bash
set -Eeuo pipefail
trap 'status=$?; printf "\nISSUE HAI — RESUME DID NOT COMPLETE SUCCESSFULLY (exit %s).\n" "$status" >&2; exit "$status"' ERR
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $# -lt 1 ]]; then printf 'ISSUE: usage: bash resume_server.sh RESULT_FOLDER [CSV_PATH]\n' >&2; exit 2; fi
out="$1"
csv="${2:-/path/to/your/feature_vectors_syscallsbinders_frequency_5_Cat.csv}"
extra=()
if [[ "${V9_ALLOW_CPU:-0}" == 1 ]]; then extra+=(--allow-cpu); fi
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_DETERMINISTIC_OPS=1
export TF_ENABLE_ONEDNN_OPTS=0
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
.venv_v9/bin/python -u run_v9.py --csv "$csv" --out "$out" --resume "${extra[@]}"
