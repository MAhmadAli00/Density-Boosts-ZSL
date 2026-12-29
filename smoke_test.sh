#!/usr/bin/env bash
set -Eeuo pipefail
trap 'status=$?; printf "\nISSUE HAI — smoke test failed (exit %s).\n" "$status" >&2; exit "$status"' ERR
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
out="$PWD/engineering_tests/smoke_$(date -u +%Y%m%dT%H%M%SZ)_$$"
.venv_v9/bin/python -u run_v9.py --smoke --out "$out"
printf '\nThis was synthetic engineering validation, not a dataset experiment.\n'
