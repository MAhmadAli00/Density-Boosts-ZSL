#!/usr/bin/env bash
set -Eeuo pipefail
trap 'status=$?; printf "\nISSUE HAI — verification failed (exit %s).\n" "$status" >&2; exit "$status"' ERR
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $# != 1 ]]; then printf 'ISSUE: usage: bash verify_results.sh RESULT_FOLDER\n' >&2; exit 2; fi
.venv_v9/bin/python -u run_v9.py --out "$1" --verify-only
