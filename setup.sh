#!/usr/bin/env bash
set -Eeuo pipefail
trap 'status=$?; printf "\nISSUE HAI — setup failed (exit %s). See the error above.\n" "$status" >&2; exit "$status"' ERR
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-gpu}"
case "$mode" in gpu|cpu) ;; *) printf 'Usage: bash setup.sh gpu|cpu\n' >&2; exit 2;; esac
python_bin="${V9_PYTHON:-python3}"
"$python_bin" - <<'PY'
import platform,sys
if sys.platform!='linux' or platform.machine() not in ('x86_64','AMD64'):
    raise SystemExit('ISSUE: this tested package targets Linux x86_64.')
if not (3,10)<=sys.version_info[:2]<=(3,12):
    raise SystemExit('ISSUE: use Python 3.10, 3.11 or 3.12 via V9_PYTHON=/path/to/python.')
PY
if [[ "$mode" == gpu ]]; then
    command -v nvidia-smi >/dev/null
    nvidia-smi
fi
if [[ -d .venv_v9 && ! -f .venv_v9/V9_SETUP_MODE ]]; then
    printf 'ISSUE: existing .venv_v9 has no package identity. Choose a fresh extracted directory.\n' >&2
    exit 1
fi
if [[ -f .venv_v9/V9_SETUP_MODE && "$(cat .venv_v9/V9_SETUP_MODE)" != "$mode" ]]; then
    printf 'ISSUE: CPU/GPU mode changed; use a fresh extracted package directory.\n' >&2
    exit 1
fi
if [[ ! -d .venv_v9 ]]; then
    "$python_bin" -m venv .venv_v9
    printf '%s\n' "$mode" > .venv_v9/V9_SETUP_MODE
fi
.venv_v9/bin/python -m pip install --upgrade pip
.venv_v9/bin/python -m pip install -r "requirements-${mode}.txt"
.venv_v9/bin/python -m pip check
.venv_v9/bin/python - "$mode" <<'PY'
import sys
import run_v9 as r
r.check_bundle()
print('Validated device:',r.configure_device(sys.argv[1]=='gpu'))
print('Core versions:',r.versions())
PY
.venv_v9/bin/python -m pip freeze > .venv_v9/installed_packages.txt
printf '\nSETUP SUCCESSFUL. Next: bash run_server.sh\n'
