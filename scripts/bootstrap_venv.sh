#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    scholar_python=/home/wzh/miniforge3/envs/all-in-rag/bin/python
    if [[ ! -x "$scholar_python" ]]; then
        scholar_python=$(command -v python3)
    fi
    "$scholar_python" -m venv --system-site-packages .venv
fi
if ! .venv/bin/python -c 'import pytest' >/dev/null 2>&1; then
    .venv/bin/pip install pytest
fi
.venv/bin/pip install --no-build-isolation --no-deps -e .
