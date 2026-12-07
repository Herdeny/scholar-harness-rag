#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    # 使用独立解释器，不依赖或修改其他项目的共享 conda 环境。
    scholar_python=${SCHOLAR_PYTHON:-$(command -v python3)}
    "$scholar_python" -m venv --system-site-packages .venv
fi
if ! .venv/bin/python -c 'import pytest' >/dev/null 2>&1; then
    .venv/bin/pip install pytest
fi
.venv/bin/pip install --no-build-isolation --no-deps -e .
