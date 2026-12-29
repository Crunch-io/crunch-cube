#!/usr/bin/env bash
# Prepares a new git worktree: its own virtual environment and the tools CI uses.
# Run from the worktree root: bash .crunch/setup-worktree.sh
# Set PYTHON to choose the interpreter.
set -euo pipefail

if [ -z "${PYTHON:-}" ] && command -v pyenv >/dev/null; then
    version="$(pyenv versions --bare | grep '^3\.10\.' | tail -1 || true)"
    if [ -n "$version" ]; then
        PYTHON="$(PYENV_VERSION="$version" pyenv which python)"
    fi
fi
PYTHON="${PYTHON:-python3}"

"$PYTHON" -m venv .venv
.venv/bin/pip install --quiet -e '.[testing]' black flake8==5.0.4 mypy==1.11 \
    check-manifest types-tabulate data-science-types uv

.venv/bin/python -c 'import sys, cr.cube; print("ready: Python", sys.version.split()[0], "cr.cube", cr.cube.__version__)'
