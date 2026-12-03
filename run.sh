#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec "${MUJOCO_PYTHON:-/home/taehyun/venvs/fr5_mujoco/bin/python}" src/pbl_cell/scene.py "$@"
