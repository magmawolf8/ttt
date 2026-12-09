#!/usr/bin/env bash
# One-time cluster setup: GL libraries, the simulator environment, and OpenPI at a pinned commit.
set -euxo pipefail
export PATH="$HOME/.local/bin:$PATH"
WORK="${WORK:-$HOME/sky_workdir}"
OPENPI_DIR="${OPENPI_DIR:-$HOME/openpi}"
OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
# GL libraries for headless rendering. Ubuntu mirrors are occasionally unreachable, so use short
# timeouts, retry, and do not fail here: the render check at the end is what decides.
APT="sudo DEBIAN_FRONTEND=noninteractive apt-get -qq -o Acquire::http::Timeout=20 -o Acquire::Retries=2"
for attempt in 1 2 3; do
  $APT update || true
  if $APT install -y --no-install-recommends libegl1 libgl1 libglvnd0 libgles2 >/dev/null; then break; fi
  echo "apt attempt $attempt failed"; sleep 20
done
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
cd "$WORK"
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements-eval.txt
if [ ! -d "$OPENPI_DIR/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/Physical-Intelligence/openpi.git "$OPENPI_DIR"
fi
cd "$OPENPI_DIR"
git fetch -q origin "$OPENPI_COMMIT" || true
git checkout -q --detach "$OPENPI_COMMIT"
GIT_LFS_SKIP_SMUDGE=1 uv sync -q
uv pip install -q --python "$WORK/.venv/bin/python" -e "$OPENPI_DIR/packages/openpi-client"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
MUJOCO_GL=egl "$WORK/.venv/bin/python" -c "
import mujoco, robosuite, openpi_client
from mujoco.egl import GLContext
GLContext(64, 64).free()
print('simulator environment ready; EGL context created')"
"$OPENPI_DIR/.venv/bin/python" -c "import jax; print('jax devices:', jax.devices())"
