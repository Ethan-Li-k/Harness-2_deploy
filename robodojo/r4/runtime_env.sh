# Source from bash. All new caches and outputs stay within this project.
export ARX_TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$ARX_TASK_DIR/cache/uv"
export UV_PYTHON_INSTALL_DIR="$ARX_TASK_DIR/runtime/python"
export XDG_CACHE_HOME="$ARX_TASK_DIR/cache"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# This override is only for the fake node, never the real hardware launcher.
export ARX_X5_VENV_DIR="$ARX_TASK_DIR/EVA-CLIENT/.venv"
cd "$ARX_TASK_DIR/EVA-CLIENT"
source .venv/bin/activate
