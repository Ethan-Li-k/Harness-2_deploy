# Source from bash. Runtime environment for the Robodojo PICO teleop stack (Ubuntu 20.04).
# Uses the dedicated conda env "eva-teleop"; never base, arx5 or ~/.local.
ROBODOJO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARX_REPO_DIR="$(cd -- "$ROBODOJO_DIR/.." && pwd)"
export ROBODOJO_DIR ARX_REPO_DIR
CONDA_ROOT="${CONDA_ROOT:-$HOME/anaconda3}"
export EVA_ENV_PREFIX="${EVA_ENV_PREFIX:-$CONDA_ROOT/envs/eva-teleop}"
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
export XDG_CACHE_HOME="$ROBODOJO_DIR/.cache"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# The fake node runs in the main env. The real hardware launcher never reads this.
export ARX_X5_VENV_DIR="$EVA_ENV_PREFIX"
export PATH="$EVA_ENV_PREFIX/bin:$ROBODOJO_DIR/tools/platform-tools:$PATH"
export ROBODOJO_RUN_DIR="$ROBODOJO_DIR/run"
export ROBODOJO_LOG_DIR="$ROBODOJO_DIR/logs"
