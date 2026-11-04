#!/usr/bin/env bash
# One-time setup of the real-hardware node env "eva-x5" (Python 3.12, required by the
# ARX SDK .so). Packaging only: never instantiates an arm, never touches CAN.
# The SDK itself is not copied: run_hardware.sh puts ARX_SDK_DIR (default: the
# Robodojo-validated ref/repo/ARX5_beta V2.1.3) on PYTHONPATH.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
INDEX="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
HW_ENV_PREFIX="${HW_ENV_PREFIX:-$CONDA_ROOT/envs/eva-x5}"
ARX_SDK_DIR="${ARX_SDK_DIR:-$HOME/Robodojo/ref/repo/ARX5_beta}"

if [[ ! -x "$HW_ENV_PREFIX/bin/python" ]]; then
  conda create -y -p "$HW_ENV_PREFIX" python=3.12
  conda env config vars set -p "$HW_ENV_PREFIX" PYTHONNOUSERSITE=1
fi
PY="$HW_ENV_PREFIX/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
# Exact r4 hardware env (same jaxls/pyroki URL issue as the main env, hence --no-deps) ...
"$PY" -m pip install --no-deps -i "$INDEX" -r "$ROBODOJO_DIR/requirements-hw.lock"
# ... plus the Robodojo-validated SDK and camera stack, resolved normally. numpy is 2.x
# as in the lab arx5 env: pyorbbecsdk2 2.1.2 requires numpy>=2.1 on Python 3.12.
"$PY" -m pip install -i "$INDEX" "numpy==2.4.6" "pin==4.1.0" "pyorbbecsdk2==2.1.2" "opencv-python==4.10.0.84"
"$PY" -m pip install --no-deps "$ARX_REPO_DIR/examples/hardware/arx_x5"
# The only accepted conflict: openpi-client 0.1.2 declares numpy<2, but the
# msgpack_numpy module the transport uses is numpy-2 safe (tobytes/dtype.str/frombuffer;
# wire format checked against the numpy-1.26 eva-teleop env). Anything else fails.
check="$("$PY" -m pip check 2>&1 || true)"
others="$(grep -v -e '^No broken requirements found' \
  -e '^openpi-client 0\.1\.2 has requirement numpy<2\.0\.0,>=1\.22\.4, but you have numpy 2\.4\.6\.$' <<<"$check" || true)"
if [[ -n "$others" ]]; then
  printf 'pip check failed:\n%s\n' "$others" >&2
  exit 1
fi
printf 'pip check: %s\n' "$(head -1 <<<"$check")"

# Import-only checks (no SingleArm instance, no CAN access).
PYTHONPATH="$ARX_SDK_DIR:$ARX_REPO_DIR:$ARX_REPO_DIR/src" "$PY" -c '
import bimanual, pinocchio, pyrealsense2, pyorbbecsdk, cv2
from bimanual import SingleArm
assert bimanual.__version__ == "1.0.0", bimanual.__version__
from examples.hardware.arx_x5 import robot, camera
assert robot.DEFAULT_ARX_X5_TYPE == 0
print("SDK import OK (no arm instantiated); pinocchio", pinocchio.__version__, "cv2", cv2.__version__)
'
printf '\nHardware env ready: %s\n' "$HW_ENV_PREFIX"
