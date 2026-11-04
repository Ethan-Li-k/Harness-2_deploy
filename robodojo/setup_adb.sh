#!/usr/bin/env bash
# Optional: install Google's official platform-tools (adb) into robodojo/tools/platform-tools.
# The r4 bundle shipped Ubuntu 22.04 adb debs (glibc 2.34), which do not run on 20.04.
# Alternative: sudo apt install -y adb
set -euo pipefail
ROBODOJO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VER="${PLATFORM_TOOLS_VERSION:-35.0.2}"
URL="https://dl.google.com/android/repository/platform-tools_r${VER}-linux.zip"
DEST="$ROBODOJO_DIR/tools"
[[ ! -e "$DEST/platform-tools" ]] || { echo "$DEST/platform-tools already exists" >&2; exit 1; }
mkdir -p "$DEST"
ZIP="$DEST/platform-tools_r${VER}-linux.zip"
curl -fL --retry 2 -o "$ZIP" "$URL"
sha256sum "$ZIP"
# r35.0.2 checked on this PC 2026-11-04: needs only GLIBC_2.16, adb 1.0.41 runs on 20.04.
if [[ "$VER" == "35.0.2" ]]; then
  echo "acfdcccb123a8718c46c46c059b2f621140194e5ec1ac9d81715be3d6ab6cd0a  $ZIP" | sha256sum -c -
fi
unzip -q "$ZIP" -d "$DEST"
"$DEST/platform-tools/adb" version
printf 'adb installed at %s/platform-tools/adb (robodojo/env.sh puts it on PATH)\n' "$DEST"
