#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASCEND_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"

echo "[build.sh] Compiling libqwen4_ascendc.so (dav-2201)..."
bisheng -x asc --npu-arch=dav-2201 -shared -fPIC -O2 \
  -I"${ASCEND_HOME}/include" \
  -I"${ASCEND_HOME}/tikcpp/tikcfw" \
  -I"${ASCEND_HOME}/tikcpp/tikcfw/impl" \
  -I"${ASCEND_HOME}/tikcpp/tikcfw/interface" \
  "${DIR}/qwen4_ascendc_kernels.cpp" \
  -o "${DIR}/libqwen4_ascendc.so"
echo "[build.sh] Done."
