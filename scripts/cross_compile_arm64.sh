#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_JSON="${ROOT_DIR}/evidence/latest/arm64_check.json"
mkdir -p "${ROOT_DIR}/evidence/latest"

if ! command -v aarch64-linux-gnu-g++ >/dev/null 2>&1; then
  echo "[arm64] aarch64-linux-gnu-g++ not found in WSL2; recording explicit boundary."
  cat > "${OUT_JSON}" <<'EOF'
{
  "status": "skipped_missing_aarch64_toolchain_in_wsl2",
  "compiler": "aarch64-linux-gnu-g++ (not installed in local WSL2)",
  "toolchain_file": "cmake/toolchains/aarch64-linux-gnu.cmake",
  "ci_verified": "Configured in .github/workflows/ci.yml (arm64-cross-compile job on ubuntu-22.04)",
  "reproduce_cmd": "sudo apt-get install g++-aarch64-linux-gnu && cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake -DEDGE_VISION_ENABLE_ONNXRUNTIME=OFF -DEDGE_VISION_ENABLE_FFMPEG=OFF && cmake --build build-arm64"
}
EOF
  exit 0
fi

BUILD_DIR="${ROOT_DIR}/build-arm64"
rm -rf "${BUILD_DIR}"
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_TOOLCHAIN_FILE="${ROOT_DIR}/cmake/toolchains/aarch64-linux-gnu.cmake" \
  -DEDGE_VISION_ENABLE_ONNXRUNTIME=OFF \
  -DEDGE_VISION_ENABLE_FFMPEG=OFF \
  -DEDGE_VISION_WERROR=OFF

cmake --build "${BUILD_DIR}" -j"$(nproc)"
FILE_OUT="$(file "${BUILD_DIR}/edge_vision_cli")"
echo "[arm64] Built: ${FILE_OUT}"

"${ROOT_DIR}/.venv/bin/python" - "${OUT_JSON}" "${FILE_OUT}" <<'PYEOF'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "status": "passed",
    "compiler": "aarch64-linux-gnu-g++",
    "toolchain_file": "cmake/toolchains/aarch64-linux-gnu.cmake",
    "binary_file": sys.argv[2],
}, indent=2) + "\n", encoding="utf-8")
PYEOF
