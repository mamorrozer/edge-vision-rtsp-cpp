#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP_DIR="${ROOT_DIR}/third_party"
DL_DIR="${TP_DIR}/.downloads"
mkdir -p "${TP_DIR}" "${DL_DIR}" "${ROOT_DIR}/models" "${ROOT_DIR}/assets/samples" "${ROOT_DIR}/evidence/latest"

echo "[bootstrap] Project root: ${ROOT_DIR}"

# 1. ONNX Runtime C++ SDK v1.19.2 (Linux x64)
ORT_VER="1.19.2"
ORT_TGZ="${DL_DIR}/onnxruntime-linux-x64-${ORT_VER}.tgz"
ORT_DIR="${TP_DIR}/onnxruntime"
if [[ ! -f "${ORT_DIR}/include/onnxruntime_cxx_api.h" ]]; then
  echo "[bootstrap] Fetching ONNX Runtime ${ORT_VER}..."
  curl -fL --retry 3 -o "${ORT_TGZ}" \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz"
  rm -rf "${ORT_DIR}"
  mkdir -p "${ORT_DIR}"
  tar -xzf "${ORT_TGZ}" -C "${ORT_DIR}" --strip-components=1
else
  echo "[bootstrap] ONNX Runtime already present."
fi

# 2. FFmpeg GPL-shared Linux64 (provides libav* headers/libs + ffmpeg/ffprobe)
FFMPEG_TXZ="${DL_DIR}/ffmpeg-master-latest-linux64-gpl-shared.tar.xz"
FFMPEG_DIR="${TP_DIR}/ffmpeg"
if [[ ! -f "${FFMPEG_DIR}/include/libavformat/avformat.h" ]] || [[ ! -x "${FFMPEG_DIR}/bin/ffmpeg" ]]; then
  echo "[bootstrap] Fetching FFmpeg Linux64 GPL-shared..."
  curl -fL --retry 3 -o "${FFMPEG_TXZ}" \
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl-shared.tar.xz"
  rm -rf "${FFMPEG_DIR}"
  mkdir -p "${FFMPEG_DIR}"
  tar -xJf "${FFMPEG_TXZ}" -C "${FFMPEG_DIR}" --strip-components=1
else
  echo "[bootstrap] FFmpeg already present."
fi

# 3. MediaMTX v1.9.3 (local RTSP server)
MTX_VER="1.9.3"
MTX_TGZ="${DL_DIR}/mediamtx_v${MTX_VER}_linux_amd64.tar.gz"
MTX_DIR="${TP_DIR}/mediamtx"
if [[ ! -x "${MTX_DIR}/mediamtx" ]]; then
  echo "[bootstrap] Fetching MediaMTX v${MTX_VER}..."
  curl -fL --retry 3 -o "${MTX_TGZ}" \
    "https://github.com/bluenviron/mediamtx/releases/download/v${MTX_VER}/mediamtx_v${MTX_VER}_linux_amd64.tar.gz"
  rm -rf "${MTX_DIR}"
  mkdir -p "${MTX_DIR}"
  tar -xzf "${MTX_TGZ}" -C "${MTX_DIR}"
else
  echo "[bootstrap] MediaMTX already present."
fi

# 4. stb_image.h and stb_image_write.h
STB_DIR="${TP_DIR}/stb"
mkdir -p "${STB_DIR}"
if [[ ! -f "${STB_DIR}/stb_image.h" ]]; then
  echo "[bootstrap] Fetching stb_image.h..."
  curl -fL --retry 3 -o "${STB_DIR}/stb_image.h" \
    "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h"
fi
if [[ ! -f "${STB_DIR}/stb_image_write.h" ]]; then
  echo "[bootstrap] Fetching stb_image_write.h..."
  curl -fL --retry 3 -o "${STB_DIR}/stb_image_write.h" \
    "https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h"
fi

# 5. Local Python 3.10 venv (strictly inside project root)
VENV_DIR="${ROOT_DIR}/.venv"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[bootstrap] Creating local Python venv..."
  python3 -m venv --copies "${VENV_DIR}"
fi
if ! "${VENV_DIR}/bin/python" -c "import onnx, onnxruntime, numpy, PIL; from onnxruntime.quantization import quantize_static" >/dev/null 2>&1; then
  echo "[bootstrap] Installing Python packages (onnx, onnxruntime, numpy, pillow)..."
  "${VENV_DIR}/bin/pip" install --upgrade pip wheel
  "${VENV_DIR}/bin/pip" install onnx==1.16.2 onnxruntime==1.19.2 numpy==1.26.4 pillow==10.4.0
else
  echo "[bootstrap] Python venv packages already ready."
fi

# 6. Copy read-only model and 20 sample images if present
SRC_MODEL="/mnt/d/AI/k230/steel_ball_yolo11n_combined_v2_320.onnx"
DST_MODEL="${ROOT_DIR}/models/steel_ball_yolo11n_combined_v2_320.onnx"
if [[ -f "${SRC_MODEL}" ]] && [[ ! -f "${DST_MODEL}" ]]; then
  echo "[bootstrap] Copying read-only ONNX model into models/..."
  cp -f "${SRC_MODEL}" "${DST_MODEL}"
fi

SRC_IMGS="/mnt/d/AI/steel_ball_test_web"
if [[ -d "${SRC_IMGS}" ]]; then
  for i in $(seq -w 1 20); do
    fname="00${i}.jpg"
    if [[ -f "${SRC_IMGS}/${fname}" ]] && [[ ! -f "${ROOT_DIR}/assets/samples/${fname}" ]]; then
      cp -f "${SRC_IMGS}/${fname}" "${ROOT_DIR}/assets/samples/${fname}"
    fi
  done
fi

if [[ -f "${DST_MODEL}" ]]; then
  "${VENV_DIR}/bin/python" -c '
import hashlib, json, os
model_path = os.path.join("'"${ROOT_DIR}"'", "models", "steel_ball_yolo11n_combined_v2_320.onnx")
manifest_path = os.path.join("'"${ROOT_DIR}"'", "models", "MODEL_MANIFEST.json")
with open(model_path, "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()
manifest = {
    "models": [
        {
            "name": "steel_ball_yolo11n_combined_v2_320",
            "precision": "fp32",
            "file": "models/steel_ball_yolo11n_combined_v2_320.onnx",
            "size_bytes": os.path.getsize(model_path),
            "sha256": sha,
            "input_shape": [1, 3, 320, 320],
            "output_shape": [1, 5, 2100],
            "classes": ["steel_ball"],
            "source": "/mnt/d/AI/k230/steel_ball_yolo11n_combined_v2_320.onnx (read-only copy)"
        }
    ]
}
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
print("[bootstrap] Wrote MODEL_MANIFEST.json")
'
fi

echo "[bootstrap] Done."
