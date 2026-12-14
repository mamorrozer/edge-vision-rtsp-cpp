#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLI="${ROOT_DIR}/build/edge_vision_cli"
FFMPEG="${ROOT_DIR}/third_party/ffmpeg/bin/ffmpeg"
FFPROBE="${ROOT_DIR}/third_party/ffmpeg/bin/ffprobe"
MEDIAMTX="${ROOT_DIR}/third_party/mediamtx/mediamtx"
FP32_MODEL="${ROOT_DIR}/models/steel_ball_yolo11n_combined_v2_320.onnx"
INT8_MODEL="${ROOT_DIR}/models/steel_ball_yolo11n_combined_v2_320_int8.onnx"
PY="${ROOT_DIR}/.venv/bin/python"

TMP_DIR="${ROOT_DIR}/evidence/tmp/rtsp_e2e"
mkdir -p "${TMP_DIR}" "${ROOT_DIR}/evidence/latest"

export LD_LIBRARY_PATH="${ROOT_DIR}/third_party/ffmpeg/lib:${ROOT_DIR}/third_party/onnxruntime/lib:${LD_LIBRARY_PATH:-}"

MTX_PID=""
PUB_PID=""
CLI_PID=""

cleanup() {
  for p in "${CLI_PID:-}" "${PUB_PID:-}" "${MTX_PID:-}"; do
    if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
      kill -TERM "$p" 2>/dev/null || true
      wait "$p" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

# 1. Build deterministic 640x480 @ 15fps H.264 MP4 from 60 real steel_ball_test_web images
SRC_IMG_DIR="/mnt/d/AI/steel_ball_test_web"
if [[ ! -d "${SRC_IMG_DIR}" ]]; then
  SRC_IMG_DIR="${ROOT_DIR}/assets/samples"
fi
SEQ_DIR="${TMP_DIR}/seq_frames"
rm -rf "${SEQ_DIR}"
mkdir -p "${SEQ_DIR}"
"${PY}" - "${SRC_IMG_DIR}" "${SEQ_DIR}" <<'PYEOF'
import glob, sys
from pathlib import Path
from PIL import Image, ImageOps

src_dir = Path(sys.argv[1])
seq_dir = Path(sys.argv[2])
imgs = sorted(glob.glob(str(src_dir / "*.jpg")))[:60]
for idx, p in enumerate(imgs):
    im = Image.open(p).convert("RGB")
    padded = ImageOps.pad(im, (640, 480), method=Image.BILINEAR, color=(114, 114, 114))
    padded.save(seq_dir / f"seq_{idx:04d}.jpg", quality=92)
print(f"[rtsp_e2e] Normalized {len(imgs)} real images to 640x480")
PYEOF

INPUT_MP4="${TMP_DIR}/steel_ball_loop.mp4"
echo "[rtsp_e2e] Generating deterministic H.264 video..."
"${FFMPEG}" -y -loglevel error -framerate 15 -i "${SEQ_DIR}/seq_%04d.jpg" \
  -c:v libx264 -preset veryfast -g 15 -pix_fmt yuv420p "${INPUT_MP4}"

# 2. Start MediaMTX on 127.0.0.1:18554
MTX_CFG="${TMP_DIR}/mediamtx.yml"
cat > "${MTX_CFG}" <<'EOF'
logLevel: warn
rtsp: yes
rtspAddress: 127.0.0.1:18554
rtmp: no
hls: no
webrtc: no
srt: no
paths:
  all:
EOF

"${MEDIAMTX}" "${MTX_CFG}" > "${TMP_DIR}/mediamtx.log" 2>&1 &
MTX_PID=$!

# Wait for RTSP port 18554
"${PY}" -c '
import socket, time, sys
for _ in range(50):
    try:
        with socket.create_connection(("127.0.0.1", 18554), timeout=0.2):
            sys.exit(0)
    except OSError:
        time.sleep(0.1)
sys.exit(1)
'

start_publisher() {
  "${FFMPEG}" -re -stream_loop -1 -i "${INPUT_MP4}" -c:v copy -f rtsp -rtsp_transport tcp \
    "rtsp://127.0.0.1:18554/input" > "${TMP_DIR}/pub.log" 2>&1 &
  PUB_PID=$!
  sleep 1.2
}

stop_publisher() {
  if [[ -n "${PUB_PID:-}" ]] && kill -0 "${PUB_PID}" 2>/dev/null; then
    kill -KILL "${PUB_PID}" 2>/dev/null || true
    wait "${PUB_PID}" 2>/dev/null || true
  fi
  PUB_PID=""
}

# Scenario A: Full Loopback (FP32 and INT8) + ffprobe + snapshot
run_loopback_case() {
  local tag="$1"
  local model="$2"
  local out_json="${TMP_DIR}/rtsp_${tag}.json"
  local out_stream="rtsp://127.0.0.1:18554/annotated_${tag}"

  echo "[rtsp_e2e] Scenario A (${tag}): starting loopback RTSP pull -> infer -> overlay -> push..."
  start_publisher
  "${CLI}" --mode rtsp --model "${model}" \
    --rtsp-in "rtsp://127.0.0.1:18554/input" \
    --rtsp-out "${out_stream}" \
    --threads 4 --duration-sec 8 \
    --out-json "${out_json}" > "${TMP_DIR}/cli_${tag}.log" 2>&1 &
  CLI_PID=$!

  local probe_json="${TMP_DIR}/ffprobe_${tag}.json"
  local probed=0
  for _ in $(seq 1 16); do
    if "${FFPROBE}" -v error -rtsp_transport tcp -show_streams -show_format -of json "${out_stream}" > "${probe_json}" 2>/dev/null; then
      if grep -q '"codec_name": "h264"' "${probe_json}"; then
        probed=1
        break
      fi
    fi
    sleep 0.5
  done
  if [[ "${probed}" -ne 1 ]]; then
    echo "[rtsp_e2e] ERROR: ffprobe failed on ${out_stream}" >&2
    cat "${TMP_DIR}/cli_${tag}.log" >&2 || true
    return 1
  fi

  if [[ "${tag}" == "int8" ]]; then
    "${FFMPEG}" -y -loglevel error -rtsp_transport tcp -i "${out_stream}" \
      -frames:v 1 "${ROOT_DIR}/evidence/latest/annotated_rtsp_sample.png"
  fi

  wait "${CLI_PID}" || true
  CLI_PID=""
  stop_publisher
}

run_loopback_case "fp32" "${FP32_MODEL}"
run_loopback_case "int8" "${INT8_MODEL}"

# Scenario B: Live Disconnect & Reconnect
echo "[rtsp_e2e] Scenario B: live disconnect & reconnect..."
start_publisher
"${CLI}" --mode rtsp --model "${INT8_MODEL}" \
  --rtsp-in "rtsp://127.0.0.1:18554/input" \
  --rtsp-out "rtsp://127.0.0.1:18554/annotated_reconn" \
  --threads 2 --duration-sec 8 --max-failures 6 \
  --initial-backoff-ms 100 --max-backoff-ms 500 \
  --read-timeout-ms 1000 --connect-timeout-ms 1000 \
  --out-json "${TMP_DIR}/rtsp_reconnect.json" > "${TMP_DIR}/cli_reconn.log" 2>&1 &
CLI_PID=$!
sleep 2.0
stop_publisher
sleep 1.0
start_publisher
wait "${CLI_PID}" || true
CLI_PID=""
stop_publisher

# Scenario C: Permanent Outage & Alert
echo "[rtsp_e2e] Scenario C: permanent outage & alert..."
start_publisher
"${CLI}" --mode rtsp --model "${INT8_MODEL}" \
  --rtsp-in "rtsp://127.0.0.1:18554/input" \
  --threads 2 --duration-sec 15 --max-failures 3 \
  --initial-backoff-ms 100 --max-backoff-ms 300 \
  --read-timeout-ms 700 --connect-timeout-ms 700 \
  --out-json "${TMP_DIR}/rtsp_permfail.json" > "${TMP_DIR}/cli_permfail.log" 2>&1 &
CLI_PID=$!
sleep 1.5
stop_publisher
wait "${CLI_PID}" || true
CLI_PID=""

# Scenario D: Worst-case live SIGTERM stop latency
echo "[rtsp_e2e] Scenario D: live SIGTERM graceful stop latency..."
start_publisher
"${CLI}" --mode rtsp --model "${INT8_MODEL}" \
  --rtsp-in "rtsp://127.0.0.1:18554/input" \
  --rtsp-out "rtsp://127.0.0.1:18554/annotated_sigterm" \
  --threads 2 --duration-sec 30 \
  --out-json "${TMP_DIR}/rtsp_sigterm.json" > "${TMP_DIR}/cli_sigterm.log" 2>&1 &
CLI_PID=$!
sleep 2.0
kill -TERM "${CLI_PID}"
wait "${CLI_PID}" || true
CLI_PID=""
stop_publisher

# Aggregate and assert all RTSP E2E gates
"${PY}" - "${TMP_DIR}" "${ROOT_DIR}/evidence/latest/rtsp_e2e.json" <<'PYEOF'
import json, sys
from pathlib import Path

tmp = Path(sys.argv[1])
out_path = Path(sys.argv[2])

fp32 = json.loads((tmp / "rtsp_fp32.json").read_text())
int8 = json.loads((tmp / "rtsp_int8.json").read_text())
probe_fp32 = json.loads((tmp / "ffprobe_fp32.json").read_text())
probe_int8 = json.loads((tmp / "ffprobe_int8.json").read_text())
reconn = json.loads((tmp / "rtsp_reconnect.json").read_text())
perm = json.loads((tmp / "rtsp_permfail.json").read_text())
sigterm = json.loads((tmp / "rtsp_sigterm.json").read_text())

def extract_stream(p):
    vs = [s for s in p.get("streams", []) if s.get("codec_type") == "video"]
    assert vs, "No video stream in ffprobe output"
    return {"codec": vs[0].get("codec_name"), "width": vs[0].get("width"), "height": vs[0].get("height")}

p_fp32 = extract_stream(probe_fp32)
p_int8 = extract_stream(probe_int8)

assert fp32["frames_inferred"] > 10 and fp32["frames_encoded"] > 10
assert int8["frames_inferred"] > 10 and int8["frames_encoded"] > 10
assert p_fp32["codec"] == "h264" and p_int8["codec"] == "h264"
assert reconn["reconnect_count"] >= 1, f"Expected reconnect_count >= 1, got {reconn['reconnect_count']}"
assert reconn["permanent_failure"] is False
assert perm["permanent_failure"] is True
assert perm["state"] == "FailedPermanent"
assert any("PermanentFailure" in a for a in perm["alerts"])
assert sigterm["last_stop_latency_us"] < 500_000, f"Stop latency too high: {sigterm['last_stop_latency_us']} us"

summary = {
    "loopback_fp32": fp32,
    "loopback_int8": int8,
    "ffprobe_fp32": p_fp32,
    "ffprobe_int8": p_int8,
    "reconnect_test": reconn,
    "permanent_failure_test": perm,
    "sigterm_stop_test": sigterm,
}
out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"[rtsp_e2e] ALL GATES PASSED! FP32 inferred={fp32['frames_inferred']} encoded={fp32['frames_encoded']}, "
      f"INT8 inferred={int8['frames_inferred']} encoded={int8['frames_encoded']}, "
      f"reconnects={reconn['reconnect_count']}, stop_latency_ms={sigterm['last_stop_latency_us']/1000.0:.2f}")
PYEOF
