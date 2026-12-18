#!/usr/bin/env bash
# Production launcher for NemoChonk-Nano-95B-A7B-Uncensored on single NVIDIA DGX Spark (GB10 sm_121a)
# Engine: chonkengine-dual-sparks (dgx-spark-opt v8: Patches 1-33, CUDA 13.5.37 + cuBLASLt 13.10)
# Full 1M context, Pixtral 30L Vision ON, Hyper-Blackwell v8:
#   - Native Blackwell W4A4 (kind::mxf4 m16n8k64, 197.9+ TFLOPS) MoE + Dense Prefill (CHONK_W4A4_PREFILL=1)
#   - Zero-LUT Q2-g64 FP16 Tensor-Core Vocab Screen (1.15 ms) + Exact Lossless MXFP8 Rescore (0.02 ms) on lm_head (CHONK_Q2_HEAD=1)
#   - Split-Expert Zero-Bank-Conflict Half2 MoE Up/Down Decode (CHONK_MOE_GROUPED_MIN_M=2)
#   - Cross-Request O(1) 0-ULP Speculative Memory (CHONK_SPEC_MEM=1) + /dev/cpu_dma_latency=0 (CHONK_CPU_DMA_LATENCY_ZERO=1)
#   - Hybrid Precision CHONK_FP4_TRUNK=5, Batched MTP CUDA Graph (B=1..2), 13-bucket dense CUDA graphs (1..32), P-core pinned.

set -euo pipefail

if [[ -d /usr/local/cuda-13.5/lib64 ]]; then
  export LD_LIBRARY_PATH="/usr/local/cuda-13.5/lib64:${LD_LIBRARY_PATH:-}"
fi

BIN="${CHONK_BIN:-$HOME/chonkengine-dual-sparks/build/apps/chonkengine-serve}"
MODEL_DIR="${CHONK_MODEL_DIR:-$HOME/models/nemochonk-nano-95b-uncensored}"
HOST="${CHONK_HOST:-0.0.0.0}"
PORT="${CHONK_PORT:-8100}"
MODEL_ID="${CHONK_MODEL_ID:-mistral-5-nano}"
CTX="${CHONK_CTX:-1048576}"
MAX_RUNNING="${CHONK_MAX_RUNNING:-32}"
MAX_PENDING="${CHONK_MAX_PENDING:-128}"
PREFILL_CHUNK="${CHONK_PREFILL_CHUNK:-32768}"
CKPT_INTERVAL="${CHONK_CKPT_INTERVAL:-32768}"
MIXED_CHUNK="${CHONK_MIXED_PREFILL_CHUNK:-4096}"
HIGH_LOAD_MIXED_CHUNK="${CHONK_HIGH_LOAD_MIXED_CHUNK:-2048}"
DECODE_PRIORITY_RATIO="${CHONK_DECODE_PRIORITY_RATIO:-2}"
KV_PAGES="${CHONK_KV_PAGES:-24576}"
GDP_CKPTS="${CHONK_GDP_CKPTS:-256}"
DEFAULT_MAX_TOKENS="${CHONK_DEFAULT_MAX_TOKENS:-8192}"
FP4_TRUNK="${CHONK_FP4_TRUNK:-5}"
W4A4_PREFILL="${CHONK_W4A4_PREFILL:-1}"
Q2_HEAD="${CHONK_Q2_HEAD:-1}"
SPEC_MEM="${CHONK_SPEC_MEM:-1}"
SPEC_MEM_PATH="${CHONK_SPEC_MEM_PATH:-/tmp/chonk_spec_mem.bin}"
CPU_DMA_ZERO="${CHONK_CPU_DMA_LATENCY_ZERO:-1}"
AUX_OVERLAP="${CHONK_AUX_OVERLAP:-1}"
GDP_FUSED_STEP="${CHONK_GDP_FUSED_STEP:-1}"
MOE_GROUPED_MIN_M="${CHONK_MOE_GROUPED_MIN_M:-2}"
TP1_MTP_MAX_B="${CHONK_TP1_MTP_MAX_B:-2}"
BATCH_MTP_DEPTH="${CHONK_BATCH_MTP_DEPTH:-1}"
MTP_ADAPTIVE="${CHONK_MTP_ADAPTIVE:-1}"
MTP_CONF_THRESH="${CHONK_MTP_CONF_THRESH:-0.20}"
PCORES="${CHONK_PCORES:-5-9,15-19}"
LOG_FILE="${CHONK_LOG:-/tmp/chonkengine_serve_${PORT}.log}"
PID_FILE="${CHONK_PID_FILE:-/tmp/chonkengine-serve-${PORT}.pid}"

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid=$(cat "$PID_FILE" 2>/dev/null || true)
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

stop_srv() {
  if is_running; then
    local pid
    pid=$(cat "$PID_FILE")
    echo "[stop] stopping chonkengine-serve (pid=$pid)..."
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  pkill -x chonkengine-serve 2>/dev/null || true
}

start_srv() {
  stop_srv
  echo "[start] launching chonkengine-serve v8 on ${HOST}:${PORT} (ctx=${CTX}, max_running=${MAX_RUNNING}, chunk=${PREFILL_CHUNK}, mixed=${MIXED_CHUNK}/${HIGH_LOAD_MIXED_CHUNK}, kv_pages=${KV_PAGES}, gdp_ckpts=${GDP_CKPTS}, fp4_trunk=${FP4_TRUNK}, w4a4=${W4A4_PREFILL}, q2_head=${Q2_HEAD}, spec_mem=${SPEC_MEM}, dma_zero=${CPU_DMA_ZERO}, min_m=${MOE_GROUPED_MIN_M})..."
  export CHONK_FP4_TRUNK="${FP4_TRUNK}"
  export CHONK_W4A4_PREFILL="${W4A4_PREFILL}"
  export CHONK_Q2_HEAD="${Q2_HEAD}"
  export CHONK_SPEC_MEM="${SPEC_MEM}"
  export CHONK_SPEC_MEM_PATH="${SPEC_MEM_PATH}"
  export CHONK_CPU_DMA_LATENCY_ZERO="${CPU_DMA_ZERO}"
  export CHONK_AUX_OVERLAP="${AUX_OVERLAP}"
  export CHONK_GDP_FUSED_STEP="${GDP_FUSED_STEP}"
  export CHONK_MOE_GROUPED_MIN_M="${MOE_GROUPED_MIN_M}"
  export CHONK_TP1_MTP_MAX_B="${TP1_MTP_MAX_B}"
  export CHONK_BATCH_MTP_DEPTH="${BATCH_MTP_DEPTH}"
  export CHONK_MTP_ADAPTIVE="${MTP_ADAPTIVE}"
  export CHONK_MTP_CONF_THRESH="${MTP_CONF_THRESH}"
  export CHONK_MIXED_PREFILL_CHUNK="${MIXED_CHUNK}"
  export CHONK_HIGH_LOAD_MIXED_CHUNK="${HIGH_LOAD_MIXED_CHUNK}"
  export CHONK_DECODE_PRIORITY_RATIO="${DECODE_PRIORITY_RATIO}"
  nohup taskset -c "${PCORES}" "${BIN}" \
    --model-dir "${MODEL_DIR}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --model-id "${MODEL_ID}" \
    --ctx "${CTX}" \
    --max-running "${MAX_RUNNING}" \
    --max-pending "${MAX_PENDING}" \
    --prefill-chunk "${PREFILL_CHUNK}" \
    --checkpoint-interval "${CKPT_INTERVAL}" \
    --kv-pages "${KV_PAGES}" \
    --gdp-checkpoints "${GDP_CKPTS}" \
    --spec auto \
    --mtp-drafts 3 \
    --kv fp8 \
    --dense fp8 \
    --fp8-gdp \
    --fp8-lm-head \
    --default-max-tokens "${DEFAULT_MAX_TOKENS}" \
    --max-request-mib 128 \
    --pending-timeout-ms 600000 \
    --read-threads 10 \
    --cors \
    --log-stats-interval-ms 10000 \
    >"${LOG_FILE}" 2>&1 < /dev/null &
  echo $! > "${PID_FILE}"

  for i in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "[start] READY in ~${i}s (pid=$(cat "$PID_FILE"))"
      return 0
    fi
    if ! is_running; then
      echo "[error] process exited prematurely! Last 40 log lines:"
      tail -n 40 "${LOG_FILE}"
      return 1
    fi
    sleep 1
  done
  echo "[error] health check timed out after 60s!"
  tail -n 40 "${LOG_FILE}"
  return 1
}

status_srv() {
  if is_running; then
    echo "RUNNING pid=$(cat "$PID_FILE")"
    curl -fsS "http://127.0.0.1:${PORT}/health" && echo
    curl -fsS "http://127.0.0.1:${PORT}/get_server_info" && echo
  else
    echo "STOPPED"
    return 1
  fi
}

case "${1:-start}" in
  start) start_srv ;;
  stop) stop_srv ;;
  restart) stop_srv; start_srv ;;
  status) status_srv ;;
  *) echo "Usage: $0 {start|stop|restart|status}"; exit 2 ;;
esac
