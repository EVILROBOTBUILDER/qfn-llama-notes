#!/usr/bin/env bash
# QFN disk-MoE spike bench harness.
# usage: run_bench.sh <label> <port> -- <llama-server args...>
# Writes logs + metrics into the spike artifact dir.
set -u
LABEL="$1"; PORT="$2"; shift 2; [ "${1:-}" = "--" ] && shift
OUT=/home/mark/sessions/artifacts/qfn-llama-spike
LOG="$OUT/server-$LABEL.log"
MET="$OUT/metrics-$LABEL.txt"
BIN=${BIN:-/home/mark/projects/inference/llama.cpp/build-qfn/bin/llama-server}

: > "$MET"
echo "label=$LABEL" >> "$MET"
echo "engine=$BIN" >> "$MET"
echo "cmd=$BIN $*" >> "$MET"
echo "start=$(date -Is)" >> "$MET"
free -g >> "$MET"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader >> "$MET"

# drop caches if we can: page cache from the download would mask disk behaviour
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null && echo "dropped_caches=yes" >> "$MET" || echo "dropped_caches=no" >> "$MET"

"$BIN" "$@" > "$LOG" 2>&1 &
PID=$!
echo "pid=$PID" >> "$MET"
T0=$(date +%s.%N)
PEAK_VRAM=0; PEAK_RSS=0; PEAK_SWAP=0
while kill -0 "$PID" 2>/dev/null; do
  read -r vram freev < <(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ',' )
  [ -n "${vram:-}" ] && [ "$vram" -gt "$PEAK_VRAM" ] && PEAK_VRAM=$vram
  if [ -r "/proc/$PID/status" ]; then
    rss=$(awk '/^VmRSS:/{print $2}' /proc/$PID/status)
    sw=$(awk '/^VmSwap:/{print $2}' /proc/$PID/status)
    [ -n "${rss:-}" ] && [ "$rss" -gt "$PEAK_RSS" ] && PEAK_RSS=$rss
    [ -n "${sw:-}" ] && [ "$sw" -gt "$PEAK_SWAP" ] && PEAK_SWAP=$sw
  fi
  # health check every iteration once server is up
  if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  sleep 1
done
T1=$(date +%s.%N)
echo "load_seconds=$(echo "$T1 - $T0" | bc)" >> "$MET"
echo "peak_vram_mib=$PEAK_VRAM" >> "$MET"
echo "peak_rss_kib=$PEAK_RSS" >> "$MET"
echo "peak_vmswap_kib=$PEAK_SWAP" >> "$MET"

if ! kill -0 "$PID" 2>/dev/null; then
  echo "server_died=yes" >> "$MET"
  tail -40 "$LOG" >> "$MET"
  exit 1
fi
echo "healthy=yes" >> "$MET"

PROMPT=${PROMPT:-"Reply with exactly: QFNOK"}
NP=${NP:-64}
BODY=$(python3 - "$PROMPT" "$NP" <<'PY'
import json,sys
print(json.dumps({"model":"qfn","messages":[{"role":"user","content":sys.argv[1]}],
 "max_tokens":int(sys.argv[2]),"temperature":0.0,"stream":False}))
PY
)
REQ_START=$(date +%s.%N)
RESP=$(curl -s --max-time 1800 -H 'Content-Type: application/json' -d "$BODY" "http://127.0.0.1:$PORT/v1/chat/completions")
REQ_END=$(date +%s.%N)
echo "request_seconds=$(echo "$REQ_END - $REQ_START" | bc)" >> "$MET"
echo "$RESP" > "$OUT/resp-$LABEL.json"
python3 - "$OUT/resp-$LABEL.json" >> "$MET" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1]))
except Exception as e:
    print("resp_parse_error",e); raise SystemExit
ch=d.get('choices',[{}])[0]
print("content="+repr((ch.get('message',{}).get('content') or '')[:200]))
print("finish="+str(ch.get('finish_reason')))
t=d.get('timings') or {}
for k in ('prompt_n','prompt_ms','prompt_per_second','predicted_n','predicted_ms','predicted_per_second'):
    if k in t: print(f"{k}={t[k]}")
PY

# faults + final memory
awk '/^VmHWM:|^VmRSS:|^VmSwap:/{print}' /proc/$PID/status >> "$MET" 2>/dev/null
awk '{print "page_faults_min=" $10 " page_faults_maj=" $12}' /proc/$PID/stat >> "$MET" 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader >> "$MET"
free -g >> "$MET"

kill "$PID" 2>/dev/null
wait "$PID" 2>/dev/null
echo "end=$(date -Is)" >> "$MET"
cat "$MET"
