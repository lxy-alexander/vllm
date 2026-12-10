#!/usr/bin/env bash
# Hot reload a running `vllm serve` over HTTP.
#
# usage: CUDA_VISIBLE_DEVICES=<gpu> bash hotswap/examples/demo_serve.sh
#
# Edits vllm/model_executor/models/qwen3.py for a moment (always restored).
set -euo pipefail

ENV_BIN=${ENV_BIN:-$HOME/miniconda3/envs/vllmsrc/bin}
PORT=${PORT:-18800}
URL=http://localhost:$PORT
MODEL=Qwen/Qwen3-0.6B
VLLM_DIR=$("$ENV_BIN/python" -c "import vllm, os; print(os.path.dirname(vllm.__file__))")
QWEN3=$VLLM_DIR/model_executor/models/qwen3.py
BACKUP=$(mktemp)
cp "$QWEN3" "$BACKUP"
LOG=$(mktemp)
SERVER_PID=""

cleanup() {
  cp "$BACKUP" "$QWEN3"
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null
  rm -f "$BACKUP"
}
trap cleanup EXIT

complete() {  # complete <max_tokens> -> prints the generated text
  curl -s "$URL/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":$1,\"temperature\":0,\"ignore_eos\":true}" |
    "$ENV_BIN/python" -c "import sys,json; print(repr(json.load(sys.stdin)['choices'][0]['text']))"
}

hot_reload() {
  curl -s -X POST "$URL/hot_reload" -H 'Content-Type: application/json' -d '{}' |
    "$ENV_BIN/python" -c "
import sys, json
r = json.load(sys.stdin)['reports'][0]
pids = sorted({p['pid'] for p in r['phases']['prepare']})
changed = sorted({c for p in r['phases']['prepare'] for m in p.get('reports', []) for c in m['changed']})
print(f\"status={r['status']}  engine_time={r['total_s']*1000:.0f}ms  changed={changed}  engine_pid={pids}\")"
}

echo "### 1. start: VLLM_PLUGINS=hotswap vllm serve $MODEL --enforce-eager"
T0=$(date +%s.%N)
VLLM_PLUGINS=hotswap "$ENV_BIN/vllm" serve "$MODEL" --port "$PORT" \
  --enforce-eager --gpu-memory-utilization 0.3 --max-model-len 2048 >"$LOG" 2>&1 &
SERVER_PID=$!
until curl -sf "$URL/health" >/dev/null; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -20 "$LOG"; exit 1; }
  sleep 1
done
printf "    server ready after %.1f s (this is what a restart costs), pid=%s\n" \
  "$(echo "$(date +%s.%N) - $T0" | bc)" "$SERVER_PID"

echo "### 2. normal request"
echo "    $(complete 12)"

echo "### 3. start a long request (400 tokens) that keeps generating during the swap"
complete 400 >"$LOG.long" &
LONG=$!
sleep 1

echo "### 4. edit qwen3.py: Qwen3ForCausalLM.forward returns hidden_states * 0"
"$ENV_BIN/python" - "$QWEN3" <<'EOF'
import sys
p = sys.argv[1]
old = "        )\n        return hidden_states\n\n    def compute_logits(\n"
s = open(p).read()
assert s.count(old) == 1
open(p, "w").write(s.replace(old, old.replace("return hidden_states", "return hidden_states * 0")))
EOF
echo "### 5. POST /hot_reload"
echo "    $(hot_reload)"
echo "### 6. new request after the hot reload"
echo "    $(complete 12)"

echo "### 7. restore qwen3.py and POST /hot_reload again"
cp "$BACKUP" "$QWEN3"
echo "    $(hot_reload)"
echo "    $(complete 12)"

wait "$LONG"
echo "### 8. the long request that was running during step 5 (not interrupted):"
"$ENV_BIN/python" - "$LOG.long" <<'EOF'
import sys
t = eval(open(sys.argv[1]).read())
k = t.find("!!!!")
print(f"    total {len(t)} chars; normal text before the swap: {t[:k][:70]!r}...")
print(f"    after the swap: {t[k:k+30]!r}... ({t.count('!')} '!' chars)")
EOF
rm -f "$LOG.long"

echo "### 9. same server process the whole time?"
kill -0 "$SERVER_PID" && echo "    yes: pid $SERVER_PID still running; /health -> $(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
echo "    weight loads in the server log: $(grep -c 'Loading weights took' "$LOG") (only at startup)"
rm -f "$LOG"
