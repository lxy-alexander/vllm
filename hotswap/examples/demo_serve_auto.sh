#!/usr/bin/env bash
# Automatic mode: edit, save, send a normal request -- no /hot_reload call.
#
# usage: CUDA_VISIBLE_DEVICES=<gpu> bash hotswap/examples/demo_serve_auto.sh
#
# Edits vllm/model_executor/models/qwen3.py for a moment (always restored).
set -euo pipefail

ENV_BIN=${ENV_BIN:-$HOME/miniconda3/envs/vllmsrc/bin}
PORT=${PORT:-18801}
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
  rm -f "$BACKUP" "$LOG"
}
trap cleanup EXIT

complete() {
  curl -s "$URL/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":$1,\"temperature\":0,\"ignore_eos\":true}" |
    "$ENV_BIN/python" -c "import sys,json; print(repr(json.load(sys.stdin)['choices'][0]['text']))"
}

edit_forward() {  # edit_forward <python expression replacing `hidden_states`>
  "$ENV_BIN/python" - "$BACKUP" "$QWEN3" "$1" <<'EOF'
import sys
src, dst, expr = sys.argv[1:]
old = "        return hidden_states\n\n    def compute_logits(\n"
s = open(src).read()
assert s.count(old) == 1
open(dst, "w").write(s.replace(old, old.replace("return hidden_states", f"return {expr}")))
EOF
}

echo "### start: VLLM_HOTSWAP_AUTO=1 VLLM_PLUGINS=hotswap vllm serve $MODEL --enforce-eager"
VLLM_HOTSWAP_AUTO=1 VLLM_PLUGINS=hotswap "$ENV_BIN/vllm" serve "$MODEL" --port "$PORT" \
  --enforce-eager --gpu-memory-utilization 0.3 --max-model-len 2048 >"$LOG" 2>&1 &
SERVER_PID=$!
until curl -sf "$URL/health" >/dev/null; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -20 "$LOG"; exit 1; }
  sleep 1
done

echo "### 1. request (original code):      $(complete 12)"

edit_forward "hidden_states * 0"
sleep 0.5
echo "### 2. saved forward -> '* 0', request: $(complete 12)"

cp "$BACKUP" "$QWEN3"
sleep 0.5
echo "### 3. saved original back, request:  $(complete 12)"

echo "### 4. a long request is running while the file is edited again:"
complete 300 >"$LOG.long" &
LONG=$!
sleep 1
edit_forward "hidden_states * 0"
sleep 0.5
echo "       new request during it:        $(complete 12)"
wait "$LONG"
"$ENV_BIN/python" - "$LOG.long" <<'EOF'
import sys
t = eval(open(sys.argv[1]).read())
k = t.find("!!!!")
print(f"       long request finished: {t[:k][-40:]!r} | {t[k:k+20]!r}... (no error)")
EOF
rm -f "$LOG.long"
cp "$BACKUP" "$QWEN3"
sleep 0.5
echo "### 5. restored, request:             $(complete 12)"

echo "### server log (no /hot_reload calls were made):"
grep -E "hot_reload [0-9a-f]+:|POST /hot_reload" "$LOG" | sed 's/^/    /'
echo "    POST /hot_reload calls: $(grep -c 'POST /hot_reload' "$LOG" || true)"
echo "    weight loads: $(grep -c 'Loading weights took' "$LOG")   server pid: $SERVER_PID (alive: $(kill -0 $SERVER_PID && echo yes))"
