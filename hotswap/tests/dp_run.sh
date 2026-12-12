#!/bin/bash
# Cross-node data parallel (DP=2): API server + DP rank 0 on ghpc007 GPU 2,
# DP rank 1 headless on ghpc008 (Slurm job $NODE1_JOB). Both import the vllm
# copy in $SRC, on NFS, so the test's edits are seen by both engines.
#
# usage: tests/dp_run.sh {eager,graph} tests/e2e_dp.py
set -u
MODE=$1; shift
PY=/data/home/xli49/miniconda3/envs/vllmsrc/bin/python
SRC=${SRC:-/data/home/xli49/lxy/hsx-mn}
NODE1_JOB=${NODE1_JOB:-48057796}
MASTER=172.18.200.7
RPC=${RPC:-29571}
export HS_PORT=${HS_PORT:-8124} HS_MODEL=${HS_MODEL:-Qwen/Qwen3-0.6B}
COMMON="--data-parallel-size 2 --data-parallel-size-local 1 \
  --data-parallel-address $MASTER --data-parallel-rpc-port $RPC \
  --gpu-memory-utilization 0.3 --max-model-len 2048 \
  --max-num-batched-tokens 8192 --max-num-seqs 256"
if [ "$MODE" = eager ]; then
  MODE_ARGS="--enforce-eager"
else
  MODE_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
fi
export PYTHONPATH=$SRC VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_PLUGINS=hotswap

srun --jobid=$NODE1_JOB --overlap -N1 -n1 env PYTHONPATH=$SRC VLLM_PLUGINS=hotswap \
  VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_HOST_IP=172.18.200.8 \
  $PY -m vllm.entrypoints.cli.main serve $HS_MODEL $COMMON $MODE_ARGS \
  --data-parallel-start-rank 1 --headless > "${NODE1_LOG:-/dev/null}" 2>&1 &
NODE1=$!
CUDA_VISIBLE_DEVICES=2 VLLM_HOST_IP=$MASTER $PY -m vllm.entrypoints.cli.main serve \
  $HS_MODEL $COMMON $MODE_ARGS --port $HS_PORT > "${NODE0_LOG:-/dev/null}" 2>&1 &
NODE0=$!

timeout 1500 $PY "$@"
RC=$?
kill $NODE0 $NODE1 2>/dev/null
wait $NODE0 $NODE1 2>/dev/null
exit $RC
