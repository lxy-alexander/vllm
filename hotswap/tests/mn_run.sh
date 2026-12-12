#!/bin/bash
# Cross-node TP=2: rank 0 on ghpc007 GPU 2 (this shell), rank 1 headless on
# ghpc008 (Slurm job $NODE1_JOB). Both import the vllm copy in $SRC, on NFS, so
# the tests' source edits are seen by both nodes.
#
# usage: tests/mn_run.sh {eager,graph,compile} <test.py> [args...]
set -u
MODE=$1; shift
PY=/data/home/xli49/miniconda3/envs/vllmsrc/bin/python
SRC=${SRC:-/data/home/xli49/lxy/hsx-mn}
NODE1_JOB=${NODE1_JOB:-48057796}
MASTER=172.18.200.7
PORT=${PORT:-29561}
PAR=${PAR:-tp}  # tp or pp: which dimension spans the two nodes
if [ "$PAR" = pp ]; then PAR_ARG="--pipeline-parallel-size 2"; PAR_KW=pipeline_parallel_size
else PAR_ARG="--tensor-parallel-size 2"; PAR_KW=tensor_parallel_size; fi
COMMON="$PAR_ARG --nnodes 2 --master-addr $MASTER --master-port $PORT \
  --gpu-memory-utilization 0.3 --max-model-len 2048 \
  --max-num-batched-tokens 8192 --max-num-seqs 256"
if [ "$MODE" = eager ]; then
  MODE_ARGS="--enforce-eager"
elif [ "$MODE" = compile ]; then
  MODE_ARGS=""  # vLLM's default: torch.compile + CUDA graphs
else
  MODE_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
fi
export PYTHONPATH=$SRC VLLM_ALLOW_INSECURE_SERIALIZATION=1 HF_HUB_OFFLINE=1

srun --jobid=$NODE1_JOB --overlap -N1 -n1 env PYTHONPATH=$SRC HF_HUB_OFFLINE=1 \
  VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_HOST_IP=172.18.200.8 \
  $PY -m vllm.entrypoints.cli.main serve Qwen/Qwen3-0.6B $COMMON $MODE_ARGS \
  --node-rank 1 --headless > "${NODE1_LOG:-/dev/null}" 2>&1 &
NODE1=$!

KW="{\"$PAR_KW\": 2, \"nnodes\": 2, \"node_rank\": 0,
     \"master_addr\": \"$MASTER\", \"master_port\": $PORT,
     \"max_num_batched_tokens\": 8192, \"max_num_seqs\": 256}"
CUDA_VISIBLE_DEVICES=2 VLLM_HOST_IP=$MASTER HOTSWAP_TEST_KW="$KW" \
  timeout 1500 $PY "$@" "$MODE"
RC=$?
kill $NODE1 2>/dev/null
wait $NODE1 2>/dev/null
exit $RC
