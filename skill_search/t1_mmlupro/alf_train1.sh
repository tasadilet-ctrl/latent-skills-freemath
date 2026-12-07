#!/bin/bash
# One SkillOpt training on ALFWorld on ONE GPU (2026-12-07). Same settings as alf_train.sh, which used two GPUs (target on
# GPU 0, optimizer on GPU 1) although SkillOpt only ever uses one of them at a time. Here both live on GPU <gpu>, behind
# swap_proxy.py:
#   target == optimizer model (e.g. Qwen3.8-27B both): one vLLM server for both roles (no --reasoning-parser so target
#     replies keep <think> text as before; the proxy strips the thinking from optimizer replies as the qwen3 reasoning
#     parser did on the old optimizer server).
#   different models: both servers with --enable-sleep-mode; the optimizer starts first and is put to sleep, then the
#     target starts; the proxy sleeps one and wakes the other whenever SkillOpt switches between rollouts and edits.
#   alf_train1.sh <size> <R> <gpu> [extra --cfg-options]     -> ~/skillopt_work/outputs/<RUN_NAME or alf_<size>_r<R>>/
set -uo pipefail
S=$1; R=$2; G=$3; shift 3
D=$(cd "$(dirname "$0")" && pwd)
W=$HOME/skillopt_work; VENV=$W/vllm_env
declare -A HF=([4b]=Qwen/Qwen3-4B [8b]=Qwen/Qwen3-8B [14b]=Qwen/Qwen3-14B [27b]=Qwen/Qwen3.6-27B [q4b]=Qwen/Qwen3.5-4B [q9b]=Qwen/Qwen3.5-9B [q27b]=Qwen/Qwen3.8-27B)
TARGET=${HF[$S]}; OPT=${OPT_MODEL:-Qwen/Qwen3.6-27B}
NAME=${RUN_NAME:-alf_${S}_r$R}; OUT=$W/outputs/$NAME
export HF_HUB_OFFLINE=1 PATH=$VENV/bin:$PATH ALFWORLD_DATA=$HOME/.cache/alfworld
mkdir -p $W/logs
free_port() { while :; do p=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$p\$" || { echo $p; return; }; done; }
ports=(); while [ ${#ports[@]} -lt 4 ]; do p=$(free_port); [[ " ${ports[*]} " == *" $p "* ]] || ports+=($p); done
PT=${ports[0]}; PO=${ports[1]}; BT=${ports[2]}; BO=${ports[3]}   # proxy target/opt ports, backend target/opt ports
wait_up() { for i in $(seq 1 120); do curl -sf localhost:$1/health >/dev/null && return 0; sleep 10; done; return 1; }
PIDS=""; trap 'kill $PIDS 2>/dev/null; wait $PIDS 2>/dev/null' EXIT
if [ "$TARGET" = "$OPT" ]; then
  MODE=shared
  echo "[alf train1] $NAME shared $TARGET gpu=$G seed=$R $(date '+%F %T')"
  CUDA_VISIBLE_DEVICES=$G VLLM_CACHE_ROOT=/dev/shm/$USER-alf1-$G vllm serve $TARGET --port $BT \
    --max-model-len 131072 --gpu-memory-utilization 0.90 --enable-prefix-caching --attention-backend FLASHINFER \
    --max-num-seqs 256 > $W/logs/${NAME}_server.log 2>&1 &
  PIDS="$PIDS $!"
  wait_up $BT || { echo "[alf train1] server failed"; exit 1; }
  python $D/swap_proxy.py --mode shared --target-port $PT --opt-port $PO --target-backend http://localhost:$BT \
    --strip-opt-think > $W/logs/${NAME}_proxy.log 2>&1 &
  PIDS="$PIDS $!"
else
  MODE=swap
  echo "[alf train1] $NAME swap target=$TARGET opt=$OPT gpu=$G seed=$R $(date '+%F %T')"
  export VLLM_SERVER_DEV_MODE=1
  CUDA_VISIBLE_DEVICES=$G VLLM_CACHE_ROOT=/dev/shm/$USER-alf1o-$G vllm serve $OPT --port $BO --enable-sleep-mode \
    --max-model-len 131072 --gpu-memory-utilization ${OPT_UTIL:-0.85} --enable-prefix-caching --attention-backend FLASHINFER \
    --max-num-seqs 32 --reasoning-parser qwen3 > $W/logs/${NAME}_optimizer.log 2>&1 &
  PIDS="$PIDS $!"
  wait_up $BO || { echo "[alf train1] optimizer server failed"; exit 1; }
  curl -sf -X POST "localhost:$BO/sleep?level=1" >/dev/null || { echo "[alf train1] optimizer sleep failed"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G VLLM_CACHE_ROOT=/dev/shm/$USER-alf1t-$G vllm serve $TARGET --port $BT --enable-sleep-mode \
    --max-model-len 32768 --gpu-memory-utilization ${TGT_UTIL:-0.85} --enable-prefix-caching --attention-backend FLASHINFER \
    --max-num-seqs 256 > $W/logs/${NAME}_target.log 2>&1 &
  PIDS="$PIDS $!"
  wait_up $BT || { echo "[alf train1] target server failed"; exit 1; }
  python $D/swap_proxy.py --mode swap --target-port $PT --opt-port $PO --target-backend http://localhost:$BT \
    --opt-backend http://localhost:$BO > $W/logs/${NAME}_proxy.log 2>&1 &
  PIDS="$PIDS $!"
fi
for i in $(seq 1 60); do grep -q "^\[proxy\] mode=" $W/logs/${NAME}_proxy.log 2>/dev/null && break; sleep 2; done
grep -q "^\[proxy\] mode=" $W/logs/${NAME}_proxy.log || { echo "[alf train1] proxy failed"; cat $W/logs/${NAME}_proxy.log; exit 1; }
export TARGET_QWEN_CHAT_BASE_URL=http://localhost:$PT/v1 TARGET_QWEN_CHAT_MODEL=$TARGET
export TARGET_QWEN_CHAT_TEMPERATURE=1.0 TARGET_QWEN_CHAT_MAX_TOKENS=16384
export OPTIMIZER_QWEN_CHAT_BASE_URL=http://localhost:$PO/v1 OPTIMIZER_QWEN_CHAT_MODEL=$OPT
export OPTIMIZER_QWEN_CHAT_TEMPERATURE=1.0 OPTIMIZER_QWEN_CHAT_MAX_TOKENS=32768
export TARGET_QWEN_CHAT_TIMEOUT_SECONDS=900 OPTIMIZER_QWEN_CHAT_TIMEOUT_SECONDS=1800
[ -n "${SMOKE:-}" ] && { echo "[alf train1] SMOKE: servers up, proxy :$PT/:$PO"; eval "$SMOKE"; exit $?; }
cd $W/SkillOpt
.venv/bin/python scripts/train.py --config configs/alfworld/default.yaml \
  --target_backend qwen_chat --optimizer_backend qwen_chat --target_model $TARGET --optimizer_model $OPT \
  --cfg-options env.out_root=$OUT evaluation.eval_test=false train.seed=$R env.workers=32 env.max_api_workers=64 \
    model.target_qwen_chat_temperature=1.0 model.optimizer_qwen_chat_temperature=1.0 \
    model.target_qwen_chat_thinking_mode=${THINK:-enabled} model.optimizer_qwen_chat_thinking_mode=enabled "$@" \
  > $W/logs/${NAME}_train.log 2>&1
rc=$?; echo "[alf train1] $NAME mode=$MODE rc=$rc $(date '+%F %T')"; exit $rc
