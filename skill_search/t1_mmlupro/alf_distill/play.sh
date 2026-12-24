#!/bin/bash
# Play ALFWorld cells on one GPU, 5 shards at once (the runner steps a batch in lockstep; games are independent, prompts and
# sampling are those of alf_eval.sh). One server for all cells of the call.
#   play.sh <4b|8b|27b> <gpu> <valid_unseen|valid_seen> <vector .pt | text | eager> <name=skill file|none> ...
#   text: normal server.  eager / .pt: eager server as needed by serve_ext.py (eager = its no-vector reference).
#   CHECK=1: run check_serve.py first (Qwen3-4B vectors only), stop if the server does not match
set -uo pipefail
S=$1; G=$2; SPLIT=$3; VEC=$4; shift 4
D=$(cd "$(dirname "$0")" && pwd); W=$HOME/skillopt_work; SH=$HOME/alf_distill/play_shards; L=$W/logs
declare -A HF=([4b]=Qwen/Qwen3-4B [8b]=Qwen/Qwen3-8B [27b]=Qwen/Qwen3.6-27B); T=${HF[$S]}
N=134; [ $SPLIT = valid_seen ] && N=140
export HF_HUB_OFFLINE=1 PATH=$W/vllm_env/bin:$PATH ALFWORLD_DATA=$HOME/.cache/alfworld
log() { echo "$(date '+%F %T') alf_play $*" | tee -a $HOME/t1_mq/jobs.txt; }
todo=(); for c in "$@"; do [ -s $W/outputs/${c%%=*}/eval_summary.json ] || todo+=("$c"); done
[ ${#todo[@]} = 0 ] && exit 0
[ -d $SH ] || python $D/shards.py make $SH
free_port() { while :; do p=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$p\$" || { echo $p; return; }; done; }
while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 30; done
PT=$(free_port); X=(--attention-backend FLASHINFER); [ $VEC != text ] && X=(--enforce-eager -O0 --worker-extension-cls serve_ext.DistillExt)
TAG=play_${S}_g${G}_$(date +%m%d_%H%M%S)
CUDA_VISIBLE_DEVICES=$G VLLM_SERVER_DEV_MODE=1 PYTHONPATH=$D:$HOME/alf_emb/code VLLM_CACHE_ROOT=/dev/shm/$USER-play-$G \
  vllm serve $T --port $PT --max-model-len 32768 --gpu-memory-utilization $([ -n "${CHECK:-}" ] && echo 0.65 || echo 0.90) \
  --enable-prefix-caching --max-num-seqs 256 "${X[@]}" > $L/$TAG.log 2>&1 &
ST=$!; PX=; trap 'kill $ST $PX 2>/dev/null; wait $ST 2>/dev/null' EXIT
for i in $(seq 180); do curl -sf localhost:$PT/health >/dev/null && break; kill -0 $ST 2>/dev/null || break; sleep 5; done
curl -sf localhost:$PT/health >/dev/null || { log "server failed ($TAG)"; exit 1; }
rpc() { curl -sf -X POST localhost:$PT/collective_rpc -H 'Content-Type: application/json' -d "$1"; }
URL=http://localhost:$PT
if [[ $VEC == *.pt ]]; then
  read R0 K < <(python -c "
import torch; from transformers import AutoTokenizer
b=torch.load('$VEC',map_location='cpu'); print(len(AutoTokenizer.from_pretrained('$T')), len(b['p']['z']) if b['kind']=='soft' else 0)")
  rpc "{\"method\":\"distill_set\",\"args\":[\"$VEC\",$R0]}" || { log "distill_set failed $VEC"; exit 1; }
  if [ -n "${CHECK:-}" ]; then
    CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$D:$HOME/alf_emb/code python $D/check_serve.py $URL $VEC > $L/$TAG.check 2>&1; rc=$?
    log "check $(tail -n 3 $L/$TAG.check | tr '\n' ' ')"; [ $rc = 0 ] || exit 1
  fi
  if [ $K -gt 0 ]; then
    PP=$(free_port); PYTHONPATH=$D:$HOME/alf_emb/code python $D/soft_proxy.py $PP $URL $K > $L/$TAG.proxy 2>&1 & PX=$!
    for i in $(seq 30); do curl -sf localhost:$PP/health >/dev/null && break; sleep 2; done; URL=http://localhost:$PP
  fi
fi
export TARGET_QWEN_CHAT_BASE_URL=$URL/v1 TARGET_QWEN_CHAT_MODEL=$T TARGET_QWEN_CHAT_TEMPERATURE=1.0
export TARGET_QWEN_CHAT_MAX_TOKENS=16384 TARGET_QWEN_CHAT_TIMEOUT_SECONDS=1800
cell() {
  local n=${1%%=*} k=${1#*=} pids=() j; [ $k = none ] && { k=$L/empty_skill.md; : > $k; }; k=$(readlink -f $k)
  for j in 0 1 2 3 4; do
    [ -s $W/outputs/${n}_s$j/eval_summary.json ] && continue
    (cd $W/SkillOpt && .venv/bin/python scripts/eval_only.py --config configs/alfworld/default.yaml --skill $k --split $SPLIT \
      --target_backend qwen_chat --optimizer_backend qwen_chat --target_model $T --optimizer_model $T --out_root $W/outputs/${n}_s$j \
      --cfg-options env.split_dir=$SH/$SPLIT/$j model.target_qwen_chat_temperature=1.0 \
        model.target_qwen_chat_thinking_mode=enabled env.workers=32 env.max_api_workers=64 > $L/${n}_s$j.log 2>&1) & pids+=($!)
  done
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  log "$S $SPLIT $(python $D/shards.py merge $n $N 2>&1 | tail -n 1)"
}
i=0; run=()
for c in "${todo[@]}"; do cell "$c" & run+=($!); i=$((i + 1)); [ $((i % 2)) = 0 ] && { wait "${run[@]}"; run=(); }; done
[ ${#run[@]} -gt 0 ] && wait "${run[@]}"
[[ $VEC == *.pt ]] && log "stats $(rpc '{"method":"distill_stats"}')"
for c in "${todo[@]}"; do [ -s $W/outputs/${c%%=*}/eval_summary.json ] || exit 1; done
