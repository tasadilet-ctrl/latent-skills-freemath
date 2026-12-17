#!/bin/bash
# Step vectors, stage 1 (2026-12-17): play the TRAINING games (train 39 + valid_seen 18 in SkillOpt's split; never test) with the text
# skill and with no skill, through record_proxy.py, so every step's prompt and reply is logged. Same runner and
# settings as the test cells (SkillOpt eval_only, thinking off, T 1.0, normal vLLM).
#   step_collect.sh <gpu> <size> <skill.md>   -> ~/alf_emb/step/<size>/rec_{skill,none}_{train,valid_seen}.jsonl
set -uo pipefail
G=$1; S=$2; SK=$(readlink -f $3)
D=$(cd "$(dirname "$0")" && pwd); W=$HOME/skillopt_work; P=$HOME/alf_emb/step/$S
declare -A HF=([q4b]=Qwen/Qwen3.5-4B [q9b]=Qwen/Qwen3.5-9B [q27b]=Qwen/Qwen3.8-27B)
TARGET=${HF[$S]}
export HF_HUB_OFFLINE=1 PATH=$W/vllm_env/bin:$PATH ALFWORLD_DATA=$HOME/.cache/alfworld
mkdir -p $P $W/logs; cp $SK $P/skill.md; : > $P/empty_skill.md
free_port() { while :; do p=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$p\$" || { echo $p; return; }; done; }
PT=$(free_port)
CUDA_VISIBLE_DEVICES=$G VLLM_CACHE_ROOT=/dev/shm/$USER-alf-$G vllm serve $TARGET --port $PT \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-prefix-caching --attention-backend FLASHINFER \
  --max-num-seqs 256 > $W/logs/stepcol_${S}_target.log 2>&1 &
ST=$!; PX=
trap 'kill $ST $PX 2>/dev/null; wait $ST 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf localhost:$PT/health >/dev/null && break; sleep 10; done
curl -sf localhost:$PT/health >/dev/null || { echo "[step collect] server failed"; exit 1; }
for arm in skill none; do
  [ $arm = skill ] && SKF=$P/skill.md || SKF=$P/empty_skill.md
  for sp in train valid_seen; do
    NAME=alf_stepcol_${S}_${arm}_$sp; OUT=$W/outputs/$NAME; REC=$P/rec_${arm}_$sp.jsonl
    [ -s $OUT/eval_summary.json ] && { echo "[step collect] $NAME exists"; continue; }
    rm -rf $OUT; : > $REC
    PP=$(free_port); python $D/record_proxy.py $PP http://localhost:$PT $REC > $W/logs/${NAME}_proxy.log 2>&1 &
    PX=$!
    for i in $(seq 1 30); do curl -sf localhost:$PP/health >/dev/null && break; sleep 2; done
    export TARGET_QWEN_CHAT_BASE_URL=http://localhost:$PP/v1 TARGET_QWEN_CHAT_MODEL=$TARGET
    export TARGET_QWEN_CHAT_TEMPERATURE=1.0 TARGET_QWEN_CHAT_MAX_TOKENS=16384 TARGET_QWEN_CHAT_TIMEOUT_SECONDS=900
    echo "[step collect] $NAME $(date '+%F %T')"
    (cd $W/SkillOpt && .venv/bin/python scripts/eval_only.py --config configs/alfworld/default.yaml --skill $SKF \
      --split $sp --target_backend qwen_chat --optimizer_backend qwen_chat --target_model $TARGET \
      --optimizer_model $TARGET --out_root $OUT --cfg-options model.target_qwen_chat_temperature=1.0 \
      model.target_qwen_chat_thinking_mode=disabled env.workers=32 env.max_api_workers=64 > $W/logs/${NAME}_eval.log 2>&1)
    rc=$?; kill $PX 2>/dev/null; wait $PX 2>/dev/null; PX=
    [ $rc = 0 ] || { echo "[step collect] $NAME rc=$rc"; exit 1; }
    echo "[step collect] $NAME done $(wc -l < $REC) steps $(date '+%F %T')"
  done
done
