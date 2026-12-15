#!/bin/bash
# Step 3: test an embedding skill on ALFWorld's 134 test games (valid_unseen) with SkillOpt's runner, exactly as
# alf_eval.sh (thinking OFF, T 1.0, up to 50 actions, 16384 max tokens) but: NO skill text, and vLLM in eager mode
# with steer_ext hooking the vector into the residual stream (Adil's relative injection, every token).
# vec = none runs the same eager server with no hook (engine check against the existing no-skill cell).
#   alf_eval_steer.sh <size> <gpu> <vec.pt|none> <layers> <gamma> <out name>
set -uo pipefail
S=$1; G=$2; VEC=$3; LAY=$4; GAM=$5; NAME=$6
D=$(cd "$(dirname "$0")" && pwd)
W=$HOME/skillopt_work; OUT=$W/outputs/$NAME
declare -A HF=([q4b]=Qwen/Qwen3.5-4B [q9b]=Qwen/Qwen3.5-9B [q27b]=Qwen/Qwen3.8-27B)
TARGET=${HF[$S]}
export HF_HUB_OFFLINE=1 PATH=$W/vllm_env/bin:$PATH ALFWORLD_DATA=$HOME/.cache/alfworld
[ -s $OUT/eval_summary.json ] && { echo "[emb eval] $NAME exists"; exit 0; }
free_port() { while :; do p=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$p\$" || { echo $p; return; }; done; }
PT=$(free_port)
CUDA_VISIBLE_DEVICES=$G VLLM_SERVER_DEV_MODE=1 PYTHONPATH=$D VLLM_CACHE_ROOT=/dev/shm/$USER-emb-$G \
  vllm serve $TARGET --port $PT --enforce-eager -O0 --worker-extension-cls steer_ext.SteerExt \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-prefix-caching --max-num-seqs 256 \
  > $W/logs/${NAME}_target.log 2>&1 &
ST=$!
trap 'kill $ST 2>/dev/null; wait $ST 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf localhost:$PT/health >/dev/null && break; sleep 10; done
curl -sf localhost:$PT/health >/dev/null || { echo "[emb eval] server failed"; exit 1; }
if [ "$VEC" != none ]; then
  R=$(curl -sf -X POST localhost:$PT/collective_rpc -H 'Content-Type: application/json' \
      -d "{\"method\":\"steer_set\",\"args\":[\"$VEC\",\"$LAY\",\"$GAM\"]}") || { echo "[emb eval] steer_set failed"; exit 1; }
  echo "[emb eval] $NAME steer $R"
fi
mkdir -p $OUT; : > $OUT.empty_skill.md
export TARGET_QWEN_CHAT_BASE_URL=http://localhost:$PT/v1 TARGET_QWEN_CHAT_MODEL=$TARGET
export TARGET_QWEN_CHAT_TEMPERATURE=1.0 TARGET_QWEN_CHAT_MAX_TOKENS=16384 TARGET_QWEN_CHAT_TIMEOUT_SECONDS=900
cd $W/SkillOpt
echo "[emb eval] $NAME vec=$VEC L=$LAY g=$GAM $(date '+%F %T')"
.venv/bin/python scripts/eval_only.py --config configs/alfworld/default.yaml --skill $OUT.empty_skill.md --split valid_unseen \
  --target_backend qwen_chat --optimizer_backend qwen_chat --target_model $TARGET --optimizer_model $TARGET \
  --out_root $OUT --cfg-options model.target_qwen_chat_temperature=1.0 model.target_qwen_chat_thinking_mode=disabled \
    env.workers=32 env.max_api_workers=64 \
  > $W/logs/${NAME}_eval.log 2>&1
rc=$?
[ "$VEC" != none ] && curl -sf -X POST localhost:$PT/collective_rpc -H 'Content-Type: application/json' \
  -d '{"method":"steer_stats"}' > $OUT/steer_stats.json
echo "[emb eval] $NAME rc=$rc $(date '+%F %T')"; exit $rc
