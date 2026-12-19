#!/bin/bash
# Step vectors, stage 3 (2026-12-17): test on ALFWorld's 134 test games exactly as alf_eval_steer.sh (SkillOpt runner,
# thinking off, T 1.0, empty skill, eager vLLM) but with step_ext.py: gate + trigger + per-task-type step vectors.
#   step_eval.sh <size> <gpu> <step.pt> <A|B|AB> <shift> <out name> [split]   (shift 0 = right type; 3 = wrong type)
#   STEP_GATE=text: task type read from each prompt's task line instead of the learned gate (default learned)
set -uo pipefail
S=$1; G=$2; SP=$3; MODE=$4; SH=$5; NAME=$6; SPLIT=${7:-valid_unseen}
D=$(cd "$(dirname "$0")" && pwd)
W=$HOME/skillopt_work; OUT=$W/outputs/$NAME
declare -A HF=([q4b]=Qwen/Qwen3.5-4B [q9b]=Qwen/Qwen3.5-9B [q27b]=Qwen/Qwen3.8-27B)
TARGET=${HF[$S]}
export HF_HUB_OFFLINE=1 PATH=$W/vllm_env/bin:$PATH ALFWORLD_DATA=$HOME/.cache/alfworld
[ -s $OUT/eval_summary.json ] && { echo "[step eval] $NAME exists"; exit 0; }
GT=$(python -c "
from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('$TARGET')
print([i for i in range(len(t)) if t.decode([i])=='>'])")
free_port() { while :; do p=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$p\$" || { echo $p; return; }; done; }
PT=$(free_port)
CUDA_VISIBLE_DEVICES=$G VLLM_SERVER_DEV_MODE=1 PYTHONPATH=$D VLLM_CACHE_ROOT=/dev/shm/$USER-emb-$G \
  vllm serve $TARGET --port $PT --enforce-eager -O0 --worker-extension-cls step_ext.StepExt \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-prefix-caching --max-num-seqs 256 \
  > $W/logs/${NAME}_target.log 2>&1 &
ST=$!
trap 'kill $ST 2>/dev/null; wait $ST 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf localhost:$PT/health >/dev/null && break; sleep 10; done
curl -sf localhost:$PT/health >/dev/null || { echo "[step eval] server failed"; exit 1; }
R=$(curl -sf -X POST localhost:$PT/collective_rpc -H 'Content-Type: application/json' \
    -d "{\"method\":\"step_set\",\"args\":[\"$SP\",\"$MODE\",$SH,$GT,\"${STEP_GATE:-learned}\"]}") || { echo "[step eval] step_set failed"; exit 1; }
echo "[step eval] $NAME set $R"
mkdir -p $OUT; : > $OUT.empty_skill.md
export TARGET_QWEN_CHAT_BASE_URL=http://localhost:$PT/v1 TARGET_QWEN_CHAT_MODEL=$TARGET
export TARGET_QWEN_CHAT_TEMPERATURE=1.0 TARGET_QWEN_CHAT_MAX_TOKENS=16384 TARGET_QWEN_CHAT_TIMEOUT_SECONDS=900
cd $W/SkillOpt
echo "[step eval] $NAME $(date '+%F %T')"
.venv/bin/python scripts/eval_only.py --config configs/alfworld/default.yaml --skill $OUT.empty_skill.md --split $SPLIT \
  --target_backend qwen_chat --optimizer_backend qwen_chat --target_model $TARGET --optimizer_model $TARGET \
  --out_root $OUT --cfg-options model.target_qwen_chat_temperature=1.0 model.target_qwen_chat_thinking_mode=disabled \
    env.workers=32 env.max_api_workers=64 \
  > $W/logs/${NAME}_eval.log 2>&1
rc=$?
curl -sf -X POST localhost:$PT/collective_rpc -H 'Content-Type: application/json' -d '{"method":"step_stats"}' > $OUT/step_stats.json
echo "[step eval] $NAME rc=$rc $(date '+%F %T')"; exit $rc
