#!/bin/bash
# WikiSkill on ALFWorld for the Qwen3 set (2026-12-22): every skill is trained with Qwen3-4B playing and Qwen3.6-27B
# editing. Adil's evolution loop via wikiskill_alf/runner_alf.py as run_wk_alf.sh, with these changes:
#   player thinking ON (SkillOpt's alf_fix training and all test cells have it on; off, Qwen3-8B solves 7.5%)
#   validation = the 140 valid_seen games SkillOpt's alf_fix used (was 18), so both methods select on the same games
#   player context 40960 (Qwen3-4B's maximum)
#   wk_train_q3.sh <R>            -> ~/wk_alf_q3/4b_r<R>/final_skills.md
#   SMOKE=2 ITERS=1 wk_train_q3.sh 0     quick check (2 games per split)
set -uo pipefail
R=$1; TGT=Qwen/Qwen3-4B; OPT=Qwen/Qwen3.6-27B
H=$HOME/t1_mq/wikiskill_alf; WK=$HOME/wikiskill_adil/wikiskill; SO=$HOME/skillopt_work/SkillOpt
PY=$SO/.venv/bin/python; OUT=$HOME/wk_alf_q3; mkdir -p $OUT/logs
export HF_HUB_OFFLINE=1 PATH=$HOME/skillopt_work/vllm_env/bin:$PATH ALFWORLD_DATA=$HOME/.cache/alfworld PYTHONUNBUFFERED=1
export WK_DIR=$WK SKILLOPT_DIR=$SO WIKISKILL_WORKERS=${WORKERS:-48} TARGET_THINKING=1 OPT_THINKING=1
tag=4b_r$R${SMOKE:+_smoke}; ws=$OUT/$tag
[ -f $ws/DONE ] && { echo "[wk q3] $tag exists"; exit 0; }
# the vector test games go before the repeat runs (2026-12-25); then wait until both GPUs are free again
[ -z "${SMOKE:-}" ] && [ $R != 1 ] && [ ! -f $HOME/alf_distill/q3_4b/VEC_TESTS_DONE ] && {
  bash $HOME/alf_distill/code_q3/vec_tests.sh
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<=2000' | wc -l)" -lt 2 ]; do sleep 30; done; }
free_port() { while :; do p=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$p\$" || { echo $p; return; }; done; }
PT=$(free_port); PO=$(free_port); while [ "$PO" = "$PT" ]; do PO=$(free_port); done
CUDA_VISIBLE_DEVICES=0 VLLM_CACHE_ROOT=/dev/shm/$USER-wkt vllm serve $TGT --port $PT --max-model-len 40960 \
  --gpu-memory-utilization 0.9 --enable-prefix-caching --attention-backend FLASHINFER --max-num-seqs 128 \
  --reasoning-parser qwen3 > $OUT/logs/vllm_target_$tag.log 2>&1 &
ST=$!
CUDA_VISIBLE_DEVICES=1 VLLM_CACHE_ROOT=/dev/shm/$USER-wko vllm serve $OPT --port $PO --max-model-len 131072 \
  --gpu-memory-utilization 0.92 --enable-prefix-caching --attention-backend FLASHINFER --max-num-seqs 32 \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml > $OUT/logs/vllm_opt_$tag.log 2>&1 &
SOP=$!
trap 'kill $ST $SOP 2>/dev/null; wait $ST $SOP 2>/dev/null' EXIT
for p in $PT $PO; do
  for i in $(seq 1 240); do curl -sf localhost:$p/health >/dev/null && break; sleep 5; done
  curl -sf localhost:$p/health >/dev/null || { echo "[wk q3] server $p failed"; exit 1; }
done
export TARGET_URL=http://127.0.0.1:$PT/v1 TARGET_MODEL=$TGT OPT_URL=http://127.0.0.1:$PO/v1 OPT_MODEL=$OPT
[ -s $ws/tasks.json ] || $PY $WK/tools/new_ws.py $ws alf --split $SO/data/alfworld_split_v140 ${SMOKE:+--smoke $SMOKE} || exit 1
echo "[wk q3] evolve $tag start $(date '+%F %T')"
$PY $H/runner_alf.py $ws --iters ${ITERS:-8} > $OUT/logs/evolve_$tag.log 2>&1
rc=$?; echo "[wk q3] evolve $tag rc=$rc $(grep '^done:' $OUT/logs/evolve_$tag.log) $(date '+%F %T')"
[ $rc = 0 ] && $PY $WK/tools/export_skill.py $ws $ws/final_skills.md && date > $ws/DONE
