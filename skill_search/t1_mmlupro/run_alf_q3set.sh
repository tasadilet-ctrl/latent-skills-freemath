#!/bin/bash
# ALFWorld table for Qwen3-4B / Qwen3-8B / Qwen3.6-27B (2026-12-22). Every skill is TRAINED with Qwen3-4B playing and
# Qwen3.6-27B editing, then TESTED on all three (alf_eval.sh: SkillOpt runner, thinking on, T 1.0, 134 test games).
#   so   = SkillOpt, outputs/alf_fix_4b_r1 (2026-11-27, exactly this model pair)     init = its starting skill
#   wk   = WikiSkill, wk_train_q3.sh        none = no skill
# Existing cells are reused by symlink: 4b none, 8b none, 4b so.
#   run_alf_q3set.sh    -> outputs alf_q3test_<size>_<skill>, "alf_q3 ..." lines in jobs.txt. Restartable.
set -uo pipefail
cd "$(dirname "$0")"
O=$HOME/skillopt_work/outputs; K=skills_alf_q3; mkdir -p $K
export THINK=enabled
: > $K/none.md; cp skills_alf_fix/4b_r1.md $K/so.md
cp $HOME/skillopt_work/SkillOpt/skillopt/envs/alfworld/skills/initial.md $K/init.md
ln -sfn alf_base_4b_think_s1 $O/alf_q3test_4b_none; ln -sfn alf_base_8b_think_s1 $O/alf_q3test_8b_none
ln -sfn alf_fixtest_4b_r1 $O/alf_q3test_4b_so
log() { echo "$(date '+%F %T') $*" | tee -a jobs.txt; }
wait_gpu() { while [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 60; done; }
t() {  # <gpu> <size> <skill>
  local n=alf_q3test_$2_$3
  [ -s $O/$n/eval_summary.json ] && { log "alf_q3 test $2 $3 exists"; return; }
  wait_gpu $1; log "alf_q3 test $2 $3 start gpu$1"
  bash alf_eval.sh $2 $K/$3.md $n $1 >> logs_alf_q3.log 2>&1
  log "alf_q3 test $2 $3 rc=$? $(tr -d '\n ' < $O/$n/eval_summary.json 2>/dev/null | grep -o '"hard":[0-9.]*')"
}
log "ALF_Q3 start"
( t 0 27b none; t 0 27b so ) & ( sleep 45; t 1 8b so; t 1 27b init; t 1 4b init ) & wait
( t 0 8b init ) ; log "ALF_Q3_SKILLOPT_TESTS_DONE"
wait_gpu 0; wait_gpu 1; log "alf_q3 wiki train start"
bash wk_train_q3.sh 1 >> logs_alf_q3.log 2>&1; log "alf_q3 wiki train rc=$? $(grep '^done:' $HOME/wk_alf_q3/logs/evolve_4b_r1.log 2>/dev/null)"
[ -s $HOME/wk_alf_q3/4b_r1/final_skills.md ] || { log "ALF_Q3_FAILED wiki"; exit 1; }
cp $HOME/wk_alf_q3/4b_r1/final_skills.md $K/wk.md
( t 0 27b wk ) & ( sleep 45; t 1 4b wk; t 1 8b wk ) & wait
log "ALF_Q3_DONE"
