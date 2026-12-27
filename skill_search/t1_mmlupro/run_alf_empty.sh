#!/bin/bash
# SkillOpt starting from an EMPTY skill (alf_distill/PROTOCOL_ALFWORLD.md): three training runs, each tested once on the three models.
# Same script, split, seeds and settings as alf_fix_4b_r{1,2,3}; the only change is env.skill_init. Restartable. Needed before
# SkillOpt and WikiSkill can be ranked, because WikiSkill starts from nothing.   run_alf_empty.sh
set -uo pipefail
cd "$(dirname "$0")"
O=$HOME/skillopt_work/outputs; K=$PWD/skills_alf_q3; PLAY=$HOME/alf_distill/code_q3/play.sh
log() { echo "$(date '+%F %T') $*" | tee -a jobs.txt; }
free2() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<=2000' | wc -l)" -lt 2 ]; do sleep 60; done; }
E0=$K/empty.md; : > $E0
log "ALF_EMPTY start"
for R in 1 2 3; do
  N=alf_empty_4b_r$R; F=$K/soe_r$R.md
  if [ ! -s $O/$N/summary.json ]; then
    free2; log "alf_empty r$R train start"
    SKILLOPT_HIDE_THINK=1 RUN_NAME=$N bash alf_train.sh 4b $R env.split_dir=data/alfworld_split_v140 env.workers=48 env.max_api_workers=96 env.skill_init=$E0 >> train_driver.log 2>&1
    rc=$?; log "alf_empty r$R train rc=$rc"
  fi
  [ -s $O/$N/summary.json ] && [ -f $O/$N/best_skill.md ] || { log "ALF_EMPTY_FAILED r$R: no trained skill"; continue; }
  grep -v "SLOW_UPDATE_\(START\|END\)" $O/$N/best_skill.md > $F
  free2; log "alf_empty tests r$R start"
  ( bash $PLAY 27b 0 valid_unseen text alf_q3test_27b_soe_r$R=$F ) & ( for m in 4b 8b; do bash $PLAY $m 1 valid_unseen text alf_q3test_${m}_soe_r$R=$F; done ) & wait
  log "ALF_EMPTY_RUN_DONE r$R cells $(ls $O/alf_q3test_{4b,8b,27b}_soe_r$R/eval_summary.json 2>/dev/null | wc -l)/3"
done
log "ALF_EMPTY_DONE"
