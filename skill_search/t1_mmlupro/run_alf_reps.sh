#!/bin/bash
# Independent repeats for the ALFWorld table (alf_distill/PROTOCOL_ALFWORLD.md, 2026-12-24): training runs 2 and 3 of SkillOpt and
# WikiSkill (Qwen3-4B player, Qwen3.6-27B editor, scripts and settings of run 1), each tested once on the three models;
# no skill and the starting skill get passes 2 and 3. Restartable. Starts after val_games.sh.
set -uo pipefail
cd "$(dirname "$0")"
W=$HOME/skillopt_work; O=$W/outputs; K=skills_alf_q3; PLAY=$HOME/alf_distill/code_q3/play.sh
log() { echo "$(date '+%F %T') $*" | tee -a jobs.txt; }
free2() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<=2000' | wc -l)" -lt 2 ]; do sleep 60; done; }
# vector runs go first: wait for seeds.sh, then up to 60 min for vec_tests.sh to begin, then until it ends
busy() { pgrep -u $USER -f "bash (val_games|seeds|vec_tests).sh" >/dev/null; }
idle=0; while [ $idle -lt 60 ]; do busy && idle=0 || idle=$((idle + 1)); [ -f $HOME/alf_distill/q3_4b/VEC_TESTS_DONE ] && ! busy && break; sleep 60; done
log "ALF_REPS start"
tests() {  # r: all cells of repeat r, 27B on GPU 0, 4B then 8B on GPU 1
  local c="" m; for a in none init so wk; do [ $a = none ] && f=none || f=$PWD/$K/$a$([ $a = init ] || echo _r$1).md; [ $f = none ] || [ -s $f ] && c="$c $a:$f"; done
  cells() { for x in $c; do echo -n "alf_q3test_$1_${x%%:*}_r$2=${x#*:} "; done; }
  ( bash $PLAY 27b 0 valid_unseen text $(cells 27b $1) ) & ( bash $PLAY 4b 1 valid_unseen text $(cells 4b $1); bash $PLAY 8b 1 valid_unseen text $(cells 8b $1) ) & wait
}
for R in 2 3; do
  if [ ! -s $O/alf_fix_4b_r$R/summary.json ]; then
    free2; log "alf_reps so r$R train start"
    SKILLOPT_HIDE_THINK=1 RUN_NAME=alf_fix_4b_r$R bash alf_train.sh 4b $R env.split_dir=data/alfworld_split_v140 env.workers=48 env.max_api_workers=96 >> train_driver.log 2>&1
    log "alf_reps so r$R train rc=$?"
  fi
  [ -s $O/alf_fix_4b_r$R/best_skill.md ] && grep -v "SLOW_UPDATE_\(START\|END\)" $O/alf_fix_4b_r$R/best_skill.md > $K/so_r$R.md
  if [ ! -f $HOME/wk_alf_q3/4b_r$R/DONE ]; then
    free2; log "alf_reps wk r$R train start"; bash wk_train_q3.sh $R >> logs_alf_q3.log 2>&1; log "alf_reps wk r$R train rc=$?"
  fi
  [ -s $HOME/wk_alf_q3/4b_r$R/final_skills.md ] && cp $HOME/wk_alf_q3/4b_r$R/final_skills.md $K/wk_r$R.md
  free2; log "alf_reps tests r$R start"; tests $R
  log "ALF_REPS_RUN_DONE r$R cells $(ls $O/alf_q3test_{4b,8b,27b}_{none,init,so,wk}_r$R/eval_summary.json 2>/dev/null | wc -l)/12"
done
log "ALF_REPS_DONE"
