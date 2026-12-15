#!/bin/bash
# Comparability step 1 (2026-12-09): test skills in ONE runner. SkillOpt's runner (alf_eval.sh = eval_only.py), player
# thinking OFF (as WikiSkill and the SkillOpt-off column), same 134 valid_unseen games, T 1.0, up to 50 actions:
#   wk   = WikiSkill's final skill (~/wk_alf/<s>_r1/final_skills.md), removing the runner difference
#   init = SkillOpt's hand-written starting skill (skillopt/envs/alfworld/skills/initial.md) alone: how much of
#          SkillOpt's gain was given to it before training
# Two lanes, one per GPU; each test waits until its GPU holds <= 2000 MiB.
#   run_alf_xrunner.sh            -> outputs alf_q35offtest_<q>_{wk,init}, log lines "alf_xrun ..." in jobs.txt
set -uo pipefail
cd "$(dirname "$0")"
W=$HOME/skillopt_work
export THINK=disabled
mkdir -p skills_alf_xrun
for s in 4b 9b 27b; do cp ~/wk_alf/${s}_r1/final_skills.md skills_alf_xrun/wk_q$s.md; done
cp $W/SkillOpt/skillopt/envs/alfworld/skills/initial.md skills_alf_xrun/init.md
log() { echo "$(date '+%F %T') $*" | tee -a jobs.txt; }
one() {  # <gpu> <size> <wk|init>
  local G=$1 q=$2 k=$3 sk
  [ $k = wk ] && sk=skills_alf_xrun/wk_$q.md || sk=skills_alf_xrun/init.md
  while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 300; done
  log "alf_xrun test $q $k start gpu$G"
  bash alf_eval.sh $q $sk alf_q35offtest_${q}_$k $G >> logs_alf_test.log 2>&1
  log "alf_xrun test $q $k rc=$? $(cat $W/outputs/alf_q35offtest_${q}_$k/eval_summary.json 2>/dev/null | tr -d '\n ' | cut -c1-200)"
}
log "ALF_XRUN start"
( one 0 q27b wk; one 0 q4b wk; one 0 q4b init ) &
( sleep 60; one 1 q27b init; one 1 q9b wk; one 1 q9b init ) &
wait
log "ALF_XRUN_DONE"
