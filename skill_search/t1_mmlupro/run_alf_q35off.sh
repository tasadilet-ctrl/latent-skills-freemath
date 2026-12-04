#!/bin/bash
# ALFWorld SkillOpt with the fix, PLAYER THINKING OFF (2026-12-03; same as run_alf_q35.sh otherwise, which had thinking on).
# Thinking off matches the WikiSkill ALFWorld runs (Adil's runner.py default), so both methods share one setting.
# As run_alf_fix.sh: SKILLOPT_HIDE_THINK=1, validation = all 140 valid_seen games,
# batch 40, 4 epochs, T 1.0) on the WikiSkill models (2026-11-30):
#   players Qwen3.5-4B / Qwen3.5-9B / Qwen3.8-27B, editor Qwen3.8-27B (same editor as the WikiSkill ALFWorld runs).
# Per model: no-skill test, training, then test of the best skill (134 valid_unseen games). Restartable.
#   run_alf_q35off.sh <first run> <last run> [sizes]     sizes default: q4b q9b q27b
set -uo pipefail
cd "$(dirname "$0")"
W=$HOME/skillopt_work
export SKILLOPT_HIDE_THINK=1 OPT_MODEL=Qwen/Qwen3.8-27B THINK=disabled
mkdir -p skills_alf_q35off; : > skills_alf_q35off/none.md
R1=$1; R2=$2; shift 2; SIZES="${*:-q4b q9b q27b}"
log() { echo "$(date '+%F %T') $*" | tee -a jobs.txt; }
gpus_free() {
  while :; do
    n=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 <= 2000' | wc -l)
    [ "$n" -ge 2 ] && return; sleep 300
  done
}
log "ALF_Q35OFF start $R1-$R2 $SIZES"
for R in $(seq $R1 $R2); do
  for s in $SIZES; do
    if [ "$R" = "$R1" ]; then
      gpus_free; bash alf_eval.sh $s skills_alf_q35off/none.md alf_q35offtest_${s}_none 0 >> logs_alf_test.log 2>&1
      log "alf_q35off test $s none rc=$? $(cat $W/outputs/alf_q35offtest_${s}_none/eval_summary.json 2>/dev/null | tr -d '\n ' | cut -c1-200)"
    fi
    name=alf_q35off_${s}_r$R; out=$W/outputs/$name
    if [ ! -s $out/summary.json ]; then
      gpus_free; log "alf_q35off train $s r$R start"
      RUN_NAME=$name bash alf_train.sh $s $R env.split_dir=data/alfworld_split_v140 env.workers=48 env.max_api_workers=96 \
        >> train_driver.log 2>&1
      log "alf_q35off train $s r$R rc=$?"
    fi
    [ -s $out/best_skill.md ] || { log "ALF_Q35OFF_TRAIN_FAILED $s r$R"; continue; }
    grep -v "SLOW_UPDATE_\(START\|END\)" $out/best_skill.md > skills_alf_q35off/${s}_r$R.md
    gpus_free; bash alf_eval.sh $s skills_alf_q35off/${s}_r$R.md alf_q35offtest_${s}_r$R 0 >> logs_alf_test.log 2>&1
    log "alf_q35off test $s r$R rc=$? $(cat $W/outputs/alf_q35offtest_${s}_r$R/eval_summary.json 2>/dev/null | tr -d '\n ' | cut -c1-200)"
  done
  log "ALF_Q35OFF_RUN_DONE r$R"
done
log "ALF_Q35OFF_DONE $R1-$R2"
