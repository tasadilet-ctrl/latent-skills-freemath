#!/bin/bash
# One ALFWorld SkillOpt row on ONE GPU (2026-12-07): training with alf_train1.sh (both models on the same GPU, see
# swap_proxy.py), then the test of the best skill on the same GPU. Same settings and names as run_alf_q35.sh (tag q35,
# player thinking on) / run_alf_q35off.sh (tag q35off, thinking off); two of these can run at once, one per GPU.
#   run_alf_1gpu.sh <gpu> <q35|q35off> <size> <R>
set -uo pipefail
cd "$(dirname "$0")"
G=$1; TAG=$2; s=$3; R=$4
W=$HOME/skillopt_work
export SKILLOPT_HIDE_THINK=1 OPT_MODEL=Qwen/Qwen3.8-27B
case $TAG in q35) export THINK=enabled; TT=q35test ;; q35off) export THINK=disabled; TT=q35offtest ;; *) exit 2 ;; esac
UP=$(echo $TAG | tr a-z A-Z)
log() { echo "$(date '+%F %T') $*" | tee -a jobs.txt; }
gpu_free() {  # this GPU holds <= 2000 MiB (nobody else, none of our leftovers)
  while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 300; done
}
mkdir -p skills_alf_$TAG
name=alf_${TAG}_${s}_r$R; out=$W/outputs/$name
if [ ! -s $out/summary.json ]; then
  gpu_free; log "alf_$TAG train1 $s r$R start gpu$G"
  RUN_NAME=$name bash alf_train1.sh $s $R $G env.split_dir=data/alfworld_split_v140 env.workers=48 env.max_api_workers=96 \
    >> train_driver.log 2>&1
  log "alf_$TAG train1 $s r$R rc=$?"
fi
[ -s $out/best_skill.md ] || { log "ALF_${UP}_TRAIN_FAILED $s r$R"; exit 1; }
grep -v "SLOW_UPDATE_\(START\|END\)" $out/best_skill.md > skills_alf_$TAG/${s}_r$R.md
gpu_free; bash alf_eval.sh $s skills_alf_$TAG/${s}_r$R.md alf_${TT}_${s}_r$R $G >> logs_alf_test.log 2>&1
log "alf_$TAG test $s r$R rc=$? $(cat $W/outputs/alf_${TT}_${s}_r$R/eval_summary.json 2>/dev/null | tr -d '\n ' | cut -c1-200)"
log "ALF_${UP}_1GPU_DONE $s r$R"
