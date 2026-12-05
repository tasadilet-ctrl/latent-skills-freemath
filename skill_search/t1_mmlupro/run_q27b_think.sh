#!/bin/bash
# Qwen3.8-27B SkillOpt with player thinking ON (the row run_alf_q35.sh did not reach; 2026-12-05).
# 1. now: the no-skill test on GPU 1 (free while run_alf_q35off.sh tests on GPU 0)
# 2. after run_alf_q35off.sh is done: training + test via run_alf_q35.sh (needs both GPUs; skips the finished no-skill test)
set -uo pipefail
cd "$(dirname "$0")"
log() { echo "$(date '+%F %T') $*" | tee -a jobs.txt; }
W=$HOME/skillopt_work
n=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$n" -le 2000 ] || { log "Q27B_THINK GPU1 busy ($n MiB), not started"; exit 1; }
log "Q27B_THINK start: no-skill test on GPU1"
bash alf_eval.sh q27b skills_alf_q35/none.md alf_q35test_q27b_none 1 >> logs_alf_test.log 2>&1
log "alf_q35 test q27b none rc=$? $(cat $W/outputs/alf_q35test_q27b_none/eval_summary.json 2>/dev/null | tr -d '\n ' | cut -c1-200)"
until grep -q "ALF_Q35OFF_DONE" jobs.txt; do sleep 300; done
exec bash run_alf_q35.sh 1 1 q27b
