#!/bin/bash
# Step vectors with the task type read from the prompt's task line (STEP_GATE=text) instead of the learned gate,
# which was right on only 52-66% of held-out steps (2026-12-19). Same step.pt (vectors, layer, m) as run_alf_step.sh.
#   run_alf_step_text.sh <gpu> <size>  -> outputs alf_steptest_<size>_<cfg>_text, "alf_steptext" lines in jobs.txt
set -uo pipefail
G=$1; S=$2
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_emb/step/$S; W=$HOME/skillopt_work
log() { echo "$(date '+%F %T') $*" | tee -a $HOME/t1_mq/jobs.txt; }
gpu_free() { while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 300; done; }
hasB=$(python3 -c "import json;print(1 if json.load(open('$P/build.json'))['chosen']['B'] else 0)")
if [ $hasB = 1 ]; then CFGS=("A 0" "AB 0" "AB 3"); else CFGS=("A 0" "A 3"); fi
for cfg in "${CFGS[@]}"; do
  set -- $cfg; M=$1; SH=$2; N=alf_steptest_${S}_${M}; [ $SH != 0 ] && N=${N}wrong; N=${N}_text
  gpu_free; log "alf_steptext test $S $N start"
  STEP_GATE=text bash $D/step_eval.sh $S $G $P/step.pt $M $SH $N > $HOME/alf_emb/logs/$N.log 2>&1
  log "alf_steptext test $S $N rc=$? $(python3 -c "import json;print(round(100*json.load(open('$W/outputs/$N/eval_summary.json'))['hard'],1))" 2>/dev/null) stats $(cat $W/outputs/$N/step_stats.json 2>/dev/null)"
done
log "ALF_STEPTEXT_DONE $S"
