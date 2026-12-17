#!/bin/bash
# ALFWorld STEP vectors (Rakhat's step-vector recipe), one model on one GPU (2026-12-17):
#   1. step_collect.sh  play train + valid_seen with the text skill and without, logging every prompt/reply
#   2. step_build.py    per-task-type vectors A (at '<action>') and B (reasoning tokens), gate, layer/m by fidelity
#   3. step_eval.sh     134 test games: A (Rakhat's design), AB (+ reasoning step), AB wrong-type control (shift 3)
#   run_alf_step.sh <gpu> <size> <skill.md>   -> outputs alf_steptest_<size>_{A,AB,ABwrong}, "alf_step" lines in jobs.txt
set -uo pipefail
G=$1; S=$2; SK=$3
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_emb/step/$S; W=$HOME/skillopt_work
declare -A HF=([q4b]=Qwen/Qwen3.5-4B [q9b]=Qwen/Qwen3.5-9B [q27b]=Qwen/Qwen3.8-27B)
export MODEL=${HF[$S]} HF_HUB_OFFLINE=1
log() { echo "$(date '+%F %T') $*" | tee -a $HOME/t1_mq/jobs.txt; }
gpu_free() { while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 300; done; }
mkdir -p $P $HOME/alf_emb/logs
gpu_free; log "alf_step $S collect start gpu$G skill=$SK"
bash $D/step_collect.sh $G $S $SK > $HOME/alf_emb/logs/stepcol_$S.log 2>&1 || { log "ALF_STEP_FAILED $S collect"; exit 1; }
if [ ! -s $P/step.pt ]; then
  gpu_free; log "alf_step $S build start"
  CUDA_VISIBLE_DEVICES=$G $W/vllm_env/bin/python $D/step_build.py $P $W/outputs > $HOME/alf_emb/logs/stepbuild_$S.log 2>&1 \
    || { log "ALF_STEP_FAILED $S build"; exit 1; }
fi
log "alf_step $S built $(python3 -c "import json;b=json.load(open('$P/build.json'));print('gate', {k: round(v,3) for k,v in b['gate_acc'].items()}, 'chosen', b['chosen'])")"
for cfg in "A 0" "AB 0" "AB 3"; do
  set -- $cfg; M=$1; SH=$2; N=alf_steptest_${S}_$M; [ $SH != 0 ] && N=${N}wrong
  if python3 -c "import json,sys;c=json.load(open('$P/build.json'))['chosen'];sys.exit(0 if all(c[k] for k in '$M') else 1)"; then
    gpu_free; log "alf_step test $S $N start"
    bash $D/step_eval.sh $S $G $P/step.pt $M $SH $N > $HOME/alf_emb/logs/$N.log 2>&1
    log "alf_step test $S $N rc=$? $(cat $W/outputs/$N/eval_summary.json 2>/dev/null | head -c 120) stats $(cat $W/outputs/$N/step_stats.json 2>/dev/null)"
  else
    log "alf_step test $S $N SKIPPED (no usable setting)"
  fi
done
log "ALF_STEP_DONE $S"
