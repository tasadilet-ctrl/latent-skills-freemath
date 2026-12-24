#!/bin/bash
# Full training: two passes over the fit states (5881 / 8 per step = 735 steps each), rates chosen by probes.sh on dev.
# GPU 0 learns from the skill text, GPU 1 from the irrelevant text (control; same variants, rates and length).
# Both are scored on the held-out games against the SKILL text. No game is played.   full.sh  -> out/full_{skill,placebo}
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_distill/q3_4b
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
V=vecall:0.3,soft1:1.0,soft8:1.0,soft32:1.0,soft128:0.3,xattn32:0.03,constq32:0.03
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
one() {  # gpu, teacher
  [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ] && { log "full $2 GPU $1 busy"; return 1; }
  CUDA_VISIBLE_DEVICES=$1 $HOME/skillopt_work/vllm_env/bin/python $D/train.py $2 $V 0.3 1470 full_$2 \
    --accum 8 --eval_every 147 --held 240 > $P/logs/full_$2.log 2>&1
  local rc=$?; log "full $2 rc=$rc"; return $rc
}
log "full training start"
one 0 skill & a=$!; one 1 placebo & b=$!
wait $a; ra=$?; wait $b; rb=$?
[ $ra = 0 ] && [ $rb = 0 ] && log "FULL_DONE" || log "FULL_FAILED skill=$ra placebo=$rb"
