#!/bin/bash
# Learning-rate choice: 100 steps per rate, scored on the dev games only (no held-out score, no games played).
# Two rates per GPU, one after the other.   probes.sh [round]   -> out/lr_*/log.json
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_distill/q3_4b
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
one() {  # gpu, rate for vectors/soft prompts, rate for attention modules
  [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ] && { log "lr $2 GPU $1 busy"; return 1; }
  CUDA_VISIBLE_DEVICES=$1 $HOME/skillopt_work/vllm_env/bin/python $D/train.py skill \
    vecall,soft1,soft8,soft32,soft128,xattn32:$3,constq32:$3 $2 100 lr_$2 --accum 8 --eval_every 50 > $P/logs/lr_$2.log 2>&1
  local rc=$?; log "lr $2 (attention $3) rc=$rc"; sleep 10; return $rc
}
log "lr tests start ${1:-1}"
if [ "${1:-1}" = 1 ]; then
  ( one 0 0.003 0.0003; one 0 0.03 0.003 ) & ( one 1 0.01 0.001; one 1 0.1 0.01 ) & wait; N="0.003 0.01 0.03 0.1"
else                                               # round 2: the best rate of round 1 was the highest one for all variants
  one 0 0.3 0.03 & one 1 1.0 0.1 & wait; N="0.3 1.0"
fi
for r in $N; do grep -q DONE $P/logs/lr_$r.log || { log "LR_FAILED round ${1:-1}"; exit 1; }; done
log "LR_DONE round ${1:-1}"
