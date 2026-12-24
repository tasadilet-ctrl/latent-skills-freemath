#!/bin/bash
# Short GPU trial of train.py on the real pairs: memory, speed, finite losses. Not a result.
#   trial.sh    waits for relabel.sh to finish, then for a free GPU
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_distill/q3_4b
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
while pgrep -u $USER -f "bash relabel.sh" >/dev/null; do sleep 10; done
[ "$(wc -l < $P/pairs_skill.jsonl)" = "$(wc -l < $P/pairs_placebo.jsonl)" ] && grep -q "ALF_DISTILL_PAIRS_DONE" $P/logs/relabel.log || { log "TRIAL_FAILED: teacher replies incomplete"; exit 1; }
G=
while [ -z "$G" ]; do
  G=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, '$2<2000{print $1; exit}'); [ -z "$G" ] && sleep 30
done
log "trial start gpu$G"
CUDA_VISIBLE_DEVICES=$G $HOME/skillopt_work/vllm_env/bin/python $D/train.py skill vecall,soft32,soft128,xattn32:0.003,constq32:0.003 0.01 10 trial \
  --accum 8 --eval_every 10 --n_dev 16 --held 8 > $P/logs/trial.log 2>&1
rc=$?; [ $rc = 0 ] && log "TRIAL_DONE" || log "TRIAL_FAILED rc=$rc"
