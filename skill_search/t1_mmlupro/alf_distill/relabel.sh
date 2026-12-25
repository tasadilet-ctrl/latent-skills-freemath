#!/bin/bash
# Stage 2 driver: after both collection arms, one vLLM server writes the skill and the placebo teacher replies.
#   relabel.sh <gpu>
set -uo pipefail
G=$1; D=$(cd "$(dirname "$0")" && pwd); W=$HOME/skillopt_work; SZ=${ALF_DISTILL_SIZE:-4b}; P=$HOME/alf_distill/q3_$SZ
export HF_HUB_OFFLINE=1 PATH=$W/vllm_env/bin:$PATH
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
[ -e $P/collect_skill.done ] && [ -e $P/collect_none.done ] || { log "relabel: collection not finished"; exit 1; }
[ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ] && { log "relabel: GPU $G busy"; exit 1; }
while :; do PT=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$PT\$" || break; done
CUDA_VISIBLE_DEVICES=$G VLLM_CACHE_ROOT=/dev/shm/$USER-alf-$G vllm serve Qwen/Qwen3-${SZ^^} --port $PT --max-model-len 40960 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching --attention-backend FLASHINFER --max-num-seqs 256 > $P/logs/relabel_server.log 2>&1 &
ST=$!; trap 'kill $ST 2>/dev/null; wait $ST 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf localhost:$PT/health >/dev/null && break; sleep 10; done
curl -sf localhost:$PT/health >/dev/null || { log "relabel: server failed"; exit 1; }
for t in skill placebo; do
  log "relabel $t start"; python $D/relabel.py $t http://localhost:$PT > $P/logs/relabel_$t.log 2>&1
  rc=$?; log "relabel $t rc=$rc $(tail -n 1 $P/logs/relabel_$t.log)"; [ $rc = 0 ] || exit 1
done
log "ALF_DISTILL_PAIRS_DONE"
