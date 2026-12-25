#!/bin/bash
# Context distillation, stage 1 (2026-12-22): play the 420 new TRAINING games once with (skill) or without (none) the
# text skill through alf_emb/record_proxy.py. Same runner and sampling settings as the test cells.
# The runner steps all its games in lockstep, so one 16k-token ramble stalls a whole batch: the games are played as
# 14 independent shards of 30 (7 at a time) with replies capped at 4096 tokens (test cells: 16384; 0-3% are longer).
# Thinking ON, as in the test cells. Needs $P/skill.md and make_split.py's shards.
#   collect.sh <gpu> <skill|none>   -> ~/alf_distill/q3_4b/rec_<arm>.jsonl, "alf_distill" lines in ~/t1_mq/jobs.txt
set -uo pipefail
G=$1; ARM=$2
SZ=${ALF_DISTILL_SIZE:-4b}; D=$(cd "$(dirname "$0")" && pwd); W=$HOME/skillopt_work; P=$HOME/alf_distill/q3_$SZ; E=$HOME/alf_emb
TARGET=Qwen/Qwen3-${SZ^^}; NAME=alf_distill_q3_${SZ}_$ARM; OUT=$W/outputs/$NAME; REC=$P/rec_$ARM.jsonl
export HF_HUB_OFFLINE=1 PATH=$W/vllm_env/bin:$PATH ALFWORLD_DATA=$HOME/.cache/alfworld
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
[ -e $P/collect_$ARM.done ] && { log "collect $ARM exists"; exit 0; }
[ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ] && { log "collect $ARM: GPU $G busy"; exit 1; }
mkdir -p $P/logs; [ -s $P/skill.md ] && [ -d $P/shards ] || { log "collect $ARM: no skill.md or shards in $P"; exit 1; }
: > $P/empty_skill.md
[ $ARM = skill ] && SKF=$P/skill.md || SKF=$P/empty_skill.md
free_port() { while :; do p=$((20000 + RANDOM % 20000)); ss -ltn | awk '{print $4}' | grep -q ":$p\$" || { echo $p; return; }; done; }
PT=$(free_port)
CUDA_VISIBLE_DEVICES=$G VLLM_CACHE_ROOT=/dev/shm/$USER-alf-$G vllm serve $TARGET --port $PT --max-model-len 40960 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching --attention-backend FLASHINFER --max-num-seqs 256 \
  > $P/logs/collect_${ARM}_server.log 2>&1 &
ST=$!; PX=
trap 'kill $ST $PX 2>/dev/null; wait $ST 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf localhost:$PT/health >/dev/null && break; sleep 10; done
curl -sf localhost:$PT/health >/dev/null || { log "collect $ARM: server failed"; exit 1; }
rm -f $OUT/../${NAME}_s*/eval_summary.json; : > $REC
PP=$(free_port); python $E/code/record_proxy.py $PP http://localhost:$PT $REC > $P/logs/collect_${ARM}_proxy.log 2>&1 &
PX=$!
for i in $(seq 1 30); do curl -sf localhost:$PP/health >/dev/null && break; sleep 2; done
export TARGET_QWEN_CHAT_BASE_URL=http://localhost:$PP/v1 TARGET_QWEN_CHAT_MODEL=$TARGET
export TARGET_QWEN_CHAT_TEMPERATURE=1.0 TARGET_QWEN_CHAT_MAX_TOKENS=4096 TARGET_QWEN_CHAT_TIMEOUT_SECONDS=900
shard() {
  k=$1; O=$W/outputs/${NAME}_s$k
  (cd $W/SkillOpt && .venv/bin/python scripts/eval_only.py --config configs/alfworld/default.yaml --skill $SKF \
    --split train --target_backend qwen_chat --optimizer_backend qwen_chat --target_model $TARGET --optimizer_model $TARGET \
    --out_root $O --cfg-options env.split_dir=$P/shards/$k model.target_qwen_chat_temperature=1.0 \
    model.target_qwen_chat_thinking_mode=enabled env.workers=30 env.max_api_workers=30 \
    env.max_completion_tokens=4096 > $P/logs/collect_${ARM}_s$k.log 2>&1)
  echo "shard $k rc=$? $(date '+%T')"
}
log "collect $ARM start (14 shards)"
for wave in "00 01 02 03 04 05 06" "07 08 09 10 11 12 13"; do
  pids=(); for k in $wave; do shard $k & pids+=($!); done; wait "${pids[@]}"
done
ok=$(ls $W/outputs/${NAME}_s*/eval_summary.json 2>/dev/null | wc -l)
log "collect $ARM finished shards $ok/14 steps $(wc -l < $REC)"
[ $ok = 14 ] && touch $P/collect_$ARM.done
