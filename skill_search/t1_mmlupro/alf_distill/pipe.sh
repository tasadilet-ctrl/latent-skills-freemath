#!/bin/bash
# Trained vectors for another player model, up to the held-out scores (no validation or test game is played).
#   ALF_DISTILL_SIZE=8b bash pipe.sh        restartable; every step is skipped when its output exists
#   ALF_GPUS=1 ...                          use only this GPU (default "0 1"); same steps and settings, one after another
# Same skill text, same 420 training games, same versions as chosen on Qwen3-4B (vecall, xattn32, soft128; constq32 = fixed-query
# control). New for this model: its own games, teacher replies and learning rates. One grid of five rates for skill and
# irrelevant text alike, 100 steps, dev games. Then three seeds each, 1470 steps.
set -uo pipefail
read -ra GP <<< "${ALF_GPUS:-0 1}"; G0=${GP[0]}; SZ=$ALF_DISTILL_SIZE; [ $SZ = 8b ] || { echo "only 8b is set up"; exit 1; }
D=$(cd "$(dirname "$0")" && pwd); A=$HOME/alf_distill; P=$A/q3_$SZ; PY=$HOME/skillopt_work/vllm_env/bin/python
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
log() { echo "$(date '+%F %T') alf_distill $SZ $*" | tee -a $HOME/t1_mq/jobs.txt; }
die() { log "PIPE_FAILED $*"; exit 1; }
gfree() { while [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 20; done; }
mkdir -p $P/logs $P/out
for x in games.json split shards skill.md; do [ -e $P/$x ] || cp -r $A/q3_4b/$x $P/ || die "copy $x"; done
log "pipe start, GPU ${GP[*]}"
while pgrep -u $USER -f "collect.sh [01] (skill|none)$" > /dev/null; do sleep 20; done  # a collection left running by a stopped pipe
if [ ${#GP[@]} = 1 ]; then
  for a in none skill; do [ -e $P/collect_$a.done ] || { gfree $G0; bash $D/collect.sh $G0 $a >> $P/logs/collect.log 2>&1; }; done
else
  gfree 0; gfree 1
  bash $D/collect.sh 0 skill >> $P/logs/collect.log 2>&1 & bash $D/collect.sh 1 none >> $P/logs/collect.log 2>&1 & wait
fi
[ -e $P/collect_skill.done ] && [ -e $P/collect_none.done ] || die collect
gfree $G0
grep -qs ALF_DISTILL_PAIRS_DONE $P/logs/relabel.log || bash $D/relabel.sh $G0 >> $P/logs/relabel.log 2>&1 || die relabel
run() {  # gpu teacher variants steps tag extra...
  local g=$1 t=$2 v=$3 n=$4 tag=$5; shift 5; [ -f $P/out/$tag/OK ] && return 0; gfree $g
  CUDA_VISIBLE_DEVICES=$g $PY $D/train.py $t $v 0.3 $n $tag --accum 8 "$@" > $P/logs/$tag.log 2>&1
  local rc=$?; log "$tag rc=$rc"; [ $rc = 0 ] && touch $P/out/$tag/OK; return $rc
}
RV=(0.01 0.03 0.1 0.3 1.0); RA=(0.001 0.003 0.01 0.03 0.1); J=()
for i in 0 1 2 3 4; do
  J+=("skill vecall:${RV[$i]},soft128:${RV[$i]},xattn32:${RA[$i]},constq32:${RA[$i]} 100 lrs_$i")
  J+=("placebo vecall:${RV[$i]},soft128:${RV[$i]},xattn32:${RA[$i]} 100 lrp_$i"); done
queue() {  # runs all of J on the GPUs in use
  local Q=$P/pipe.next; echo 0 > $Q
  next() { ( flock 9; n=$(<$Q); echo $((n + 1)) > $Q; echo $n ) 9> $Q.lock; }
  w() { local n; while n=$(next); [ $n -lt ${#J[@]} ]; do run $1 ${J[$n]}; done; }
  local g; for g in "${GP[@]}"; do w $g & done; wait
  local j a; for j in "${J[@]}"; do read -ra a <<< "$j"; [ -f $P/out/${a[3]}/OK ] || return 1; done
}
queue || die "learning rates"
pick() { python3 - $P $1 <<'X'
import json, math, sys
b = {}
for i in range(5):
    d = json.load(open(f"{sys.argv[1]}/out/{sys.argv[2]}_{i}/log.json"))
    for n, lr in d["lr"].items():
        f = d["hist"][-1]["dev_fid"][n]
        if math.isfinite(f): b.setdefault(n, []).append((f, lr))
print(",".join(f"{n}:{max(x)[1]}" for n, x in b.items()))
X
}
S=$(pick lrs); C=$(pick lrp); [ -n "$S" ] && [ -n "$C" ] || die "no rates"; log "rates skill $S control $C"
J=(); F="--eval_every 147 --held 240"
for s in 0 1 2; do J+=("skill $S 1470 seed_skill_$s $F --seed $s"); done; for s in 0 1 2; do J+=("placebo $C 1470 seed_placebo_$s $F --seed $s"); done
queue || die seeds
log "PIPE_DONE"
