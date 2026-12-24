#!/bin/bash
# PROTOCOL step 3 and 4 (after val_games.sh, 2026-12-24). Versions chosen on the 140 validation games: vecall, soft128, xattn32
# (best of each family); constq32 = fixed-query control. No game is played here.   seeds.sh
#  1. skill text, seeds 1 and 2 (seed 0 = out/full_skill), same rates and length.
#  2. irrelevant-text control: its own learning rates, probed like the skill's (100 steps, dev, same grids), because
#     vecall diverged at the skill's rate; then three seeds.
# -> out/seed_skill_{1,2}, out/plr_{0..3}, out/seed_placebo_{0,1,2}; every run is scored on the held-out games against the SKILL text
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_distill/q3_4b; PY=$HOME/skillopt_work/vllm_env/bin/python
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
run() {  # gpu teacher variants steps tag extra...
  local g=$1 t=$2 v=$3 n=$4 tag=$5; shift 5
  [ -f $P/out/$tag/OK ] && return 0
  while [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 20; done
  CUDA_VISIBLE_DEVICES=$g $PY $D/train.py $t $v 0.3 $n $tag --accum 8 "$@" > $P/logs/$tag.log 2>&1
  local rc=$?; log "$tag rc=$rc"; [ $rc = 0 ] && touch $P/out/$tag/OK; return $rc
}
log "seeds start"
SK=vecall:0.3,soft128:0.3,xattn32:0.03,constq32:0.03
F="--eval_every 147 --held 240"
run 0 skill $SK 1470 seed_skill_1 $F --seed 1 & a=$!; run 1 skill $SK 1470 seed_skill_2 $F --seed 2 & b=$!
wait $a; ra=$?; wait $b; rb=$?
( run 0 placebo vecall:0.01,soft128:0.03,xattn32:0.001 100 plr_0; run 0 placebo vecall:0.03,soft128:0.1,xattn32:0.003 100 plr_1 ) &
( run 1 placebo vecall:0.1,soft128:0.3,xattn32:0.01 100 plr_2; run 1 placebo vecall:0.3,soft128:1.0,xattn32:0.03 100 plr_3 ) & wait
PL=$(python3 - $P <<'X'
import json, sys
b = {}
for i in range(4):
    d = json.load(open(f"{sys.argv[1]}/out/plr_{i}/log.json"))
    for n, lr in d["lr"].items():
        b.setdefault(n, []).append((d["hist"][-1]["dev_fid"][n], lr))
print(",".join(f"{n}:{max(x)[1]}" for n, x in b.items()))
X
) && [ -n "$PL" ] || { log "SEEDS_FAILED: control rates"; exit 1; }
log "control rates $PL"
( run 0 placebo $PL 1470 seed_placebo_0 $F --seed 0; run 0 placebo $PL 1470 seed_placebo_2 $F --seed 2 ) &
run 1 placebo $PL 1470 seed_placebo_1 $F --seed 1 & wait
n=$(ls $P/out/seed_{skill_1,skill_2,placebo_0,placebo_1,placebo_2}/OK 2>/dev/null | wc -l)
[ $n = 5 ] && log "SEEDS_DONE" || log "SEEDS_FAILED $n/5"
