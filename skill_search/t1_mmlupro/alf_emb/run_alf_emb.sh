#!/bin/bash
# ALFWorld embedding skills, one model on one GPU (2026-12-15). Adil's pipeline (adil branch, 05_make_embedding_skills):
#   1. extract.py  three vectors from the model's best text skill (SkillOpt runner, thinking off): placebo / nothing / control
#   2. sweep.py    (layers, gamma) per vector by fidelity among non-degenerate settings, on TRAINING-game prompts
#   3. alf_eval_steer.sh  134 test games, no skill text, vector injected; plus an unsteered eager run (engine check)
# The control vector is tested at the setting chosen for the "nothing" vector (it is that arm's null).
#   run_alf_emb.sh <gpu> <size> <skill.md>     -> ~/alf_emb/vec/<size>/, outputs alf_embtest_<size>_*, "alf_emb" lines in jobs.txt
set -uo pipefail
G=$1; S=$2; SK=$3
D=$(cd "$(dirname "$0")" && pwd); E=$HOME/alf_emb; V=$E/vec/$S; W=$HOME/skillopt_work
declare -A HF=([q4b]=Qwen/Qwen3.5-4B [q9b]=Qwen/Qwen3.5-9B [q27b]=Qwen/Qwen3.8-27B)
export MODEL=${HF[$S]} HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G
PY=$W/vllm_env/bin/python
log() { echo "$(date '+%F %T') $*" | tee -a $HOME/t1_mq/jobs.txt; }
gpu_free() { while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 300; done; }
mkdir -p $V $E/logs
cp $SK $V/skill.md
if [ ! -s $V/v_control.pt ]; then
  gpu_free; log "alf_emb $S extract start gpu$G skill=$SK"
  $PY $D/extract.py $V/skill.md $V > $E/logs/extract_$S.log 2>&1 || { log "ALF_EMB_FAILED $S extract"; exit 1; }
fi
for a in placebo nothing; do
  if [ ! -s $V/sweep_$a.json ]; then
    gpu_free; log "alf_emb $S sweep $a start"
    $PY $D/sweep.py $V $a $E/probes_raw.jsonl $V/skill.md > $E/logs/sweep_${S}_$a.log 2>&1 || { log "ALF_EMB_FAILED $S sweep $a"; exit 1; }
  fi
done
pick() { python3 -c "import json;c=json.load(open('$V/sweep_$1.json'))['chosen'];print(c['layers'],c['gamma']) if c else print('none none')"; }
read LP GP < <(pick placebo); read LN GN < <(pick nothing)
log "alf_emb $S chosen placebo L$LP g$GP | nothing L$LN g$GN (control uses nothing's)"
summ() { cat $W/outputs/$1/eval_summary.json 2>/dev/null | tr -d '\n ' | sed -E 's/"skill":"[^"]*",//' | cut -c1-120; }
run() {  # <tag> <vec|none> <layers> <gamma>
  local name=alf_embtest_${S}_$1
  [ "$2" != none ] && [ "$3" = none ] && { log "alf_emb test $S $1 SKIPPED (no usable setting)"; return; }
  gpu_free; log "alf_emb test $S $1 start L$3 g$4"
  bash $D/alf_eval_steer.sh $S $G $2 $3 $4 $name >> $E/logs/eval_$S.log 2>&1
  log "alf_emb test $S $1 rc=$? $(summ $name)"
}
run eagernone none - -
run placebo $V/v_placebo.pt $LP $GP
run nothing $V/v_nothing.pt $LN $GN
run control $V/v_control.pt $LN $GN
log "ALF_EMB_DONE $S"
