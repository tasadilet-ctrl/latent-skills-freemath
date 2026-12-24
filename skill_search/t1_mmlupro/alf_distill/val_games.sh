#!/bin/bash
# After full.sh: every trained version plays the 140 validation games once (version choice, PROTOCOL step 2), next to no skill
# and the skill text on the same eager server. Two GPUs, one server per version.   val_games.sh
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_distill/q3_4b; O=$P/out/full_skill
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
while pgrep -u $USER -f "bash full.sh" >/dev/null; do sleep 30; done
grep -q "FULL_DONE" $P/logs/full.log || { log "VAL_FAILED: full training did not finish"; exit 1; }
log "val games start"
v() { CHECK=1 bash $D/play.sh 4b $1 valid_seen $O/$2.pt vq3_val_$2=none || log "val $2 failed"; }
( bash $D/play.sh 4b 0 valid_seen eager vq3_val_none=none vq3_val_text=$P/skill.md; v 0 xattn32; v 0 soft32; v 0 soft8 ) &
( v 1 vecall; v 1 soft128; v 1 constq32; v 1 soft1 ) & wait
n=$(ls $HOME/skillopt_work/outputs/vq3_val_{none,text,xattn32,soft32,soft8,vecall,soft128,constq32,soft1}/eval_summary.json 2>/dev/null | wc -l)
[ $n = 9 ] && log "VAL_DONE" || log "VAL_FAILED $n/9"
