#!/bin/bash
# PROTOCOL steps 3 and 4: the 134 test games with trained vectors (ALF_DISTILL_SIZE = 4b | 8b; ALF_GPUS="0 1" by default). Called by wk_train_q3.sh before it starts, so that
# it runs between the SkillOpt and WikiSkill repeats. Held-out scores were reported first (2026-12-25).   vec_tests.sh
#   vq3_test_{none,text}_p{1,2,3}                         same (eager) server, three passes
#   vq3_test_{vecall,xattn32,soft128,constq32}_s{0,1,2}   trained on the skill text, one pass per training seed
#   vq3_test_{vecall,xattn32,soft128}_ctl_s{0,1,2}        trained on irrelevant text
# Random vectors (also planned) are run separately: they can make the model write to the length limit. Restartable.
#   8b only: vq3_8b_test_soft128_rand_s{0,1,2}            random change in the prompt (4b: rand_tests.sh)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); SZ=${ALF_DISTILL_SIZE:-4b}; P=$HOME/alf_distill/q3_$SZ; O=$HOME/skillopt_work/outputs
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
[ -f $P/VEC_TESTS_DONE ] && exit 0
[ -f $P/out/seed_skill_2/OK ] && [ -f $P/out/seed_placebo_2/OK ] || { log "VEC_TESTS_FAILED: training runs missing"; exit 1; }
F0=seed_skill_0; N=vq3_${SZ}_test; [ $SZ = 4b ] && { F0=full_skill; N=vq3_test; }
SKR=($F0 seed_skill_1 seed_skill_2); PLR=(seed_placebo_0 seed_placebo_1 seed_placebo_2)
J=(); for s in 0 1 2; do
  for v in vecall xattn32 soft128 constq32; do J+=("$P/out/${SKR[$s]}/$v.pt ${N}_${v}_s$s=none"); done
  for v in vecall xattn32 soft128; do J+=("$P/out/${PLR[$s]}/$v.pt ${N}_${v}_ctl_s$s=none"); done
done
T="eager"; for i in 1 2 3; do T="$T ${N}_none_p$i=none ${N}_text_p$i=$P/skill.md"; done; J+=("$T")
W=30; [ $SZ = 4b ] && W=27 || for s in 0 1 2; do J+=("$P/out/${SKR[$s]}/rand_soft128.pt ${N}_soft128_rand_s$s=none"); done
read -ra GP <<< "${ALF_GPUS:-0 1}"; log "vec tests $SZ start, GPU ${GP[*]}, ${#J[@]} jobs"
Q=$P/vec_tests.next; echo 0 > $Q
next() { ( flock 9; n=$(<$Q); echo $((n + 1)) > $Q; echo $n ) 9> $Q.lock; }
work() {
  local n vec cells; while n=$(next); [ $n -lt ${#J[@]} ]; do
    read -r vec cells <<< "${J[$n]}"
    CHECK=$([[ $vec = eager || $vec = */rand_* ]] || echo 1) bash $D/play.sh $SZ $1 valid_unseen $vec $cells || log "vec test failed: ${vec#$P/out/} "
  done
}
for g in "${GP[@]}"; do work $g & done; wait
R=(); [ $SZ = 4b ] || R=($O/${N}_soft128_rand_s[012]/eval_summary.json)
n=$(ls "${R[@]}" $O/${N}_{none,text}_p[123]/eval_summary.json $O/${N}_{vecall,xattn32,soft128,constq32,vecall_ctl,xattn32_ctl,soft128_ctl}_s[012]/eval_summary.json 2>/dev/null | wc -l)
[ $n = $W ] && { touch $P/VEC_TESTS_DONE; log "VEC_TESTS_DONE $SZ"; } || log "VEC_TESTS_FAILED $SZ $n/$W"
