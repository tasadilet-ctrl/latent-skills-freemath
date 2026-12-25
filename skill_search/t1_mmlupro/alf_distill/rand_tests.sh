#!/bin/bash
# Random-vector control, Qwen3-4B, 134 test games: rand_soft128 and rand_vecall, three each. The random per-layer vectors break
# the model (held-out score -2 to -3), so replies can run to the length limit: each pass is stopped after 90 minutes and
# reported as unfinished.   rand_tests.sh -> vq3_test_{soft128,vecall}_rand_s{0,1,2}
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$HOME/alf_distill/q3_4b; O=$HOME/skillopt_work/outputs
export ALF_DISTILL_SIZE=4b
log() { echo "$(date '+%F %T') alf_distill $*" | tee -a $HOME/t1_mq/jobs.txt; }
PYTHONPATH=$D CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 $HOME/skillopt_work/vllm_env/bin/python $D/make_rand.py || { log "RAND_FAILED make_rand"; exit 1; }
one() { timeout 5400 bash $D/play.sh 4b $1 valid_unseen $P/out/$2/rand_$3.pt vq3_test_$3_rand_s$4=none; local rc=$?; [ $rc = 0 ] || log "random $3 s$4 not finished rc=$rc"; sleep 15; }
log "random tests start"
( one 0 full_skill soft128 0; one 0 seed_skill_2 soft128 2; one 0 seed_skill_1 vecall 1 ) &
( one 1 seed_skill_1 soft128 1; one 1 full_skill vecall 0; one 1 seed_skill_2 vecall 2 ) & wait
log "RAND_DONE $(ls $O/vq3_test_*_rand_s?/eval_summary.json 2>/dev/null | wc -l)/6"
