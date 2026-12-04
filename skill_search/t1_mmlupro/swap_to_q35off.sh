#!/bin/bash
# After the thinking-on 9B test (or a 9B train failure), stop run_alf_q35.sh (PGID 3858473) and start the thinking-off queue.
J=$HOME/t1_mq/jobs.txt
until grep -qE "alf_q35 test q9b r1|ALF_Q35_TRAIN_FAILED q9b" $J; do sleep 60; done
sleep 5; kill -TERM -3858473 2>/dev/null; sleep 60
echo "$(date "+%F %T") ALF_Q35 stopped after the q9b test (user: rerun SkillOpt with thinking off)" >> $J
cd $HOME/t1_mq && exec bash run_alf_q35off.sh 1 1
