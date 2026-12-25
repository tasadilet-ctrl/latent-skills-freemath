#!/bin/bash
# Order of the vector work from 2026-12-25 (text repeats paused): 4B test games (running) -> random control -> 8B up to held-out scores
D=$(cd "$(dirname "$0")" && pwd); while pgrep -u $USER -f "vec_tests.sh$" >/dev/null; do sleep 30; done
bash $D/rand_tests.sh; ALF_DISTILL_SIZE=8b bash $D/pipe.sh
