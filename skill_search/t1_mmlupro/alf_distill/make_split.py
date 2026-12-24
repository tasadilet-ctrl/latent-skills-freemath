"""Context distillation of the ALFWorld text skill, stage 0 (2026-12-22): pick NEW training games.

420 games (70 per task type) from ALFWorld's official TRAIN set, one trial per task folder, skipping every folder
used by any of SkillOpt's splits (path_split and v140, whose 140 validation games chose the skills). Per type: 55 fit, 5 dev (learning rate / checkpoint choice), 10 held
(reported fidelity only). No valid_seen / valid_unseen game is touched.
    python make_split.py <SkillOpt dir> <out dir>
-> <out>/split/{train,val,test}/items.json  (the runner wants three splits; val/test are copies of 6 TRAIN items
   and are never run), <out>/games.json (id -> part, type, gamefile)
"""
import glob
import json
import os
import random
import sys

SO, OUT = sys.argv[1], sys.argv[2]
ROOT = os.path.expanduser("~/.cache/alfworld")
rng = random.Random(20261222)
used, label = set(), {}
for f in sorted(glob.glob(f"{SO}/data/alfworld*/*/items.json")):
    for x in json.load(open(f)):
        folder = x["gamefile"].split("/")[2]
        used.add(folder)
        label[folder.split("-")[0]] = x["task_type"]
assert len(label) == 6, label
by = {}
base = f"{ROOT}/json_2.1.1/train"
for folder in sorted(os.listdir(base)):
    t = folder.split("-")[0]
    if t not in label or folder in used:
        continue
    trials = sorted(d for d in os.listdir(f"{base}/{folder}") if os.path.exists(f"{base}/{folder}/{d}/game.tw-pddl"))
    if trials:
        by.setdefault(t, []).append(f"json_2.1.1/train/{folder}/{rng.choice(trials)}/game.tw-pddl")
items, games = [], {}
for t in sorted(by):
    g = by[t]
    rng.shuffle(g)
    print(t, "folders available", len(g))
    assert len(g) >= 70
    for i, gf in enumerate(g[:70]):
        k = f"distill:{label[t]}:{i:02d}"
        games[k] = {"part": "fit" if i < 55 else "dev" if i < 60 else "held", "type": label[t], "gamefile": gf}
        items.append({"id": k, "gamefile": gf, "task_type": label[t]})
rng.shuffle(items)
assert all(x["gamefile"].startswith("json_2.1.1/train/") for x in items)
for sp, it in [("train", items), ("val", items[:6]), ("test", items[:6])]:
    os.makedirs(f"{OUT}/split/{sp}", exist_ok=True)
    json.dump(it, open(f"{OUT}/split/{sp}/items.json", "w"), indent=1)
for k in range(14):                                 # shards for collect.sh
    for sp, it in [("train", items[k * 30:(k + 1) * 30]), ("val", items[:6]), ("test", items[:6])]:
        os.makedirs(f"{OUT}/shards/{k:02d}/{sp}", exist_ok=True)
        json.dump(it, open(f"{OUT}/shards/{k:02d}/{sp}/items.json", "w"), indent=1)
json.dump(games, open(f"{OUT}/games.json", "w"), indent=1)
print(len(items), "games")
