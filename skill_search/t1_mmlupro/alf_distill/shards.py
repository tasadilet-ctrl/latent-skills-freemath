"""shards.py make <out dir>: 5 shards of the 134 test games and of the 140 validation games (games kept, order interleaved)
shards.py merge <out name> <n expected>: join <out name>_s? into one results.jsonl + eval_summary.json"""
import glob
import json
import os
import sys

SO = os.path.expanduser("~/skillopt_work")
if sys.argv[1] == "make":
    tr = json.load(open(f"{SO}/SkillOpt/data/alfworld_path_split/train/items.json"))[:6]
    for split, key, f in [("valid_unseen", "test", "alfworld_path_split/test"), ("valid_seen", "val", "alfworld_split_v140/val")]:
        it = json.load(open(f"{SO}/SkillOpt/data/{f}/items.json"))
        for k in range(5):
            for sp in ["train", "val", "test"]:
                d = f"{sys.argv[2]}/{split}/{k}/{sp}"
                os.makedirs(d, exist_ok=True)
                json.dump(it[k::5] if sp == key else tr, open(f"{d}/items.json", "w"))
        print(split, len(it), [len(it[k::5]) for k in range(5)])
else:
    o, n = f"{SO}/outputs/{sys.argv[2]}", int(sys.argv[3])
    rows = [json.loads(l) for f in sorted(glob.glob(f"{o}_s[0-4]/results.jsonl")) for l in open(f)]
    assert len(rows) == n == len({r["id"] for r in rows}), (len(rows), n)
    os.makedirs(o, exist_ok=True)
    with open(f"{o}/results.jsonl", "w") as f:
        for r in sorted(rows, key=lambda r: r["id"]):
            f.write(json.dumps(r) + "\n")
    h = sum(int(r["hard"]) for r in rows) / n
    json.dump({"n_items": n, "hard": h, "sharded": 5}, open(f"{o}/eval_summary.json", "w"))
    print(f"{sys.argv[2]} won {round(h * n)}/{n} = {100 * h:.1f}")
