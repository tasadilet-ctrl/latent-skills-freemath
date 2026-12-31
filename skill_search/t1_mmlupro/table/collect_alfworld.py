"""Collect ALFWorld WikiSkill vs SkillOpt per-game results + training records on the box into one JSON (2026-12-09).
Run on the box:  python3 collect_alfworld.py > alfworld_collected.json
Per-game outcomes only (id, task type, solved, turns) -- no game text, no skills."""
import glob
import json
import os
import re
from datetime import datetime

H = os.path.expanduser("~")
SO, WK, MQ = f"{H}/skillopt_work/outputs", f"{H}/wk_alf", f"{H}/t1_mq"
SIZES = {"4B": ("4b", "q4b"), "9B": ("9b", "q9b"), "27B": ("27b", "q27b")}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def so_cell(name):
    rows = jl(f"{SO}/{name}/results.jsonl")
    return {r["id"].replace("test:", "").replace("val:", ""): {"y": int(r["hard"]), "t": r["task_type"], "turns": r.get("n_turns")} for r in rows}


def wk_cell(name):
    rows = jl(f"{WK}/test/{name}/results.jsonl")
    return {r["id"].replace("alf-test-", ""): {"y": int(r["score"] >= 1), "t": r["task_type"], "turns": None} for r in rows}


def words(p):
    txt = open(p).read()
    return {"words": len(txt.split()), "chars": len(txt)}


jobs = open(f"{MQ}/jobs.txt").read().splitlines()


def job_hours(start_pat, end_pat):
    def ts(line):
        return datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
    s = [l for l in jobs if re.search(start_pat, l)]
    e = [l for l in jobs if re.search(end_pat, l)]
    if not s or not e:
        return None
    return round((ts(e[-1]) - ts(s[-1])).total_seconds() / 3600, 1)


def so_train(name):
    d = f"{SO}/{name}"
    hist = json.load(open(f"{d}/history.json"))
    base = jl(f"{d}/selection_eval_baseline/results.jsonl")
    tok = {"rollout": 0, "optimizer": 0}
    for h in hist:
        for k, v in h["tokens"].items():
            tok["rollout" if k == "rollout" else "optimizer"] += v["prompt_tokens"] + v["completion_tokens"]
    return {"val_n": len(base), "val_baseline": sum(int(r["hard"]) for r in base) / len(base),
            "steps": [{"step": h["step"], "train": h["rollout_hard"], "val": h["selection_hard"], "action": h["action"],
                       "skill_chars": h["candidate_skill_len"]} for h in hist],
            "best": max(h["best_score"] for h in hist), "best_step": hist[-1]["best_step"],
            "accepted": sum(h["action"].startswith("accept") for h in hist),
            "tokens_M": {k: round(v / 1e6, 1) for k, v in tok.items()},
            "sum_step_hours": round(sum(h["wall_time_s"] for h in hist) / 3600, 1)}


def wk_train(s):
    st = json.load(open(f"{WK}/{s}_r1/runs/state.json"))
    hist = st["history"]
    times = sorted(os.path.getmtime(p) for p in glob.glob(f"{WK}/{s}_r1/runs/*"))
    return {"val_n": 18, "val_baseline": st["baseline"], "best": st["r_best"],
            "steps": [{"step": h["iter"], "train": h["train_mean"], "val": h["r_val"], "accepted": h["accepted"],
                       "proposal": h["proposal"][:60]} for h in hist],
            "accepted": sum(bool(h["accepted"]) for h in hist), "iters": len(hist),
            "unappliable": sum("unappliable" in h["proposal"] for h in hist)}


out = {"cells": {}, "train": {}, "skills": {}}
for S, (w, q) in SIZES.items():
    out["cells"][f"WK-none-{S}"] = wk_cell(f"{w}_none")
    out["cells"][f"WK-skill-{S}"] = wk_cell(f"{w}_r1")
    out["cells"][f"SOoff-none-{S}"] = so_cell(f"alf_q35offtest_{q}_none")
    out["cells"][f"SOoff-skill-{S}"] = so_cell(f"alf_q35offtest_{q}_r1")
    out["cells"][f"SOon-none-{S}"] = so_cell(f"alf_q35test_{q}_none")
    out["cells"][f"SOon-skill-{S}"] = so_cell(f"alf_q35test_{q}_r1")
    out["cells"][f"WKx-skill-{S}"] = so_cell(f"alf_q35offtest_{q}_wk")      # WikiSkill skill, SkillOpt runner
    out["cells"][f"INIT-skill-{S}"] = so_cell(f"alf_q35offtest_{q}_init")   # SkillOpt's initial.md alone
    for arm in ["eagernone", "placebo", "nothing", "control"]:                # embedding skills (alf_emb/)
        out["cells"][f"EMB-{arm}-{S}"] = so_cell(f"alf_embtest_{q}_{arm}")
    for arm in ["A", "AB", "ABwrong"]:                                         # Rakhat's step vectors (alf_emb/step_*)
        if os.path.exists(f"{SO}/alf_steptest_{q}_{arm}/results.jsonl"):
            out["cells"][f"STEP-{arm}-{S}"] = so_cell(f"alf_steptest_{q}_{arm}")
    for arm in ["A", "AB", "ABwrong", "Awrong"]:                               # same, task type read from the task text
        if os.path.exists(f"{SO}/alf_steptest_{q}_{arm}_text/eval_summary.json"):
            out["cells"][f"STEPT-{arm}-{S}"] = so_cell(f"alf_steptest_{q}_{arm}_text")
    out["train"][f"WK-{S}"] = wk_train(w)
    out["train"][f"SOoff-{S}"] = so_train(f"alf_q35off_{q}_r1")
    out["train"][f"SOon-{S}"] = so_train(f"alf_q35_{q}_r1")
    out["train"][f"SOoff-{S}"]["hours"] = job_hours(f"alf_q35off train {q} r1 start", f"alf_q35off train {q} r1 rc=")
    out["train"][f"SOon-{S}"]["hours"] = job_hours(f"alf_q35 train1? {q} r1 start", f"alf_q35 train1? {q} r1 rc=")
    out["skills"][f"WK-{S}"] = words(f"{WK}/{w}_r1/final_skills.md")
    out["skills"][f"SOoff-{S}"] = words(f"{MQ}/skills_alf_q35off/{q}_r1.md")
    out["skills"][f"SOon-{S}"] = words(f"{MQ}/skills_alf_q35/{q}_r1.md")
out["emb"] = {}
for S, (w, q) in SIZES.items():
    ch = [l for l in open(f"{MQ}/jobs.txt") if f"alf_emb {q} chosen" in l][-1]
    out["emb"][S] = ch.split("chosen ", 1)[1].split(" (")[0].strip()
out["step"] = {}
for S, (w, q) in SIZES.items():
    b = json.load(open(f"{H}/alf_emb/step/{q}/build.json"))
    out["step"][S] = {"gate_acc": b["gate_acc"], "gate_layer": b["gate_layer"], "chosen": b["chosen"],
                      "n_selection_replies": b["n_selection_replies"]}


def outcome(d, r, verb, appliance):
    """how a heating / cooling game ended, from its accepted actions (counts only)"""
    if int(r["hard"]):
        return "won"
    cv = json.load(open(f"{d}/predictions/{r['id']}/conversation.json"))
    acts = [x["action"] for x in cv if "Nothing happens" not in x["env_feedback"]]
    if any(x.startswith(verb + " ") for x in acts):
        return "processed, still lost"
    if any(re.match(r"(put|move) .*" + appliance, x) for x in acts):
        return "put in appliance, never processed"
    return "took something, never processed" if any(x.startswith("take ") for x in acts) else "took nothing"


# Qwen3 set (2026-12-22): one skill per method, trained with Qwen3-4B playing + Qwen3.6-27B editing, tested on all three
out["q3"] = {"cells": {}, "heat": {}, "cool": {}, "words": {}}
for m in ["4b", "8b", "27b"]:
    for arm in ["none", "init", "so", "wk"]:
        d = f"{SO}/alf_q3test_{m}_{arm}"
        if os.path.exists(f"{d}/eval_summary.json"):
            out["q3"]["cells"][f"{arm}-{m}"] = so_cell(f"alf_q3test_{m}_{arm}")
            for verb, appliance in [("heat", "microwave"), ("cool", "fridge")]:
                c = {}
                for r in jl(f"{d}/results.jsonl"):
                    if r["task_type"] == f"pick_{verb}_then_place_in_recep":
                        k = outcome(d, r, verb, appliance)
                        c[k] = c.get(k, 0) + 1
                out["q3"][verb][f"{arm}-{m}"] = c
for arm in ["init", "so", "wk"]:
    if os.path.exists(f"{MQ}/skills_alf_q3/{arm}.md"):
        out["q3"]["words"][arm] = words(f"{MQ}/skills_alf_q3/{arm}.md")["words"]
out["q3"]["train_so"] = so_train("alf_fix_4b_r1")
st = json.load(open(f"{H}/wk_alf_q3/4b_r1/runs/state.json"))
out["q3"]["train_wk"] = {"val_n": 140, "val_baseline": st["baseline"], "best": st["r_best"],
                         "steps": [{"step": h["iter"], "val": h["r_val"], "accepted": bool(h["accepted"])} for h in st["history"]]}
# trained vectors (alf_distill/): 140 validation games, Qwen3-4B, + match to the skill text on held-out training games
out["q3val"] = {"cells": {}, "fid": {}, "own_fid": {}, "n_params": {}}
for v in ["none", "text", "vecall", "constq32", "xattn32", "soft128", "soft32", "soft8", "soft1"]:
    out["q3val"]["cells"][v] = so_cell(f"vq3_val_{v}")
for t in ["skill", "placebo"]:
    d = json.load(open(f"{H}/alf_distill/q3_4b/out/full_{t}/log.json"))
    out["q3val"]["fid"][t] = d["held"]["skillrep"]["fid"]
    out["q3val"]["own_fid"][t] = {k: x[0] for k, x in d["best"].items()}
    out["q3val"]["n_params"] = d["n_params"]
    out["q3val"]["n_held"] = [d["held"]["skillrep"]["n"], len(set(d["held"]["skillrep"]["game"]))]
# trained vectors on the 134 test games (alf_distill/vec_tests.sh): Qwen3-4B, three passes / training seeds per row
out["q3vec"] = {"cells": {}, "fid": {}, "own_fid": {}}
for v in ["none", "text"]:
    for i in "123":
        out["q3vec"]["cells"][f"{v}_{i}"] = so_cell(f"vq3_test_{v}_p{i}")
for v in ["vecall", "xattn32", "soft128", "constq32", "vecall_ctl", "xattn32_ctl", "soft128_ctl"]:
    for s in "012":
        out["q3vec"]["cells"][f"{v}_{int(s) + 1}"] = so_cell(f"vq3_test_{v}_s{s}")
for s in "012":  # random control in the prompt; the per-layer one never finished a game in 90 minutes
    out["q3vec"]["cells"][f"soft128_rand_{int(s) + 1}"] = so_cell(f"vq3_test_soft128_rand_s{s}")
for t, runs in [("skill", ["full_skill", "seed_skill_1", "seed_skill_2"]), ("placebo", [f"seed_placebo_{s}" for s in "012"])]:
    d = [json.load(open(f"{H}/alf_distill/q3_4b/out/{r}/log.json")) for r in runs]
    out["q3vec"]["fid"][t] = [x["held"]["skillrep"]["fid"] for x in d]
    out["q3vec"]["own_fid"][t] = [{k: b[0] for k, b in x["best"].items()} for x in d]
# the same for Qwen3-8B (vec_tests.sh with ALF_DISTILL_SIZE=8b)
out["q3vec8"] = {"cells": {}, "fid": {}, "own_fid": {}}
for v in ["none", "text"]:
    for i in "123":
        out["q3vec8"]["cells"][f"{v}_{i}"] = so_cell(f"vq3_8b_test_{v}_p{i}")
for v in ["vecall", "xattn32", "soft128", "constq32", "vecall_ctl", "xattn32_ctl", "soft128_ctl", "soft128_rand"]:
    for s in "012":
        out["q3vec8"]["cells"][f"{v}_{int(s) + 1}"] = so_cell(f"vq3_8b_test_{v}_s{s}")
for t in ["skill", "placebo"]:
    d = [json.load(open(f"{H}/alf_distill/q3_8b/out/seed_{t}_{s}/log.json")) for s in "012"]
    out["q3vec8"]["fid"][t] = [x["held"]["skillrep"]["fid"] for x in d]
    out["q3vec8"]["own_fid"][t] = [{k: b[0] for k, b in x["best"].items()} for x in d]
# repeats 2 and 3 of the text table (run_alf_reps.sh): per-game outcomes, training records, skill lengths
out["q3reps"] = {"cells": {}, "words": {}, "train": {}}
for r in "123":
    x = "" if r == "1" else f"_r{r}"
    for m in ["4b", "8b", "27b"]:
        for arm in ["none", "init", "so", "wk"]:
            out["q3reps"]["cells"][f"{arm}-{m}_{r}"] = so_cell(f"alf_q3test_{m}_{arm}{x}")
    for arm in ["so", "wk"]:
        out["q3reps"]["words"][f"{arm}_{r}"] = words(f"{MQ}/skills_alf_q3/{arm}{x}.md")["words"]
    out["q3reps"]["train"][f"so_{r}"] = so_train(f"alf_fix_4b_r{r}")
    st = json.load(open(f"{H}/wk_alf_q3/4b_r{r}/runs/state.json"))
    out["q3reps"]["train"][f"wk_{r}"] = {"val_baseline": st["baseline"], "best": st["r_best"], "accepted": sum(bool(h["accepted"]) for h in st["history"]),
                                         "iters": len(st["history"])}
# SkillOpt from an empty skill (run_alf_empty.sh): three training runs, each tested once per model
out["q3empty"] = {"cells": {f"soe-{m}_{r}": so_cell(f"alf_q3test_{m}_soe_r{r}") for m in ["4b", "8b", "27b"] for r in "123"},
                  "words": {f"soe_{r}": words(f"{MQ}/skills_alf_q3/soe_r{r}.md")["words"] for r in "123"},
                  "train": {f"soe_{r}": so_train(f"alf_empty_4b_r{r}") for r in "123"}}
print(json.dumps(out))
