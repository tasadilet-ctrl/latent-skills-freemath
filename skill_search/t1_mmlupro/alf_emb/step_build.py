"""Step vectors, stage 2 (2026-12-17): Rakhat's step-vector recipe (rakhat/step-vector-pilot, record/pilot_qwen3-4b:
make_step_vector.py, combo.py) adapted to ALFWorld.

Rakhat (HotpotQA): a skill = several steps; each step = vector + gate + trigger.
    trigger  the forward pass that feeds in the ':' of the reply's final 'Answer:'
    vector   mean state at the trigger with [skill text + the reply the model wrote WITH the skill]
             minus mean state there with [no skill + the reply it wrote WITHOUT], on training questions where the
             skill reply behaved as the skill asks and the plain one did not; added ONCE, raw, at one layer, x m
    gate     logistic regression on a layer-G state: which step applies (yes/no question or not)
    Sbody    the same difference averaged over the reply's later tokens, added on every token of the answer
ALFWorld:
    steps    the skill's per-task-type recipe -> one vector per task type (6), picked by the gate
    trigger  the forward pass that feeds in the '>' of the reply's last '<action>' (the model is about to name its
             action) -> vector A[type]
    body     mean over ALL reply tokens (the reasoning before the action) -> vector B[type], added on every
             generated token (Rakhat's Sbody; his missing 'working first' step)
    'skill behaved' = the game was SOLVED with the skill; 'plain did not' = the game FAILED without it
             (fallback to all games of that arm/type when fewer than MIN steps)
    gate     6-way softmax regression on the layer-G state (G = 50% depth) of the token being steered, trained on
             no-skill states at triggers and random reply tokens (per token, so it works inside vLLM's mixed batch)
    m, layer chosen on HELD-OUT games by fidelity, as in the embedding pipeline: on no-skill replies,
             F = 1 - sum KL(text || steered) / sum KL(text || plain) over the action tokens (A) or all reply tokens
             (B), text = the same reply with the skill text in the prompt. Rakhat hand-picked m=1.5 at layer 32.
All data are TRAINING games (SkillOpt's train 39 + valid_seen 18); 20% of games (by task description hash) are held out.
    MODEL=Qwen/Qwen3.5-4B python step_build.py <step dir with rec_*.jsonl, skill.md> <outputs dir>
-> <step dir>/step.pt, build.json
"""
import glob
import hashlib
import json
import os
import random
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alf_common as AC  # noqa: E402

P, OUTS = sys.argv[1], sys.argv[2]
S = os.path.basename(P.rstrip("/"))
model_id = os.environ["MODEL"]
MIN, CAP, NHELD = 30, 400, 48
MS = [0.5, 1, 1.5, 2, 3, 4, 6, 8]
rng = random.Random(0)
torch.manual_seed(0)
skill = open(f"{P}/skill.md").read()
SEC = AC.skill_section(skill) + "\n"
t0 = time.time()
log = lambda *a: print(f"[step build {S} {time.time() - t0:6.0f}s]", *a, flush=True)


def norm_desc(s):
    return s.strip().rstrip(".").strip().lower()


# ---------------------------------------------------------------- records: type, outcome, game, held-out flag
recs = []
for arm in ["skill", "none"]:
    for sp in ["train", "valid_seen"]:
        res = [json.loads(l) for l in open(f"{OUTS}/alf_stepcol_{S}_{arm}_{sp}/results.jsonl") if l.strip()]
        by = {}
        for r in res:
            by.setdefault(norm_desc(r["task_description"]), []).append(r)
        for l in open(f"{P}/rec_{arm}_{sp}.jsonl"):
            r = json.loads(l)
            m = re.search(r"Your task is to: (.*?)\n", r["user"])
            g = by.get(norm_desc(m.group(1))) if m else None
            if not g:
                continue
            body = r["user"][len(SEC):] if arm == "skill" else r["user"]
            if arm == "skill" and not r["user"].startswith(SEC):
                continue
            hs = {x["hard"] for x in g}
            key = sp + "|" + norm_desc(m.group(1))
            recs.append({"arm": arm, "type": g[0]["task_type"], "solved": hs.pop() if len(hs) == 1 else None,
                         "held": int(hashlib.md5(key.encode()).hexdigest(), 16) % 5 == 0,
                         "body": body, "resp": r["response"]})
TYPES = sorted({r["type"] for r in recs})       # the runner's own labels (e.g. 'pick_and_place', not '..._simple')
assert len(TYPES) == 6, TYPES
log(f"types {TYPES}")
log(f"{len(recs)} step records; " + ", ".join(f"{a} {sum(r['arm'] == a for r in recs)}" for a in ["skill", "none"]))

tok, model, layers = AC.load_model(model_id)
n = len(layers)
G = round(0.5 * n)
CAND = sorted({round(0.5 * n), round(0.625 * n), round(0.75 * n)})
GT = {i for i in range(len(tok)) if tok.decode([i]) == ">"}
AC_ = {i for i in range(len(tok)) if tok.decode([i]) == "action"}
LT = {i for i in range(len(tok)) if tok.decode([i]).strip() == "<"}
CLOSE = {i for i in range(len(tok)) if tok.decode([i]).strip() == "</"}
log(f"layers {n}, gate layer {G}, candidate injection layers {CAND}; '>' ids {sorted(GT)}")


def encode(r, with_skill):
    pr = tok(AC.render(tok, skill if with_skill else "", r["body"]), add_special_tokens=False).input_ids
    y = tok(r["resp"], add_special_tokens=False).input_ids
    trig = [j for j in range(2, len(y)) if y[j] in GT and y[j - 1] in AC_ and y[j - 2] in LT]
    if not trig or len(y) < 4:
        return None
    j = trig[-1]
    close = next((k for k in range(j + 1, len(y)) if y[k] in CLOSE), len(y) - 1)
    return {"ids": pr + y, "P": len(pr), "L": len(y), "trig": len(pr) + j, "close": len(pr) + close}


store = {}


def cap_hook(l):
    def fn(m, a, o):
        store[l] = (o[0] if isinstance(o, tuple) else o)[0]
    return fn


hooks = [layers[l].register_forward_hook(cap_hook(l)) for l in sorted(set(CAND) | {G})]

# ---------------------------------------------------------------- pass 1: states for vectors and gate (build games)
sums = {}   # (kind, arm, sel, type, layer) -> [sum, count]     kind in trig/body, sel in good/all
gate_x, gate_y = {"build": [], "held_trig": [], "held_tok": []}, {"build": [], "held_trig": [], "held_tok": []}
held_none = []
pool = {}
for r in recs:
    pool.setdefault((r["arm"], r["type"], r["held"]), []).append(r)
todo = []
for (arm, t, held), lst in pool.items():
    rng.shuffle(lst)
    if not held:
        todo += lst[:CAP]
    elif arm == "none":
        todo += lst[:CAP // 4]
        held_none += lst
log(f"pass 1: {len(todo)} replies to read")


def acc(kind, arm, sel, t, l, v):
    k = (kind, arm, sel, t, l)
    if k not in sums:
        sums[k] = [torch.zeros_like(v), 0]
    sums[k][0] += v
    sums[k][1] += 1


with torch.no_grad():
    for i, r in enumerate(todo):
        e = encode(r, r["arm"] == "skill")
        if e is None:
            continue
        model(input_ids=torch.tensor([e["ids"]], device="cuda"))
        good = (r["arm"] == "skill" and r["solved"] == 1) or (r["arm"] == "none" and r["solved"] == 0)
        if not r["held"]:
            for l in CAND:
                h = store[l].float()
                for kind, v in [("trig", h[e["trig"]]), ("body", h[e["P"]:e["P"] + e["L"]].mean(0))]:
                    acc(kind, r["arm"], "all", r["type"], l, v.cpu())
                    if good:
                        acc(kind, r["arm"], "good", r["type"], l, v.cpu())
        if r["arm"] == "none":
            hg = store[G].float()
            pos = rng.sample(range(e["P"], e["P"] + e["L"]), min(3, e["L"]))
            y = TYPES.index(r["type"])
            if r["held"]:
                gate_x["held_trig"].append(hg[e["trig"]].cpu()); gate_y["held_trig"].append(y)
                for p in pos:
                    gate_x["held_tok"].append(hg[p].cpu()); gate_y["held_tok"].append(y)
            else:
                for p in [e["trig"]] + pos:
                    gate_x["build"].append(hg[p].cpu()); gate_y["build"].append(y)
        if (i + 1) % 200 == 0:
            log(f"  {i + 1}/{len(todo)}")

# ---------------------------------------------------------------- vectors
vec, counts = {"A": {}, "B": {}}, {}
for kind, name in [("trig", "A"), ("body", "B")]:
    for l in CAND:
        rows = []
        for t in TYPES:
            pos_ = sums.get((kind, "skill", "good", t, l))
            neg = sums.get((kind, "none", "good", t, l))
            sel = "good"
            if pos_ is None or neg is None or pos_[1] < MIN or neg[1] < MIN:
                pos_, neg, sel = sums[(kind, "skill", "all", t, l)], sums[(kind, "none", "all", t, l)], "all"
            rows.append(pos_[0] / pos_[1] - neg[0] / neg[1])
            counts[f"{name}{l}:{t}"] = [sel, pos_[1], neg[1]]
        vec[name][l] = torch.stack(rows)

# ---------------------------------------------------------------- gate: 6-way softmax regression at layer G
X = torch.stack(gate_x["build"]).cuda()
Y = torch.tensor(gate_y["build"], device="cuda")
mu, sd = X.mean(0), X.std(0) + 1e-3
W_ = torch.zeros(X.shape[1], 6, device="cuda", requires_grad=True)
b_ = torch.zeros(6, device="cuda", requires_grad=True)
opt = torch.optim.Adam([W_, b_], lr=1e-2)
Z = (X - mu) / sd
for it in range(600):
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(Z @ W_ + b_, Y) + 1e-3 * (W_ ** 2).sum()
    loss.backward()
    opt.step()
gate = {"layer": G, "mu": mu.cpu(), "sd": sd.cpu(), "W": W_.detach().cpu(), "b": b_.detach().cpu()}


def gate_cls(h):
    return (((h.float() - gate["mu"].to(h.device)) / gate["sd"].to(h.device)) @ gate["W"].to(h.device)
            + gate["b"].to(h.device)).argmax(-1)


gacc = {}
for k in ["build", "held_trig", "held_tok"]:
    x = torch.stack(gate_x[k]).cuda()
    gacc[k] = (gate_cls(x).cpu() == torch.tensor(gate_y[k])).float().mean().item()
log(f"gate accuracy {gacc}")

# ---------------------------------------------------------------- selection by fidelity on held-out no-skill replies
for hd in hooks:
    hd.remove()
hooks = [layers[G].register_forward_hook(cap_hook(G))]
sel_recs = []
for t in TYPES:
    sel_recs += [r for r in held_none if r["type"] == t and len(r["resp"]) < 6000][:NHELD // 6]
steer = {}


def steer_hook(l):
    def fn(m, a, o):
        if l not in steer:
            return o
        pos, add = steer[l]
        h = o[0] if isinstance(o, tuple) else o
        h = h.clone()
        h[0, pos] += add.to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return fn


hooks += [layers[l].register_forward_hook(steer_hook(l)) for l in CAND]


def logp(ids, lo, hi):
    with torch.no_grad():
        lg = model(input_ids=torch.tensor([ids], device="cuda")).logits[0, lo:hi].float()
    return torch.log_softmax(lg, -1)


def kl(lp, lq):
    return (lp.exp() * (lp - lq)).sum().item()


grid = [(l, m) for l in CAND for m in MS]
res = {"A": {g: 0.0 for g in grid}, "B": {g: 0.0 for g in grid}}
base = {"A": 0.0, "B": 0.0}
used = 0
for i, r in enumerate(sel_recs):
    e, et = encode(r, False), encode(r, True)
    if e is None or et is None or e["L"] > 1500:     # very long replies (4B rambles) would not fit full-vocab KL in memory
        continue
    used += 1
    d = et["P"] - e["P"]
    spans = {"A": (e["trig"], e["close"] + 1), "B": (e["P"], e["P"] + e["L"] - 1)}
    steer.clear()
    lp_plain = logp(e["ids"], e["P"], e["P"] + e["L"])
    hg = store[G]
    cls = gate_cls(hg[e["P"]:e["P"] + e["L"]]).cpu()
    lp_text = logp(et["ids"], et["P"], et["P"] + et["L"])
    for k, (lo, hi) in spans.items():
        lt, lpl = lp_text[lo - e["P"]:hi - e["P"]], lp_plain[lo - e["P"]:hi - e["P"]]
        base[k] += kl(lt, lpl)
        for (l, m) in grid:
            steer.clear()
            if k == "A":
                c = cls[e["trig"] - e["P"]]
                steer[l] = ([e["trig"]], (m * vec["A"][l][c]).cuda()[None])
            else:
                steer[l] = (list(range(e["P"], e["P"] + e["L"])), (m * vec["B"][l][cls]).cuda())
            res[k][(l, m)] += kl(lt, logp(e["ids"], e["P"], e["P"] + e["L"])[lo - e["P"]:hi - e["P"]])
    if (i + 1) % 8 == 0:
        log(f"  selection {i + 1}/{len(sel_recs)}")
for hd in hooks:
    hd.remove()

fid = {k: {f"L{l} m{m}": 1 - res[k][(l, m)] / base[k] for (l, m) in grid} for k in res}
chosen = {}
for k in fid:
    (l, m), f = max(((g, 1 - res[k][g] / base[k]) for g in grid), key=lambda x: x[1])
    chosen[k] = {"layer": l, "m": m, "fidelity": f} if f > 0 else None
log(f"chosen {chosen}")
torch.save({"gate": gate, "types": TYPES, "A": {l: vec["A"][l] for l in CAND}, "B": {l: vec["B"][l] for l in CAND},
            "chosen": chosen, "n_layers": n}, f"{P}/step.pt")
json.dump({"model": model_id, "n_layers": n, "gate_layer": G, "candidates": CAND, "gate_acc": gacc,
           "counts": counts, "n_selection_replies": used, "base_kl": base, "fidelity": fid, "chosen": chosen,
           "vec_norm": {k: {l: vec[k][l].norm(dim=-1).tolist() for l in CAND} for k in vec}},
          open(f"{P}/build.json", "w"), indent=1)
log("done")
