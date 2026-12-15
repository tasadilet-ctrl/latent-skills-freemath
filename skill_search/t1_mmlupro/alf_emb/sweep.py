"""Step 2: choose (layers, gamma) for a vector WITHOUT looking at test accuracy (Adil's 04_measure_fidelity +
05_check_degeneration, on ALFWorld step prompts from the 39 TRAINING games).

    MODEL=... python sweep.py <vec_dir> <arm: placebo|nothing> <probes_raw.jsonl> <skill.md>

fidelity  = 1 - KL(text || steered) / KL(text || plain), teacher-forced on a 96-token greedy continuation y written
            under the TEXT skill (Adil's src/fidelity.py). For the placebo arm the plain/steered prompts carry the
            placebo section, as the vector was extracted against it; for the nothing arm they carry no section.
degeneration: free greedy generation (512 tokens) of the steered model with NO skill text (as at test time):
            distinct-token ratio (Adil's calibrate.py) and the share of replies with a complete <action>...</action>.
Grid = Adil's defaults rescaled to the model's depth: single layers at 50/62.5/75% and bands 37.5-62.5% and
56-81% (for 64 layers exactly his 32,40,48,24-40,36-52), gammas 0.02 0.05 0.1 0.2 0.4.
Pick: the highest fidelity among settings whose distinct >= 0.85 x and action rate >= 0.8 x the unsteered model's.
Writes <vec_dir>/sweep_<arm>.json.
"""
import json
import os
import re
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/alf_emb/kit"))
import alf_common as A  # noqa: E402
from src import hooks  # noqa: E402
from steer_ext import _parse_layers  # noqa: E402

vec_dir, arm, probes_file, skill_path = sys.argv[1:5]
NPROBE, YTOK, GEN = 16, 96, 512
GAMMAS = [0.02, 0.05, 0.1, 0.2, 0.4]
tok, model, layers = A.load_model(os.environ["MODEL"])
n = len(layers)
r = lambda f: int(round(f * n))
BANDS = [f"{r(.5)}", f"{r(.625)}", f"{r(.75)}", f"{r(.375)}-{r(.625)}", f"{r(.5625)}-{r(.8125)}"]
blob = torch.load(f"{vec_dir}/v_{arm}.pt", map_location="cpu")
skill = open(skill_path).read()
base_text = open(f"{vec_dir}/placebo.md").read() if arm == "placebo" else ""
rows = [json.loads(l) for l in open(probes_file)]
bodies = []
for row in rows:  # step-0 prompt of each game, in game order; the runner's text after its skill-free prefix
    if row["user"] not in bodies:
        bodies.append(row["user"])
    if len(bodies) >= 39:
        break
bodies = bodies[:NPROBE]
dev = "cuda"


def ids_of(skill_text, body):
    return tok(A.render(tok, skill_text, body), return_tensors="pt").input_ids.to(dev)


@torch.no_grad()
def logprobs(p, y, ctx=None):
    x = torch.cat([p, y], 1)
    if ctx is None:
        lg = model(input_ids=x).logits
    else:
        with ctx:
            lg = model(input_ids=x).logits
    s = p.shape[1] - 1
    return F.log_softmax(lg[0, s:s + y.shape[1]].float(), -1)


def kl(lp, lq):
    return (lp.exp() * (lp - lq)).sum(-1).mean().item()


cases = []
for b in bodies:
    pt, pp = ids_of(skill, b), ids_of(base_text, b)
    with torch.no_grad():
        g = model.generate(input_ids=pt, max_new_tokens=YTOK, do_sample=False, pad_token_id=tok.pad_token_id)
    y = g[:, pt.shape[1]:]
    lpt = logprobs(pt, y)
    cases.append({"pp": pp, "y": y, "lpt": lpt, "floor": kl(lpt, logprobs(pp, y))})
floor = sum(c["floor"] for c in cases) / len(cases)
print(f"[sweep] {os.environ['MODEL']} arm={arm} KL(text||plain)={floor:.4f}", flush=True)


@torch.no_grad()
def free_gen(ctx):
    enc = tok([A.render(tok, "", b) for b in bodies], return_tensors="pt", padding=True).to(dev)
    if ctx is None:
        g = model.generate(**enc, max_new_tokens=GEN, do_sample=False, pad_token_id=tok.pad_token_id)
    else:
        with ctx:
            g = model.generate(**enc, max_new_tokens=GEN, do_sample=False, pad_token_id=tok.pad_token_id)
    outs = [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True) for o in g]
    dist = sum(len(set(tok(o).input_ids)) / max(len(tok(o).input_ids), 1) for o in outs) / len(outs)
    act = sum(bool(re.search(r"<action>.+?</action>", o, re.S)) for o in outs) / len(outs)
    return dist, act, outs[0][:300]


b_dist, b_act, b_ex = free_gen(None)
print(f"[sweep] unsteered: distinct {b_dist:.3f} action {b_act:.2f}", flush=True)
res = []
for band in BANDS:
    vecs = {l: blob["vectors"][l] for l in _parse_layers(band, n)}
    for g in GAMMAS:
        k = sum(kl(c["lpt"], logprobs(c["pp"], c["y"], hooks.inject(layers, vecs, gamma=g, mode="relative")))
                for c in cases) / len(cases)
        dist, act, ex = free_gen(hooks.inject(layers, vecs, gamma=g, mode="relative"))
        ok = dist >= 0.85 * b_dist and act >= 0.8 * b_act
        res.append({"layers": band, "gamma": g, "kl": k, "fidelity": 1 - k / floor, "distinct": dist, "action": act,
                    "usable": ok, "example": ex})
        print(f"[sweep] L{band:<7} g{g:<5} fidelity {1 - k / floor:+.3f}  distinct {dist:.3f}  action {act:.2f}"
              f"  {'ok' if ok else 'DEGENERATE'}", flush=True)
usable = [x for x in res if x["usable"]]
best = max(usable, key=lambda x: x["fidelity"]) if usable else None
print(f"[sweep] chosen: {best and (best['layers'], best['gamma'], round(best['fidelity'], 3))}", flush=True)
json.dump({"model": os.environ["MODEL"], "arm": arm, "floor_kl": floor, "bands": BANDS, "gammas": GAMMAS,
           "unsteered": {"distinct": b_dist, "action": b_act, "example": b_ex}, "rows": res, "chosen": best},
          open(f"{vec_dir}/sweep_{arm}.json", "w"), indent=1)
