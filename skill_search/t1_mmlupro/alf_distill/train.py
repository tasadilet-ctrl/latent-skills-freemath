"""Context distillation, stage 3 (2026-12-22): train small latent skills to imitate a TEXT teacher.

Teacher = Qwen3-4B (thinking on) with a text (skill or placebo) in the prompt. Student = the same frozen model WITHOUT the text plus
    softK     K trained embeddings in the place where the text would stand (start of the user message)
    vecL      ONE trained vector added to the output of layer L at every reply token (as step vector B)
    vecall    one trained vector per layer, same positions
    xattnK    K trained slots (init: skill-token embeddings) read by cross-attention from the CURRENT hidden state at
              every layer: h += scale_l * Wo_l attn(Wq_l h, Wk_l S, Wv_l S), rank 64, 4 heads, Wo = 0 at the start, at
              every reply token. Far more parameters than the others (counts are logged)
    constqK   same module, query = a learned constant per layer: same capacity except Wq, not state-dependent
    A variant may carry its own learning rate: soft32:0.01
Random control (held set): soft/vec values with the trained displacement from the start replaced by a random one of the
same norm per row (rand_<variant>).
Loss = KL(teacher || student) averaged over the reply tokens of the teacher's own replies.
Fidelity on HELD games = 1 - sum KL(skill text || student) / sum KL(skill text || no skill), always against the SKILL
text, also for the placebo-trained control. Sets: 'skillrep' = replies written with the skill (as trained);
'plainrep' = the no-skill arm's own replies (the metric of alf_emb/step_build.py). Whole reply and action tokens only.
    python train.py <skill|placebo> <variant,...> <lr> <steps> <tag> [--max_minutes M]
-> ~/alf_distill/q3_4b/out/<tag>/{<variant>.pt, log.json}
All variants in one process share each example's teacher pass."""
import argparse
import json
import os
import random
import sys
import time

import torch

from common import DEV, P, action_span, load_model, render

ap = argparse.ArgumentParser()
ap.add_argument("teacher"); ap.add_argument("variants"); ap.add_argument("lr", type=float)
ap.add_argument("steps", type=int); ap.add_argument("tag")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--max_minutes", type=float, default=1e9)
ap.add_argument("--n_dev", type=int, default=96)
ap.add_argument("--held", type=int, default=0, help="held states to score at the end (0 = none: lr probes)")
ap.add_argument("--seed", type=int, default=0, help="initial module weights, order of the examples, random controls")
a = ap.parse_args()
O = f"{P}/out/{a.tag}"
os.makedirs(O, exist_ok=True)
t0 = time.time()
log = lambda *x: print(f"[{a.tag} {time.time() - t0:6.0f}s]", *x, flush=True)
torch.manual_seed(a.seed)
tok, model, layers = load_model()
model.requires_grad_(False)
E = model.get_input_embeddings()
D = E.weight.shape[1]
skill = open(f"{P}/skill.md").read()
text = {"skill": skill, "placebo": open(f"{P}/placebo.md").read() if a.teacher == "placebo" else None}
enc = lambda s: tok(s, add_special_tokens=False).input_ids
MARK = "<<<BODY>>>"
HEAD = render(tok, "", MARK).split(MARK)[0]


def prompts(body, t=None):
    return enc(render(tok, text[t] if t else "", body))


def split_prompt(body):
    """soft vectors go between HEAD and the body. The body starts with a newline, so splitting turns the one '\\n\\n' token
    into two '\\n' tokens (all other tokens are unchanged); serving must split the prompt in the same way"""
    full = render(tok, "", body)
    assert full.startswith(HEAD)
    return enc(HEAD), enc(full[len(HEAD):])


# ---------------------------------------------------------------- students
emb_rms = E.weight[: len(tok)].float().pow(2).mean().sqrt().item()
sk_ids = enc(skill)
V = {}                                             # name -> {"z": param, "scale": float, kind}
LR = {}


def tok_init(k):
    src = sk_ids if a.teacher == "skill" else enc(text["placebo"])
    ix = torch.tensor([src[int((i + 0.5) * len(src) / k)] for i in range(k)], device=DEV)
    return E.weight[ix].float() / emb_rms


R_, HEADS = 64, 4
for name in a.variants.split(","):
    name, _, own = name.partition(":")
    LR[name] = float(own) if own else a.lr
    if name.startswith(("xattn", "constq")):
        cq, k, n = name.startswith("constq"), int(name.lstrip("xatnconsq")), len(layers)
        p = {"S": tok_init(k), "Wk": torch.randn(n, D, R_, device=DEV), "Wv": torch.randn(n, D, R_, device=DEV),
             "Wo": torch.zeros(n, R_, D, device=DEV)}
        p["q" if cq else "Wq"] = torch.randn(n, R_, device=DEV) if cq else torch.randn(n, D, R_, device=DEV)
        V[name] = {"kind": "attn", "layers": list(range(n)), "scale": None, "p": p}
    elif name.startswith("soft"):
        V[name] = {"kind": "soft", "scale": emb_rms, "p": {"z": tok_init(int(name[4:]))}}
    else:
        ls = list(range(len(layers))) if name == "vecall" else [int(name[3:])]
        V[name] = {"kind": "vec", "layers": ls, "scale": None, "p": {"z": torch.zeros(len(ls), D, device=DEV)}}
for n, v in V.items():
    v["init"] = {k: x.clone() for k, x in v["p"].items()}
    for x in v["p"].values():
        x.requires_grad_(True)
    v["n_params"] = sum(x.numel() for x in v["p"].values())
STEPF = f"{P}/step.pt"                              # optional: untrained step vectors built for THIS model
STEP = torch.load(STEPF, map_location="cpu") if os.path.exists(STEPF) else None
OLD = {"stepA": "A", "stepB": "B", "stepAB": "AB"} if STEP else {}
active = {}                                        # layer -> (start position, delta)


def hook(l):
    def fn(m, i, o):
        if l not in active:
            return o
        s, d = active[l]
        h = o[0] if isinstance(o, tuple) else o
        if callable(d):
            d = d(h[0, s:])
        h = torch.cat([h[:, :s], h[:, s:] + d.to(h.dtype)], 1)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return fn


for l, m in enumerate(layers):
    m.register_forward_hook(hook(l))


def logits(ids, L, soft=None, at=0):
    """log-probs predicting the last L tokens of ids; soft = embeddings inserted at position `at`"""
    e = E(torch.tensor([ids], device=DEV))
    if soft is not None:
        e = torch.cat([e[:, :at], soft[None].to(e.dtype), e[:, at:]], 1)
    lg = model(inputs_embeds=e, use_cache=False, logits_to_keep=L + 1).logits[0, :-1]
    return torch.log_softmax(lg.float(), -1)


def attn_delta(v, l):
    p, sc = v["p"], v["scale"][l]

    def fn(h):                                     # h [T, D] -> delta [T, D], in float32
        T, d = h.shape[0], R_ // HEADS
        S = p["S"] / D ** 0.5
        k, w = (S @ p["Wk"][l]).view(-1, HEADS, d), (S @ p["Wv"][l]).view(-1, HEADS, d)
        if "q" in p:
            q = p["q"][l].expand(T, -1)
        else:
            x = h.float()
            q = (x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)) @ p["Wq"][l] / D ** 0.5
        at = torch.einsum("thd,khd->htk", q.reshape(T, HEADS, d), k) / d ** 0.5
        o = torch.einsum("htk,khd->thd", at.softmax(-1), w).reshape(T, R_)
        return sc * (o @ p["Wo"][l]) / R_ ** 0.5
    return fn


def student(name, body, y, typ=None):
    active.clear()
    if name in OLD:                                # the existing step vectors (alf_emb), true task type
        ids, c = prompts(body), STEP["types"].index(typ)
        for w in OLD[name]:
            ch, d = STEP["chosen"][w], torch.zeros(len(y), D, device=DEV)
            row = ch["m"] * STEP[w][ch["layer"]][c].float().to(DEV)
            if w == "B":
                d[:] = row
            else:
                am = action_mask(y)
                if am is not None and am.any():
                    d[max(0, int(am.nonzero()[0]) - 1)] = row
            active[ch["layer"]] = (len(ids), d if ch["layer"] not in active else d + active[ch["layer"]][1])
        out = logits(ids + y, len(y))
        active.clear()
        return out
    v = V[name]
    if v["kind"] == "soft":
        pre, post = split_prompt(body)
        return logits(pre + post + y, len(y), v["p"]["z"] * v["scale"], len(pre))
    ids = prompts(body)
    for j, l in enumerate(v["layers"]):
        active[l] = (len(ids), attn_delta(v, j) if v["kind"] == "attn" else v["p"]["z"][j] * v["scale"][j])
    out = logits(ids + y, len(y))
    active.clear()
    return out


def kl(lt, ls):
    return (lt.exp() * (lt - ls)).sum(-1)


def load(teacher, part, n=None):
    R = [json.loads(l) for l in open(f"{P}/pairs_{teacher}.jsonl")]
    R = [r for r in R if r["part"] == part and len(r["y"]) >= 4]
    return R[:n] if n else R


fit = load(a.teacher, "fit")
dev = load("skill", "dev", a.n_dev) if a.teacher == "skill" else load(a.teacher, "dev", a.n_dev)
log(f"fit {len(fit)} dev {len(dev)}; emb rms {emb_rms:.4f}; params " + " ".join(f"{n} {v['n_params']:,}" for n, v in V.items()))

# residual-stream scale per layer (for the vectors' parametrisation): median over REPLY tokens, where the vectors act.
# A mean over the whole prompt is inflated by the first token's massive activation.
rms = {}
hs = [m.register_forward_hook(lambda m, i, o, l=l: rms.setdefault(l, []).append(
    (o[0] if isinstance(o, tuple) else o)[0, at0:].float().pow(2).mean(-1).sqrt().median().item())) for l, m in enumerate(layers)]
with torch.no_grad():
    for r in fit[:8]:
        at0 = len(prompts(r["body"]))
        logits(prompts(r["body"]) + r["y"], len(r["y"]))
for h in hs:
    h.remove()
for v in V.values():
    if v["kind"] != "soft":
        v["scale"] = [0.1 * sum(rms[l]) / len(rms[l]) for l in v["layers"]]


def action_mask(y):
    s, mask, cur = "", [], False                   # tokens after the last '<action>' up to its closing tag
    toks = [tok.decode([t]) for t in y]
    full = "".join(toks)
    span = action_span(full)
    if span is None:
        return None
    st, en = span
    p = 0
    for x in toks:
        mask.append(p < en and p + len(x) > st)
        p += len(x)
    return torch.tensor(mask, device=DEV)


def score(rows, teacher, names):
    """fidelity to `teacher` text on rows with token lists y; per-row KL sums are returned for bootstraps"""
    out = {n: [] for n in ["plain"] + names}
    act = {n: [] for n in ["plain"] + names}
    with torch.no_grad():
        for r in rows:
            lt = logits(prompts(r["body"], teacher) + r["y"], len(r["y"]))
            am = action_mask(r["y"])
            for n in out:
                active.clear()
                ls = logits(prompts(r["body"]) + r["y"], len(r["y"])) if n == "plain" else student(n, r["body"], r["y"], r["type"])
                k = kl(lt, ls)
                out[n].append(k.sum().item())
                act[n].append(k[am].sum().item() if am is not None else 0.0)
    return out, act


# nan = no data (e.g. every reply was cut before its action)
fid = lambda s: {n: 1 - sum(s[n]) / sum(s["plain"]) if sum(s["plain"]) > 0 else float("nan") for n in s if n != "plain"}
opts = {n: torch.optim.Adam(list(v["p"].values()), lr=LR[n], betas=(0.9, 0.99)) for n, v in V.items()}
rng = random.Random(1 + a.seed)
order, hist = [], []
best = {n: (-1e9, None, 0) for n in V}
names = list(V)
stop = False
for step in range(a.steps + 1):
    sched = min(1, (step + 1) / 20) * (0.1 + 0.9 * max(0.0, 1 - step / a.steps))
    if step % a.eval_every == 0 or step == a.steps or stop:
        o, _ = score(dev, a.teacher, names)
        f = fid(o)
        for n in names:
            if f[n] > best[n][0]:
                best[n] = (f[n], {k: x.detach().clone() for k, x in V[n]["p"].items()}, step)
        hist.append({"step": step, "minutes": (time.time() - t0) / 60, "dev_fid": f})
        log(f"step {step} dev fidelity " + " ".join(f"{n} {f[n]:+.3f}" for n in names))
        json.dump({"args": vars(a), "hist": hist}, open(f"{O}/log.json", "w"), indent=1)
        if stop or step == a.steps:
            break
    for _ in range(a.accum):
        if not order:
            order = list(range(len(fit)))
            rng.shuffle(order)
        r = fit[order.pop()]
        with torch.no_grad():
            active.clear()
            lt = logits(prompts(r["body"], a.teacher) + r["y"], len(r["y"]))
        for n in names:
            (kl(lt, student(n, r["body"], r["y"])).mean() / a.accum).backward()
    for n in names:
        torch.nn.utils.clip_grad_norm_(list(V[n]["p"].values()), 1.0)
        for g in opts[n].param_groups:
            g["lr"] = LR[n] * sched
        opts[n].step()
        opts[n].zero_grad()
    if step in (0, 4):
        log(f"step {step} done" + (f": peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if DEV == "cuda" else ""))
    stop = (time.time() - t0) / 60 > a.max_minutes
for n in names:
    for k, x in V[n]["p"].items():
        x.data.copy_(best[n][1][k])
    # effective values: soft = scale * z (embeddings); vec = scale[j] * z[j]; attn = see attn_delta
    torch.save({"variant": n, "kind": V[n]["kind"], "layers": V[n].get("layers"), "scale": V[n]["scale"], "lr": LR[n],
                "teacher": a.teacher, "dev_fid": best[n][0], "step": best[n][2], "n_params": V[n]["n_params"],
                "p": {k: x.cpu() for k, x in best[n][1].items()}}, f"{O}/{n}.pt")
g_ = torch.Generator(device=DEV).manual_seed(a.seed)
RAND = []
for n in names if a.held else []:
    if V[n]["kind"] != "attn":
        z0, z = V[n]["init"]["z"], V[n]["p"]["z"].detach()
        r = torch.randn(z.shape, generator=g_, device=DEV)
        r = r / r.norm(dim=-1, keepdim=True) * (z - z0).norm(dim=-1, keepdim=True)
        V["rand_" + n] = {**V[n], "p": {"z": z0 + r}}
        RAND.append("rand_" + n)
        torch.save({"variant": "rand_" + n, "kind": V[n]["kind"], "layers": V[n].get("layers"), "scale": V[n]["scale"], "lr": 0,
                    "teacher": a.teacher, "dev_fid": float("nan"), "step": 0, "n_params": V[n]["n_params"],
                    "p": {"z": (z0 + r).cpu()}}, f"{O}/rand_{n}.pt")
res = {"args": vars(a), "hist": hist, "best": {n: [best[n][0], best[n][2]] for n in names},
       "lr": LR, "n_params": {n: V[n]["n_params"] for n in names}}
if a.held:
    H = {"skillrep": load("skill", "held", a.held)}
    H["plainrep"] = [json.loads(l) for l in open(f"{P}/held_plain.jsonl")][: a.held]
    if a.teacher == "placebo":
        log("control: trained on irrelevant text, scored against the SKILL text")
    res["held"] = {}
    for k, rows in H.items():
        o, ac = score(rows, "skill", names + RAND + list(OLD))
        res["held"][k] = {"n": len(rows), "game": [r["game"] for r in rows], "kl": o, "kl_action": ac, "fid": fid(o), "fid_action": fid(ac)}
        log(f"HELD {k} n={len(rows)} fidelity to the SKILL text: " + " ".join(f"{n} {v:+.3f}" for n, v in fid(o).items()))
        log(f"HELD {k} action tokens: " + " ".join(f"{n} {v:+.3f}" for n, v in fid(ac).items()))
json.dump(res, open(f"{O}/log.json", "w"), indent=1)
log("DONE")
