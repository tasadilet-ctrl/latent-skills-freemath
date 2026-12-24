"""Does the server play the vectors that were trained? For one .pt file:
 1. HF model + saved file reproduces the dev fidelity logged in training (file and formulas are right)
 2. greedy replies from the server: its log-probs vs HF with the vectors, and vs HF without (hooks are right)
    check_serve.py <server url> <variant.pt>"""
import json
import sys
import urllib.request

import torch

from common import DEV, P, load_model, render
from serve_ext import layer_delta
from soft_proxy import reserved, soft_ids

url, path = sys.argv[1], sys.argv[2]
blob = torch.load(path, map_location="cpu")
tok, model, layers = load_model()
p = {k: x.to(DEV).float() for k, x in blob["p"].items()}
E = model.get_input_embeddings()
R0, on, start = reserved(tok), [False], [0]
enc = lambda s: tok(s, add_special_tokens=False).input_ids


def hook(l):
    def fn(m, i, o):
        if not on[0]:
            return
        h = o[0] if isinstance(o, tuple) else o
        d = layer_delta(blob, p, l, h[0, start[0]:])
        if d is None:
            return
        h = torch.cat([h[:, :start[0]], h[:, start[0]:] + d.to(h.dtype)], 1)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return fn


for l, m in enumerate(layers):
    m.register_forward_hook(hook(l))


def lp(ids, y, steer):
    t = torch.tensor([ids + y], device=DEV)
    e = E(t.clamp(max=R0 - 1))
    if blob["kind"] == "soft" and steer:
        k = t[0] >= R0
        e = e.clone()
        e[0, k] = (p["z"] * blob["scale"])[t[0, k] - R0].to(e.dtype)
    on[0], start[0] = steer, len(ids)
    out = torch.log_softmax(model(inputs_embeds=e, use_cache=False, logits_to_keep=len(y) + 1).logits[0, :-1].float(), -1)
    on[0] = False
    return out


soft = blob["kind"] == "soft"
K = len(p["z"]) if soft else 0
plain = lambda b: enc(render(tok, "", b))
stud = lambda b: soft_ids(tok, b, K) if soft else plain(b)
teach = open(f"{P}/{'skill' if blob['teacher'] == 'skill' else 'placebo'}.md").read()
kl = lambda a, b: (a.exp() * (a - b)).sum().item()
with torch.no_grad():
    rows = [json.loads(l) for l in open(f"{P}/pairs_{blob['teacher']}.jsonl")]
    rows = [r for r in rows if r["part"] == "dev" and len(r["y"]) >= 4][:96]
    a = b = 0
    for r in rows:
        lt = lp(enc(render(tok, teach, r["body"])), r["y"], False)
        a += kl(lt, lp(stud(r["body"]), r["y"], True))
        b += kl(lt, lp(plain(r["body"]), r["y"], False))
    f = 1 - a / b
    print(f"{blob['variant']}: dev fidelity logged {blob['dev_fid']:.3f} recomputed {f:.3f}")
    ds, dp = [], []
    for r in rows[:8]:
        ids = stud(r["body"])
        q = {"model": "Qwen/Qwen3-4B", "prompt": ids, "temperature": 0, "max_tokens": 200, "logprobs": 1, "return_token_ids": True}
        c = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", json.dumps(q).encode(),
                       {"Content-Type": "application/json"}), timeout=600).read())["choices"][0]
        y, sv = c["token_ids"], torch.tensor(c["logprobs"]["token_logprobs"], device=DEV)
        yi = torch.tensor(y, device=DEV)[:, None]
        n = min(len(y), len(sv))
        ds.append((lp(ids, y, True).gather(1, yi)[:n, 0] - sv[:n]).abs().mean().item())
        dp.append((lp(plain(r["body"]), y, False).gather(1, yi)[:n, 0] - sv[:n]).abs().mean().item())
s, q = sum(ds) / 8, sum(dp) / 8
print(f"server log-prob gap: to HF with the vectors {s:.4f}, to HF without them {q:.4f}")
ok = abs(f - blob["dev_fid"]) < 0.02 and s < 0.05 and s < q / 3
print("SERVE_OK" if ok else "SERVE_MISMATCH", blob["variant"])
sys.exit(0 if ok else 1)
