"""Smoke test for step_ext.py (2026-12-17): fake step.pt files on a live eager vLLM server.
  zero vectors      -> greedy replies identical to no extension (masks/hooks do not disturb the forward)
  big B, layer G    -> replies change; stats count decode tokens and '>' triggers
    python step_smoke.py <port> <model> <n_layers> <hidden> <probes.jsonl> <tmpdir>"""
import json
import sys
import urllib.request

import torch

port, model, n, H, probes, tmp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
GATE = sys.argv[7] if len(sys.argv) > 7 else "learned"
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(model)
GT = [i for i in range(len(tok)) if tok.decode([i]) == ">"]
G = round(0.5 * n)


def post(path, body):
    req = urllib.request.Request(f"http://localhost:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


def fake(scale):
    gen = torch.Generator().manual_seed(0)
    v = torch.randn(6, H, generator=gen) * scale
    gate = {"layer": G, "mu": torch.zeros(H), "sd": torch.ones(H), "W": torch.randn(H, 6, generator=gen), "b": torch.zeros(6)}
    p = f"{tmp}/fake_{scale}.pt"
    types = ["look_at_obj_in_light", "pick_and_place", "pick_clean_then_place_in_recep",
             "pick_cool_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_two_obj_and_place"]
    torch.save({"gate": gate, "types": types, "A": {G: v}, "B": {G: v}, "n_layers": n,
                "chosen": {"A": {"layer": G, "m": 1.0}, "B": {"layer": G, "m": 1.0}}}, p)
    return p


rows = [json.loads(l) for l in open(probes)][:8]
print("gate", GATE, "probe tasks:", [r["user"].split("Your task is to: ")[1].split(chr(10))[0] for r in rows])


def run():
    outs = []
    for r in rows:
        d = post("/v1/chat/completions", {"model": model, "temperature": 0, "max_tokens": 200,
                 "messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                 "chat_template_kwargs": {"enable_thinking": False}})
        outs.append(d["choices"][0]["message"]["content"])
    return outs


base = run()
print("set zero", post("/collective_rpc", {"method": "step_set", "args": [fake(0.0), "AB", 0, GT, GATE]}))
z = run()
print("zero vectors identical:", sum(a == b for a, b in zip(base, z)), "/", len(base))
print("stats", post("/collective_rpc", {"method": "step_stats"}))
print("set big", post("/collective_rpc", {"method": "step_set", "args": [fake(5.0), "AB", 0, GT, GATE]}))
b = run()
print("big vectors changed:", sum(a != c for a, c in zip(base, b)), "/", len(base))
print("stats", post("/collective_rpc", {"method": "step_stats"}))
print("example base:", repr(base[0][-160:]))
print("example big :", repr(b[0][-160:]))
post("/collective_rpc", {"method": "step_clear"})
