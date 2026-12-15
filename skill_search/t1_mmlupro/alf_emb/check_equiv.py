"""Check that steer_ext (vLLM) steers like Adil's hooks.inject (HF): greedy continuations of the same prompts,
unsteered and steered, in both engines. Run with a vLLM server already up (steer set via RPC by this script).
    MODEL=... python check_equiv.py <vectors.pt> <layers> <gamma> <vllm port>"""
import json
import os
import sys
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/alf_emb/kit"))
import alf_common as A  # noqa: E402
from src import hooks  # noqa: E402

vec, layers, gamma, port = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
model_id = os.environ["MODEL"]
bodies = A.neutral_prompts(50)[-3:]
N = 40


def post(path, obj):
    req = urllib.request.Request(f"http://localhost:{port}{path}", json.dumps(obj).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read() or b"{}")


def vllm_gen():
    out = []
    for b in bodies:
        r = post("/v1/chat/completions", {"model": model_id, "max_tokens": N, "temperature": 0,
                                          "messages": [{"role": "system", "content": A.SYSTEM},
                                                       {"role": "user", "content": b}],
                                          "chat_template_kwargs": {"enable_thinking": False}})
        out.append(r["choices"][0]["message"]["content"])
    return out


v_plain = vllm_gen()
print("rpc set:", post("/collective_rpc", {"method": "steer_set", "args": [vec, layers, str(gamma)]}))
v_steer = vllm_gen()
print("rpc stats:", post("/collective_rpc", {"method": "steer_stats"}))
post("/collective_rpc", {"method": "steer_clear"})

tok, model, L = A.load_model(model_id)
blob = torch.load(vec, map_location="cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from steer_ext import _parse_layers  # noqa: E402
vecs = {l: blob["vectors"][l] for l in _parse_layers(layers, len(L))}


def hf_gen(ctx):
    out = []
    for b in bodies:
        ids = tok(A.render(tok, "", b), return_tensors="pt").to("cuda")
        with torch.no_grad():
            if ctx:
                with hooks.inject(L, vecs, gamma=gamma, mode="relative"):
                    g = model.generate(**ids, max_new_tokens=N, do_sample=False)
            else:
                g = model.generate(**ids, max_new_tokens=N, do_sample=False)
        out.append(tok.decode(g[0, ids.input_ids.shape[1]:], skip_special_tokens=True))
    return out


h_plain, h_steer = hf_gen(False), hf_gen(True)


def common_words(a, b):
    a, b = a.split(), b.split()
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


for i in range(len(bodies)):
    print(f"--- prompt {i}")
    print(f"  plain  vLLM: {v_plain[i][:110]!r}\n         HF  : {h_plain[i][:110]!r}   same first words: {common_words(v_plain[i], h_plain[i])}")
    print(f"  steer  vLLM: {v_steer[i][:110]!r}\n         HF  : {h_steer[i][:110]!r}   same first words: {common_words(v_steer[i], h_steer[i])}")
    print(f"  steered differs from plain (vLLM): {v_steer[i] != v_plain[i]}")
