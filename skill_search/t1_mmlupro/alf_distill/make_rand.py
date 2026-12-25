"""Random control for training seed 0 of Qwen3-4B (seeds 1, 2 were saved by train.py): the trained displacement from the start
is replaced by a random one with the same norm per row, as in train.py.   make_rand.py -> out/full_skill/rand_{vecall,soft128}.pt"""
import glob
import os

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from common import MODEL, P

tok = AutoTokenizer.from_pretrained(MODEL)
for f in glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/*/*.safetensors")):
    with safe_open(f, "pt") as s:
        if "model.embed_tokens.weight" in s.keys():
            E = s.get_tensor("model.embed_tokens.weight").float()
rms = E[: len(tok)].pow(2).mean().sqrt().item()
src = tok(open(f"{P}/skill.md").read(), add_special_tokens=False).input_ids
g = torch.Generator().manual_seed(0)
for v in ["vecall", "soft128"]:
    b = torch.load(f"{P}/out/full_skill/{v}.pt", map_location="cpu")
    z = b["p"]["z"].float()
    z0 = torch.zeros_like(z) if v == "vecall" else E[[src[int((i + 0.5) * len(src) / 128)] for i in range(128)]] / rms
    r = torch.randn(z.shape, generator=g)
    r = r / r.norm(dim=-1, keepdim=True) * (z - z0).norm(dim=-1, keepdim=True)
    torch.save({**b, "variant": "rand_" + v, "lr": 0, "dev_fid": float("nan"), "step": 0, "p": {"z": z0 + r}}, f"{P}/out/full_skill/rand_{v}.pt")
    print(v, "rms check", round(b["scale"], 6) if v == "soft128" else "", round(rms, 6), "moved", (z - z0).norm(dim=-1).mean().item(),
          "start", z0.norm(dim=-1).mean().item())
