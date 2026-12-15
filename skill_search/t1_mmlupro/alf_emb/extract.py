"""Step 1: build the three embedding vectors of an ALFWorld skill (Adil's src/extract_vectors.py, ALFWorld rendering).

    MODEL=Qwen/Qwen3.5-4B python extract.py <skill.md> <out_dir>

Pool: Adil's 50 neutral everyday tasks (pools/neutral_tasks.jsonl), NOT ALFWorld games, so the vector cannot
memorise the benchmark. Each prompt is read three ways, rendered as SkillOpt's runner renders a step (skill in the
user turn under its "## Skill Knowledge" wrapper), at the FINAL PROMPT TOKEN of every decoder layer:
    S = skill section + prompt      P = length-matched placebo section + prompt      N = prompt alone
and the three vectors are the mean differences (one per layer), as in Adil's kit:
    placebo  = S - P   the controlled vector ("a skill section exists" cancels)
    nothing  = S - N   the uncontrolled vector
    control  = P - N   the null: prompt presence only, no procedure
Saved in the kit's format (vectors/norm/coherence/meta) as <out_dir>/v_{placebo,nothing,control}.pt, plus the
placebo text it used (placebo.md) and placebo_info.json.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alf_common as A  # noqa: E402

skill_path, out = sys.argv[1], sys.argv[2]
model_id = os.environ["MODEL"]
os.makedirs(out, exist_ok=True)
tok, model, layers = A.load_model(model_id)
n_layers = len(layers)
skill = open(skill_path).read()
placebo, info = A.make_placebo(tok, skill)
open(f"{out}/placebo.md", "w").write(placebo)
json.dump(info, open(f"{out}/placebo_info.json", "w"))
print(f"[extract] {model_id} layers={n_layers} placebo {info}", flush=True)

store = {}
hs = [layers[l].register_forward_hook(
    (lambda l: lambda m, a, o: store.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu()))(l))
    for l in range(n_layers)]


@torch.no_grad()
def read(skill_text, body):
    ids = tok(A.render(tok, skill_text, body), return_tensors="pt").to("cuda")
    model(**ids)
    return torch.stack([store[l] for l in range(n_layers)])


diffs = {"placebo": [], "nothing": [], "control": []}
for i, p in enumerate(A.neutral_prompts(50)):
    S, P, N = read(skill, p), read(placebo, p), read("", p)
    diffs["placebo"].append(S - P)
    diffs["nothing"].append(S - N)
    diffs["control"].append(P - N)
    if (i + 1) % 10 == 0:
        print(f"[extract]   {i + 1}/50", flush=True)
for h in hs:
    h.remove()

for arm, d in diffs.items():
    stack = torch.stack(d)
    mean = stack.mean(0)
    coh = torch.nn.functional.cosine_similarity(stack, mean.unsqueeze(0).expand_as(stack), dim=-1).mean(0)
    torch.save({"vectors": {l: mean[l].clone() for l in range(n_layers)}, "norm": mean.norm(dim=-1), "coherence": coh,
                "meta": {"pool": "neutral", "n": len(d), "n_layers": n_layers, "model": model_id, "arm": arm,
                         "skill": os.path.basename(skill_path), "skill_position": "user (SkillOpt ALFWorld wrapper)"}},
               f"{out}/v_{arm}.pt")
    print(f"[extract] {arm}: norm/coherence at 25/50/75% depth: " + "  ".join(
        f"L{l} {mean[l].norm():.2f}/{coh[l]:+.2f}" for l in (n_layers // 4, n_layers // 2, 3 * n_layers // 4)),
        flush=True)
