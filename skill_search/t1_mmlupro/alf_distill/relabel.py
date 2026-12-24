"""Context distillation, stage 2 (2026-12-22): paired teacher replies. For sampled game states from BOTH arms' play,
sample one reply with the skill text in the prompt and one with a same-length irrelevant (placebo) text.
    python relabel.py <skill|placebo> <server base url>      (vLLM /v1/completions, T 1.0)
-> ~/alf_distill/q3_4b/pairs_<teacher>.jsonl: {part, type, game, arm, body, resp, finish}
   also states.jsonl (the sampled states, identical for both teachers) and placebo.md
Replies are cut at MAXY tokens (the KL is taken over the reply's first MAXY tokens)."""
import asyncio
import glob
import json
import os
import random
import re
import sys

import aiohttp
from transformers import AutoTokenizer

from common import AC, MAXY, MODEL, P, TAG, render

TEACH, URL = sys.argv[1], sys.argv[2]
OUTS = os.path.expanduser(os.environ.get("ALF_DISTILL_OUTS", "~/skillopt_work/outputs"))
N = json.loads(os.environ.get("ALF_DISTILL_N", '{"fit": 6000, "dev": 96, "held": 240}'))          # states per part, half from each arm, equal per task type
tok = AutoTokenizer.from_pretrained(MODEL)
skill = open(f"{P}/skill.md").read()
SEC = AC.skill_section(skill) + "\n"
desc = lambda s: s.strip().rstrip(".").strip().lower()


def states():
    """Replies carry no game id, so a state is matched to its game by the task sentence; sentences shared by games of
    different parts are dropped, so no held-out task sentence is ever seen in fit/dev."""
    games = json.load(open(f"{P}/games.json"))
    d2g = {}
    for arm in ["skill", "none"]:
        for l in (l for f in sorted(glob.glob(f"{OUTS}/alf_distill_{TAG}_{arm}_s*/results.jsonl")) for l in open(f)):
            r = json.loads(l)
            d2g.setdefault(desc(r["task_description"]), set()).add(str(r["id"]))
    part, dropped = {}, 0
    for d, ids in d2g.items():
        ps, ts = {games[i]["part"] for i in ids}, {games[i]["type"] for i in ids}
        if len(ps) == 1 and len(ts) == 1:
            part[d] = (ps.pop(), ts.pop())
        else:
            dropped += 1
    pool = {}
    for arm in ["skill", "none"]:
        for l in open(f"{P}/rec_{arm}.jsonl"):
            r = json.loads(l)
            u = r["user"]
            if arm == "skill":
                assert u.startswith(SEC)
                u = u[len(SEC):]
            m = re.search(r"Your task is to: (.*?)\n", u)
            pt = part.get(desc(m.group(1))) if m else None
            if pt:
                pool.setdefault((pt[0], pt[1], arm), {}).setdefault(u, (desc(m.group(1)), r["response"], r["finish"]))
    print("task sentences", len(d2g), "dropped (shared across parts/types)", dropped)
    rng, out = random.Random(0), []
    for (p, t, arm), bodies in sorted(pool.items()):
        b = sorted(bodies.items())
        rng.shuffle(b)
        q = N[p] // 12
        print(p, t, arm, "states", len(b), "take", min(q, len(b)))
        out += [{"part": p, "type": t, "arm": arm, "game": g, "own": own, "own_finish": fin, "body": x} for x, (g, own, fin) in b[:q]]
    rng.shuffle(out)
    return out


async def main():
    st = states()
    if TEACH == "skill":
        text = skill
        json.dump(st, open(f"{P}/states.json", "w"))
        with open(f"{P}/held_plain.jsonl", "w") as f:      # the no-skill arm's own replies on held games
            for x in st:
                if x["part"] == "held" and x["arm"] == "none":
                    y = tok(x["own"], add_special_tokens=False).input_ids
                    if x["own_finish"] == "stop":
                        y.append(tok.convert_tokens_to_ids("<|im_end|>"))
                    f.write(json.dumps({**x, "y": y[:MAXY]}) + "\n")
    else:
        text, info = AC.make_placebo(tok, skill)
        open(f"{P}/placebo.md", "w").write(text)
        print("placebo", info)
    sem = asyncio.Semaphore(256)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        async def one(i, x):
            ids = tok(render(tok, text, x["body"]), add_special_tokens=False).input_ids
            async with sem, s.post(f"{URL}/v1/completions", json={
                    "model": MODEL, "prompt": ids, "max_tokens": MAXY, "temperature": 1.0, "seed": i,
                    "return_token_ids": True, "skip_special_tokens": False}) as r:
                assert r.status == 200, await r.text()
                c = (await r.json())["choices"][0]
            return {**x, "y": c["token_ids"], "resp": c["text"], "finish": c["finish_reason"]}
        res = await asyncio.gather(*[one(i, x) for i, x in enumerate(st)])
    with open(f"{P}/pairs_{TEACH}.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    L = sorted(len(r["y"]) for r in res)
    print(TEACH, len(res), "median reply", L[len(L) // 2], "cut at max", sum(r["finish"] == "length" for r in res))

asyncio.run(main())
