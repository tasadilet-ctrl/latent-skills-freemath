"""Recording proxy for the step-vector pipeline (2026-12-17): forwards SkillOpt's chat requests to a real vLLM
server unchanged and logs each (system, user, response) so the replies can be re-read by the HF model with and
without the skill text in context (Rakhat's make_step_vector.py reads the model's OWN replies the same way).
    python record_proxy.py <port> <upstream base, e.g. http://localhost:8000> <out.jsonl>
Only ever pointed at TRAINING games (train, valid_seen), never test."""
import json
import sys

import aiohttp
from aiohttp import web

port, up, out = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
f = open(out, "a")
sess = None


async def chat(req):
    global sess
    if sess is None:
        sess = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600))
    body = await req.json()
    async with sess.post(f"{up}/v1/chat/completions", json=body) as r:
        data = await r.json()
        status = r.status
    if status == 200:
        msgs = body["messages"]
        f.write(json.dumps({"system": msgs[0]["content"], "user": msgs[-1]["content"],
                            "response": data["choices"][0]["message"]["content"] or "",
                            "finish": data["choices"][0].get("finish_reason")}) + "\n")
        f.flush()
    return web.json_response(data, status=status)


async def passthru(req):
    async with aiohttp.ClientSession() as s, s.get(f"{up}{req.path}") as r:
        return web.Response(body=await r.read(), status=r.status, content_type=r.content_type)

app = web.Application(client_max_size=1 << 28)
app.add_routes([web.post("/v1/chat/completions", chat), web.get("/health", passthru), web.get("/v1/models", passthru)])
web.run_app(app, port=port, print=None)
