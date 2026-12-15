"""Record the exact step prompts SkillOpt's ALFWorld runner sends, on the TRAINING games (never test): a fake
OpenAI endpoint that logs each user message and always answers `look`. The first prompt of each game (step 0) is
the probe set for fidelity / degeneration (Adil's 04_/05_ steps, ALFWorld prompts instead of LiveMath).
    python capture_probes.py <port> <out.jsonl>     (then run eval_only.py --split train against it)"""
import json
import sys

from aiohttp import web

port, out = int(sys.argv[1]), sys.argv[2]
f = open(out, "w")


async def chat(req):
    body = await req.json()
    msgs = body["messages"]
    f.write(json.dumps({"system": msgs[0]["content"], "user": msgs[-1]["content"]}) + "\n")
    f.flush()
    return web.json_response({"choices": [{"message": {"role": "assistant",
                                                       "content": "<think>probe</think><action>look</action>"},
                                           "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


async def health(req):
    return web.Response(text="ok")

app = web.Application(client_max_size=1 << 28)
app.add_routes([web.post("/v1/chat/completions", chat), web.get("/health", health)])
web.run_app(app, port=port, print=None)
