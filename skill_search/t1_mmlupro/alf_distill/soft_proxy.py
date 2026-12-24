"""Chat requests -> /v1/completions with K reserved tokens at the start of the user message (where serve_ext.py puts the
trained prompt vectors), split exactly as in training (train.py split_prompt).   soft_proxy.py <port> <upstream> <K>"""
import sys

import aiohttp
from aiohttp import web
from transformers import AutoTokenizer

from common import AC, MODEL, render


def reserved(tok):
    return len(tok)                                # ids len(tok)..151935 exist in the embedding but not in the tokenizer


def soft_ids(tok, body, k):
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    head = render(tok, "", "<<<BODY>>>").split("<<<BODY>>>")[0]
    full = render(tok, "", body)
    assert full.startswith(head)
    return enc(head) + [reserved(tok) + i for i in range(k)] + enc(full[len(head):])


if __name__ == "__main__":
    port, up, K = int(sys.argv[1]), sys.argv[2].rstrip("/"), int(sys.argv[3])
    tok, sess = AutoTokenizer.from_pretrained(MODEL), [None]

    async def chat(req):
        b = await req.json()
        ms = b["messages"]
        assert len(ms) == 2 and ms[0]["content"] == AC.SYSTEM and b["chat_template_kwargs"]["enable_thinking"]
        if sess[0] is None:
            sess[0] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600))
        q = {"model": b["model"], "prompt": soft_ids(tok, ms[1]["content"], K), "temperature": b.get("temperature", 1.0),
             "max_tokens": b.get("max_tokens") or b["max_completion_tokens"]}
        async with sess[0].post(f"{up}/v1/completions", json=q) as r:
            d = await r.json()
            if r.status != 200:
                return web.json_response(d, status=r.status)
        c = d["choices"][0]
        return web.json_response({"id": d["id"], "object": "chat.completion", "model": d["model"], "usage": d["usage"], "choices": [
            {"index": 0, "finish_reason": c["finish_reason"], "message": {"role": "assistant", "content": c["text"]}}]})

    async def health(req):
        return web.Response(text="ok")
    app = web.Application(client_max_size=1 << 28)
    app.add_routes([web.post("/v1/chat/completions", chat), web.get("/health", health)])
    web.run_app(app, port=port, print=None)
