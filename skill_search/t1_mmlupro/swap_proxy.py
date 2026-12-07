"""One-GPU SkillOpt training: a proxy in front of the answer (target) and skill-edit (optimizer) vLLM servers.

SkillOpt alternates between rollouts (target calls) and skill edits (optimizer calls), so with two servers on two GPUs
one GPU always sits idle. This proxy lets both roles share one GPU (2026-12-07):

  --mode swap    two vLLM servers on the same GPU, both started with --enable-sleep-mode. Only one is awake. A request
                 for the sleeping role waits until the awake role's in-flight requests finish (new requests for the awake
                 role are held once the other role asks for a switch, so neither starves), then the awake server is put to sleep
                 (level 1: weights to CPU RAM, KV cache freed) and the other is woken.
  --mode shared  target and optimizer are the same model: one server, no swapping. The shared server runs without
                 --reasoning-parser so target replies keep their <think>...</think> text (ALFWorld's action parser needs
                 it, as with the old separate target server); for optimizer replies the proxy does what the qwen3
                 reasoning parser did on the old optimizer server: text up to </think> goes to reasoning_content,
                 the rest is the content.

  swap_proxy.py --mode swap|shared --target-port P1 --opt-port P2 --target-backend URL [--opt-backend URL]
                [--strip-opt-think]
"""
import argparse
import asyncio
import json
import time

from aiohttp import ClientSession, ClientTimeout, web

ROLES = ("target", "opt")


def strip_think(text):
    """As vLLM's qwen3 reasoning parser: reasoning before </think>, content after. No </think> = all reasoning."""
    if text is None:
        return None, None
    if "</think>" not in text:
        return text.replace("<think>", "", 1).strip() or None, None
    reasoning, content = text.split("</think>", 1)
    return reasoning.replace("<think>", "", 1).strip() or None, content.lstrip("\n") or None


class Swapper:
    def __init__(self, backends, mode, session):
        self.backends, self.mode, self.s = backends, mode, session
        self.active = None  # role whose server is awake (swap mode)
        self.inflight = {r: 0 for r in ROLES}
        self.want = None  # role a waiting request asked to switch to
        self.cond = asyncio.Condition()
        self.swaps = 0

    async def _call(self, url, method="POST"):
        async with self.s.request(method, url, timeout=ClientTimeout(total=1800)) as r:
            body = await r.text()
            if r.status != 200:
                raise RuntimeError(f"{url} -> {r.status} {body[:200]}")
            return body

    async def init(self):
        if self.mode != "swap":
            return
        # Leave the optimizer asleep and the target awake (rollouts come first).
        for r in ROLES:
            st = json.loads(await self._call(self.backends[r] + "/is_sleeping", "GET"))["is_sleeping"]
            print(f"[proxy] {r} is_sleeping={st}", flush=True)
        await self._switch_to("target")

    async def _switch_to(self, role):
        other = "opt" if role == "target" else "target"
        t0 = time.time()
        if json.loads(await self._call(self.backends[other] + "/is_sleeping", "GET"))["is_sleeping"] is False:
            await self._call(self.backends[other] + "/sleep?level=1")
        if json.loads(await self._call(self.backends[role] + "/is_sleeping", "GET"))["is_sleeping"]:
            await self._call(self.backends[role] + "/wake_up")
        self.active = role
        self.swaps += 1
        print(f"[proxy] {time.strftime('%F %T')} awake={role} swap#{self.swaps} took {time.time() - t0:.1f}s", flush=True)

    async def acquire(self, role):
        if self.mode != "swap":
            return
        other = "opt" if role == "target" else "target"
        async with self.cond:
            # Go when our server is awake and no switch to the other role is pending. Otherwise ask for a switch
            # (blocks new requests of the awake role) and do it once the awake role's in-flight requests are done.
            while not (self.active == role and self.want != other):
                if self.active != role:
                    if self.want is None:
                        self.want = role
                    if self.want == role and self.inflight[other] == 0:
                        await self._switch_to(role)
                        self.want = None
                        self.cond.notify_all()
                        continue
                await self.cond.wait()
            self.inflight[role] += 1

    async def release(self, role):
        if self.mode != "swap":
            return
        async with self.cond:
            self.inflight[role] -= 1
            self.cond.notify_all()


def make_app(args, role, swapper, session):
    backend = swapper.backends[role]
    strip = role == "opt" and args.strip_opt_think

    async def handle(request):
        path = request.match_info["tail"]
        body = await request.read()
        gated = path.startswith("v1/") and request.method == "POST"
        if gated:
            await swapper.acquire(role)
        try:
            async with session.request(request.method, f"{backend}/{path}", data=body, params=request.query,
                                       headers={"Content-Type": request.headers.get("Content-Type", "application/json")},
                                       timeout=ClientTimeout(total=None)) as r:
                data = await r.read()
                status, ctype = r.status, r.headers.get("Content-Type", "application/json")
        finally:
            if gated:
                await swapper.release(role)
        if strip and status == 200 and path.endswith("chat/completions"):
            obj = json.loads(data)
            for ch in obj.get("choices") or []:
                msg = ch.get("message") or {}
                reasoning, content = strip_think(msg.get("content"))
                msg["content"], msg["reasoning_content"] = content, reasoning
            data = json.dumps(obj).encode()
        return web.Response(body=data, status=status, headers={"Content-Type": ctype})

    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["swap", "shared"], required=True)
    ap.add_argument("--target-port", type=int, required=True)
    ap.add_argument("--opt-port", type=int, required=True)
    ap.add_argument("--target-backend", required=True)
    ap.add_argument("--opt-backend")
    ap.add_argument("--strip-opt-think", action="store_true")
    args = ap.parse_args()
    backends = {"target": args.target_backend.rstrip("/"),
                "opt": (args.opt_backend or args.target_backend).rstrip("/")}
    session = ClientSession(timeout=ClientTimeout(total=None))
    swapper = Swapper(backends, args.mode, session)
    await swapper.init()
    for role, port in (("target", args.target_port), ("opt", args.opt_port)):
        runner = web.AppRunner(make_app(args, role, swapper, session), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
    print(f"[proxy] mode={args.mode} target :{args.target_port}->{backends['target']} "
          f"opt :{args.opt_port}->{backends['opt']} strip_opt_think={args.strip_opt_think}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
