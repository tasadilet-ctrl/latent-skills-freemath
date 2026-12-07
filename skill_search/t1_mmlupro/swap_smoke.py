"""Smoke test for alf_train1.sh + swap_proxy.py on real vLLM servers (run via SMOKE=... alf_train1.sh).
Sends target requests (thinking as THINK), an optimizer request (thinking on), then target again; prints replies and
GPU memory after each phase. Uses the env vars alf_train1.sh exports."""
import concurrent.futures as cf
import json
import os
import subprocess
import time
import urllib.request


def chat(role, text, think, max_tokens):
    base, model = os.environ[f"{role}_QWEN_CHAT_BASE_URL"], os.environ[f"{role}_QWEN_CHAT_MODEL"]
    payload = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
               "temperature": 1.0, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["message"]


def gpu():
    g = os.environ.get("SMOKE_GPU", "0")
    return subprocess.run(["nvidia-smi", "-i", g, "--query-gpu=memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


think = os.environ.get("THINK", "enabled") == "enabled"
q = "You are in a kitchen. Task: put a clean mug in the coffeemachine. Reply as <think>...</think><action>...</action>."
for phase in ("target", "optimizer", "target"):
    t0 = time.time()
    if phase == "target":
        with cf.ThreadPoolExecutor(8) as ex:
            msgs = list(ex.map(lambda _: chat("TARGET", q, think, 2048), range(8)))
    else:
        msgs = [chat("OPTIMIZER", "Write one short rule for an ALFWorld agent. Think briefly first.", True, 4096)]
    m = msgs[0]
    print(f"== {phase}: {len(msgs)} replies in {time.time() - t0:.0f}s, gpu mem {gpu()}")
    print("   content:", repr((m.get("content") or "")[:300]))
    print("   reasoning:", repr((m.get("reasoning_content") or m.get("reasoning") or "")[:150]))
