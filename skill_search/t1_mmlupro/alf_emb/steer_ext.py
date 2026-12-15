"""vLLM worker extension: Adil's embedding-skill injection (src/hooks.py inject, mode "relative", positions "all")
inside vLLM, so ALFWorld rollouts get vLLM's speed and kernels (2026-12-15).

    vllm serve ... --enforce-eager -O0 --worker-extension-cls steer_ext.SteerExt   (PYTHONPATH has this dir)
    POST /collective_rpc {"method": "steer_set", "args": ["<vectors.pt>", "<layers e.g. 16 or 12-20>", "<gamma>"]}

Adil's hook, on every forward pass (prompt prefill and each decode step), at each chosen layer:
    h <- h + gamma * ||h|| * v / ||v||          h = the residual stream after that layer, per token
vLLM's Qwen decoder layers return (hidden_states, residual) with the stream = hidden_states + residual (the add is
fused into the next layer's norm), so the hook measures ||hidden_states + residual|| and adds the delta to
hidden_states. Eager mode (-O0, --enforce-eager) is required: compiled graphs / CUDA graphs would skip Python hooks.
"""
import torch


def _decoder_layers(model):
    best = None
    for _, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) > 0 and "DecoderLayer" in type(mod[0]).__name__:
            if best is None or len(mod) > len(best):
                best = mod
    if best is None:
        raise RuntimeError("no decoder layers found")
    return best


def _parse_layers(spec, n):
    out = []
    for part in str(spec).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    assert all(0 <= l < n for l in out), f"layers {out} out of range 0..{n - 1}"
    return out


class SteerExt:
    def steer_set(self, path, layers, gamma):
        self.steer_clear()
        dl = _decoder_layers(self.model_runner.model)
        blob = torch.load(path, map_location="cpu")
        assert blob["meta"]["n_layers"] == len(dl), (blob["meta"]["n_layers"], len(dl))
        chosen, g = _parse_layers(layers, len(dl)), float(gamma)
        self._steer_handles, self._steer_calls = [], [0]

        def make(unit):
            def fn(module, args, out):
                h, res = out
                u = unit.to(device=h.device, dtype=h.dtype)
                stream = h if res is None else h + res
                self._steer_calls[0] += 1
                return (h + g * stream.norm(dim=-1, keepdim=True) * u, res)
            return fn

        for l in chosen:
            v = blob["vectors"][l].float()
            self._steer_handles.append(dl[l].register_forward_hook(make(v / v.norm().clamp(min=1e-6))))
        return {"layers": chosen, "gamma": g, "n_layers": len(dl), "vec": str(path).split("/")[-1]}

    def steer_clear(self):
        for hd in getattr(self, "_steer_handles", []):
            hd.remove()
        self._steer_handles = []
        return "cleared"

    def steer_stats(self):
        return {"hook_calls": getattr(self, "_steer_calls", [0])[0], "n_hooks": len(getattr(self, "_steer_handles", []))}
