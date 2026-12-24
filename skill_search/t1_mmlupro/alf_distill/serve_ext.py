"""vLLM worker extension that plays with a trained latent skill (train.py's .pt files), 2026-12-24.
    vllm serve ... --enforce-eager -O0 --worker-extension-cls serve_ext.DistillExt      (PYTHONPATH has this dir)
    POST /collective_rpc {"method": "distill_set", "args": ["<variant>.pt", <first reserved token id>]}
soft: prompts carry reserved token ids R0..R0+K-1 (soft_proxy.py); their embeddings are replaced by the trained vectors.
vec / attn: added to each layer's output at REPLY tokens only (position >= the request's prompt length), as in training."""
import torch

R_, HEADS = 64, 4


def attn_delta(p, l, sc, h):
    """= train.py attn_delta; h [T, D] is the full residual stream"""
    D, T, d = h.shape[-1], h.shape[0], R_ // HEADS
    S = p["S"] / D ** 0.5
    k, w = (S @ p["Wk"][l]).view(-1, HEADS, d), (S @ p["Wv"][l]).view(-1, HEADS, d)
    if "q" in p:
        q = p["q"][l].expand(T, -1)
    else:
        x = h.float()
        q = (x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)) @ p["Wq"][l] / D ** 0.5
    at = torch.einsum("thd,khd->htk", q.reshape(T, HEADS, d), k) / d ** 0.5
    o = torch.einsum("htk,khd->thd", at.softmax(-1), w).reshape(T, R_)
    return sc * (o @ p["Wo"][l]) / R_ ** 0.5


def layer_delta(blob, p, l, h):
    """delta for layer l, or None; h = residual stream at the steered tokens"""
    if blob["kind"] == "soft" or l not in blob["layers"]:
        return None
    j = blob["layers"].index(l)
    if blob["kind"] == "attn":
        return attn_delta(p, j, blob["scale"][j], h)
    return (p["z"][j] * blob["scale"][j]).expand(h.shape[0], -1)


class DistillExt:
    def distill_set(self, path, r0):
        from steer_ext import _decoder_layers
        mr = self.model_runner
        model = mr.model
        dl = _decoder_layers(model)
        dev = next(model.parameters()).device
        blob = torch.load(path, map_location="cpu")
        p = {k: x.to(dev).float() for k, x in blob["p"].items()}
        S = self._d_stats = {"variant": blob["variant"], "forwards": 0, "reply_tokens": 0, "soft_tokens": 0, "skipped": 0}
        st, plen, last = {"m": None}, {}, [None]
        oa, op = mr.req_states.add_request, mr.prepare_inputs

        def add_request(req_id, prompt_len, *a, **k):
            plen[req_id] = prompt_len
            return oa(req_id, prompt_len, *a, **k)

        def prepare_inputs(*a, **k):
            last[0] = op(*a, **k)
            return last[0]

        mr.req_states.add_request, mr.prepare_inputs = add_request, prepare_inputs
        if blob["kind"] == "soft":
            Z = p["z"] * blob["scale"]
            emb = [m for n, m in model.named_modules() if n.endswith("embed_tokens")][0]

            def emb_hook(m, args, out):
                ids = args[0]
                k = (ids >= r0) & (ids < r0 + Z.shape[0])
                if bool(k.any()):
                    S["soft_tokens"] += int(k.sum())
                    out = out.clone()
                    out[k] = Z[ids[k] - r0].to(out.dtype)
                    return out
            emb.register_forward_hook(emb_hook)
            return {"kind": "soft", "K": Z.shape[0]}

        def pre0(m, args, kwargs):
            pos = args[0] if args else kwargs["positions"]
            ib, st["m"] = last[0], None
            n = [] if ib is None else [int(x) for x in ib.num_scheduled_tokens[:ib.num_reqs]]
            if ib is None or pos.dim() != 1 or sum(n) != pos.shape[0]:
                S["skipped"] += 1
                return
            pl = torch.repeat_interleave(torch.tensor([plen[r] for r in ib.req_ids[:ib.num_reqs]], device=pos.device),
                                         torch.tensor(n, device=pos.device))
            st["m"] = (pos >= pl).nonzero().squeeze(1)
            S["forwards"] += 1
            S["reply_tokens"] += st["m"].numel()

        def make(l):
            def fn(m, args, out):
                ix = st["m"]
                if ix is None or ix.numel() == 0:
                    return
                h, res = out
                d = layer_delta(blob, p, l, (h if res is None else h + res)[ix])
                if d is None:
                    return
                h = h.clone()
                h[ix] += d.to(h.dtype)
                return h, res
            return fn
        dl[0].register_forward_pre_hook(pre0, with_kwargs=True)
        for l, m in enumerate(dl):
            m.register_forward_hook(make(l))
        return {"kind": blob["kind"], "layers": len(blob["layers"])}

    def distill_stats(self):
        return getattr(self, "_d_stats", {})
