"""vLLM worker extension for ALFWorld step vectors (Rakhat's gate + trigger + step vector, 2026-12-17; see step_build.py).

    vllm serve ... --enforce-eager -O0 --worker-extension-cls step_ext.StepExt   (PYTHONPATH has this dir)
    POST /collective_rpc {"method": "step_set", "args": ["<step.pt>", "<A|B|AB>", <shift>, [<'>' token ids>]]}

Per forward pass (vLLM flattens all requests' tokens into one batch):
  * generated tokens = tokens of requests scheduled with exactly ONE token this step (decode); prompt tokens are never
    steered (prefill requests have many). Per-request counts from the attention metadata's query_start_loc.
  * trigger = a generated token whose id is '>' (in these replies '>' only appears in '<action>' and '</action>';
    firing after '</action>' only touches the end-of-reply token).
  * gate = argmax of the softmax regression on the layer-G stream of that same token -> task type; shift k uses the
    (type + k) mod 6 vector instead (wrong-type control).
  * A: at triggers, layer LA: h += mA * A[type];  B: at every generated token, layer LB: h += mB * B[type].
vLLM layers return (hidden, residual) and the stream is their sum; the delta is added to hidden (as steer_ext.py).
"""
import torch
from vllm.forward_context import get_forward_context

from steer_ext import _decoder_layers


class StepExt:
    def step_set(self, path, mode, shift, gt_ids):
        self.step_clear()
        model = self.model_runner.model
        dl = _decoder_layers(model)
        blob = torch.load(path, map_location="cpu")
        assert blob["n_layers"] == len(dl)
        g, ch = blob["gate"], blob["chosen"]
        dev = next(model.parameters()).device
        emb = [m for name, m in model.named_modules() if name.endswith("embed_tokens")]
        assert emb, "no embed_tokens module"
        tok_gt = torch.tensor(gt_ids, dtype=torch.long)
        st = {"mask_dec": None, "mask_trig": None, "cls": None, "ids": None}
        self._step_stats = {"forwards": 0, "dec_tokens": 0, "triggers": 0, "skipped": 0,
                            "cls_hist": [0] * 6, "mode": mode, "shift": int(shift)}
        S = self._step_stats
        H = []

        def pre_emb(module, args):          # remember this step's token ids (flattened over requests)
            st["ids"] = args[0]

        def pre_l0(module, args, kwargs):   # inside the forward context: per-request token counts from attention metadata
            st["mask_dec"] = st["mask_trig"] = st["cls"] = None
            ids = st.get("ids")
            md = get_forward_context().attn_metadata
            md = md[0] if isinstance(md, list) else md
            qsl = next((m.query_start_loc for m in (md or {}).values() if getattr(m, "query_start_loc", None) is not None), None)
            if ids is None or ids.dim() != 1 or qsl is None:
                S["skipped"] += 1
                return
            T = ids.shape[0]
            lens = torch.diff(qsl.to(ids.device).long())
            lens = lens[lens > 0]
            if int(lens.sum()) != T:
                S["skipped"] += 1
                return
            dec = torch.repeat_interleave(lens == 1, lens)
            trig = dec & torch.isin(ids, tok_gt.to(ids.device))
            st["mask_dec"], st["mask_trig"] = dec, trig
            S["forwards"] += 1
            S["dec_tokens"] += int(dec.sum())
            S["triggers"] += int(trig.sum())

        H.append(emb[0].register_forward_pre_hook(pre_emb))
        H.append(dl[0].register_forward_pre_hook(pre_l0, with_kwargs=True))
        gmu, gsd, gW, gb = (g[k].to(dev).float() for k in ["mu", "sd", "W", "b"])

        def gate_fn(module, args, out):
            if st["mask_dec"] is None or not bool(st["mask_dec"].any()):
                return
            h, res = out
            x = (h if res is None else h + res)[st["mask_dec"]].float()
            c = (((x - gmu) / gsd) @ gW + gb).argmax(-1)
            for k, v in zip(*torch.unique(c, return_counts=True)):
                S["cls_hist"][int(k)] += int(v)
            st["cls"] = (c + int(shift)) % 6

        H.append(dl[g["layer"]].register_forward_hook(gate_fn))

        def add_fn(vecs, m, which):
            V = (m * vecs).to(dev)

            def fn(module, args, out):
                if st["cls"] is None:
                    return
                h, res = out
                dec = st["mask_dec"]
                if which == "B":
                    idx, c = dec.nonzero().squeeze(1), st["cls"]
                else:
                    t_in_dec = st["mask_trig"][dec]
                    if not bool(t_in_dec.any()):
                        return
                    idx, c = st["mask_trig"].nonzero().squeeze(1), st["cls"][t_in_dec]
                h = h.clone()
                h[idx] += V[c].to(h.dtype)
                return (h, res)
            return fn

        out = {"gate_layer": g["layer"], "mode": mode, "shift": int(shift), "embed": [n for n, m in model.named_modules() if n.endswith("embed_tokens")]}
        for which in ["A", "B"]:
            if which in mode:
                c = ch[which]
                assert c is not None, f"no usable setting for {which}"
                assert c["layer"] >= g["layer"]
                H.append(dl[c["layer"]].register_forward_hook(add_fn(blob[which][c["layer"]].float(), c["m"], which)))
                out[which] = c
        self._step_handles = H
        return out

    def step_clear(self):
        for hd in getattr(self, "_step_handles", []):
            hd.remove()
        self._step_handles = []
        return "cleared"

    def step_stats(self):
        return getattr(self, "_step_stats", {})
