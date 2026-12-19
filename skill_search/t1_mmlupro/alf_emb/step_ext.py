"""vLLM worker extension for ALFWorld step vectors (Rakhat's gate + trigger + step vector, 2026-12-17; see step_build.py).

    vllm serve ... --enforce-eager -O0 --worker-extension-cls step_ext.StepExt   (PYTHONPATH has this dir)
    POST /collective_rpc {"method": "step_set", "args": ["<step.pt>", "<A|B|AB>", <shift>, [<'>' token ids>], "<learned|text>"]}

Per forward pass (vLLM flattens all requests' tokens into one batch):
  * generated tokens = tokens of requests scheduled with exactly ONE token this step (decode); prompt tokens are never
    steered (prefill requests have many). Per-request counts from the attention metadata's query_start_loc.
  * trigger = a generated token whose id is '>' (in these replies '>' only appears in '<action>' and '</action>';
    firing after '</action>' only touches the end-of-reply token).
  * gate = argmax of the softmax regression on the layer-G stream of that same token -> task type; shift k uses the
    (type + k) mod 6 vector instead (wrong-type control).
  * gate "text" (2026-12-19) replaces the learned gate: each request's task type is read from its prompt
    ("Your task is to: ..." -> type by keywords; exact on all 191 train/valid_seen/test games checked) when vLLM adds
    the request (req_states.add_request), and every generated token of that request uses that type's vector.
    Per-token request ids come from the InputBatch that model_runner.prepare_inputs returns for this step.
  * A: at triggers, layer LA: h += mA * A[type];  B: at every generated token, layer LB: h += mB * B[type].
vLLM layers return (hidden, residual) and the stream is their sum; the delta is added to hidden (as steer_ext.py).
"""
import re

import torch
from vllm.forward_context import get_forward_context

from steer_ext import _decoder_layers


def text_type(desc):
    d = desc.lower()
    if "lamp" in d or d.startswith("look at") or d.startswith("examine"):
        return "look_at_obj_in_light"
    if re.search(r"\btwo\b", d):
        return "pick_two_obj_and_place"
    if "clean" in d:
        return "pick_clean_then_place_in_recep"
    if "cool" in d:
        return "pick_cool_then_place_in_recep"
    if "hot" in d or "heat" in d:
        return "pick_heat_then_place_in_recep"
    return "pick_and_place"


class StepExt:
    def _install_text_tracking(self, types):
        """Wrap add_request (prompt -> task type per req_id) and prepare_inputs (this step's InputBatch). Once."""
        if getattr(self, "_text_tracking", False):
            return
        from transformers import AutoTokenizer
        mr = self.model_runner
        tok = AutoTokenizer.from_pretrained(mr.vllm_config.model_config.tokenizer)
        self._req_type, self._last_ib, self._types = {}, [None], types
        orig_add, orig_prep = mr.req_states.add_request, mr.prepare_inputs

        def add_request(req_id, prompt_len, all_token_ids, *a, **k):
            m = re.search(r"Your task is to: (.*?)\n", tok.decode(all_token_ids[:prompt_len]))
            t = text_type(m.group(1)) if m else None
            self._req_type[req_id] = self._types.index(t) if t in self._types else -1
            return orig_add(req_id, prompt_len, all_token_ids, *a, **k)

        def prepare_inputs(*a, **k):
            ib = orig_prep(*a, **k)
            self._last_ib[0] = ib
            return ib

        mr.req_states.add_request = add_request
        mr.prepare_inputs = prepare_inputs
        self._text_tracking = True

    def step_set(self, path, mode, shift, gt_ids, gate_mode="learned"):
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
        self._step_stats = {"forwards": 0, "dec_tokens": 0, "triggers": 0, "skipped": 0, "untyped_tokens": 0,
                            "cls_hist": [0] * 6, "mode": mode, "shift": int(shift), "gate": gate_mode}
        if gate_mode == "text":
            self._install_text_tracking(list(blob["types"]))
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
            if gate_mode == "text":
                ib = self._last_ib[0]
                if ib is None or ib.num_reqs != len(lens) or int(ib.num_scheduled_tokens[:ib.num_reqs].sum()) != T:
                    S["skipped"] += 1
                    return
                rt = torch.tensor([self._req_type.get(r, -1) for r in ib.req_ids[:ib.num_reqs]], device=ids.device)
                ctok = torch.repeat_interleave(rt, lens)
                S["untyped_tokens"] += int((dec & (ctok < 0)).sum())
                dec = dec & (ctok >= 0)
                c = ctok[dec]
                for k, v in zip(*torch.unique(c, return_counts=True)):
                    S["cls_hist"][int(k)] += int(v)
                st["cls"] = (c + int(shift)) % 6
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

        if gate_mode != "text":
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

        out = {"gate": gate_mode, "gate_layer": g["layer"], "mode": mode, "shift": int(shift), "embed": [n for n, m in model.named_modules() if n.endswith("embed_tokens")]}
        for which in ["A", "B"]:
            if which in mode:
                c = ch[which]
                assert c is not None, f"no usable setting for {which}"
                assert gate_mode == "text" or c["layer"] >= g["layer"]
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
