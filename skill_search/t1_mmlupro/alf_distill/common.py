"""Shared settings of the context distillation, thinking ON (2026-12-22). ALF_DISTILL_SIZE = 4b (default) | 8b | 27b.
ALF_DISTILL_DIR / ALF_DISTILL_DEV override the data folder and device (used by the CPU smoke test only)."""
import os
import sys

import torch

sys.path.insert(0, os.path.expanduser("~/alf_emb/code"))
import alf_common as AC  # noqa: E402

SIZE = os.environ.get("ALF_DISTILL_SIZE", "4b")
MODEL, TAG = {"4b": "Qwen/Qwen3-4B", "8b": "Qwen/Qwen3-8B", "27b": "Qwen/Qwen3.6-27B"}[SIZE], f"q3_{SIZE}"
P = os.path.expanduser(os.environ.get("ALF_DISTILL_DIR", f"~/alf_distill/{TAG}"))
DEV = os.environ.get("ALF_DISTILL_DEV", "cuda")
MAXY = int(os.environ.get("ALF_DISTILL_MAXY", 2048))   # 90-99% of Qwen3-4B's replies are shorter (1024: 66-90%)


def render(tok, skill_text, body):
    """the prompt as SkillOpt's runner sends it; with thinking on it ends at 'assistant\\n' and the reply itself
    starts with '<think>', so every trained vector also acts on the reasoning"""
    return tok.apply_chat_template([{"role": "system", "content": AC.SYSTEM},
                                    {"role": "user", "content": AC.user_msg(skill_text, body)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=True)


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(DEV).eval()
    return tok, model, model.model.layers


def action_span(full):
    """character span of the final action; only searched after '</think>', because the reasoning often quotes
    '<action>'. None if the reply was cut before its action."""
    th = full.rfind("</think>")
    st = full.rfind("<action>")
    if th < 0 or st < th:
        return None
    st += len("<action>")
    en = full.find("</action>", st)
    return st, len(full) if en < 0 else en
