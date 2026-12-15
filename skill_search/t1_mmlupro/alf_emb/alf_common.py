"""Shared pieces for the ALFWorld embedding-skill pipeline (2026-12-15).

Prompts are rendered exactly as SkillOpt's ALFWorld runner sends them (skillopt/envs/alfworld/rollout.py, thinking
off): system = the fixed one-liner, user = [skill section + "\\n"] + the step's observation prompt. The skill
section is the runner's own wrapper (_build_skill_prompt), so a vector is extracted from the same text the text-skill
condition puts in front of the model.
"""
import glob
import json
import os

import torch

KIT = os.path.expanduser("~/alf_emb/kit")
SYSTEM = "You are an expert agent operating in the ALFRED Embodied Environment."


def skill_section(text):
    """= SkillOpt rollout._build_skill_prompt"""
    if not text or not text.strip():
        return ""
    return ("\n\n## Skill Knowledge\n"
            "Below is a skill document with learned strategies. "
            "Use these guidelines to inform your decisions:\n\n"
            f"{text}\n")


def user_msg(skill_text, body):
    sec = skill_section(skill_text)
    return sec + "\n" + body if sec else body


def render(tok, skill_text, body):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": user_msg(skill_text, body)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_model(model_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True).cuda().eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    layers = None
    for _, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) > 0 and "DecoderLayer" in type(mod[0]).__name__:
            if layers is None or len(mod) > len(layers):
                layers = mod
    return tok, model, layers


def neutral_prompts(n=50):
    return [json.loads(l)["prompt"] for l in open(f"{KIT}/pools/neutral_tasks.jsonl")][:n]


def make_placebo(tok, skill_text):
    """Adil's src/make_placebo.py: writing-convention lines from his placebo files (no procedure), cut at a line
    boundary to the skill's token count. His pool is shorter than our longest skills, so when it runs out the lines
    are reused from the start (dedup of repeated bullets is dropped only in that case)."""
    pool = ["skills/skillopt/placebo_skillopt_qwen3-8b_learned.md", "skills/skillopt/placebo_skillopt_nometa.md",
            "skills/placebo_livemath_ts.md", "skills/placebo_matched.md", "skills/placebo_register.md",
            "skills/placebo_notation.md"]
    lines, seen = [], set()
    for p in pool:
        for l in open(f"{KIT}/{p}").read().splitlines():
            if l.startswith("- ") and l in seen:
                continue
            seen.add(l)
            lines.append(l)
    n = lambda s: len(tok(s).input_ids)
    target, reps = n(skill_text), 0
    seq = list(lines)
    while n("\n".join(seq)) < target:
        seq += lines
        reps += 1
    best, text = None, ""
    for i in range(1, len(seq) + 1):
        if seq[i - 1].startswith("#") or not seq[i - 1].strip():
            continue
        t = "\n".join(seq[:i]).rstrip() + "\n"
        d = abs(n(t) - target)
        if best is None or d < best:
            best, text = d, t
        if n(t) > target:
            break
    return text, {"skill_tokens": target, "placebo_tokens": n(text), "pool_reused": reps}
