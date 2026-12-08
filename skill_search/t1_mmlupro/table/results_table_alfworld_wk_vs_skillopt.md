# ALFWorld — WikiSkill and SkillOpt, run 1

| Model | Method | ALFWorld (%) | Δ vs no skill |
|---|---|---|---|
| Qwen3.5-4B | No skill (thinking off) | 41.8 | – |
|  | WikiSkill (thinking off) | **60.4** | +18.7 |
|  | No skill (thinking off, SkillOpt runner) | 47.0 | – |
|  | SkillOpt (thinking off) | **76.9** | +29.9 |
|  | No skill (thinking on) | 51.5 | – |
|  | SkillOpt (thinking on) | **73.1** | +21.6 |
| Qwen3.5-9B | No skill (thinking off) | 41.8 | – |
|  | WikiSkill (thinking off) | **79.1** | +37.3 |
|  | No skill (thinking off, SkillOpt runner) | 41.8 | – |
|  | SkillOpt (thinking off) | **73.1** | +31.3 |
|  | No skill (thinking on) | 46.3 | – |
|  | SkillOpt (thinking on) | **78.4** | +32.1 |
| Qwen3.8-27B | No skill (thinking off) | 66.4 | – |
|  | WikiSkill (thinking off) | **85.1** | +18.7 |
|  | No skill (thinking off, SkillOpt runner) | 67.2 | – |
|  | SkillOpt (thinking off) | **88.8** | +21.6 |
|  | No skill (thinking on) | 69.4 | – |
|  | SkillOpt (thinking on) | **85.8** | +16.4 |

134 test games (valid_unseen), one run each, one test pass. Editor Qwen3.8-27B for both methods.
WikiSkill (Adil's setup): 8 iterations, 18 val games, no temperature sent; no skill scored with its runner.
SkillOpt (fixed): T 1.0, batch 40, 4 epochs, 140 val games, editor sees no thinking; no skill scored with
SkillOpt's runner. Each Δ is against the no-skill row directly above it (same runner, same thinking).
