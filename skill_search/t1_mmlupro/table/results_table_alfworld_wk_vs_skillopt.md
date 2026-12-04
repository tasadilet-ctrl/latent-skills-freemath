# ALFWorld — WikiSkill and SkillOpt, run 1

| Model | Method | ALFWorld (%) | Δ vs no skill |
|---|---|---|---|
| Qwen3.5-4B | No skill (thinking off) | 41.8 | – |
|  | WikiSkill (thinking off) | **60.4** | +18.7 |
|  | No skill (thinking on) | 51.5 | – |
|  | SkillOpt (thinking on) | **73.1** | +21.6 |
| Qwen3.5-9B | No skill (thinking off) | 41.8 | – |
|  | WikiSkill (thinking off) | **79.1** | +37.3 |
|  | No skill (thinking on) | 46.3 | – |
|  | SkillOpt (thinking on) | running | – |
| Qwen3.8-27B | No skill (thinking off) | 66.4 | – |
|  | WikiSkill (thinking off) | **85.1** | +18.7 |
|  | No skill (thinking on) | queued | – |
|  | SkillOpt (thinking on) | queued | – |

134 test games (valid_unseen), one run, one test pass. Editor Qwen3.8-27B for both methods.
WikiSkill (Adil's setup): player thinking off, 8 iterations, 18 val games. Δ vs no skill with thinking off.
SkillOpt (fixed): player thinking on, T 1.0, batch 40, 4 epochs, 140 val games, editor sees no thinking.
Δ vs no skill with thinking on. Qwen3.5-9B and Qwen3.8-27B SkillOpt rows still running.
