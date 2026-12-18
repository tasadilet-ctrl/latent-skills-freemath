# ALFWorld skills (Qwen3.5-4B / 9B, Qwen3.8-27B)

Final text skills from one training run per cell (r1), as tested in `table/RESULTS_ALFWORLD.txt`.
Test = 134 valid_unseen games (SkillOpt's alfworld_path_split), solved % (one pass, T 1.0). Skill editor: Qwen3.8-27B.

| file | method | thinking | trained from | test: own runner | test: SkillOpt runner, think off |
|---|---|---|---|---|---|
| `wikiskill/qwen3.5-4b.md` | WikiSkill | off | empty skill | 60.4 (none 41.8) | 57.5 |
| `wikiskill/qwen3.5-9b.md` | WikiSkill | off | empty skill | 79.1 (none 41.8) | 85.8 |
| `wikiskill/qwen3.8-27b.md` | WikiSkill | off | empty skill | 85.1 (none 66.4) | 83.6 |
| `skillopt_think_off/qwen3.5-4b.md` | SkillOpt | off | `skillopt_initial.md` | 76.9 (none 47.0) | 76.9 |
| `skillopt_think_off/qwen3.5-9b.md` | SkillOpt | off | `skillopt_initial.md` | 73.1 (none 41.8) | 73.1 |
| `skillopt_think_off/qwen3.8-27b.md` | SkillOpt | off | `skillopt_initial.md` | 88.8 (none 67.2) | 88.8 |
| `skillopt_think_on/qwen3.5-4b.md` | SkillOpt | on | `skillopt_initial.md` | 73.1 (none 51.5) | – |
| `skillopt_think_on/qwen3.5-9b.md` | SkillOpt | on | `skillopt_initial.md` | 78.4 (none 46.3) | – |
| `skillopt_think_on/qwen3.8-27b.md` | SkillOpt | on | `skillopt_initial.md` | 85.8 (none 69.4) | – |
| `skillopt_initial.md` | SkillOpt's hand-written starting skill (from the SkillOpt repo, untrained) | off | – | – | 64.2 / 70.1 / 82.1 (4B/9B/27B) |

No skill in SkillOpt's runner, thinking off: 47.0 / 41.8 / 67.2 (4B / 9B / 27B).

Embedding / step-vector runs (`alf_emb/`) used the best text skill per model: 4B `skillopt_think_off/qwen3.5-4b.md`,
9B `wikiskill/qwen3.5-9b.md`, 27B `skillopt_think_off/qwen3.8-27b.md`.

Skills were trained only on training games (SkillOpt: train 39 + valid_seen selection; WikiSkill: its own 18-game
selection set); they contain no test games or answers.
