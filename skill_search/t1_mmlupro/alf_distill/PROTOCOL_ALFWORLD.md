# ALFWorld evaluation protocol (fixed 2026-12-24, before any trained-vector score on held-out or test games)

Reference papers: WikiSkill (arXiv:2608.27454) and CompactSkills (arXiv:2612.07134).

**Test set.** The 134 valid_unseen games, up to 50 actions, SkillOpt's runner, thinking on, T 1.0.
Models: Qwen3-4B, Qwen3-8B, Qwen3.6-27B. Every skill is trained with Qwen3-4B playing and Qwen3.6-27B editing.

**Text skills (as WikiSkill Sec. 4.2).** Three independent training runs per method (SkillOpt, WikiSkill). Each of the
three skills is tested once per model; the score is the mean of the three. No skill and the starting skill have no
training, so they get three test passes. Run 1 of every cell already exists and is kept whatever runs 2-3 show.

**Vector skills.** The source is the WikiSkill run-1 text (chosen by validation score, before this protocol).
1. Fidelity on held-out training games is reported before any test game is played.
2. The versions to test are chosen by games won on the 140 valid_seen games: the best version of each family (one vector per
   layer / vectors in the prompt / state-reading vectors). No choice uses test games.
3. Each chosen version is trained with three seeds and each seed is tested once; mean of three.
4. Controls, same procedure: the same version trained on irrelevant text; the fixed-query module; random vectors of the
   same size (where defined); no skill and the skill text on the same server settings.

**Statistics.** Mean over the three runs, with the standard deviation between runs. Comparisons: paired bootstrap over games
(10,000 resamples; runs are resampled as well, so training luck counts), two-sided p, 95% interval, with Holm correction inside each
family of comparisons (text; vectors). All planned cells are reported, including failures.

**Known differences from the papers.** Different models (Qwen3 / 3.6, not Qwen3.5) and thinking on, so absolute scores are not
comparable; compare gains over no skill. WikiSkill starts every method from an empty skill; our SkillOpt starts from its
hand-written skill, so a SkillOpt-from-empty arm is needed before ranking the two methods. Validation is 140 games, not 18.
CompactSkills does not state its split, number of runs, or thinking mode in the text we could read.

**Log of later decisions (2026-12-24, before any test game with vectors).**
- Versions chosen on validation: vecall (113/140), xattn32 (112), soft128 (105; soft32 and soft8 won 104). constq32 = fixed-query control.
- The irrelevant-text control gets its own learning rates (same grids, 100 steps, dev games), because vecall diverged at the
  skill's rate. All three control seeds use the new rates; the first control run (out/full_placebo) stays on record.

**Later decisions (2026-12-25, 15:00, while the Qwen3-4B vector test games were running).**
- Order (user, changed twice that day): text repeats first, unchanged, right after the Qwen3-4B vector test games; the random and
  Qwen3-8B vector work below comes after the text skills.
- Random vectors: three rand_soft128 and three rand_vecall passes; a pass is stopped after 90 minutes and reported as unfinished.
- Qwen3-8B vectors: the versions chosen on Qwen3-4B (vecall, xattn32, soft128, constq32 as control), not chosen again. Own games,
  teacher replies and learning rates; five rates for the skill and the irrelevant text alike. Three seeds each.

**Qwen3-4B vector test games finished (2026-12-25, 18:52).** All 27 passes complete (134 games each, all 21 vector server checks passed).
- `vec_tests.sh` first logged "VEC_TESTS_FAILED 108/27": its count also matched the shard folders. Count fixed, no game was replayed.
- Fixed while writing the report, after the scores were seen: the Holm family is all 16 comparisons listed in the report (every row
  against no skill, vectors against their irrelevant-text control and against the text, state reading against fixed reading).
- Random vectors not run yet.

**Text repeats finished (2026-12-27, 13:55).** All 36 cells complete (no skill, starting skill, SkillOpt, WikiSkill; three models; three runs).
- SkillOpt's three trainings differ only in the seed (configs compared); all three count, although run 1 scored much higher on validation.
- Holm family for text, fixed while writing the report, after the scores were seen: the same 18 comparisons as in the run-1 table.

**SkillOpt from an empty skill (2026-12-27, before any of its scores).** `run_alf_empty.sh`: seeds 1, 2, 3, settings of the SkillOpt runs
above, only the starting skill is an empty file. Each final skill is tested once on the three models, whatever its validation score.
Planned comparisons per model: against no skill, against WikiSkill, against SkillOpt from the hand-written skill (9 tests, Holm).

**SkillOpt from an empty skill finished (2026-12-28, 21:56).** All 9 cells complete. Then started: random vectors on Qwen3-4B
(`rand_tests.sh`), followed by Qwen3-8B vector training up to the held-out scores (`pipe.sh`); no Qwen3-8B test game before those are reported.

**Random vectors on Qwen3-4B finished (2026-12-29, 01:25).** Prompt vectors (rand_soft128): three complete passes, 39, 44 and 42 of 134.
Per layer (rand_vecall): all three passes stopped at 90 minutes with no finished game, reported as unfinished.
- Seed 0's random files were drawn after training (`make_rand.py`), so its held-out score belongs to another draw of the same kind.
- After the scores were seen, two comparisons (random against no skill, trained against random) joined the Holm family: 18 instead of 16.
- Qwen3-8B vectors: at the user's request GPU 0 was freed at 01:52. The skill-text games restarted from zero on GPU 1, and every later
  step runs there one after another (`ALF_GPUS=1 pipe.sh`), with the same settings.

**Qwen3-8B vectors trained (2026-12-30, 13:45); written before any Qwen3-8B test game with vectors.** Held-out match (mean of three
seeds): soft128 0.91, xattn32 0.90, constq32 0.82, vecall 0.81; irrelevant text -0.01 to 0.08; random change in the prompt -0.01.
- Test plan, as on Qwen3-4B: no skill and skill text three passes; the four versions and the three irrelevant-text controls three
  seeds each, one pass per seed. Added from the start: random change in the prompt, three draws. 30 cells of 134 games.
- Random per-layer vectors are not played: their held-out match (-2.9 to -4.0) is as bad as on Qwen3-4B, where no game finished.
- Comparisons: the same 18 as in the Qwen3-4B table, with their own Holm correction.
- GPU 1 only, all jobs one after another (`ALF_GPUS=1 ALF_DISTILL_SIZE=8b vec_tests.sh`).

**Qwen3-8B vector test games finished (2026-12-31, 11:37).** All 30 cells complete (134 games each, all 21 vector server checks passed).
Analysed as planned above: 18 comparisons, own Holm correction.
