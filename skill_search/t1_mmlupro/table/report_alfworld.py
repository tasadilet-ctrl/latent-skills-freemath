"""ALFWorld WikiSkill vs SkillOpt -- full text report in the style of RESULTS_TABLE.txt (2026-12-09).
  python3 report_alfworld.py alfworld_collected.json   -> RESULTS_ALFWORLD.txt (+ .png render)
Input: collect_alfworld.py output (per-game outcomes on the 134 valid_unseen games + training records)."""
import json
import random
import sys
from math import comb

D = json.load(open(sys.argv[1]))
C, T, SK = D["cells"], D["train"], D["skills"]
SIZES = ["4B", "9B", "27B"]
MODEL = {"4B": "Qwen3.5-4B", "9B": "Qwen3.5-9B", "27B": "Qwen3.8-27B"}
ARMS = [("WK", "WikiSkill  think off"), ("SOoff", "SkillOpt   think off"), ("SOon", "SkillOpt   think on ")]
W = 114
out = []
p = out.append


def acc(cell):
    v = C[cell]
    return 100 * sum(x["y"] for x in v.values()) / len(v)


def mcnemar(a, b):
    """exact two-sided McNemar on paired games; returns (b gained, b lost, p)"""
    A, B = C[a], C[b]
    g = sum(1 for k in A if A[k]["y"] == 0 and B[k]["y"] == 1)
    l = sum(1 for k in A if A[k]["y"] == 1 and B[k]["y"] == 0)
    n = g + l
    pv = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(g, l) + 1)) / 2 ** n)
    return g, l, pv


def pf(pv):
    s = f"{pv:.3f}" if pv >= 0.001 else "<.001"
    return s + ("*" if pv < 0.05 / 9 else " ")


def pf12(pv):  # Bonferroni over the 12 head-to-head tests
    return (f"{pv:.3f}" if pv >= 0.001 else "<.001") + ("*" if pv < 0.05 / 12 else " ")


def rule(ch="-"):
    p(ch * W)


def head(t):
    p(""); rule(); p(t); rule()


rule("=")
p(" ALFWORLD: DO TEXT SKILLS BEAT NO SKILL?")
rule("=")

# ================================================================ PART 1: Qwen3 set
Q = D["q3"]
QM = {"4b": "Qwen3-4B", "8b": "Qwen3-8B", "27b": "Qwen3.6-27B"}
QA = [(k, lab) for k, lab in [("none", "no skill"), ("init", "starting skill"), ("so", "SkillOpt"), ("wk", "WikiSkill")]
      if any(f"{k}-{m}" in Q["cells"] for m in QM)]
PEND = [QM[m] for m in QM if f"wk-{m}" not in Q["cells"]]
has = lambda k, m: f"{k}-{m}" in Q["cells"]
C.update({f"q3-{k}": v for k, v in Q["cells"].items()})
p(" PART 1.  CURRENT MODELS: Qwen3-4B / Qwen3-8B / Qwen3.6-27B  (2026-12-31)")
rule("=")
p(" Every skill is trained with Qwen3-4B playing and Qwen3.6-27B editing, then tested on all three models.")
p(" 134 test games (valid_unseen), SkillOpt's runner, thinking on, T 1.0, up to 50 actions per game.")
p(f" Starting skill = the hand-written text SkillOpt begins from ({Q['words']['init']} words). SkillOpt = its trained result ({Q['words']['so']} in run 1).")
p(f" WikiSkill starts from no skill and writes its own ({Q['words']['wk']} words in run 1).")
if PEND:
    p(f" WikiSkill on {', '.join(PEND)} is still running; it will be added.")
PAIRS = [(k, "none") for k, _ in QA[1:]] + [(k, "init") for k, _ in QA[2:]] + ([("wk", "so")] if len(QA) == 4 else [])
LAB = dict(QA)
# ---------------------------------------------------------------- three runs per cell (run_alf_reps.sh)
import numpy as np
NB = 10000


def boot(A, B, rng):
    """A, B: runs x games (0/1). Mean difference in points; games (paired) and the runs of each side are resampled together"""
    ng = A.shape[1]
    gw = rng.multinomial(ng, np.ones(ng) / ng, size=NB) / ng
    ra, rb = (rng.multinomial(3, np.ones(3) / 3, size=NB) / 3 for _ in range(2))
    z = 100 * (((ra @ A) - (rb @ B)) * gw).sum(1)
    pv = min(1.0, 2 * (1 + min((z <= 1e-9).sum(), (z >= -1e-9).sum())) / (NB + 1))
    return 100 * (A.mean() - B.mean()), *np.percentile(z, [2.5, 97.5]), pv


def holm(ps):
    o, r, m = sorted(ps, key=ps.get), {}, 0.0
    for i, c in enumerate(o):
        m = max(m, min(1.0, ps[c] * (len(o) - i)))
        r[c] = m
    return r


pfmt = lambda x: "<.001" if x < .001 else f"{x:.3f}"
RP = D["q3reps"]
rids = sorted(RP["cells"]["none-4b_1"])
assert len(rids) == 134 and len(RP["cells"]) == 36 and all(sorted(c) == rids for c in RP["cells"].values())
RY = {(k, m): np.array([[RP["cells"][f"{k}-{m}_{r}"][g]["y"] for g in rids] for r in "123"], float) for k, _ in QA for m in QM}
EP = D["q3empty"]
assert len(EP["cells"]) == 9 and all(sorted(c) == rids for c in EP["cells"].values())
RY.update({("soe", m): np.array([[EP["cells"][f"soe-{m}_{r}"][g]["y"] for g in rids] for r in "123"], float) for m in QM})
_g = np.random.default_rng(1)
RR = {(b, a_, m): boot(RY[b, m], RY[a_, m], _g) for b, a_ in PAIRS for m in QM}
RH = holm({c: v[3] for c, v in RR.items()})
head("GAMES WON %, THREE RUNS PER CELL  (main result)")
p("  SkillOpt starts from the hand-written starting skill; 'SkillOpt, empty' starts from nothing, as WikiSkill does.")
p("  SkillOpt and WikiSkill: three separate training runs, each skill tested once per model. No skill and the starting skill have no")
p("  training: three test passes. Same 134 games everywhere. Each cell: runs 1 / 2 / 3, then mean and standard deviation (SD).")
p("")
p(f"  {'':<16}" + "".join(f"{QM[m]:>36}" for m in QM))
for k, lab in QA[:3] + [("soe", "SkillOpt, empty")] + QA[3:]:
    row = f"  {lab:<16}"
    for m in QM:
        r = 100 * RY[k, m].mean(1)
        row += f"{' / '.join(f'{x:.1f}' for x in r) + f'  {r.mean():5.1f} (SD {r.std(ddof=1):.1f})':>36}"
    p(row)
p("")
p(f"  {'difference, points':<30}" + "".join(f"{QM[m]:>32}" for m in QM))
for b, a_ in PAIRS:
    row = f"  {LAB[b] + ' vs ' + LAB[a_]:<30}"
    for m in QM:
        d_, lo, hi, _ = RR[b, a_, m]
        row += f"{f'{d_:+.1f} [{lo:+.1f}, {hi:+.1f}] {pfmt(RH[b, a_, m])}{chr(42) if RH[b, a_, m] < .05 else chr(32)}':>32}"
    p(row)
p("")
p(f"  [95% interval], then p after Holm correction for all {len(RR)} comparisons; * = p below 0.05. Paired bootstrap, {NB:,} resamples of")
p("  games and of runs, so the luck of a training run counts. With three runs per cell that luck is only roughly measured.")
p("")
EC = [("soe", "none", "SkillOpt, empty vs no skill"), ("wk", "soe", "WikiSkill vs SkillOpt, empty"), ("soe", "so", "SkillOpt, empty vs SkillOpt")]
_g = np.random.default_rng(2)
ER = {(b, a_, m): boot(RY[b, m], RY[a_, m], _g) for b, a_, _ in EC for m in QM}
EH = holm({c: v[3] for c, v in ER.items()})
p(f"  {'SkillOpt from an empty skill':<30}" + "".join(f"{QM[m]:>32}" for m in QM))
for b, a_, lab in EC:
    row = f"  {lab:<30}"
    for m in QM:
        d_, lo, hi, _ = ER[b, a_, m]
        row += f"{f'{d_:+.1f} [{lo:+.1f}, {hi:+.1f}] {pfmt(EH[b, a_, m])}{chr(42) if EH[b, a_, m] < .05 else chr(32)}':>32}"
    p(row)
p("")
p("  Same statistics; Holm correction for these 9 comparisons, which were fixed before these runs started.")
p("")
p("  WikiSkill beats no skill on all three models, by 15 to 46 points. It is the only method for which this is shown everywhere:")
p("  SkillOpt beats no skill on the 4B and 8B, but on the 27B its 11 points do not hold after the correction.")
p("  Ranking with an equal start (both from nothing): WikiSkill is better than SkillOpt on the 4B (12 points) and the 8B (10 points).")
p("  On the 27B the two are not separated (2 points; the interval allows 5 worse to 10 better).")
p("  The hand-written start is not shown to help SkillOpt's final result: from nothing it reaches the same mean on the 4B and 8B")
p("  (equal win totals by coincidence, the single runs differ) and about the same on the 27B.")
p("  What still differs between the methods: each trains in its own game runner, and WikiSkill gets 8 rounds of edits, SkillOpt 4.")
p("  On the 27B no trained skill beats the hand-written starting skill (81.6), whose mean is the highest there.")
p("  Skills trained with the 4B playing do carry over to the larger models, but the gain shrinks as the model grows.")
p("")
p(f"  {'training (4B plays, 27B edits)':<38}{'validation % before -> best':>30}{'edits accepted':>17}{'words':>8}")
for k, lab, st0 in [("so", "SkillOpt", "starting skill"), ("wk", "WikiSkill", "no skill")]:
    for r in "123":
        t = RP["train"][f"{k}_{r}"]
        n_ = t["iters"] if k == "wk" else len(t["steps"])
        p(f"  {f'{lab} run {r} (from {st0})':<38}{f'{100 * t["val_baseline"]:.1f} -> {100 * t["best"]:.1f}':>30}{f'{t["accepted"]} of {n_}':>17}{RP['words'][f'{k}_{r}']:>8}")
for r in "123":
    t = EP["train"][f"soe_{r}"]
    p(f"  {f'SkillOpt run {r} (from an empty skill)':<38}{f'{100 * t["val_baseline"]:.1f} -> {100 * t["best"]:.1f}':>30}{f'{t["accepted"]} of {len(t["steps"])}':>17}{EP['words'][f'soe_{r}']:>8}")
p("  SkillOpt's runs have the same settings apart from the seed and the start. Validation scores are not comparable")
p("  between the methods, because each trains in its own game runner.")
head("RUN 1 ONLY: GAMES WON %  (won/134)")
p(f"  {'model':<14}" + "".join(f"{lab:>20}" for _, lab in QA))
for m in QM:
    p(f"  {QM[m]:<14}" + "".join(f"{f'{acc(f"q3-{k}-{m}"):.1f} ({sum(x["y"] for x in C[f"q3-{k}-{m}"].values()):>3})' if has(k, m) else 'running':>20}" for k, _ in QA))
head("RUN 1 ONLY: PAIRED COMPARISONS  points [games newly won / newly lost] (exact McNemar p)")
NT = len(PAIRS) * 3
p(f"  {'':<30}" + "".join(f"{QM[m]:>26}" for m in QM))
for b, a_ in PAIRS:
    row = f"  {LAB[b] + ' vs ' + LAB[a_]:<30}"
    for m in QM:
        if not (has(a_, m) and has(b, m)):
            row += f"{'running':>26}"
            continue
        g, l, pv = mcnemar(f"q3-{a_}-{m}", f"q3-{b}-{m}")
        cell = f"{100 * (g - l) / 134:+.1f} [{g}/{l}] ({f'{pv:.3f}' if pv >= .001 else '<.001'}{'*' if pv < .05 / NT else ''})"
        row += f"{cell:>26}"
    p(row)
p("")
p(f"  * = also significant after correcting for all {NT} planned comparisons (p < {.05 / NT:.4f}). Without a star, treat p between")
p("  that and 0.05 as suggestive. These are the results of run 1 alone; the three-run section above replaces them.")
p("  In run 1 every skill beats no skill on every model. SkillOpt's training adds a lot over its starting skill on the 4B it was")
p("  trained with, less on the 8B, and scores LOWER than the starting skill on the 27B.")
p("  In run 1 WikiSkill is the only trained skill that is clearly better than no skill on all three models (all starred). It has the")
p("  highest score on the 4B and 8B; its lead over SkillOpt there (8-10 points) is suggestive (p = 0.007 each).")
p("  On the 27B the hand-written starting skill scores highest, but the test cannot separate it from WikiSkill")
p("  (3 points, p = 0.45), nor WikiSkill from SkillOpt (p = 0.21). No trained skill beats the starting skill there.")
head("RUN 1 ONLY: GAMES WON BY TASK TYPE")
qt = sorted({x["t"] for x in C["q3-none-4b"].values()})
SH = {"look_at_obj_in_light": "look", "pick_and_place": "pick", "pick_clean_then_place_in_recep": "clean",
      "pick_cool_then_place_in_recep": "cool", "pick_heat_then_place_in_recep": "heat", "pick_two_obj_and_place": "two"}
nq = {t: sum(x["t"] == t for x in C["q3-none-4b"].values()) for t in qt}
p(f"  {'':<30}" + "".join(f"{f'{SH.get(t, t)} ({nq[t]})':>12}" for t in qt))
for m in QM:
    for k, lab in [x for x in QA if has(x[0], m)]:
        p(f"  {QM[m] + '  ' + lab:<30}" + "".join(f"{sum(x['y'] for x in C[f'q3-{k}-{m}'].values() if x['t'] == t):>12}" for t in qt))
p("")
_two = lambda k, m: sum(x["y"] for x in C[f"q3-{k}-{m}"].values() if x["t"] == "pick_two_obj_and_place")
p(f"  Two-object games: the starting skill and SkillOpt win {_two('init', '4b')} and {_two('so', '4b')} of 17 on the 4B (no skill {_two('none', '4b')}); WikiSkill wins {_two('wk', '4b')}.")
p("  Its text tells the player to place the first object before looking for the second.")
head("RUN 1 ONLY: WHY THE 27B DROPS WITH SKILLOPT'S SKILL: HEATING GAMES")
HK = ["won", "put in appliance, never processed", "took something, never processed", "took nothing", "processed, still lost"]
p(f"  {'':<30}" + "".join(f"{h:>16}" for h in ["won", "in microwave,", "took it,", "took nothing", "heated,"]))
p(f"  {'':<30}" + "".join(f"{h:>16}" for h in ["", "never heated", "never heated", "", "still lost"]))
for m in QM:
    for k, lab in [x for x in QA[1:] if has(x[0], m)]:
        p(f"  {QM[m] + '  ' + lab:<30}" + "".join(f"{Q['heat'][f'{k}-{m}'].get(h, 0):>16}" for h in HK))
p("")
p("  In run 1 SkillOpt added a wrong rule: put the object in the microwave, close it, then heat. The skills of runs 2 and 3 do not")
p("  have it, and the 27B scores higher with them (81.3 and 76.1 against 71.6). In ALFWorld the object is heated")
p("  while still held. The skill is reported as trained; the rule was not corrected by hand.")
p("  WikiSkill has a similar unneeded step for cooling (put it in the fridge, take it out). It did no visible harm:")
p("  " +
  ", ".join(f"{QM[m]} wins {Q['cool'][f'wk-{m}'].get('won', 0)} of 21" for m in QM if has("wk", m)) + ".")
t_ = Q["train_so"]
w_ = Q["train_wk"]
head("RUN 1 ONLY: TRAINING OF THE TWO SKILLS  (same 39 training and 140 validation games)")
p(f"  SkillOpt : starting skill {100 * t_['val_baseline']:.1f}% -> best {100 * t_['best']:.1f}% at step {t_['best_step']}; "
  f"{t_['accepted']} of {len(t_['steps'])} edits accepted.")
p(f"  WikiSkill: no skill       {100 * w_['val_baseline']:.1f}% -> best {100 * w_['best']:.1f}% at step {max(w_['steps'], key=lambda x: x['val'] or 0)['step']}; "
  f"{sum(x['accepted'] for x in w_['steps'])} of {len(w_['steps'])} edits accepted.")
p("  Validation scores are not comparable between methods: each trains in its own game runner. All test cells above use")
p("  SkillOpt's runner.")
p("  No skill (4B, 8B) and SkillOpt on 4B were tested")
p("  earlier with the same runner and settings; the other run-1 cells ran from 2026-12-22 on.")

# ---------------------------------------------------------------- trained vectors, validation games
X = D["q3val"]
XV = [("vecall", "one vector per layer", "layer"), ("xattn32", "32 vectors, read by state", "state"),
      ("constq32", "32 vectors, fixed reading", "control"), ("soft128", "128 vectors in the prompt", "prompt"),
      ("soft32", "32 vectors in the prompt", "prompt"), ("soft8", "8 vectors in the prompt", "prompt"),
      ("soft1", "1 vector in the prompt", "prompt")]
PICK = {"vecall", "xattn32", "soft128"}
xids = sorted(X["cells"]["none"])
assert all(sorted(c) == xids for c in X["cells"].values())
_rng = random.Random(0)
BOOT = [_rng.choices(range(len(xids)), k=len(xids)) for _ in range(10000)]


def xdiff(a, b):
    """games won, a - b, in points, with a 95% paired bootstrap interval over games"""
    e = [X["cells"][a][i]["y"] - X["cells"][b][i]["y"] for i in xids]
    z = sorted(100 * sum(e[i] for i in s) / len(e) for s in BOOT)
    return f"{100 * sum(e) / len(e):+.1f} [{z[250]:+.1f}, {z[9749]:+.1f}]"


head("TRAINED VECTORS IN PLACE OF THE SKILL TEXT: 140 VALIDATION GAMES, Qwen3-4B  (not the test set)")
p("  The vectors are trained so that Qwen3-4B WITHOUT the text predicts the same words as Qwen3-4B WITH the WikiSkill text.")
p("  valid_seen games, thinking on, T 1.0, one training run and one pass per row. The test games follow below.")
p("")
p(f"  {'':<30}{'won %':>7}{'(won)':>7}{'vs no skill [95%]':>24}{'vs skill text [95%]':>24}{'match':>8}{'control':>9}")
for v, lab, _ in [("none", "no skill", ""), ("text", "skill text (WikiSkill)", "")] + XV:
    w = sum(x["y"] for x in X["cells"][v].values())
    row = f"  {('> ' if v in PICK else '  ') + lab:<30}{100 * w / len(xids):>7.1f}{f'({w})':>7}"
    row += f"{xdiff(v, 'none') if v != 'none' else '':>24}{xdiff(v, 'text') if v != 'text' else '':>24}"
    p(row + (f"{X['fid']['skill'][v]:>8.2f}{round(X['fid']['placebo'][v], 2) + 0.0:>9.2f}" if v in X["fid"]["skill"] else ""))
p("")
p("  > = best of its family (per layer / read by state / in the prompt): goes on to the test games with three training runs.")
p("  The fixed reading goes on too, as a control.")
p(f"  match = share of the gap between no skill and skill text that is closed, on {X['n_held'][0]} replies from {X['n_held'][1]} held-out training")
p("  games (0 = like no skill, 1 = like the text). control = the same vectors trained on an irrelevant text.")
p("  intervals: paired bootstrap over games, 10,000 resamples. They leave out the luck of the training run.")
p("")
p("  Every version beats no skill. All but the single prompt vector come within about 5 points of the text itself.")
p("  None is shown to be better than the text: the leads of about 5 points may be luck, and choosing the winners on these")
p("  same games makes them look slightly better than they are.")
p(f"  Reading by state against fixed reading: {xdiff('xattn32', 'constq32')} points, so games do not show that it is needed.")
p("  A closer match did not mean more wins: one vector per layer is fifth on match and first in games.")
p("  128 beat 32 and 8 prompt vectors by one game, so that choice is close to a coin flip.")
p(f"  The per-layer control learned its own text poorly ({X['own_fid']['placebo']['vecall']:.2f} on that text); it was retrained at a lower rate for the test games.")
# ---------------------------------------------------------------- trained vectors, test games
import numpy as np
VA = [("none", "no skill"), ("text", "skill text (WikiSkill)"), ("vecall", "one vector per layer"), ("xattn32", "32 vectors, read by state"),
      ("soft128", "128 vectors in the prompt"), ("constq32", "32 vectors, fixed reading"), ("vecall_ctl", "irrelevant text, per layer"),
      ("xattn32_ctl", "irrelevant text, by state"), ("soft128_ctl", "irrelevant text, in prompt"),
      ("soft128_rand", "random change, in prompt")]
VL = dict(VA)
VCMP = [("text", "none")] + [(a, "none") for a in ["vecall", "xattn32", "soft128", "constq32", "vecall_ctl", "xattn32_ctl", "soft128_ctl"]] \
    + [(a, a + "_ctl") for a in ["vecall", "xattn32", "soft128"]] + [(a, "text") for a in ["vecall", "xattn32", "soft128", "constq32"]] \
    + [("xattn32", "constq32"), ("soft128_rand", "none"), ("soft128", "soft128_rand")]
NB = 10000


def vstats(V):
    """games won per row (3 runs x 134 games), the listed comparisons and their Holm-corrected p"""
    vids = sorted(D["q3vec"]["cells"]["none_1"])
    assert len(vids) == 134 and len(V["cells"]) == 30 and all(sorted(c) == vids for c in V["cells"].values())
    VY = {a: np.array([[V["cells"][f"{a}_{i}"][g]["y"] for g in vids] for i in "123"], float) for a, _ in VA}
    rng = np.random.default_rng(0)
    VR = {}
    for a, b in VCMP:  # mean difference in points; games (paired) and the three runs of each side are resampled together
        gw = rng.multinomial(134, np.ones(134) / 134, size=NB) / 134
        ra, rb = (rng.multinomial(3, np.ones(3) / 3, size=NB) / 3 for _ in range(2))
        z = 100 * (((ra @ VY[a]) - (rb @ VY[b])) * gw).sum(1)
        pv = min(1.0, 2 * (1 + min((z <= 1e-9).sum(), (z >= -1e-9).sum())) / (NB + 1))
        VR[a, b] = 100 * (VY[a].mean() - VY[b].mean()), *np.percentile(z, [2.5, 97.5]), pv
    VH, m = {}, 0.0
    for i, c in enumerate(sorted(VCMP, key=lambda c: VR[c][3])):  # Holm
        m = max(m, min(1.0, VR[c][3] * (len(VCMP) - i)))
        VH[c] = m
    return VY, VR, VH


def vtable(V, VY, VR, VH):
    p(f"  {'':<30}{'run 1':>8}{'run 2':>8}{'run 3':>8}{'mean':>9}{'SD':>7}{'match to the text':>21}")
    for a, lab in VA:
        r = 100 * VY[a].mean(1)
        base, t = a.replace("_ctl", ""), "placebo" if a.endswith("_ctl") else "skill"
        base = "rand_soft128" if a == "soft128_rand" else base
        f = [x[base] for x in V["fid"][t]] if a not in ("none", "text") else None
        p(f"  {lab:<30}" + "".join(f"{x:>8.1f}" for x in r) + f"{r.mean():>9.1f}{r.std(ddof=1):>7.1f}" + (f"{round(np.mean(f), 2) + 0.0:>21.2f}" if f else ""))
    p("")
    p(f"  {'difference, points':<58}{'mean':>7}{'95% interval':>18}{'p':>9}{'p (Holm)':>11}")
    pfmt = lambda x: "<.001" if x < .001 else f"{x:.3f}"
    for c in VCMP:
        m, lo, hi, pv = VR[c]
        p(f"  {VL[c[0]] + ' vs ' + VL[c[1]]:<58}{m:>+7.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>18}{pfmt(pv):>9}{pfmt(VH[c]):>11}")


V = D["q3vec"]
VY, VR, VH = vstats(V)
head("TRAINED VECTORS IN PLACE OF THE SKILL TEXT: 134 TEST GAMES, Qwen3-4B, THREE RUNS PER ROW")
p("  valid_unseen games, thinking on, T 1.0. Vectors: three training runs, one test pass each. No skill and skill text: three test")
p("  passes. The versions were chosen on the validation games above, before any of these games was played.")
p("")
vtable(V, VY, VR, VH)
p("")
p(f"  intervals and p: paired bootstrap, {NB:,} resamples of games and of runs. Holm corrects for all {len(VCMP)} comparisons listed.")
p("  irrelevant text = the same kind of vectors, trained the same way to imitate a text that has nothing to do with the task.")
p("  random change = the 128 prompt vectors before training (word vectors taken from the skill text) plus a random change as large")
p("  as the trained one; three random draws. Its match is the mean of three draws, two of which are the ones played here.")
p("  match = as above, on held-out training games, mean of three training runs.")
p("")
_nd = sorted(int((VY["soft128"][i] != VY["soft128"][j]).sum()) for i, j in [(0, 1), (0, 2), (1, 2)])
_own = lambda v: np.mean([x[v] for x in V["own_fid"]["placebo"]])
p("  Trained vectors can stand in for the skill text on Qwen3-4B: all four versions raise the games won from 29% to 71-75%, as the")
p("  text does (72%). The gain comes from what the text says: the same vectors trained on an irrelevant text stay near no skill.")
_lo = min(VR[(a, "text")][1] for a in ["vecall", "xattn32", "soft128", "constq32"])
_hi = max(VR[(a, "text")][2] for a in ["vecall", "xattn32", "soft128", "constq32"])
p(f"  No version is shown to be better or worse than the text. The intervals still allow {-_lo:.0f} points worse to {_hi:.0f} points better.")
p("  Reading by state is not shown to help over the fixed reading, although it matches the text more closely (0.91 against 0.82).")
p(f"  The three runs of the 128 prompt vectors all won 101 games, by chance: {_nd[0]}-{_nd[-1]} games ended differently between any two runs.")
p("  Limits: one model and one skill text (WikiSkill run 1), so this says nothing about other texts. Qwen3-8B follows below.")
p("  The control vectors matched their own text less well")
p(f"  per layer ({_own('vecall'):.2f}) and by state ({_own('xattn32'):.2f}) than in the prompt ({_own('soft128'):.2f}).")
p("  The random control in the prompt also stays near no skill, so extra vectors of that size do not help by themselves.")
p("  The same control with one random vector per layer has no score: it broke the model. Replies ran on without ending, and")
p("  all three passes were stopped at the 90-minute limit, set beforehand, with no finished game.")
p("  There is no random control for reading by state.")
p("  The two comparisons with the random control were added after its scores were seen; the correction now covers them too.")
V8 = D["q3vec8"]
Y8, R8, H8 = vstats(V8)
p("")
head("TRAINED VECTORS IN PLACE OF THE SKILL TEXT: 134 TEST GAMES, Qwen3-8B, THREE RUNS PER ROW")
p("  The same skill text, vector versions, training games and test games as for Qwen3-4B; the vectors are trained anew on the 8B's")
p("  own games. The versions were not chosen again, and the match was written down before any of these games was played.")
p("")
vtable(V8, Y8, R8, H8)
p("")
p("  Statistics and row names as in the Qwen3-4B table, with a separate Holm correction for these 18 comparisons, all fixed before")
p("  the games. The match of the random change is for the three draws played here.")
p("")
_f = ["vecall", "xattn32", "soft128", "constq32"]
_m = lambda a: 100 * Y8[a].mean()
p(f"  The Qwen3-4B result repeats on Qwen3-8B: all four versions raise the games won from {_m('none'):.0f}% to {min(map(_m, _f)):.0f}-{max(map(_m, _f)):.0f}%, as the text does ({_m('text'):.0f}%).")
p(f"  No version is shown to be better or worse than the text. The intervals allow {-min(R8[a, 'text'][1] for a in _f):.0f} points worse to {max(R8[a, 'text'][2] for a in _f):.0f} points better.")
p("  The gain comes from what the text says: every control stays far below. Vectors trained on an irrelevant text score 5 to 7")
p("  points under no skill, a drop that is not established (the intervals include zero).")
p("  The random change in the prompt is near no skill.")
p("  Reading by state is again not shown to help over the fixed reading, although it matches the text better (0.90 against 0.82).")
p("  Limits: still one skill text (WikiSkill run 1). Random vectors per layer were not played: their match was as bad as on the 4B,")
p("  where no game finished. The irrelevant-text vectors matched their own text less well per layer and by state")
_o8 = lambda v: np.mean([x[v] for x in V8["own_fid"]["placebo"]])
p(f"  ({_o8('vecall'):.2f} and {_o8('xattn32'):.2f}) than in the prompt ({_o8('soft128'):.2f}).")
p(""); p("")
rule("=")
p(" PART 2.  EARLIER MODELS: WikiSkill vs SkillOpt, Qwen3.5-4B / 9B / Qwen3.8-27B")
rule("=")
p(" 134 test games (valid_unseen, SkillOpt's alfworld_path_split), one training run per cell, one test pass.")
p(" Skill editor Qwen3.8-27B for both methods. Up to 50 actions per game. Solved = game won (hard).")

# ---------------------------------------------------------------- headline
head("THE HEADLINE")
d = {(a, s): acc(f"{a}-skill-{s}") - acc(f"{a}-none-{s}") for a, _ in ARMS for s in SIZES}
ps = {(a, s): mcnemar(f"{a}-none-{s}", f"{a}-skill-{s}")[2] for a, _ in ARMS for s in SIZES}
p(f"  9 of 9 skill cells beat their no-skill baseline, by +{min(d.values()):.1f} to +{max(d.values()):.1f} points.")
p(f"  All 9 are significant on paired McNemar (largest p = {max(ps.values()):.1e}; Bonferroni threshold for 9")
GG = sum(mcnemar(f"{a}-none-{s}", f"{a}-skill-{s}")[0] for a, _ in ARMS for s in SIZES)
LL = sum(mcnemar(f"{a}-none-{s}", f"{a}-skill-{s}")[1] for a, _ in ARMS for s in SIZES)
p(f"  tests = 0.0056). Over all cells skills newly solve {GG} games and break {LL} ({GG / LL:.0f} to 1).")
p("")
h2h = {s: mcnemar(f"WK-skill-{s}", f"SOoff-skill-{s}") for s in SIZES}
p("  Which METHOD is better is NOT settled. In ONE runner (see SAME RUNNER) SkillOpt wins at 4B, WikiSkill")
p("  wins at 9B, 27B ties. And SkillOpt starts from a hand-written skill that alone gives " +
  "/".join(f"{acc(f'INIT-skill-{s}') - acc(f'SOoff-none-{s}'):+.1f}" for s in SIZES) + " points;")
p("  WikiSkill starts from nothing. Even a fixed 516-word recipe skill beats no skill significantly.")
p("")
p("  The same skills as STEERING VECTORS (Adil's pipeline) do nothing measurable: " +
  "/".join(f"{acc(f'EMB-nothing-{s}') - acc(f'EMB-eagernone-{s}'):+.1f}" for s in SIZES) + " vs no skill,")
p("  equal to a content-free control vector (see EMBEDDING SKILLS). Rakhat's STEP VECTORS (per-task-type vectors")
p("  at the action token / on the reasoning) also match no skill, even with the true task type.")
p("  These vectors were computed from activations, not trained; vectors TRAINED to imitate the text do work (see Part 1).")

# ---------------------------------------------------------------- accuracy matrix
head("ACCURACY %  (solved/134)")
p(f"  {'model':<13}" + "".join(f"{lab.split()[0]+' '+lab.split()[2]:>24}" for _, lab in ARMS))
p(f"  {'':<13}" + "".join(f"{'none':>12}{'skill':>12}" for _ in ARMS))
for s in SIZES:
    row = f"  {MODEL[s]:<13}"
    for a, _ in ARMS:
        for c in ("none", "skill"):
            cell = f"{a}-{c}-{s}"
            row += f"{acc(cell):>6.1f}({sum(x['y'] for x in C[cell].values()):>3})" + "  "
    p(row)
p("")
p("  WikiSkill cells use Adil's WikiSkill runner (thinking off), SkillOpt cells use SkillOpt's runner")
p("  (eval_only.py). Each skill is compared with the no-skill cell from ITS OWN runner and thinking setting.")

# ---------------------------------------------------------------- deltas
head("DELTA vs that pair's no-skill baseline   [games newly solved / newly failed]  (exact McNemar p)")
p(f"  {'model':<13}" + "".join(f"{lab:>29}" for _, lab in ARMS))
for s in SIZES:
    row = f"  {MODEL[s]:<13}"
    for a, _ in ARMS:
        g, l, pv = mcnemar(f"{a}-none-{s}", f"{a}-skill-{s}")
        row += f"{d[(a, s)]:>+9.1f} [{g:>2}/{l:>2}] ({pf(pv)})"
    p(row)
p("")
p("  * = significant after Bonferroni over the 9 cells (p < 0.0056).")
G = sum(mcnemar(f"{a}-none-{s}", f"{a}-skill-{s}")[0] for a, _ in ARMS for s in SIZES)
L = sum(mcnemar(f"{a}-none-{s}", f"{a}-skill-{s}")[1] for a, _ in ARMS for s in SIZES)
p(f"  Summed over cells: {G} games newly solved vs {L} newly failed. A skill is not free: it breaks")
p(f"  ~{L / 9:.0f} games per cell that the model solved without it (sampling at T=1 contributes some of this).")

# ---------------------------------------------------------------- head to head
head("HEAD-TO-HEAD ON THE SAME 134 GAMES   (B - A, [B only / A only], exact McNemar p)")
pairs = [("WK-none-{s}", "SOoff-none-{s}", "runner effect, no skill    WikiSkill -> SkillOpt runner"),
         ("WK-skill-{s}", "SOoff-skill-{s}", "method, thinking off       WikiSkill -> SkillOpt"),
         ("SOoff-none-{s}", "SOon-none-{s}", "thinking, no skill         off -> on (SkillOpt runner)"),
         ("SOoff-skill-{s}", "SOon-skill-{s}", "thinking, with skill       off -> on (SkillOpt)")]
p(f"  {'comparison':<55}" + "".join(f"{MODEL[s]:>15}" for s in SIZES))
for a, b, lab in pairs:
    row = f"  {lab:<55}"
    for s in SIZES:
        A, B = a.format(s=s), b.format(s=s)
        g, l, pv = mcnemar(A, B)
        row += f"{acc(B) - acc(A):>+6.1f} ({pf12(pv)})"
    p(row)
    row = f"  {'':<55}"
    for s in SIZES:
        g, l, _ = mcnemar(a.format(s=s), b.format(s=s))
        row += f"{'[' + str(g) + '/' + str(l) + ']':>15}"
    p(row)
p("")
p("  * = significant after Bonferroni over these 12 tests (p < 0.0042). Only one comparison passes:")
p("  SkillOpt over WikiSkill at 4B. On 134 paired games a difference of ~5 points is noise; it takes")
p("  roughly 10+ points with lopsided discordant games to reach significance.")
gdiff = {s: (acc(f"SOoff-skill-{s}") - acc(f"SOoff-none-{s}")) - (acc(f"WK-skill-{s}") - acc(f"WK-none-{s}")) for s in SIZES}
p("  Delta-of-deltas (SkillOpt gain minus WikiSkill gain, thinking off): " +
  "   ".join(f"{s} {gdiff[s]:+.1f}" for s in SIZES))

# ---------------------------------------------------------------- same runner (step 1)
head("SAME RUNNER  (all in SkillOpt's runner, thinking off; B - A [B only / A only] (exact McNemar p))")
p("  none     = no skill                       init = SkillOpt's hand-written STARTING skill (initial.md,")
p("  WikiSkill = WikiSkill's final skill       516 words: a step recipe per task type), before any training")
p("  SkillOpt = SkillOpt's final skill (trained FROM init)")
p("")
p(f"  {'':<34}" + "".join(f"{MODEL[s]:>22}" for s in SIZES))
p(f"  {'accuracy  none':<34}" + "".join(f"{acc(f'SOoff-none-{s}'):>22.1f}" for s in SIZES))
p(f"  {'          init (no training)':<34}" + "".join(f"{acc(f'INIT-skill-{s}'):>22.1f}" for s in SIZES))
p(f"  {'          WikiSkill':<34}" + "".join(f"{acc(f'WKx-skill-{s}'):>22.1f}" for s in SIZES))
p(f"  {'          SkillOpt':<34}" + "".join(f"{acc(f'SOoff-skill-{s}'):>22.1f}" for s in SIZES))
p("")
cmp_ = [("SOoff-none-{s}", "INIT-skill-{s}", "init vs none"),
        ("SOoff-none-{s}", "WKx-skill-{s}", "WikiSkill vs none"),
        ("INIT-skill-{s}", "SOoff-skill-{s}", "SkillOpt vs init (= its training)"),
        ("INIT-skill-{s}", "WKx-skill-{s}", "WikiSkill vs init"),
        ("WKx-skill-{s}", "SOoff-skill-{s}", "SkillOpt vs WikiSkill  <- METHOD"),
        ("WK-skill-{s}", "WKx-skill-{s}", "WikiSkill skill: own -> SO runner")]
for a, b, lab in cmp_:
    row = f"  {lab:<34}"
    for s in SIZES:
        A, B = a.format(s=s), b.format(s=s)
        g, l, pv = mcnemar(A, B)
        row += f"{acc(B) - acc(A):>+7.1f} [{g:>2}/{l:>2}] ({pf12(pv)})"
    p(row)
p("")
share = [100 * (acc(f"INIT-skill-{s}") - acc(f"SOoff-none-{s}")) / (acc(f"SOoff-skill-{s}") - acc(f"SOoff-none-{s}")) for s in SIZES]
p("  * = p < 0.0042 (same Bonferroni threshold as the head-to-head section).")
p("  1. The runner was NOT the reason for the gap: moving WikiSkill's skills into SkillOpt's runner")
p("     changes them by " + "/".join(f"{acc(f'WKx-skill-{s}') - acc(f'WK-skill-{s}'):+.1f}" for s in SIZES) + " (none significant after correction).")
p("  2. SkillOpt's hand-written STARTING skill does most of SkillOpt's work: init alone gives " +
  "/".join(f"{acc(f'INIT-skill-{s}') - acc(f'SOoff-none-{s}'):+.1f}" for s in SIZES) + ",")
p("     i.e. " + "/".join(f"{x:.0f}%" for x in share) + " of SkillOpt's total gain. SkillOpt's training adds " +
  "/".join(f"{acc(f'SOoff-skill-{s}') - acc(f'INIT-skill-{s}'):+.1f}" for s in SIZES) + " on top")
p("     (significant only at 4B).")
p("  3. Same runner, the method ranking FLIPS with model size: SkillOpt wins at 4B, WikiSkill wins at 9B")
p("     (both significant), 27B is a tie. With n = 1 run per cell this looks like training luck, not a")
p("     method property -- e.g. WikiSkill's 4B training wasted 4/7 iterations and scored below init (n.s.).")
p("  => To compare METHODS, SkillOpt must start from an empty skill as WikiSkill does (step 2), and both")
p("     need repeat runs. 'A hand-written 516-word recipe skill' is itself a strong baseline row.")


# ---------------------------------------------------------------- embedding skills (alf_emb/)
EMBSRC = {"4B": "SkillOpt", "9B": "WikiSkill", "27B": "SkillOpt"}
TXT = {"4B": "SOoff-skill-4B", "9B": "WKx-skill-9B", "27B": "SOoff-skill-27B"}
head("EMBEDDING SKILLS  (skill text -> steering vector; SkillOpt runner, thinking off, empty skill in prompt)")
p("  Adil's pipeline: vector = mean last-token hidden state (with skill text) - (without), over 50 neutral")
p("  prompts; injected as h += gamma*|h|*v at every token. Layer/gamma picked by fidelity on 16 TRAIN probes.")
p("  placebo = skill - same-length placebo text   nothing = skill - no text   control = placebo - no text")
p("  (control has NO skill content: a skill vector must beat it to show the skill, not just 'some text').")
p("  Skill source: " + ", ".join(f"{s} {EMBSRC[s]}" for s in SIZES) + " final skill. Chosen layer (L) / gamma (g):")
for s in SIZES:
    p(f"    {s:>3}: {D['emb'][s]}")
p("")
p(f"  {'':<34}" + "".join(f"{MODEL[s]:>22}" for s in SIZES))
for k, lab in [("EMB-eagernone-{s}", "accuracy  none (steering engine)"), ("SOoff-none-{s}", "          none (earlier run)"),
               ("EMB-placebo-{s}", "          placebo vector"), ("EMB-nothing-{s}", "          nothing vector"),
               ("EMB-control-{s}", "          control vector"), ("TXT", "          skill as TEXT")]:
    p(f"  {lab:<34}" + "".join(f"{acc(TXT[s] if k == 'TXT' else k.format(s=s)):>22.1f}" for s in SIZES))
p("")
for a, b, lab in [("EMB-eagernone-{s}", "SOoff-none-{s}", "none rerun (pure noise)"),
                  ("EMB-eagernone-{s}", "EMB-placebo-{s}", "placebo vector vs none"),
                  ("EMB-eagernone-{s}", "EMB-nothing-{s}", "nothing vector vs none"),
                  ("EMB-eagernone-{s}", "EMB-control-{s}", "control vector vs none"),
                  ("EMB-control-{s}", "EMB-nothing-{s}", "nothing vs control  <- SKILL?"),
                  ("EMB-nothing-{s}", "TXT", "text vs nothing vector")]:
    row = f"  {lab:<34}"
    for s in SIZES:
        A, B = a.format(s=s), (TXT[s] if b == "TXT" else b.format(s=s))
        g, l, pv = mcnemar(A, B)
        row += f"{acc(B) - acc(A):>+7.1f} [{g:>2}/{l:>2}] ({pf12(pv)})"
    p(row)
p("")
vs = [mcnemar(f"EMB-eagernone-{s}", f"EMB-{a}-{s}")[2] for a in ["placebo", "nothing"] for s in SIZES]
p(f"  1. No skill vector beats no skill at any size (smallest p = {min(vs):.3f}); several are slightly below it.")
p("  2. Skill vectors are indistinguishable from the content-free control vector, so whatever a vector")
p("     does is not carried by the skill's content.")
p("  3. The same skill as TEXT beats the nothing vector by " + "/".join(
  f"{acc(TXT[s]) - acc(f'EMB-nothing-{s}'):+.1f}" for s in SIZES) + " (all p < .001).")
p("  4. Why: the best usable settings reproduce only 3-9% of the text skill's effect on next-token")
p("     predictions (fidelity); stronger steering degenerates generation before behaviour moves.")
p("  5. Noise: two no-skill runs of one model differ by up to " + f"{max(abs(acc(f'EMB-eagernone-{s}') - acc(f'SOoff-none-{s}')) for s in SIZES):.0f}"
  + " points (T = 1.0), so vector-vs-none gaps")
p("     of this size are within noise; the text-skill gaps are far outside it.")
p("  => On ALFWorld a skill works as TEXT; as a steering vector it does nothing measurable.")


# ---------------------------------------------------------------- step vectors (Rakhat's recipe, alf_emb/step_*)
head("STEP VECTORS  (Rakhat's step-vector recipe adapted; same runner/engine as EMBEDDING SKILLS, empty skill)")
p("  Rakhat (HotpotQA): a skill = steps; each step = vector + gate + trigger. Vector = mean state with [skill text +")
p("  the model's OWN reply with the skill] minus [no skill + its own reply without], added once at a trigger token.")
p("  ALFWorld: one vector per task type (6 = the skill's per-type recipes), picked by a learned gate (6-way softmax")
p("  regression on the 50%-depth state of the steered token).  A = added at the '>' of '<action>' (the action")
p("  choice; = Rakhat's yes/no step).  B = added on every generated token (the reasoning; his missing 'working")
p("  first' step).  Built from games SOLVED with the skill minus games FAILED without it, on 57 TRAINING games per")
p("  arm (train 39 + valid_seen 18); layer and strength m by fidelity on held-out training games (Rakhat: m 1.5).")
p("  wrong = AB with each step given another task type's vector (control: does the CONTENT matter?).")
p("")
SP = D["step"]
p(f"  {'':<34}" + "".join(f"{MODEL[s]:>22}" for s in SIZES))
def cellacc(k):
    return f"{acc(k):>22.1f}" if k in C else f"{'not run':>22}"
for k, lab in [("EMB-eagernone-{s}", "accuracy  none (steering engine)"), ("SOoff-none-{s}", "          none (earlier run)"),
               ("EMB-nothing-{s}", "          Adil vector (nothing)"), ("STEP-A-{s}", "          step A (action)"),
               ("STEP-AB-{s}", "          step A+B (+ reasoning)"), ("STEP-ABwrong-{s}", "          step A+B, WRONG type"),
               ("TXT", "          skill as TEXT")]:
    p(f"  {lab:<34}" + "".join(cellacc(TXT[s]) if k == "TXT" else cellacc(k.format(s=s)) for s in SIZES))
p(f"  {'gate accuracy, held-out games':<34}" + "".join(f"{100 * SP[s]['gate_acc']['held_trig']:>21.0f}%" for s in SIZES))
p(f"  {'   (on its own training games)':<34}" + "".join(f"{100 * SP[s]['gate_acc']['build']:>21.0f}%" for s in SIZES))
for k in "AB":
    p(f"  {'fidelity ' + k + ' (layer, m)':<34}" + "".join(
        f"{('%.2f (L%d, m%g)' % (SP[s]['chosen'][k]['fidelity'], SP[s]['chosen'][k]['layer'], SP[s]['chosen'][k]['m'])) if SP[s]['chosen'][k] else 'none > 0':>22}"
        for s in SIZES))
p("")
for a, b, lab in [("EMB-eagernone-{s}", "STEP-A-{s}", "step A vs none"),
                  ("EMB-eagernone-{s}", "STEP-AB-{s}", "step A+B vs none"),
                  ("STEP-ABwrong-{s}", "STEP-AB-{s}", "right vs WRONG type  <- SKILL?"),
                  ("STEP-A-{s}", "TXT", "text vs step A")]:
    row = f"  {lab:<34}"
    for s in SIZES:
        A_, B_ = a.format(s=s), (TXT[s] if b == "TXT" else b.format(s=s))
        if A_ in C and B_ in C:
            g, l, pv = mcnemar(A_, B_)
            row += f"{acc(B_) - acc(A_):>+7.1f} [{g:>2}/{l:>2}] ({pf12(pv)})"
        else:
            row += f"{'-':>22}"
    p(row)
p("")
st = [s for s in SIZES if f"STEP-A-{s}" in C]
p("  1. No step version beats no skill: " + "; ".join(
  f"{s} A {acc(f'STEP-A-{s}') - acc(f'EMB-eagernone-{s}'):+.1f}" for s in st) + " vs the same-engine none run")
p("     (9B's none run is a high draw: the earlier 9B none run is 41.8, and vs that the step runs are -2..+3).")
p("  2. Right-type vectors = wrong-type vectors (4B and 9B, n.s.): nothing measurable comes from the skill content.")
p("  3. The text skill beats step A by " + "/".join(f"{acc(TXT[s]) - acc(f'STEP-A-{s}'):+.1f}" for s in st) + " (all p < .001).")
p("  4. Caveat: the gate is weak. It picks the right task type on " + "/".join(
  f"{100 * SP[s]['gate_acc']['held_trig']:.0f}%" for s in SIZES) + " of held-out training steps (Rakhat's")
p("     yes/no gate: 99.6%), while scoring ~100% on its own 45 training games: it memorised games, not types. So a")
p("     third to a half of steps get another type's vector, which also blurs the right-vs-wrong control.")
p("  5. 4B's action-vector fidelity is 0.96 (9B/27B 0.08-0.12) yet its score does not move. Likely (not checked):")
p("     the reasoning before '<action>' already fixes the action, so matching the text skill on those few tokens")
p("     changes little. 27B A+B was not run: no reasoning-vector setting had fidelity > 0.")
p("")
p("  STEP VECTORS, TASK TYPE FROM THE TEXT (answers caveat 4).  Same vectors, but the learned gate is replaced by")
p("  the true task type, read with a keyword rule from the prompt's 'Your task is to: ...' line (0 errors on 191")
p("  games; every steered token typed).  wrong = each type shifted to another type's vector (AB; 27B: A only).")
p("")
p(f"  {'':<34}" + "".join(f"{MODEL[s]:>22}" for s in SIZES))
for k, lab in [("EMB-eagernone-{s}", "accuracy  none (steering engine)"), ("SOoff-none-{s}", "          none (earlier run)"),
               ("STEPT-A-{s}", "          step A, true type"), ("STEPT-AB-{s}", "          step A+B, true type"),
               ("STEPT-W-{s}", "          WRONG type (control)"), ("TXT", "          skill as TEXT")]:
    def ck(s, k=k):
        if k == "TXT":
            return TXT[s]
        if k == "STEPT-W-{s}":
            return f"STEPT-ABwrong-{s}" if f"STEPT-ABwrong-{s}" in C else f"STEPT-Awrong-{s}"
        return k.format(s=s)
    p(f"  {lab:<34}" + "".join(cellacc(ck(s)) for s in SIZES))
p("")
def right_wrong(s):
    return ("STEPT-ABwrong-" + s, "STEPT-AB-" + s) if f"STEPT-ABwrong-{s}" in C else ("STEPT-Awrong-" + s, "STEPT-A-" + s)
for pairs, lab in [(lambda s: ("EMB-eagernone-" + s, "STEPT-A-" + s), "step A vs none (same engine)"),
                   (lambda s: ("SOoff-none-" + s, "STEPT-A-" + s), "step A vs none (earlier run)"),
                   (lambda s: ("EMB-eagernone-" + s, "STEPT-AB-" + s), "step A+B vs none (same engine)"),
                   (right_wrong, "right vs WRONG type  <- SKILL?"),
                   (lambda s: ("STEPT-A-" + s, TXT[s]), "text vs step A")]:
    row = f"  {lab:<34}"
    for s in SIZES:
        A_, B_ = pairs(s)
        if A_ in C and B_ in C:
            g, l, pv = mcnemar(A_, B_)
            row += f"{acc(B_) - acc(A_):>+7.1f} [{g:>2}/{l:>2}] ({pf12(pv)})"
        else:
            row += f"{'-':>22}"
    p(row)
p("")
p("  6. With the correct type on every step, still no gain: step A is " + "/".join(
  f"{acc(f'STEPT-A-{s}') - acc(f'SOoff-none-{s}'):+.1f}" for s in SIZES if f"STEPT-A-{s}" in C)
  + " vs the earlier none run; the same-engine")
p("     none gaps (4B +6, 9B -8..-12) are the size of the gap between the two none runs themselves (6-9 points).")
p("  7. Right type = wrong type at every size (n.s.; 9B's wrong type even scores higher). The weak gate was not")
p("     the reason: the vectors carry no usable skill content.")
p("  => Neither Adil's whole-skill vectors nor Rakhat's step vectors carry an ALFWorld skill; only the text does.")

# ---------------------------------------------------------------- task types
head("BY TASK TYPE   accuracy %, none -> skill")
types = sorted({x["t"] for x in C["WK-none-4B"].values()})
short = {"look_at_obj_in_light": "look", "pick_and_place_simple": "pick", "pick_clean_then_place_in_recep": "clean",
         "pick_cool_then_place_in_recep": "cool", "pick_heat_then_place_in_recep": "heat",
         "pick_two_obj_and_place": "pick2"}
nt = {t: sum(1 for x in C["WK-none-4B"].values() if x["t"] == t) for t in types}


TYPE = {k: x["t"] for k, x in C["WK-none-4B"].items()}  # same games in every cell; one label differs by runner


def tacc(cell, t):
    v = [x["y"] for k, x in C[cell].items() if TYPE[k] == t]
    return 100 * sum(v) / len(v)


for s in SIZES:
    p(f"  {MODEL[s]:<13}" + "".join(f"{short[t] + ' (' + str(nt[t]) + ')':>14}" for t in types))
    for a, lab in ARMS:
        p(f"    {lab.split()[0] + ' ' + lab.split()[2]:<15}" + "".join(
            f"{tacc(f'{a}-none-{s}', t):>6.0f}->{tacc(f'{a}-skill-{s}', t):>3.0f}  " for t in types))
p("")
hard_t = min(types, key=lambda t: sum(tacc(f"{a}-none-{s}", t) for a, _ in ARMS for s in SIZES))
p(f"  Hardest type with no skill: {short[hard_t]} ({hard_t}). Per-type cells hold 17-31 games, so a")
p("  single game moves a cell by 3-6 points; read these as direction, not size.")
p(f"  Skills HURT pick2 (two objects) at 4B: WikiSkill {tacc('WK-none-4B', 'pick_two_obj_and_place'):.0f}->"
  f"{tacc('WK-skill-4B', 'pick_two_obj_and_place'):.0f}, SkillOpt-on {tacc('SOon-none-4B', 'pick_two_obj_and_place'):.0f}->"
  f"{tacc('SOon-skill-4B', 'pick_two_obj_and_place'):.0f}; also WikiSkill 4B pick {tacc('WK-none-4B', 'pick_and_place_simple'):.0f}->"
  f"{tacc('WK-skill-4B', 'pick_and_place_simple'):.0f}.")
p("  The biggest gains are on cool/heat/clean, the")
p("  multi-step tasks (find -> transform with fridge/microwave/sink -> place) that the small models mostly fail.")

# ---------------------------------------------------------------- turns
head("ACTIONS PER GAME  (SkillOpt runner only; WikiSkill's runner does not log turns)")
p(f"  {'':<26}" + "".join(f"{MODEL[s]:>22}" for s in SIZES))
p(f"  {'':<26}" + "".join(f"{'none':>11}{'skill':>11}" for s in SIZES))
for a, lab in ARMS[1:]:
    for which, f in (("all games", lambda x: True), ("solved games", lambda x: x["y"] == 1)):
        row = f"  {lab[11:].strip() + ', ' + which:<26}"
        for s in SIZES:
            for c in ("none", "skill"):
                v = [x["turns"] for x in C[f"{a}-{c}-{s}"].values() if f(x) and x["turns"] is not None]
                row += f"{sum(v) / len(v):>11.1f}"
        p(row)
p("")
p("  Skills make solved games shorter as well as more frequent: the skill-using player wastes fewer actions.")

# ---------------------------------------------------------------- training
head("TRAINING RECORD")
p(f"  {'arm':<22}{'model':<13}{'val n':>6}{'val base':>9}{'val best':>9}{'@step':>6}{'accepted':>10}"
  f"{'unappl.':>8}{'skill words':>12}{'hours':>7}{'tok (M)':>9}")
for a, lab in ARMS:
    for s in SIZES:
        t = T[f"{a}-{s}"]
        n_it = t.get("iters", len(t["steps"]))
        best_step = t.get("best_step")
        if best_step is None:
            best_step = next((st["step"] for st in t["steps"] if st.get("val") == t["best"]), "-")
        hrs = t.get("hours")
        tok = t.get("tokens_M")
        p(f"  {lab:<22}{MODEL[s]:<13}{t['val_n']:>6}{100 * t['val_baseline']:>9.1f}{100 * t['best']:>9.1f}"
          f"{best_step!s:>6}{str(t['accepted']) + '/' + str(n_it):>10}{t.get('unappliable', 0):>8}"
          f"{SK[f'{a}-{s}']['words']:>12}{(f'{hrs:.1f}' if hrs else '-'):>7}"
          f"{(f"{tok['rollout'] + tok['optimizer']:.0f}" if tok else '-'):>9}")
p("")
p("  val = selection split used to accept/reject edits (WikiSkill 18 games, SkillOpt 140 valid_seen games).")
p("  accepted = edits that passed validation / iterations run. unappl. = WikiSkill patches whose")
p("  'replace' target was not found in the skill (wasted iterations). hours = wall clock of training on the")
p("  box (SkillOpt thinking-on 27B trained on ONE GPU, all others on two). tok = rollout + editor tokens.")
p("")
def rng(xs):
    return f"{min(xs):+.0f} to {max(xs):+.0f}"
vg = {a: [100 * (T[f"{a}-{s}"]["best"] - T[f"{a}-{s}"]["val_baseline"]) for s in SIZES] for a, _ in ARMS}
tg = {a: [d[(a, s)] for s in SIZES] for a, _ in ARMS}
vb = [100 * T[f"{a}-{s}"]["val_baseline"] for a in ("SOoff", "SOon") for s in SIZES]
tb = [acc(f"{a}-none-{s}") for a in ("SOoff", "SOon") for s in SIZES]
p(f"  Val -> test: WikiSkill's 18-game val gains ({rng(vg['WK'])}) overstate its test gains ({rng(tg['WK'])});")
p(f"  with 18 games one game = 5.6 points. SkillOpt's 140-game val gains ({rng(vg['SOoff'] + vg['SOon'])}) understate")
p(f"  its test gains ({rng(tg['SOoff'] + tg['SOon'])}), partly because valid_seen starts higher with no skill")
p(f"  ({min(vb):.0f}-{max(vb):.0f}% vs {min(tb):.0f}-{max(tb):.0f}% on test), and because SkillOpt's 'val base' is the hand-written")
p("  starting skill (initial.md), not no skill: its val gain is what TRAINING added over that skill.")
gap = {s: 100 * (T[f"SOon-{s}"]["best"] - T[f"SOon-{s}"]["val_baseline"]) for s in SIZES}

# ---------------------------------------------------------------- caveats
head("WHAT THIS TABLE CAN AND CANNOT SAY")
for line in [
    "CAN:    skills help on ALFWorld, for both methods, all three models, both thinking settings.",
    "CANNOT: rank WikiSkill vs SkillOpt. The two differ in runner/prompt (SkillOpt lists admissible",
    "        actions), training budget (8 iterations x 18 val games vs 4 epochs x 140 val games),",
    "        temperature (server default vs 1.0) -- and n = 1 run per cell. Earlier audits found that",
    "        reruns with another seed do not reproduce cell values exactly.",
    "CANNOT: say thinking on beats off (or vice versa): " + "/".join(f"{acc(f'SOon-none-{s}') - acc(f'SOoff-none-{s}'):+.1f}" for s in SIZES)
    + " with no skill, " + "/".join(f"{acc(f'SOon-skill-{s}') - acc(f'SOoff-skill-{s}'):+.1f}" for s in SIZES) + " with skill,",
    "        none significant.",
    "NOT COMPARABLE to the WikiSkill paper's ALFWorld numbers: different harness, model versions,",
    "        and the paper reports 3 runs.",
    "CANNOT: rule out a vector at a stronger/other setting helping; we tested the fidelity-best",
    "        non-degenerate setting per vector (5 layer bands x 5 gammas swept), one test pass each.",
    "CANNOT: rule out step vectors helping at other layers/strengths or with other triggers; with the TRUE",
    "        task type (read from the task text) they still match no skill and right type = wrong type.",
    "TO FIRM UP the method comparison: 2 more training runs per cell (several GPU-days), or at least",
    "        re-test each final skill 2 more times to separate test-sampling noise from training noise.",
]:
    p("  " + line)
rule("=")

txt = "\n".join(out) + "\n"
open("RESULTS_ALFWORLD.txt", "w").write(txt)
print(txt)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
lines = txt.splitlines()
fig = plt.figure(figsize=(W * 0.085, len(lines) * 0.165 + 0.3))
fig.text(0.01, 0.995, txt, family="DejaVu Sans Mono", fontsize=9, va="top", ha="left")
fig.savefig("RESULTS_ALFWORLD.png", dpi=150, facecolor="white")
