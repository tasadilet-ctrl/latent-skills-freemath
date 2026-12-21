"""One-page overview of all ALFWorld results (text skills + vector skills) as a PNG.
  python3 make_alfworld_overview.py alfworld_collected.json   -> ALFWORLD_OVERVIEW.png
Input: collect_alfworld.py output. Accuracy % on the 134 valid_unseen test games."""
import json
import sys
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = json.load(open(sys.argv[1]))["cells"]
S = ["4B", "9B", "27B"]
ALPHA = 0.05 / 12  # Bonferroni threshold used in RESULTS_ALFWORLD.txt


def acc(k):
    v = C[k]
    return 100 * sum(x["y"] for x in v.values()) / len(v)


def pval(a, b):
    A, B = C[a], C[b]
    g = sum(1 for k in A if A[k]["y"] == 0 and B[k]["y"] == 1)
    l = sum(1 for k in A if A[k]["y"] == 1 and B[k]["y"] == 0)
    n = g + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(g, l) + 1)) / 2 ** n)


def cell(k, base=None):
    if k not in C:
        return "not run"
    s = f"{acc(k):.1f}"
    if base:
        d = acc(k) - acc(base)
        s += f"  ({d:+.1f}{'*' if pval(base, k) < ALPHA else ''})"
    return s


TXT = {"4B": "SOoff-skill-4B", "9B": "WKx-skill-9B", "27B": "SOoff-skill-27B"}
rows = []  # (label, [3 values], style)  style: section | base | row | best


def sec(t):
    rows.append((t, ["", "", ""], "section"))


def add(label, key, base=None, style="row"):
    rows.append((label, [cell(key.format(s=s) if "{s}" in key else key[s], base.format(s=s) if base else None)
                         for s in S], style))


sec("1. TEXT SKILLS   (gain vs the 'none' row of the same runner/setting)")
add("WikiSkill runner, think off   none", "WK-none-{s}", style="base")
add("      WikiSkill skill", "WK-skill-{s}", "WK-none-{s}")
add("SkillOpt runner, think off   none", "SOoff-none-{s}", style="base")
add("      SkillOpt hand-written start skill (untrained)", "INIT-skill-{s}", "SOoff-none-{s}")
add("      WikiSkill skill", "WKx-skill-{s}", "SOoff-none-{s}")
add("      SkillOpt skill", "SOoff-skill-{s}", "SOoff-none-{s}")
add("SkillOpt runner, think on   none", "SOon-none-{s}", style="base")
add("      SkillOpt skill", "SOon-skill-{s}", "SOon-none-{s}")
sec("2. SKILLS AS VECTORS   (SkillOpt runner, think off, no skill text in prompt)")
add("none (steering setup)", "EMB-eagernone-{s}", style="base")
add("none (earlier run)", "SOoff-none-{s}", style="base")
add("Adil: skill vector (skill - no text)", "EMB-nothing-{s}")
add("Adil: skill vector (skill - placebo text)", "EMB-placebo-{s}")
add("Adil: control vector (placebo - no text, no skill content)", "EMB-control-{s}")
add("Rakhat, learned type gate: at action", "STEP-A-{s}")
add("Rakhat, learned type gate: action + reasoning", "STEP-AB-{s}")
add("Rakhat, learned type gate: action + reasoning, WRONG type", "STEP-ABwrong-{s}")
add("Rakhat, type from task text: at action", "STEPT-A-{s}")
add("Rakhat, type from task text: action + reasoning", "STEPT-AB-{s}")
rows.append(("Rakhat, type from task text: WRONG type (control)",
             [cell(f"STEPT-ABwrong-{s}" if f"STEPT-ABwrong-{s}" in C else f"STEPT-Awrong-{s}") for s in S], "row"))
add("Same skill as TEXT (best skill per model)", TXT, style="best")

fig = plt.figure(figsize=(13, 0.34 * (len(rows) + 1) + 1.4))
ax = fig.add_axes([0.01, 1.0 / (0.34 * (len(rows) + 1) + 1.4), 0.98, 0.34 * (len(rows) + 1) / (0.34 * (len(rows) + 1) + 1.4)])
ax.axis("off")
tab = ax.table(cellText=[[r[0]] + r[1] for r in rows],
               colLabels=["", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.8-27B"],
               colWidths=[0.52, 0.16, 0.16, 0.16], bbox=[0, 0, 1, 1], cellLoc="center")
tab.auto_set_font_size(False)
tab.set_fontsize(10)
for (r, c), ce in tab.get_celld().items():
    ce.set_edgecolor("#d0d0d0")
    if c == 0:
        ce.set_text_props(ha="left")
        ce.PAD = 0.02
    if r == 0:
        ce.set_facecolor("#2f3e4e")
        ce.set_text_props(color="white", weight="bold")
        continue
    style = rows[r - 1][2]
    if style == "section":
        ce.set_facecolor("#e4e9ef")
        ce.set_text_props(weight="bold")
    elif style == "base":
        ce.set_facecolor("#f6f6f6")
    elif style == "best":
        ce.set_facecolor("#dff0dc")
        ce.set_text_props(weight="bold")
    # highlight the best text skill per model in section 1
for j, s in enumerate(S):
    best = max(range(len(rows)), key=lambda i: float(rows[i][1][j].split()[0]) if rows[i][2] == "row" and i < 9
               and rows[i][1][j][:1].isdigit() else -1)
    tab[best + 1, j + 1].set_text_props(weight="bold")

ax.set_title("ALFWorld: all results  (accuracy %, 134 test games valid_unseen, 1 training run + 1 test pass per cell)",
             fontsize=12, weight="bold", loc="left", pad=10)
fig.text(0.012, 0.012,
         "* = paired exact McNemar p < 0.0042 (Bonferroni over 12 tests).  Vectors built from the best text skill per model "
         "(4B/27B SkillOpt, 9B WikiSkill).\n"
         "27B 'action + reasoning' not run: no reasoning-vector setting had fidelity > 0 (its wrong-type control is action-only).  "
         "Two no-skill runs of one model\ndiffer by up to 9 points (T = 1.0).  "
         "Text skills: +16 to +37 over no skill, all significant.  Vectors: all within noise of no skill; text beats them by 22-46.",
         fontsize=8.6, color="#333")
plt.savefig("ALFWORLD_OVERVIEW.png", dpi=170, bbox_inches="tight")
print("ALFWORLD_OVERVIEW.png")
