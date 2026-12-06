import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = 134
# per model: list of (no-skill label, solved | str, method label, solved | str)
models = [
 ("Qwen3.5-4B",  [("No skill (thinking off)", 56, "WikiSkill (thinking off)", 81),
                  ("No skill (thinking off, SkillOpt runner)", 63, "SkillOpt (thinking off)", 103),
                  ("No skill (thinking on)", 69, "SkillOpt (thinking on)", 98)]),
 ("Qwen3.5-9B",  [("No skill (thinking off)", 56, "WikiSkill (thinking off)", 106),
                  ("No skill (thinking off, SkillOpt runner)", 56, "SkillOpt (thinking off)", "running"),
                  ("No skill (thinking on)", 62, "SkillOpt (thinking on)", 105)]),
 ("Qwen3.8-27B", [("No skill (thinking off)", 89, "WikiSkill (thinking off)", 114),
                  ("No skill (thinking off, SkillOpt runner)", "queued", "SkillOpt (thinking off)", "queued"),
                  ("No skill (thinking on)", 93, "SkillOpt (thinking on)", "queued")]),
]
pct = lambda n: f"{100 * n / N:.1f}"
rows = []
md = ["# ALFWorld — WikiSkill and SkillOpt, run 1", "", "| Model | Method | ALFWorld (%) | Δ vs no skill |", "|---|---|---|---|"]
for m, pairs in models:
    rows.append(("model", m, "", ""))
    first = True
    for bl, bn, ml, mn in pairs:
        bv = pct(bn) if isinstance(bn, int) else bn
        mv = pct(mn) if isinstance(mn, int) else mn
        d = f"{(mn - bn) * 100 / N:+.1f}" if isinstance(mn, int) and isinstance(bn, int) else "–"
        rows += [("base", bl, bv, "–"), ("method", ml, mv, d)]
        md.append(f"| {m if first else ''} | {bl} | {bv} | – |"); first = False
        md.append(f"|  | {ml} | {'**'+mv+'**' if isinstance(mn, int) else mv} | {d} |")
    rows.append(("sep", "", "", ""))
rows.pop()
note = ["134 test games (valid_unseen), one run each, one test pass. Editor Qwen3.8-27B for both methods.",
        "WikiSkill (Adil's setup): 8 iterations, 18 val games, no temperature sent; no skill scored with its runner.",
        "SkillOpt (fixed): T 1.0, batch 40, 4 epochs, 140 val games, editor sees no thinking; no skill scored with",
        "SkillOpt's runner. Each Δ is against the no-skill row directly above it (same runner, same thinking)."]
md += ["", *note]
open("results_table_alfworld_wk_vs_skillopt.md", "w").write("\n".join(md) + "\n")
lh = 0.5; H = 1.6 + lh * (len(rows) + 1.2) + 0.32 * len(note)
fig = plt.figure(figsize=(12, H), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 12); ax.set_ylim(0, H)
y = H - 0.5
ax.text(6, y, "ALFWorld — WikiSkill and SkillOpt, run 1", ha="center", va="center", fontsize=22, weight="bold")
y -= 0.65; ax.plot([0.7, 11.3], [y, y], color="k", lw=2.5)
y -= 0.55; X = [0.8, 7.0, 9.2]
for x, t in zip(X, ["Method", "ALFWorld (%)", "Δ vs no skill"]): ax.text(x, y, t, fontsize=17, weight="bold", va="center")
y -= 0.5; ax.plot([0.7, 11.3], [y, y], color="k", lw=1.2); y -= 0.55
pend = ("running", "queued")
for kind, a, b, c in rows:
    if kind == "sep":
        y += 0.15; ax.plot([0.7, 11.3], [y, y], color="k", lw=0.9); y -= 0.55; continue
    if kind == "model":
        ax.text(X[0], y, a, fontsize=17, style="italic", color="#444", va="center")
    else:
        ax.text(X[0] + 0.3, y, a, fontsize=16, va="center", weight="bold" if kind == "method" else "normal")
        ax.text(X[1], y, b, fontsize=16, va="center", weight="bold" if kind == "method" and b not in pend else "normal",
                color="#888" if b in pend else "k", style="italic" if b in pend else "normal")
        ax.text(X[2], y, c, fontsize=16, va="center", color="#1a7f37" if c.startswith("+") else "k")
    y -= lh
y += 0.2; ax.plot([0.7, 11.3], [y, y], color="k", lw=2.5); y -= 0.4
for t in note: ax.text(0.7, y, t, fontsize=12.5, color="#444", va="center"); y -= 0.32
fig.savefig("results_table_alfworld_wk_vs_skillopt.png", bbox_inches="tight", pad_inches=0.15, facecolor="white")
