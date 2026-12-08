"""Score charts for `bench report`: one row per benchmark, one bar per model.

Every score the harness reports is a fraction in [0, 1] (accuracy, ARC task
score, rubric fraction, Harbor mean reward), so all benchmarks share one
0-100% axis. Whiskers are 95% confidence intervals (score ± 1.96·stderr)
where the benchmark reports a stderr. Writes a light and a dark PNG.

Colors: the validated categorical palette (8 slots, light and dark steps).
A model's color comes from its position in config/models.yaml, so it stays
the same across reports and filters.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7",
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835",
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
    },
}
OTHER = {"light": "#898781", "dark": "#898781"}  # never generate a 9th hue

DISPLAY = {
    "hle": "Humanity's Last Exam",
    "frontierscience": "FrontierScience",
    "imo_answerbench": "IMO-AnswerBench",
    "arxivmath": "ArXivMath",
    "arc_agi_2": "ARC-AGI-2",
    "livecodebench_pro": "LiveCodeBench Pro",
    "terminal_bench": "Terminal-Bench 2.0",
    "gdpval": "GDPval (rubric)",
}

BAR_IN = 0.16      # bar thickness in inches (~24 px at 150 dpi)
GAP_IN = 0.013     # ~2 px surface gap between a group's bars
GROUP_GAP_IN = 0.22
DPI = 150


def _label(bench: str) -> str:
    if ":" in bench:  # multi-task benchmarks, e.g. tau2:tau2_airline
        parent, task = bench.split(":", 1)
        sub = task.split("_", 1)[-1]
        return f"{'τ²-bench' if parent == 'tau2' else DISPLAY.get(parent, parent)} · {sub}"
    return DISPLAY.get(bench, bench)


def _order(values: list[str], preferred: list[str]) -> list[str]:
    rank = {v: i for i, v in enumerate(preferred)}
    return sorted(values, key=lambda v: (rank.get(v.split(":")[0], len(rank)), v))


def _n(samples: str) -> int | None:
    try:
        return int(str(samples).split("/")[0])
    except ValueError:
        return None


def plot_scores(latest: pd.DataFrame, out_dir: Path, model_order: list[str], bench_order: list[str]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = latest.copy()
    models = _order(sorted(df["model"].unique()), model_order)
    benches = _order(sorted(df["benchmark"].unique()), bench_order)
    slot = {m: (model_order.index(m) if m in model_order else None) for m in models}

    n_m = len(models)
    group_h = n_m * BAR_IN + (n_m - 1) * GAP_IN
    height = 1.3 + len(benches) * (group_h + GROUP_GAP_IN) + 0.4
    paths = []

    for mode, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(9, height), dpi=DPI)
        fig.patch.set_facecolor(t["surface"])
        ax.set_facecolor(t["surface"])

        yticks, ylabels = [], []
        for b_i, bench in enumerate(benches):
            top = b_i * (group_h + GROUP_GAP_IN)
            rows = df[df["benchmark"] == bench]
            # n = distinct samples: repeated attempts (epochs, e.g. ARC pass@2) don't add questions
            epochs = rows["epochs"] if "epochs" in rows else pd.Series([1] * len(rows), index=rows.index)
            n = max(((_n(s) or 0) // max(int(e or 1), 1)) for s, e in zip(rows["samples"], epochs)) if not rows.empty else 0
            yticks.append(top + group_h / 2)
            ylabels.append(f"{_label(bench)}\nn={n}" if n else _label(bench))
            for m_i, model in enumerate(models):
                y = top + m_i * (BAR_IN + GAP_IN) + BAR_IN / 2
                row = rows[rows["model"] == model]
                if row.empty:
                    continue
                score = row["score"].iloc[0]
                s = slot[model]
                color = t["series"][s] if s is not None and s < len(t["series"]) else OTHER[mode]
                if score is None or (isinstance(score, float) and math.isnan(score)):
                    ax.text(1, y, "n/a", va="center", ha="left", fontsize=8, color=t["muted"])
                    continue
                pct = 100 * float(score)
                ax.barh(y, pct, height=BAR_IN, color=color, linewidth=0, zorder=3)
                tip = pct
                err = row["stderr"].iloc[0]
                if err is not None and not (isinstance(err, float) and math.isnan(err)) and err > 0:
                    lo, hi = max(0.0, pct - 196 * err), min(100.0, pct + 196 * err)
                    ax.plot([lo, hi], [y, y], color=t["ink2"], linewidth=1, zorder=4, solid_capstyle="butt")
                    for x in (lo, hi):
                        ax.plot([x, x], [y - BAR_IN * 0.25, y + BAR_IN * 0.25], color=t["ink2"], linewidth=1, zorder=4)
                    tip = max(tip, hi)
                ax.text(tip + 1.2, y, f"{pct:.1f}%", va="center", ha="left", fontsize=8, color=t["ink2"], zorder=5)

        ax.set_xlim(0, 108)
        ax.set_ylim(len(benches) * (group_h + GROUP_GAP_IN) - GROUP_GAP_IN / 2, -GROUP_GAP_IN / 2)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=t["muted"], fontsize=8)
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, color=t["ink"], fontsize=9)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.grid(axis="x", color=t["grid"], linewidth=0.7, zorder=0)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(t["axis"])
        ax.spines["left"].set_linewidth(0.8)

        # Legend (always, for 2+ models): swatch + name in text ink.
        if n_m >= 2:
            from matplotlib.patches import Patch

            handles = [Patch(facecolor=(t["series"][slot[m]] if slot[m] is not None and slot[m] < 8 else OTHER[mode]),
                             label=m) for m in models]
            leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.62 / height),
                             ncol=min(n_m, 4), frameon=False, fontsize=8.5, handlelength=1.0,
                             handleheight=0.9, columnspacing=1.6)
            for txt in leg.get_texts():
                txt.set_color(t["ink"])

        fig.text(0.012, 1 - 0.18 / height, "Benchmark scores", fontsize=13, fontweight="bold",
                 color=t["ink"], va="top")
        fig.text(0.012, 1 - 0.43 / height,
                 "Latest successful run per model · whiskers: 95% CI (±1.96 × stderr) where reported · n = samples",
                 fontsize=8, color=t["ink2"], va="top")
        fig.subplots_adjust(left=0.26, right=0.98, top=1 - 1.15 / height, bottom=0.35 / height)

        path = out_dir / ("scores.png" if mode == "light" else "scores-dark.png")
        fig.savefig(path, facecolor=t["surface"])
        plt.close(fig)
        paths.append(path)
    return paths
