"""Score charts for `bench report`: one row per benchmark, one bar per model.

Fractions in [0, 1] (accuracy, ARC task score, rubric fraction, Harbor mean
reward) share one 0-100% panel; Spearman-scored benchmarks (ProteinGym,
BindingGYM) get a second panel on a -1..1 axis, so the two scales never share
an axis. Whiskers are 95% confidence intervals (score ± 1.96·stderr)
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
    "lab_bench": "LAB-Bench",
    "bixbench": "BixBench",
    "labbench2": "LABBench2",
    "labbench2-deterministic": "LABBench2 (program-graded)",
    "proteingym": "ProteinGym",
    "bindinggym": "BindingGYM",
    "tau2": "τ²-bench",
}

BAR_IN = 0.16      # bar thickness in inches (~24 px at 150 dpi)
GAP_IN = 0.013     # ~2 px surface gap between a group's bars
GROUP_GAP_IN = 0.22
DPI = 150


def _label(bench: str) -> str:
    if ":" in bench:  # multi-task benchmarks, e.g. tau2:tau2_airline, lab_bench:lab_bench_litqa
        parent, task = bench.split(":", 1)
        sub = task.removeprefix(f"{parent}_")
        return f"{DISPLAY.get(parent, parent)} · {sub}"
    return DISPLAY.get(bench, bench)


def _order(values: list[str], preferred: list[str]) -> list[str]:
    rank = {v: i for i, v in enumerate(preferred)}
    return sorted(values, key=lambda v: (rank.get(v.split(":")[0].removesuffix("-deterministic"), len(rank)), v))


def _n(samples: str) -> int | None:
    try:
        return int(str(samples).split("/")[0])
    except ValueError:
        return None


def _is_correlation(rows: pd.DataFrame) -> bool:
    """Spearman-scored benchmarks (ProteinGym, BindingGYM) live on a -1..1 axis, not 0-100%."""
    return "metric" in rows and rows["metric"].astype(str).str.contains("spearman").any()


def _draw_panel(ax, df: pd.DataFrame, benches: list[str], models: list[str], slot: dict, t: dict,
                mode: str, group_h: float, corr: bool) -> None:
    scale = 1.0 if corr else 100.0
    yticks, ylabels, lows = [], [], [0.0]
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
                ax.text(0.01 * scale, y, "n/a", va="center", ha="left", fontsize=8, color=t["muted"])
                continue
            v = scale * float(score)
            ax.barh(y, v, height=BAR_IN, color=color, linewidth=0, zorder=3)
            lo_tip, hi_tip = min(v, 0.0), max(v, 0.0)
            err = row["stderr"].iloc[0]
            if err is not None and not (isinstance(err, float) and math.isnan(err)) and err > 0:
                floor, ceil = (-1.0, 1.0) if corr else (0.0, 100.0)
                lo, hi = max(floor, v - 1.96 * scale * err), min(ceil, v + 1.96 * scale * err)
                ax.plot([lo, hi], [y, y], color=t["ink2"], linewidth=1, zorder=4, solid_capstyle="butt")
                for x in (lo, hi):
                    ax.plot([x, x], [y - BAR_IN * 0.25, y + BAR_IN * 0.25], color=t["ink2"], linewidth=1, zorder=4)
                lo_tip, hi_tip = min(lo_tip, lo), max(hi_tip, hi)
            lows.append(lo_tip)
            label = f"{v:.2f}" if corr else f"{v:.1f}%"
            if corr and v < 0:
                ax.text(lo_tip - 0.012, y, label, va="center", ha="right", fontsize=8, color=t["ink2"], zorder=5)
            else:
                ax.text(hi_tip + 0.012 * scale, y, label, va="center", ha="left", fontsize=8, color=t["ink2"], zorder=5)

    if corr:
        left = max(-1.0, math.floor((min(lows) - 0.12) * 4) / 4) if min(lows) < 0 else -0.1
        ax.set_xlim(left, 1.08)
        ticks = [x for x in (-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1) if x >= left]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{x:g}" for x in ticks], color=t["muted"], fontsize=8)
        ax.axvline(0, color=t["axis"], linewidth=0.8, zorder=2)
        ax.set_xlabel("Spearman ρ with measured effects (1 = perfect ranking, 0 = random)",
                      color=t["ink2"], fontsize=8)
    else:
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=t["muted"], fontsize=8)
    ax.set_ylim(len(benches) * (group_h + GROUP_GAP_IN) - GROUP_GAP_IN / 2, -GROUP_GAP_IN / 2)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, color=t["ink"], fontsize=9)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.grid(axis="x", color=t["grid"], linewidth=0.7, zorder=0)
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(t["axis"])
    ax.spines["left"].set_linewidth(0.8)


def plot_scores(latest: pd.DataFrame, out_dir: Path, model_order: list[str], bench_order: list[str]) -> list[Path]:
    """Accuracy-type scores on a 0-100% panel; correlation scores on their own -1..1 panel below."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = latest.copy()
    models = _order(sorted(df["model"].unique()), model_order)
    benches = _order(sorted(df["benchmark"].unique()), bench_order)
    corr = [b for b in benches if _is_correlation(df[df["benchmark"] == b])]
    frac = [b for b in benches if b not in corr]
    panels = [(bs, kind) for bs, kind in ((frac, False), (corr, True)) if bs]
    slot = {m: (model_order.index(m) if m in model_order else None) for m in models}

    n_m = len(models)
    group_h = n_m * BAR_IN + (n_m - 1) * GAP_IN
    heights = [len(bs) * (group_h + GROUP_GAP_IN) for bs, _ in panels]  # same inches per bar in both
    gap = 0.75 if len(panels) == 2 else 0.0
    bottom = 0.35 + (0.3 if corr else 0.0)  # room for the correlation axis title
    height = 1.3 + sum(heights) + gap + bottom + 0.05
    paths = []

    for mode, t in THEMES.items():
        fig, axes = plt.subplots(len(panels), 1, figsize=(9, height), dpi=DPI, squeeze=False,
                                 gridspec_kw={"height_ratios": heights, "hspace": gap / (sum(heights) / len(panels))})
        fig.patch.set_facecolor(t["surface"])
        for ax, (bs, kind) in zip(axes[:, 0], panels):
            _draw_panel(ax, df, bs, models, slot, t, mode, group_h, kind)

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
        fig.subplots_adjust(left=0.26, right=0.98, top=1 - 1.15 / height, bottom=bottom / height)

        path = out_dir / ("scores.png" if mode == "light" else "scores-dark.png")
        fig.savefig(path, facecolor=t["surface"])
        plt.close(fig)
        paths.append(path)
    return paths


def _fmt_tokens(x: float) -> str:
    return f"{x:,.0f}" if x < 10_000 else (f"{x / 1e3:.0f}K" if x < 1e6 else f"{x / 1e6:.1f}M")


def _fmt_secs(x: float) -> str:
    return f"{x:.1f}s" if x < 120 else (f"{x / 60:.1f}m" if x < 7200 else f"{x / 3600:.1f}h")


def plot_usage(latest: pd.DataFrame, out_dir: Path, model_order: list[str], bench_order: list[str]) -> list[Path]:
    """Median tokens and median model seconds per question, side by side (log axes)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    df = latest.copy()
    models = _order(sorted(df["model"].unique()), model_order)
    benches = _order(sorted(df["benchmark"].unique()), bench_order)
    slot = {m: (model_order.index(m) if m in model_order else None) for m in models}
    n_m = len(models)
    group_h = n_m * BAR_IN + (n_m - 1) * GAP_IN
    height = 1.3 + len(benches) * (group_h + GROUP_GAP_IN) + 0.5
    panels = [
        ("tokens_per_q_median", "Tokens per question (median)", _fmt_tokens),
        ("model_s_per_q_median", "Model time per question (median)", _fmt_secs),
    ]
    paths = []
    for mode, t in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, height), dpi=DPI, sharey=True)
        fig.patch.set_facecolor(t["surface"])
        for ax, (col, title, fmt) in zip(axes, panels):
            ax.set_facecolor(t["surface"])
            vals = pd.to_numeric(df.get(col), errors="coerce")
            positive = vals[vals > 0]
            lo = 10 ** math.floor(math.log10(positive.min())) if not positive.empty else 1
            hi = 10 ** math.ceil(math.log10(positive.max() * 3)) if not positive.empty else 10
            yticks, ylabels = [], []
            for b_i, bench in enumerate(benches):
                top = b_i * (group_h + GROUP_GAP_IN)
                yticks.append(top + group_h / 2)
                ylabels.append(_label(bench))
                for m_i, model in enumerate(models):
                    y = top + m_i * (BAR_IN + GAP_IN) + BAR_IN / 2
                    row = df[(df["benchmark"] == bench) & (df["model"] == model)]
                    if row.empty:
                        continue
                    v = pd.to_numeric(row[col], errors="coerce").iloc[0] if col in row else float("nan")
                    s = slot[model]
                    color = t["series"][s] if s is not None and s < len(t["series"]) else OTHER[mode]
                    if pd.isna(v) or v <= 0:
                        ax.text(lo * 1.1, y, "n/a", va="center", ha="left", fontsize=8, color=t["muted"])
                        continue
                    ax.barh(y, v - lo, left=lo, height=BAR_IN, color=color, linewidth=0, zorder=3)
                    ax.text(v * 1.08, y, fmt(v), va="center", ha="left", fontsize=8, color=t["ink2"], zorder=5)
            ax.set_xscale("log")
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p, f=fmt: f(x)))
            ax.tick_params(axis="x", colors=t["muted"], labelsize=8, length=0, which="both")
            ax.tick_params(axis="y", length=0, pad=6)
            ax.grid(axis="x", which="major", color=t["grid"], linewidth=0.7, zorder=0)
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color(t["axis"])
            ax.spines["left"].set_linewidth(0.8)
            ax.set_title(title, loc="left", fontsize=10, color=t["ink"], pad=8)
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylabels, color=t["ink"], fontsize=9)
            ax.set_ylim(len(benches) * (group_h + GROUP_GAP_IN) - GROUP_GAP_IN / 2, -GROUP_GAP_IN / 2)

        if n_m >= 2:
            handles = [Patch(facecolor=(t["series"][slot[m]] if slot[m] is not None and slot[m] < 8 else OTHER[mode]),
                             label=m) for m in models]
            leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.62 / height),
                             ncol=min(n_m, 4), frameon=False, fontsize=8.5, handlelength=1.0,
                             handleheight=0.9, columnspacing=1.6)
            for txt in leg.get_texts():
                txt.set_color(t["ink"])
        fig.text(0.012, 1 - 0.18 / height, "Tokens and time per question", fontsize=13, fontweight="bold",
                 color=t["ink"], va="top")
        fig.text(0.012, 1 - 0.43 / height,
                 "Model time = the tested model's own successful API calls (no tools, judge, retries or queueing) · "
                 "log scale · Terminal-Bench: model calls not timed by Harbor",
                 fontsize=8, color=t["ink2"], va="top")
        fig.subplots_adjust(left=0.17, right=0.98, top=1 - 1.25 / height, bottom=0.35 / height, wspace=0.2)
        path = out_dir / ("usage.png" if mode == "light" else "usage-dark.png")
        fig.savefig(path, facecolor=t["surface"])
        plt.close(fig)
        paths.append(path)
    return paths
