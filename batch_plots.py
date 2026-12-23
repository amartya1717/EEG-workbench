"""
Batch Plots
-----------
Matplotlib figures for the Automate panel. Every function returns a
matplotlib.figure.Figure built from plain dicts produced by batch_processor,
so the same figures are used on screen and embedded in exported reports.

Colour roles (validated categorical pair, colour-blind safe):
    SERIES_A  — condition A / run X
    SERIES_B  — condition B / run Y
Status colours are used only for quality grade, always with a text label.
"""

from typing import Any, Dict, List, Optional

import numpy as np
from matplotlib.figure import Figure

from config import config


SERIES_A = "#257de0"   # blue
SERIES_B = "#f47230"   # orange
SERIES_C = "#00b894"   # aqua
NEUTRAL  = "#8a8a8a"
TEXT     = "#191919"
TEXT_2   = "#666666"
GRID     = "#e6e6e6"

STATUS_GOOD     = "#2e7d32"
STATUS_WARNING  = "#e65100"
STATUS_CRITICAL = "#b71c1c"


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontsize=11, color=TEXT, loc="left", pad=10)
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _message(text: str) -> Figure:
    fig = Figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, color=TEXT_2, wrap=True)
    return fig


def _short(name: str, n: int = 28) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------

def plot_quality_scores(results: List[Dict[str, Any]]) -> Figure:
    rows = [r for r in results if r.get("quality_score") is not None]
    if not rows:
        return _message("No quality scores yet — run the batch first.")
    g = config.get_section("grades")
    names = [_short(r["name"]) for r in rows]
    scores = [r["quality_score"] for r in rows]

    def colour(s):
        if s >= g.get("good", 80):
            return STATUS_GOOD
        if s >= g.get("acceptable", 60):
            return STATUS_WARNING
        return STATUS_CRITICAL

    h = max(3.0, 0.32 * len(rows) + 1.4)
    fig = Figure(figsize=(8, h), dpi=100)
    ax = fig.add_subplot(111)
    y = np.arange(len(rows))
    bars = ax.barh(y, scores, height=0.62, color=[colour(s) for s in scores],
                   edgecolor="white", linewidth=2)
    for bar, r in zip(bars, rows):
        if not r.get("include", True):
            bar.set_alpha(0.3)
    for yi, s, r in zip(y, scores, rows):
        label = f"{s}  {r.get('grade', '')}" + ("" if r.get("include", True) else "  (excluded)")
        ax.text(s + 1, yi, label, va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    for thr, lbl in ((g.get("good", 80), "Good"), (g.get("acceptable", 60), "Acceptable")):
        ax.axvline(thr, color=NEUTRAL, linewidth=1, linestyle="--")
        ax.text(thr, -0.9, lbl, fontsize=7, color=TEXT_2, ha="center")
    _style(ax, "Quality score per recording", "Score (0–100)", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_bad_channel_frequency(group: Dict[str, Any]) -> Figure:
    freq = group.get("quality", {}).get("bad_channel_frequency", {})
    if not freq:
        return _message("No bad channels were flagged in any included recording.")
    items = list(freq.items())[:25]
    fig = Figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(111)
    x = np.arange(len(items))
    ax.bar(x, [v for _, v in items], width=0.7, color=SERIES_A, edgecolor="white", linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _ in items], rotation=45, ha="right")
    n = group.get("n_included", 0)
    _style(ax, f"How often each channel was flagged bad (of {n} recordings)", "", "Recordings")
    ax.grid(axis="x", visible=False)
    ax.yaxis.get_major_locator().set_params(integer=True)
    fig.tight_layout()
    return fig


def plot_trial_retention(results: List[Dict[str, Any]], reject_uv: float) -> Figure:
    rows = [r for r in results if r.get("epochs")]
    if not rows:
        return _message("No epoch data — enable epochs and make sure the files contain events.")
    h = max(3.0, 0.32 * len(rows) + 1.4)
    fig = Figure(figsize=(8, h), dpi=100)
    ax = fig.add_subplot(111)
    y = np.arange(len(rows))
    vals = [r["epochs"]["pct_kept"] for r in rows]
    ax.barh(y, vals, height=0.62, color=SERIES_A, edgecolor="white", linewidth=2)
    for yi, r in zip(y, rows):
        e = r["epochs"]
        ax.text(e["pct_kept"] + 1, yi, f"{e['n_kept']}/{e['n_total']}", va="center", fontsize=8, color=TEXT)
    ax.axvline(75, color=NEUTRAL, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([_short(r["name"]) for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    _style(ax, f"Trials kept after ±{reject_uv} µV rejection", "% of trials kept", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# ERPs
# ---------------------------------------------------------------------------

def _shade_window(ax, window):
    if window:
        ax.axvspan(window[0], window[1], color="#f2f2f2", zorder=0)


def plot_grand_erp(group: Dict[str, Any]) -> Figure:
    a, b = group.get("cond_a"), group.get("cond_b")
    grand = group.get("grand_erp", {})
    if not grand or (a not in grand and b not in grand):
        return _message("No ERP data — check that epochs were created for the chosen conditions.")
    diff = group.get("difference")
    window = group.get("window")

    fig = Figure(figsize=(9, 6 if diff else 4), dpi=100)
    axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]}) if diff else [fig.add_subplot(111)]
    ax = axes[0]
    _shade_window(ax, window)
    for cond, colour in ((a, SERIES_A), (b, SERIES_B)):
        if cond not in grand:
            continue
        e = grand[cond]
        t = np.asarray(e["times"]) * 1000
        m, s = np.asarray(e["mean"]), np.asarray(e["sem"])
        ax.fill_between(t, m - s, m + s, color=colour, alpha=0.18, linewidth=0)
        ax.plot(t, m, color=colour, linewidth=2, label=f"{cond} (n={e['n_subjects']})")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.axhline(0, color=TEXT_2, linewidth=0.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _style(ax, "Grand-average ERP (± SEM across recordings)", "", "Amplitude (µV)")

    if diff:
        ax2 = axes[1]
        _shade_window(ax2, window)
        t = np.asarray(diff["times"]) * 1000
        m, s = np.asarray(diff["mean"]), np.asarray(diff["sem"])
        ax2.fill_between(t, m - s, m + s, color=NEUTRAL, alpha=0.25, linewidth=0)
        ax2.plot(t, m, color=TEXT, linewidth=2)
        ax2.axvline(0, color=TEXT_2, linewidth=0.8)
        ax2.axhline(0, color=TEXT_2, linewidth=0.5)
        _style(ax2, f"Difference wave: {a} − {b}", "Time (ms)", "Δ Amplitude (µV)")
    else:
        ax.set_xlabel("Time (ms)", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    return fig


def plot_subject_erps(results: List[Dict[str, Any]], group: Dict[str, Any], cond: str) -> Figure:
    rows = [r for r in results if cond in r.get("erp", {})]
    if not rows:
        return _message(f"No recordings contain condition '{cond}'.")
    fig = Figure(figsize=(9, 4.5), dpi=100)
    ax = fig.add_subplot(111)
    _shade_window(ax, group.get("window"))
    for r in rows:
        e = r["erp"][cond]
        ax.plot(np.asarray(e["times"]) * 1000, e["mean_uv"], color=NEUTRAL, linewidth=1, alpha=0.6)
    g = group.get("grand_erp", {}).get(cond)
    if g:
        ax.plot(np.asarray(g["times"]) * 1000, g["mean"], color=SERIES_A, linewidth=2.4,
                label=f"Grand average (n={g['n_subjects']})")
        ax.plot([], [], color=NEUTRAL, linewidth=1, label="Individual recordings")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.axhline(0, color=TEXT_2, linewidth=0.5)
    _style(ax, f"Per-recording ERPs — {cond}", "Time (ms)", "Amplitude (µV)")
    fig.tight_layout()
    return fig


def plot_window_amplitudes(group: Dict[str, Any]) -> Figure:
    ws = group.get("window_stats", {})
    a_vals, b_vals = ws.get("a_values", []), ws.get("b_values", [])
    if not a_vals:
        return _message("No paired window amplitudes — both conditions must exist in each recording.")
    a, b = group["cond_a"], group["cond_b"]
    fig = Figure(figsize=(6, 4.5), dpi=100)
    ax = fig.add_subplot(111)
    for va, vb in zip(a_vals, b_vals):
        ax.plot([0, 1], [va, vb], color=NEUTRAL, linewidth=1, alpha=0.6, zorder=1)
    ax.scatter(np.zeros(len(a_vals)), a_vals, s=48, color=SERIES_A, edgecolor="white", linewidth=2, zorder=2)
    ax.scatter(np.ones(len(b_vals)), b_vals, s=48, color=SERIES_B, edgecolor="white", linewidth=2, zorder=2)
    for x, vals, colour in ((0, a_vals, SERIES_A), (1, b_vals, SERIES_B)):
        m = float(np.mean(vals))
        ax.plot([x - 0.18, x + 0.18], [m, m], color=colour, linewidth=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([a, b])
    ax.set_xlim(-0.5, 1.5)
    lo, hi = group["window"]
    title = f"Mean amplitude {lo:g}–{hi:g} ms (one line per recording)"
    _style(ax, title, "", "Amplitude (µV)")
    ax.grid(axis="x", visible=False)
    if ws.get("t") is not None:
        from batch_processor import format_p
        ax.text(0.5, 1.0, f"t({ws['df']}) = {ws['t']:.2f}, p {format_p(ws['p'])}, dz = {ws['dz']:.2f}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    return fig


def plot_band_power_group(group: Dict[str, Any]) -> Figure:
    bp = group.get("band_power", {})
    a, b = group.get("cond_a"), group.get("cond_b")
    conds = [c for c in (a, b) if c in bp]
    if not conds:
        return _message("No band-power data for the selected conditions.")
    bands = list(bp[conds[0]].keys())
    x = np.arange(len(bands))
    width = 0.38 if len(conds) == 2 else 0.6
    fig = Figure(figsize=(9, 4.2), dpi=100)
    ax = fig.add_subplot(111)
    for i, (cond, colour) in enumerate(zip(conds, (SERIES_A, SERIES_B))):
        off = (i - (len(conds) - 1) / 2) * width
        means = [bp[cond][bd]["mean"] for bd in bands]
        sems = [bp[cond][bd]["sem"] for bd in bands]
        ax.bar(x + off, means, width=width * 0.92, color=colour, edgecolor="white", linewidth=2,
               yerr=sems, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 3},
               label=f"{cond} (n={bp[cond][bands[0]]['n']})")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(bands, rotation=12)
    ax.legend(fontsize=8, frameon=False)
    _style(ax, "Band power per condition (mean ± SEM across recordings)", "", "Power (µV²/Hz, log)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Run comparison
# ---------------------------------------------------------------------------

def plot_compare_difference_waves(cmp: Dict[str, Any]) -> Figure:
    gx, gy = cmp["group_x"], cmp["group_y"]
    dx, dy = gx.get("difference"), gy.get("difference")
    if not dx and not dy:
        return _message("Neither run has a difference wave (need two conditions with epochs).")
    fig = Figure(figsize=(9, 4.5), dpi=100)
    ax = fig.add_subplot(111)
    _shade_window(ax, gy.get("window"))
    for d, g, label, colour in ((dx, gx, cmp["run_x"], SERIES_A), (dy, gy, cmp["run_y"], SERIES_B)):
        if not d:
            continue
        t = np.asarray(d["times"]) * 1000
        m, s = np.asarray(d["mean"]), np.asarray(d["sem"])
        ax.fill_between(t, m - s, m + s, color=colour, alpha=0.15, linewidth=0)
        ax.plot(t, m, color=colour, linewidth=2, label=f"{label}: {g['cond_a']} − {g['cond_b']}")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.axhline(0, color=TEXT_2, linewidth=0.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _style(ax, "Difference wave by run (± SEM)", "Time (ms)", "Δ Amplitude (µV)")
    fig.tight_layout()
    return fig


def plot_compare_grand_erp(cmp: Dict[str, Any], which: str = "a") -> Figure:
    gx, gy = cmp["group_x"], cmp["group_y"]
    key = "cond_a" if which == "a" else "cond_b"
    fig = Figure(figsize=(9, 4.5), dpi=100)
    ax = fig.add_subplot(111)
    drawn = False
    for g, label, colour in ((gx, cmp["run_x"], SERIES_A), (gy, cmp["run_y"], SERIES_B)):
        cond = g.get(key)
        e = g.get("grand_erp", {}).get(cond)
        if not e:
            continue
        drawn = True
        t = np.asarray(e["times"]) * 1000
        m, s = np.asarray(e["mean"]), np.asarray(e["sem"])
        ax.fill_between(t, m - s, m + s, color=colour, alpha=0.15, linewidth=0)
        ax.plot(t, m, color=colour, linewidth=2, label=f"{label}: {cond}")
    if not drawn:
        return _message("No grand-average ERP in either run.")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.axhline(0, color=TEXT_2, linewidth=0.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _style(ax, f"Grand-average ERP by run — condition {'A' if which == 'a' else 'B'}",
           "Time (ms)", "Amplitude (µV)")
    fig.tight_layout()
    return fig


def _paired_run_plot(cmp, kx, ky, title, ylabel) -> Figure:
    rows = [r for r in cmp["rows"] if r[kx] is not None and r[ky] is not None]
    if not rows:
        return _message("No recordings have this value in both runs.")
    fig = Figure(figsize=(6, 4.5), dpi=100)
    ax = fig.add_subplot(111)
    for r in rows:
        ax.plot([0, 1], [r[kx], r[ky]], color=NEUTRAL, linewidth=1, alpha=0.6, zorder=1)
    ax.scatter(np.zeros(len(rows)), [r[kx] for r in rows], s=48, color=SERIES_A,
               edgecolor="white", linewidth=2, zorder=2)
    ax.scatter(np.ones(len(rows)), [r[ky] for r in rows], s=48, color=SERIES_B,
               edgecolor="white", linewidth=2, zorder=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([cmp["run_x"], cmp["run_y"]])
    ax.set_xlim(-0.5, 1.5)
    _style(ax, title, "", ylabel)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_compare_scores(cmp: Dict[str, Any]) -> Figure:
    return _paired_run_plot(cmp, "score_x", "score_y",
                            "Quality score per recording, by run", "Score (0–100)")


def plot_compare_effects(cmp: Dict[str, Any]) -> Figure:
    return _paired_run_plot(cmp, "effect_x", "effect_y",
                            "Window effect (A − B) per recording, by run", "Δ Amplitude (µV)")


# ---------------------------------------------------------------------------
# Registries used by the panel and the report
# ---------------------------------------------------------------------------

RESULT_PLOTS = [
    "Grand-average ERP + difference wave",
    "Window amplitude per recording (A vs B)",
    "Per-recording ERPs — condition A",
    "Per-recording ERPs — condition B",
    "Band power by condition",
    "Quality score per recording",
    "Trial retention per recording",
    "Bad-channel frequency",
]

COMPARE_PLOTS = [
    "Difference wave by run",
    "Grand-average ERP by run — condition A",
    "Grand-average ERP by run — condition B",
    "Quality score by run",
    "Window effect by run",
]


def make_result_plot(name: str, results: List[Dict[str, Any]], group: Dict[str, Any],
                     settings: Dict[str, Any]) -> Figure:
    usable = [r for r in results if r["status"] != "error" and r.get("include", True)]
    if name == RESULT_PLOTS[0]:
        return plot_grand_erp(group)
    if name == RESULT_PLOTS[1]:
        return plot_window_amplitudes(group)
    if name == RESULT_PLOTS[2]:
        return plot_subject_erps(usable, group, group.get("cond_a", ""))
    if name == RESULT_PLOTS[3]:
        return plot_subject_erps(usable, group, group.get("cond_b", ""))
    if name == RESULT_PLOTS[4]:
        return plot_band_power_group(group)
    if name == RESULT_PLOTS[5]:
        return plot_quality_scores([r for r in results if r["status"] != "error"])
    if name == RESULT_PLOTS[6]:
        return plot_trial_retention(usable, settings["epochs"]["reject_uv"])
    if name == RESULT_PLOTS[7]:
        return plot_bad_channel_frequency(group)
    return _message("Unknown plot.")


def make_compare_plot(name: str, cmp: Dict[str, Any]) -> Figure:
    if name == COMPARE_PLOTS[0]:
        return plot_compare_difference_waves(cmp)
    if name == COMPARE_PLOTS[1]:
        return plot_compare_grand_erp(cmp, "a")
    if name == COMPARE_PLOTS[2]:
        return plot_compare_grand_erp(cmp, "b")
    if name == COMPARE_PLOTS[3]:
        return plot_compare_scores(cmp)
    if name == COMPARE_PLOTS[4]:
        return plot_compare_effects(cmp)
    return _message("Unknown plot.")
