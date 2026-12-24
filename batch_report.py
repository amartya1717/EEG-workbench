"""
Batch Report
------------
Builds a self-contained HTML report (figures embedded as PNG) and CSV / JSON
exports for a BatchRun. No GUI code here.

    html, images = build_html(run, group, options, compare=None, image_mode="base64")
        image_mode="base64" -> <img src="data:..."> (for the exported file)
        image_mode="names"  -> <img src="fig_N.png"> + images dict {name: png bytes}
                               (the panel registers these for its preview)
    export_csv(run, path)
"""

import base64
import csv
import html as _html
import io
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import batch_plots as bp
from batch_processor import BatchRun, BANDS, format_p, group_methods_text


DEFAULT_OPTIONS = {
    "title": "EEG Batch Analysis Report",
    "author": "",
    "summary": True,
    "settings": True,
    "group_stats": True,
    "figures": True,
    "file_table": True,
    "file_details": True,
    "methods": True,
    "limits": True,
}

REPORT_FIGURES = [
    bp.RESULT_PLOTS[0],   # grand ERP
    bp.RESULT_PLOTS[1],   # window amplitude
    bp.RESULT_PLOTS[4],   # band power
    bp.RESULT_PLOTS[5],   # quality
    bp.RESULT_PLOTS[6],   # retention
    bp.RESULT_PLOTS[7],   # bad channels
]

CSS = """
body { font-family: Arial, Helvetica, sans-serif; color: #191919; max-width: 1050px;
       margin: 24px auto; padding: 0 20px; line-height: 1.45; font-size: 14px; }
h1 { font-size: 24px; margin-bottom: 2px; }
h2 { font-size: 18px; border-bottom: 1px solid #ddd; padding-bottom: 4px; margin-top: 30px; }
h3 { font-size: 15px; margin-bottom: 4px; }
.meta { color: #666; font-size: 12px; }
table { border-collapse: collapse; width: 100%; font-size: 12px; margin: 8px 0; }
th, td { border: 1px solid #ddd; padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: #f4f4f4; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
table.tiles { border: none; width: auto; }
td.tile { border: 1px solid #ddd; padding: 8px 14px; min-width: 120px; }
.tile .v { font-size: 22px; font-weight: bold; }
.tile .l { font-size: 11px; color: #666; }
.good { color: #2e7d32; font-weight: bold; } .warn { color: #e65100; font-weight: bold; }
.bad { color: #b71c1c; font-weight: bold; }
.methods { background: #e8eaf6; padding: 10px 12px; border-radius: 4px; font-size: 13px; }
.note { background: #fff8e1; border: 1px solid #ffe082; padding: 8px 12px; border-radius: 4px; font-size: 12px; }
img { max-width: 100%; margin: 6px 0 14px; }
@media print { h2 { page-break-after: avoid; } img, table { page-break-inside: avoid; } }
"""


def _e(x: Any) -> str:
    return _html.escape("" if x is None else str(x))


def _num(x: Optional[float], fmt: str = "{:.2f}") -> str:
    return "—" if x is None else fmt.format(x)


def _fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


def _status_class(r: Dict[str, Any]) -> str:
    return {"ok": "good", "warning": "warn", "error": "bad"}.get(r.get("status"), "")


def build_html(run: BatchRun, group: Dict[str, Any], options: Optional[Dict[str, Any]] = None,
               compare: Optional[Dict[str, Any]] = None,
               image_mode: str = "base64") -> Tuple[str, Dict[str, bytes]]:
    o = dict(DEFAULT_OPTIONS)
    o.update(options or {})
    images: Dict[str, bytes] = {}
    results = run.ordered_results()

    def img(fig, alt: str) -> str:
        png = _fig_png(fig)
        if image_mode == "base64":
            src = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        else:
            src = f"fig_{len(images)}.png"
            images[src] = png
            return f'<img src="{src}" alt="{_e(alt)}" width="760">'   # Qt preview ignores CSS max-width
        return f'<img src="{src}" alt="{_e(alt)}">'

    h: List[str] = []
    h.append(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_e(o['title'])}</title>"
             f"<style>{CSS}</style></head><body>")
    if o["title"]:
        h.append(f"<h1>{_e(o['title'])}</h1>")
    meta = [f"Run: <b>{_e(run.name)}</b>", f"executed {_e(run.created)}",
            f"report generated {datetime.now().strftime('%Y-%m-%d %H:%M')}"]
    if o.get("author"):
        meta.insert(0, f"Author: {_e(o['author'])}")
    if run.parent_name:
        meta.append(f"tweaked from <b>{_e(run.parent_name)}</b>")
    h.append(f"<p class='meta'>{' · '.join(meta)}</p>")

    q = group.get("quality", {})
    ws = group.get("window_stats", {})

    # --- Summary -------------------------------------------------------
    if o["summary"]:
        h.append("<h2>Summary</h2><table class='tiles'><tr>")
        tiles = [
            (f"{group['n_included']}/{group['n_files']}", "recordings included"),
            (str(group["n_failed"]), "failed"),
            (_num(q.get("mean"), "{:.0f}"), "mean quality score"),
            (_num(q.get("mean_bad_channels"), "{:.1f}"), "bad channels / recording"),
            (_num(q.get("mean_ica_excluded"), "{:.1f}"), "ICA components removed / recording"),
            (_num(q.get("mean_pct_kept"), "{:.0f}%"), "mean trial retention"),
        ]
        for v, l in tiles:
            h.append(f"<td class='tile'><span class='v'>{_e(v)}</span><br><span class='l'>{_e(l)}</span></td>")
        h.append("</tr></table>")
        if group.get("cond_a") and group.get("cond_b") and ws.get("n"):
            lo, hi = group["window"]
            sentence = (f"Across {ws['n']} recording(s), mean amplitude in the {lo:g}–{hi:g} ms window was "
                        f"{ws['mean_a']:.2f} µV for <b>{_e(group['cond_a'])}</b> and {ws['mean_b']:.2f} µV for "
                        f"<b>{_e(group['cond_b'])}</b> (difference {ws['mean_diff']:+.2f} µV")
            if ws.get("t") is not None:
                sentence += f"; t({ws['df']}) = {ws['t']:.2f}, p {_e(format_p(ws['p']))}, d<sub>z</sub> = {ws['dz']:.2f}"
            sentence += ")."
            h.append(f"<p>{sentence}</p>")
        if group.get("not_in_stats"):
            h.append(f"<p class='warn'>Not in the paired statistics (no value for both conditions): "
                     f"{_e(', '.join(group['not_in_stats']))}</p>")
        if q.get("review"):
            h.append(f"<p class='warn'>Review recommended (score below 'Acceptable'): "
                     f"{_e(', '.join(q['review']))}</p>")

    # --- Settings ------------------------------------------------------
    if o["settings"]:
        h.append("<h2>Pipeline settings</h2><table><tr><th>Section</th><th>Parameter</th><th>Value</th></tr>")
        for sec, vals in run.settings.items():
            if sec == "output":
                continue
            for k, v in vals.items():
                h.append(f"<tr><td>{_e(sec)}</td><td>{_e(k)}</td><td>{_e(v)}</td></tr>")
        h.append("</table>")

    # --- Group statistics ----------------------------------------------
    if o["group_stats"] and group.get("cond_a"):
        h.append("<h2>Group statistics</h2>")
        lo, hi = group["window"]
        h.append(f"<p>Condition A: <b>{_e(group['cond_a'])}</b> · Condition B: <b>{_e(group['cond_b'])}</b> · "
                 f"window {lo:g}–{hi:g} ms · ROI: {_e(run.settings['analysis'].get('roi_channels') or 'all EEG')}</p>")
        h.append("<h3>Window mean amplitude (paired across recordings)</h3>")
        h.append("<table><tr><th>n</th><th>Mean A (µV)</th><th>Mean B (µV)</th><th>Mean A−B</th>"
                 "<th>SD diff</th><th>t</th><th>df</th><th>p</th><th>d<sub>z</sub></th></tr>")
        h.append("<tr>" + "".join(f"<td class='num'>{v}</td>" for v in (
            ws.get("n", 0), _num(ws.get("mean_a")), _num(ws.get("mean_b")), _num(ws.get("mean_diff")),
            _num(ws.get("sd_diff")), _num(ws.get("t")), ws.get("df") if ws.get("df") is not None else "—",
            _e(format_p(ws.get("p"))), _num(ws.get("dz")))) + "</tr></table>")
        bs = group.get("band_stats", {})
        if bs:
            h.append("<h3>Band power (paired across recordings)</h3><table><tr><th>Band</th>"
                     "<th>Mean A</th><th>Mean B</th><th>A vs B</th><th>t</th><th>p</th></tr>")
            for band, st in bs.items():
                pct = (st["mean_diff"] / st["mean_b"] * 100) if st.get("mean_b") else None
                h.append(f"<tr><td>{_e(band)}</td><td class='num'>{_num(st.get('mean_a'), '{:.3g}')}</td>"
                         f"<td class='num'>{_num(st.get('mean_b'), '{:.3g}')}</td>"
                         f"<td class='num'>{_num(pct, '{:+.0f}%')}</td><td class='num'>{_num(st.get('t'))}</td>"
                         f"<td class='num'>{_e(format_p(st.get('p')))}</td></tr>")
            h.append("</table>")

    # --- Figures -------------------------------------------------------
    if o["figures"]:
        h.append("<h2>Figures</h2>")
        for name in REPORT_FIGURES:
            fig = bp.make_result_plot(name, results, group, run.settings)
            h.append(f"<h3>{_e(name)}</h3>{img(fig, name)}")

    # --- Comparison ----------------------------------------------------
    if compare:
        h.append(f"<h2>Run comparison: {_e(compare['run_x'])} vs {_e(compare['run_y'])}</h2>")
        if compare["settings_diff"]:
            h.append("<p>Changed settings:</p><ul>" +
                     "".join(f"<li><code>{_e(d)}</code></li>" for d in compare["settings_diff"]) + "</ul>")
        else:
            h.append("<p>Settings are identical.</p>")
        gx, gy = compare["group_x"], compare["group_y"]
        h.append("<table><tr><th></th><th>" + _e(compare["run_x"]) + "</th><th>" + _e(compare["run_y"]) + "</th></tr>")
        for label, fx in (
            ("Recordings included", lambda g: g["n_included"]),
            ("Mean quality score", lambda g: _num(g["quality"].get("mean"), "{:.1f}")),
            ("Bad channels / recording", lambda g: _num(g["quality"].get("mean_bad_channels"), "{:.1f}")),
            ("ICA removed / recording", lambda g: _num(g["quality"].get("mean_ica_excluded"), "{:.1f}")),
            ("Mean trial retention", lambda g: _num(g["quality"].get("mean_pct_kept"), "{:.1f}%")),
            ("Window effect A−B (µV)", lambda g: _num(g["window_stats"].get("mean_diff"))),
            ("Paired t-test", lambda g: f"t = {_num(g['window_stats'].get('t'))}, p {format_p(g['window_stats'].get('p'))}"),
        ):
            h.append(f"<tr><td>{label}</td><td class='num'>{_e(fx(gx))}</td><td class='num'>{_e(fx(gy))}</td></tr>")
        h.append("</table>")
        for name in (bp.COMPARE_PLOTS[0], bp.COMPARE_PLOTS[3]):
            h.append(f"<h3>{_e(name)}</h3>{img(bp.make_compare_plot(name, compare), name)}")

    # --- Per-file table ------------------------------------------------
    a, b = group.get("cond_a"), group.get("cond_b")
    if o["file_table"]:
        h.append("<h2>Per-recording results</h2><table><tr><th>File</th><th>Status</th><th>Incl.</th>"
                 "<th>Ch</th><th>Dur (s)</th><th>Bad ch</th><th>ICA removed</th><th>Score</th><th>Grade</th>"
                 f"<th>Trials kept</th><th>{_e(a)} (µV)</th><th>{_e(b)} (µV)</th><th>A−B</th></tr>")
        for r in results:
            ep = r.get("epochs") or {}
            wa, wb = r.get("window", {}).get(a), r.get("window", {}).get(b)
            d = (wa - wb) if (wa is not None and wb is not None) else None
            kept_txt = f"{ep.get('n_kept')}/{ep.get('n_total')}" if ep else "—"
            h.append(
                f"<tr><td>{_e(r['name'])}</td><td class='{_status_class(r)}'>{_e(r['status'])}</td>"
                f"<td>{'yes' if r.get('include', True) else 'no'}</td>"
                f"<td class='num'>{_e(r.get('n_channels') or '—')}</td>"
                f"<td class='num'>{_num(r.get('duration_sec'), '{:.0f}')}</td>"
                f"<td class='num'>{len(r.get('bad_channels', []))}</td>"
                f"<td>{_e(', '.join(map(str, r.get('ica_excluded', []))) or '—')}</td>"
                f"<td class='num'>{_e(r.get('quality_score') if r.get('quality_score') is not None else '—')}</td>"
                f"<td>{_e(r.get('grade') or '—')}</td>"
                f"<td class='num'>{_e(kept_txt)}</td>"
                f"<td class='num'>{_num(wa)}</td><td class='num'>{_num(wb)}</td><td class='num'>{_num(d)}</td></tr>")
        h.append("</table>")

    # --- Per-file details ----------------------------------------------
    if o["file_details"]:
        h.append("<h2>Per-recording notes</h2>")
        for r in results:
            items = []
            if r.get("error"):
                items.append(f"<span class='bad'>Error:</span> {_e(r['error'])}")
            if r.get("bad_channels"):
                items.append(f"Bad channels: {_e(', '.join(r['bad_channels']))}"
                             + (" (interpolated)" if r.get("interpolated") else ""))
            det = r.get("ica_detection") or {}
            if det.get("eog_error"):
                items.append(f"EOG detection: {_e(det['eog_error'])}")
            for w in r.get("warnings", []):
                items.append(f"<span class='warn'>Warning:</span> {_e(w)}")
            for n in r.get("notes", []):
                items.append(_e(n))
            if r.get("epoch_note"):
                items.append(f"Epochs: {_e(r['epoch_note'])}")
            if r.get("roi_used"):
                items.append(f"ROI: {_e(r['roi_used'])}")
            interp = r.get("interpretation") or {}
            for f in (interp.get("quality", {}) or {}).get("findings", []):
                if f.get("severity") in ("medium", "high"):
                    items.append(f"{_e(f['title'])}")
            if items:
                h.append(f"<h3>{_e(r['name'])}</h3><ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")

    # --- Methods -------------------------------------------------------
    if o["methods"]:
        h.append("<h2>Methods paragraph</h2>")
        h.append(f"<div class='methods'>{_e(group_methods_text(run, group))}</div>")

    if o["limits"]:
        h.append("<h2>Interpretation limits</h2><div class='note'><ul>"
                 "<li>Statistics are a single paired t-test on window mean amplitude; no correction for "
                 "multiple comparisons (e.g. across bands or windows) is applied.</li>"
                 "<li>Each recording counts as one observation. If several files come from the same "
                 "participant, the observations are not independent.</li>"
                 "<li>Automatic ICA exclusion uses correlation with EOG or frontal proxy channels and "
                 "can miss or over-remove components; inspect a sample of recordings manually.</li>"
                 "<li>ERP component labels come from fixed latency windows, not from fitted models.</li>"
                 "</ul></div>")

    h.append("</body></html>")
    return "\n".join(h), images


def export_csv(run: BatchRun, group: Dict[str, Any], path: str) -> None:
    a, b = group.get("cond_a"), group.get("cond_b")
    bands = list(BANDS)
    header = ["file", "path", "status", "included", "error", "n_channels", "sfreq", "duration_sec",
              "n_bad_channels", "bad_channels", "interpolated", "ica_components", "ica_excluded",
              "quality_score", "grade", "mean_rms_uv", "max_ptp_uv",
              "trials_total", "trials_kept", "pct_kept",
              f"window_{a}_uv", f"window_{b}_uv", "window_diff_uv"]
    header += [f"bp_{a}_{bd}" for bd in bands] + [f"bp_{b}_{bd}" for bd in bands]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in run.ordered_results():
            m = r.get("metrics", {})
            ep = r.get("epochs") or {}
            wa, wb = r.get("window", {}).get(a), r.get("window", {}).get(b)
            bpa = r.get("band_power", {}).get(a, {})
            bpb = r.get("band_power", {}).get(b, {})
            row = [r["name"], r["path"], r["status"], r.get("include", True), r.get("error", ""),
                   r.get("n_channels"), r.get("sfreq"), r.get("duration_sec"),
                   len(r.get("bad_channels", [])), ";".join(r.get("bad_channels", [])), r.get("interpolated"),
                   r.get("ica_n_components"), ";".join(map(str, r.get("ica_excluded", []))),
                   r.get("quality_score"), r.get("grade"),
                   m.get("mean_rms", 0) * 1e6 if m else None, m.get("max_peak_to_peak", 0) * 1e6 if m else None,
                   ep.get("n_total"), ep.get("n_kept"), ep.get("pct_kept"),
                   wa, wb, (wa - wb) if (wa is not None and wb is not None) else None]
            row += [bpa.get(bd) for bd in bands] + [bpb.get(bd) for bd in bands]
            w.writerow(row)
