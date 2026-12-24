"""
Batch Processor
---------------
Pure processing logic for the Automate panel. No GUI code here.

Runs the same preprocessing + epoch analysis over many recordings, keeps
per-file results, aggregates them into group-level statistics, and compares
two runs (e.g. before / after a parameter tweak).

Reuses the single-file building blocks unchanged:
    EEGPreprocessor  (preprocessing.py)
    EEGInterpreter   (interpreter.py)
    EpochAnalyzer    (epoch_analyzer.py)

Key objects
    default_settings()        -> nested dict of every batch parameter
    BatchRun                  -> one execution: settings + per-file results
    process_file(path, s)     -> (result dict, cleaned raw)  — full pipeline
    analyse_epochs(raw, s)    -> epoch / ERP / band-power part only (fast re-run)
    compute_group(run)        -> group statistics over included files
    compare_runs(run_x, run_y)-> per-file and group deltas between two runs
    needs_full_rerun(a, b)    -> True if preprocessing/ICA settings differ
"""

import copy
import json
import os
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import mne

from preprocessing import EEGPreprocessor, match_channels
from history_manager import HistoryManager
from interpreter import EEGInterpreter
from epoch_analyzer import EpochAnalyzer
from config import config


SUPPORTED_EXTENSIONS = (".set", ".edf", ".bdf", ".fif", ".fif.gz", ".vhdr")

BANDS = {
    "Delta (1-4 Hz)":   (1, 4),
    "Theta (4-8 Hz)":   (4, 8),
    "Alpha (8-12 Hz)":  (8, 12),
    "Beta (12-30 Hz)":  (12, 30),
    "Gamma (30-45 Hz)": (30, 45),
}

# Sections whose change invalidates the cleaned data (needs full re-run).
PREPROCESSING_SECTIONS = ("preprocessing", "ica")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def default_settings() -> Dict[str, Any]:
    """All batch parameters, seeded from the single-file config defaults."""
    p = config.get_section("pipeline")
    ui = config.get_section("ui")
    return {
        "preprocessing": {
            "run_bandpass":          True,
            "l_freq":                float(p.get("l_freq", 1.0)),
            "h_freq":                float(p.get("h_freq", 40.0)),
            "run_notch":             True,
            "notch_freq":            float(p.get("notch_freq", 50.0)),
            "run_reference":         True,
            "variance_z_threshold":  float(p.get("variance_z_threshold", 3.0)),
            "flat_std_threshold":    float(p.get("flat_std_threshold", 1e-7)),
            "interpolate_bads":      bool(p.get("interpolate_bads", True)),
            "apply_montage_if_missing": True,
        },
        "ica": {
            "fit":               bool(p.get("fit_ica", True)),
            "n_components":      int(p.get("n_ica_components", 20)),
            "exclusion_mode":    "auto",       # auto | fixed | none
            "eog_proxy":         "Fp1,Fp2",
            "fixed_components":  "",
            "max_auto_exclude":  3,
            "detect_muscle":     False,
            "fit_decim":         3,            # fit ICA on every 3rd sample (speed)
        },
        "epochs": {
            "enabled":        True,
            "event_labels":   "",              # blank = all events
            "tmin":           -0.2,
            "tmax":           0.8,
            "baseline_start": -0.2,
            "baseline_end":   0.0,
            "reject_uv":      100.0,
        },
        "analysis": {
            "condition_a":   "",               # blank = auto (first common)
            "condition_b":   "",
            "window_lo_ms":  250.0,
            "window_hi_ms":  500.0,
            "roi_channels":  "Pz",             # electrodes averaged for the ERP
            "audience":      ui.get("default_audience", "researcher"),
        },
        "output": {
            "keep_in_memory": True,
            "save_cleaned":   False,
            "output_folder":  "",
            "parallel_files": 1,               # recordings processed at once
        },
    }


def merge_settings(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay a (possibly partial / older) settings dict on top of defaults."""
    out = copy.deepcopy(base)
    for sec, vals in (override or {}).items():
        if isinstance(vals, dict) and sec in out:
            out[sec].update(vals)
        else:
            out[sec] = vals
    return out


def settings_diff(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    """Human-readable list of 'section.key: old → new' for differing values."""
    lines = []
    for sec in sorted(set(a) | set(b)):
        sa, sb = a.get(sec, {}), b.get(sec, {})
        if not isinstance(sa, dict) or not isinstance(sb, dict):
            if sa != sb:
                lines.append(f"{sec}: {sa} → {sb}")
            continue
        for key in sorted(set(sa) | set(sb)):
            if sa.get(key) != sb.get(key):
                lines.append(f"{sec}.{key}: {sa.get(key)!r} → {sb.get(key)!r}")
    return lines


def needs_full_rerun(old: Dict[str, Any], new: Dict[str, Any]) -> bool:
    return any(old.get(s) != new.get(s) for s in PREPROCESSING_SECTIONS)


def _parse_list(text: str) -> List[str]:
    return [t.strip() for t in str(text or "").split(",") if t.strip()]


# ---------------------------------------------------------------------------
# Lightweight history — the batch run doesn't need per-step snapshots,
# and snapshotting every step of every file would exhaust memory.
# ---------------------------------------------------------------------------

class _LightHistory(HistoryManager):
    def set_original_raw(self, raw):
        pass

    def update_current_raw(self, raw):
        pass

    def add_snapshot(self, label, raw, step_type=None, details=None):
        pass


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def is_supported(path: str) -> bool:
    return path.lower().endswith(SUPPORTED_EXTENSIONS)


def load_raw(path: str) -> mne.io.BaseRaw:
    lower = path.lower()
    if lower.endswith(".set"):
        return mne.io.read_raw_eeglab(path, preload=True, verbose=False)
    if lower.endswith(".edf"):
        return mne.io.read_raw_edf(path, preload=True, verbose=False)
    if lower.endswith(".bdf"):
        return mne.io.read_raw_bdf(path, preload=True, verbose=False)
    if lower.endswith((".fif", ".fif.gz")):
        return mne.io.read_raw_fif(path, preload=True, verbose=False)
    if lower.endswith(".vhdr"):
        return mne.io.read_raw_brainvision(path, preload=True, verbose=False)
    raise ValueError(f"Unsupported file type: {os.path.basename(path)}")


def find_files(folder: str, recursive: bool = True) -> List[str]:
    found = []
    if recursive:
        for root, _dirs, files in os.walk(folder):
            for f in files:
                if is_supported(f):
                    found.append(os.path.join(root, f))
    else:
        for f in os.listdir(folder):
            full = os.path.join(folder, f)
            if os.path.isfile(full) and is_supported(f):
                found.append(full)
    return sorted(found)


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------

def _empty_result(path: str) -> Dict[str, Any]:
    return {
        "path": path,
        "name": os.path.basename(path),
        "status": "pending",        # ok | warning | error
        "error": "",
        "warnings": [],
        "notes": [],               # informational, do not change status
        "elapsed_sec": 0.0,
        "include": True,
        # preprocessing
        "n_channels": None, "sfreq": None, "duration_sec": None,
        "bad_channels": [], "interpolated": False,
        "ica_fitted": False, "ica_n_components": None,
        "ica_excluded": [], "ica_detection": {},
        "metrics": {}, "quality_score": None, "grade": "",
        "interpretation": None, "methods_text": "",
        "report": {},
        "cleaned_path": "",
        # epochs
        "events": {}, "epochs": None, "roi_used": "",
        "erp": {}, "band_power": {}, "window": {},
    }


def _save_cleaned(raw, settings: Dict[str, Any], res: Dict[str, Any]) -> None:
    out = settings["output"]
    if not (raw is not None and out.get("save_cleaned") and out.get("output_folder")):
        return
    try:
        os.makedirs(out["output_folder"], exist_ok=True)
        stem = res["name"]
        for ext in SUPPORTED_EXTENSIONS:
            if stem.lower().endswith(ext):
                stem = stem[: -len(ext)]
                break
        target = os.path.join(out["output_folder"], f"{stem}_cleaned_raw.fif")
        # a re-run may read the data from this very file, so don't overwrite it
        if os.path.abspath(target) != os.path.abspath(res.get("cleaned_path") or "") \
                or not os.path.exists(target):
            raw.save(target, overwrite=True, verbose=False)
        res["cleaned_path"] = target
    except Exception as e:
        res["warnings"].append(f"Could not save cleaned file: {e}")


def _status(res: Dict[str, Any]) -> str:
    # epoch_note means something is missing or incomplete in the analysis
    return "warning" if res["warnings"] or res.get("epoch_note") else "ok"


def process_file(path: str, settings: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[mne.io.BaseRaw]]:
    """
    Full pipeline for one file. Never raises — errors are captured in the
    result dict (status='error'). Returns (result, cleaned_raw or None).
    """
    t0 = time.time()
    res = _empty_result(path)
    s_pre = settings["preprocessing"]
    s_ica = settings["ica"]

    try:
        pre = EEGPreprocessor(path)
        pre.history = _LightHistory()

        try:
            raw = load_raw(path)
        except Exception as e:
            raise ValueError(f"Could not read file — is it a valid recording? ({type(e).__name__}: {e})")
        if s_pre.get("apply_montage_if_missing") and raw.get_montage() is None:
            try:
                raw.set_montage("standard_1020", on_missing="ignore",
                                match_case=False, verbose=False)
                pre.report["notes"].append("Applied standard 10-20 montage (none in file).")
            except Exception as e:
                res["warnings"].append(f"Could not apply montage: {e}")

        pre.raw = raw
        pre.cleaned_raw = raw            # no copy — the original isn't needed later
        pre.report["loaded"] = True
        pre.report["n_channels"] = len(raw.ch_names)
        pre.report["sfreq"] = float(raw.info["sfreq"])
        pre.report["duration_sec"] = float(raw.times[-1])
        pre.report["steps"].append(f"Loaded {os.path.splitext(path)[1]} file")

        if s_pre["run_bandpass"]:
            pre.apply_bandpass_filter(l_freq=s_pre["l_freq"], h_freq=s_pre["h_freq"])
        if s_pre["run_notch"]:
            pre.apply_notch_filter(freqs=s_pre["notch_freq"])
        # Detect and repair bad channels BEFORE average referencing
        bads = pre.detect_bad_channels(
            variance_z_threshold=s_pre["variance_z_threshold"],
            flat_std_threshold=s_pre["flat_std_threshold"],
        )

        if s_pre["interpolate_bads"] and bads:
            try:
                # reset_bads=True so interpolated channels are used downstream
                pre.cleaned_raw.interpolate_bads(reset_bads=True, verbose=False)
                pre.report["interpolation"] = {
                    "performed": True, "channels": bads, "n_interpolated": len(bads)}
                pre.report["steps"].append("Interpolated bad channels")
                res["interpolated"] = True
            except Exception as e:
                pre.report["interpolation"] = {
                    "performed": False, "channels": bads, "reason": str(e)}
                res["warnings"].append(f"Interpolation failed: {e}")

        if s_pre["run_reference"]:
            pre.set_average_reference()

        # --- ICA -----------------------------------------------------------
        if s_ica["fit"]:
            try:
                _run_ica(pre, s_ica, res)
            except Exception as e:
                res["warnings"].append(f"ICA failed: {e}")

        pre.compute_artifact_metrics()   # after ICA, so the score reflects final data

        interp = EEGInterpreter(pre.report, audience=settings["analysis"]["audience"]).interpret()
        cleaned = pre.cleaned_raw

        res.update({
            "n_channels":    pre.report["n_channels"],
            "sfreq":         pre.report["sfreq"],
            "duration_sec":  pre.report["duration_sec"],
            "bad_channels":  list(bads),
            "metrics":       dict(pre.report.get("artifact_metrics", {})),
            "quality_score": interp["quality"]["score"],
            "grade":         interp["quality"]["grade"],
            "interpretation": interp,
            "methods_text":  interp["methods_text"],
            "report":        _jsonable(pre.report),
        })

        # Free memory held by the preprocessor
        pre.history.pre_ica_raw = None
        pre.raw = None
        pre.ica = None

        _save_cleaned(cleaned, settings, res)

        res.update(analyse_epochs(cleaned, settings))
        res["status"] = _status(res)

    except Exception as e:
        res["status"] = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        cleaned = None

    res["elapsed_sec"] = round(time.time() - t0, 2)
    return res, cleaned


def _run_ica(pre: EEGPreprocessor, s_ica: Dict[str, Any], res: Dict[str, Any]) -> None:
    raw = pre.cleaned_raw
    n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude="bads"))
    # Average reference (and interpolation) reduce rank — keep n_components below it.
    rank_loss = 1 + (len(pre.report.get("bad_channels", [])) if res["interpolated"] else 0)
    n_comp = int(max(2, min(int(s_ica["n_components"]), n_eeg - rank_loss)))
    if n_comp < int(s_ica["n_components"]):
        res["notes"].append(
            f"ICA components reduced {s_ica['n_components']} → {n_comp} to match data rank.")

    # Same as EEGPreprocessor.fit_ica, plus `decim`: fit on every Nth sample
    # (≈3× faster, same components), then apply to the full-rate data.
    decim = max(1, int(s_ica.get("fit_decim", 1)))
    if raw.info["sfreq"] / decim < 2.5 * float(raw.info.get("lowpass") or 40.0):
        decim = 1   # never decimate below ~2.5× the low-pass edge
    ica = mne.preprocessing.ICA(n_components=n_comp, random_state=97,
                                max_iter="auto", method="fastica")
    ica.fit(raw, decim=decim if decim > 1 else None, verbose=False)
    pre.ica = ica
    pre.history.set_pre_ica_raw(raw)
    pre.report["ica"] = {
        "fitted": True, "n_components_requested": n_comp,
        "n_components_fitted": getattr(ica, "n_components_", None),
        "excluded_components": [], "applied": False,
    }
    pre.report["steps"].append(f"Fitted ICA with n_components={n_comp}"
                               + (f" (fit decimation {decim})" if decim > 1 else ""))
    n_fitted = int(getattr(ica, "n_components_", n_comp) or n_comp)
    res["ica_fitted"] = True
    res["ica_n_components"] = n_fitted

    exclude: List[int] = []
    mode = s_ica.get("exclusion_mode", "none")

    if mode == "auto":
        det = {"eog_indices": [], "ecg_indices": [], "muscle_indices": [], "suggested_exclude": []}
        types = set(raw.get_channel_types())

        # EOG — real EOG channel first, else frontal proxy channels
        try:
            if "eog" in types:
                idx, scores = pre.ica.find_bads_eog(raw, verbose=False)
            else:
                proxies = match_channels(s_ica.get("eog_proxy", ""), raw.ch_names)
                if not proxies:
                    raise ValueError("No EOG channel and no proxy channels present")
                idx, scores = pre.ica.find_bads_eog(raw, ch_name=proxies, verbose=False)
            det["eog_indices"] = [int(i) for i in idx]
        except Exception as e:
            det["eog_error"] = str(e)

        # ECG — only when a cardiac channel exists (EEG-only ECG synthesis isn't supported)
        if "ecg" in types:
            try:
                idx, scores = pre.ica.find_bads_ecg(raw, verbose=False)
                det["ecg_indices"] = [int(i) for i in idx]
            except Exception as e:
                det["ecg_error"] = str(e)

        if s_ica.get("detect_muscle"):
            try:
                idx, scores = pre.ica.find_bads_muscle(raw, verbose=False)
                det["muscle_indices"] = [int(i) for i in idx]
            except Exception as e:
                det["muscle_error"] = str(e)

        ordered = []
        for i in det["eog_indices"] + det["ecg_indices"] + det["muscle_indices"]:
            if i not in ordered:
                ordered.append(i)
        exclude = ordered[: int(s_ica.get("max_auto_exclude", 3))]
        det["suggested_exclude"] = exclude
        pre.report["ica_auto_detection"] = det
        res["ica_detection"] = det

    elif mode == "fixed":
        for tok in _parse_list(s_ica.get("fixed_components", "")):
            try:
                i = int(tok)
            except ValueError:
                continue
            if 0 <= i < n_fitted and i not in exclude:
                exclude.append(i)

    if exclude:
        pre.apply_ica_exclusion(",".join(map(str, exclude)))
    res["ica_excluded"] = exclude


# ---------------------------------------------------------------------------
# Epoch analysis (the fast, re-runnable part)
# ---------------------------------------------------------------------------

def _band_power(data_uv: np.ndarray, sfreq: float) -> Dict[str, float]:
    """
    Total band power: Hann-windowed spectrum of every trial and channel,
    averaged (so induced as well as evoked activity counts). µV²/Hz.
    data_uv: (n_trials, n_channels, n_times)
    """
    n = data_uv.shape[-1]
    win = np.hanning(n)
    spec = np.fft.rfft(data_uv * win, axis=-1)
    psd = (np.abs(spec) ** 2) / (sfreq * np.sum(win ** 2))
    psd = psd.mean(axis=(0, 1))
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    out = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        out[name] = float(psd[mask].mean()) if np.any(mask) else 0.0
    return out


def analyse_epochs(raw: Optional[mne.io.BaseRaw], settings: Dict[str, Any]) -> Dict[str, Any]:
    """Events → epochs → ERP / band power / window amplitude per condition."""
    out = {"events": {}, "epochs": None, "roi_used": "", "erp": {},
           "band_power": {}, "window": {}, "epoch_note": ""}
    s_ep, s_an = settings["epochs"], settings["analysis"]
    if raw is None or not s_ep.get("enabled"):
        return out

    try:
        ea = EpochAnalyzer(raw)
        counts = ea.read_events()
        out["events"] = {str(k): int(v) for k, v in counts.items()}
        if not counts:
            out["epoch_note"] = "No events found in recording."
            return out

        wanted = _parse_list(s_ep.get("event_labels", ""))
        labels = [l for l in counts if (not wanted or str(l) in wanted)]
        if not labels:
            out["epoch_note"] = f"None of the requested events {wanted} are present."
            return out

        ea.create_epochs(
            event_labels=labels,
            tmin=float(s_ep["tmin"]), tmax=float(s_ep["tmax"]),
            baseline=(float(s_ep["baseline_start"]), float(s_ep["baseline_end"])),
            reject_threshold_uv=float(s_ep["reject_uv"]),
        )
        epochs = ea.epochs
        rep = ea.report
        total = int(rep["n_trials_total"])
        kept = int(rep["n_trials_kept"])
        out["epochs"] = {
            "n_total": total, "n_kept": kept, "n_rejected": total - kept,
            "pct_kept": round(kept / total * 100, 1) if total else 0.0,
            "conditions": [str(l) for l in labels],
        }
        if kept == 0:
            out["epoch_note"] = "All trials were rejected — try a higher rejection threshold."
            return out

        roi = match_channels(s_an.get("roi_channels", ""), epochs.ch_names)
        have = {c.lower() for c in roi}
        missing = [c for c in _parse_list(s_an.get("roi_channels", "")) if c.lower() not in have]
        # After average referencing, the mean of ALL channels is zero by
        # definition, so an ERP needs a chosen subset of electrodes.
        use_erp = bool(roi) or not settings["preprocessing"]["run_reference"]
        if not use_erp:
            out["epoch_note"] = "No ERP: set ROI channels to electrodes in this recording, e.g. Pz."
        elif missing:
            used = ", ".join(roi) if roi else "all EEG channels"
            out["epoch_note"] = (f"ROI channel(s) not in this recording: {', '.join(missing)}. "
                                 f"Used {used}.")
        picks = roi if roi else "eeg"
        out["roi_used"] = ", ".join(roi) if roi else "all EEG"

        times = epochs.times
        t_ms = times * 1000
        lo, hi = float(s_an["window_lo_ms"]), float(s_an["window_hi_ms"])
        wmask = (t_ms >= lo) & (t_ms <= hi)
        sfreq = float(epochs.info["sfreq"])

        for cond in epochs.event_id:
            sub = epochs[cond]
            if len(sub) == 0:
                continue
            d = sub.get_data(picks=picks) * 1e6              # µV
            mean = d.mean(axis=(0, 1))
            out["band_power"][str(cond)] = _band_power(sub.get_data(picks=picks) * 1e6, sfreq)
            if not use_erp:
                continue
            out["erp"][str(cond)] = {
                "times": times.tolist(),
                "mean_uv": mean.tolist(),
                "n_trials": int(len(sub)),
                "peaks": ea._detect_erp_components(times, mean),
            }
            out["window"][str(cond)] = float(mean[wmask].mean()) if np.any(wmask) else None

    except Exception as e:
        out["epoch_note"] = f"Epoch analysis failed: {type(e).__name__}: {e}"

    return out


# ---------------------------------------------------------------------------
# Run container
# ---------------------------------------------------------------------------

class BatchRun:
    """One execution of the batch: frozen settings + per-file results."""

    def __init__(self, name: str, settings: Dict[str, Any], files: List[str],
                 parent_name: str = ""):
        self.name = name
        self.created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.settings = copy.deepcopy(settings)
        self.files = list(files)
        self.parent_name = parent_name           # run this one was tweaked from
        self.mode = "full"                       # full | reanalysis
        self.results: Dict[str, Dict[str, Any]] = {}
        self.cache: Dict[str, Any] = {}          # path -> cleaned raw (not serialised)
        self.cancelled = False

    # --- helpers --------------------------------------------------------
    def ordered_results(self) -> List[Dict[str, Any]]:
        return [self.results[f] for f in self.files if f in self.results]

    def usable_results(self) -> List[Dict[str, Any]]:
        return [r for r in self.ordered_results()
                if r["status"] != "error" and r.get("include", True)]

    def has_cache_for_all(self) -> bool:
        return all(self.cache.get(f) is not None or
                   (self.results.get(f, {}).get("cleaned_path") and
                    os.path.exists(self.results[f]["cleaned_path"]))
                   for f in self.files if self.results.get(f, {}).get("status") != "error")

    def get_cleaned(self, path: str):
        raw = self.cache.get(path)
        if raw is not None:
            return raw
        cp = self.results.get(path, {}).get("cleaned_path")
        if cp and os.path.exists(cp):
            return mne.io.read_raw_fif(cp, preload=True, verbose=False)
        return None

    def free_cache(self):
        self.cache.clear()

    # --- serialisation --------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return _jsonable({
            "name": self.name, "created": self.created, "settings": self.settings,
            "files": self.files, "parent_name": self.parent_name, "mode": self.mode,
            "results": self.results,
        })

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BatchRun":
        run = cls(d.get("name", "Loaded run"),
                  merge_settings(default_settings(), d.get("settings", {})),
                  d.get("files", []), d.get("parent_name", ""))
        run.created = d.get("created", run.created)
        run.mode = d.get("mode", "full")
        run.results = d.get("results", {})
        return run

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "BatchRun":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy types so json.dump never chokes."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


# ---------------------------------------------------------------------------
# Runner (called from a worker thread by the panel)
# ---------------------------------------------------------------------------

def execute_run(run: BatchRun, base: Optional[BatchRun] = None,
                progress=None, file_done=None, cancel_event=None) -> BatchRun:
    """
    Fill run.results. If `base` is given and preprocessing/ICA settings are
    unchanged, only the epoch analysis is redone on the base run's cleaned data.
    progress(i, total, message) and file_done(path, result) are optional callbacks.
    """
    reuse = (base is not None and not needs_full_rerun(base.settings, run.settings)
             and base.has_cache_for_all())
    run.mode = "reanalysis" if reuse else "full"
    keep = run.settings["output"].get("keep_in_memory", True)
    total = len(run.files)
    lock = threading.Lock()
    started = [0]

    def one(path):
        if cancel_event is not None and cancel_event.is_set():
            run.cancelled = True
            return
        name = os.path.basename(path)
        with lock:
            i = started[0]
            started[0] += 1
        # failed files are always processed again
        if reuse and path in base.results and base.results[path]["status"] != "error":
            if progress:
                progress(i, total, f"Re-analysing {name}")
            res = copy.deepcopy(base.results[path])
            raw = base.get_cleaned(path)
            res["warnings"] = [w for w in res["warnings"]
                               if not w.startswith("Could not save cleaned file")]
            _save_cleaned(raw, run.settings, res)
            res.update(analyse_epochs(raw, run.settings))
            res["status"] = _status(res)
        else:
            if progress:
                progress(i, total, f"Processing {name}")
            res, raw = process_file(path, run.settings)
            if base is not None and path in base.results:
                res["include"] = base.results[path].get("include", True)
        with lock:
            if keep and raw is not None:
                run.cache[path] = raw
            run.results[path] = res
        if file_done:
            file_done(path, res)

    workers = 1 if reuse else max(1, int(run.settings["output"].get("parallel_files", 1)))
    if workers == 1:
        for path in run.files:
            one(path)
            if run.cancelled:
                break
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, run.files))

    if progress:
        progress(len(run.results), total, "Cancelled" if run.cancelled else "Done")
    return run


# ---------------------------------------------------------------------------
# Group statistics
# ---------------------------------------------------------------------------

def _common_conditions(results: List[Dict[str, Any]]) -> List[str]:
    if not results:
        return []
    order = list(results[0].get("erp", {}).keys())
    common = set(order)
    for r in results[1:]:
        common &= set(r.get("erp", {}).keys())
    return [c for c in order if c in common]


def all_conditions(run: BatchRun) -> List[str]:
    seen = []
    for r in run.ordered_results():
        for c in r.get("erp", {}):
            if c not in seen:
                seen.append(c)
    return seen


def resolve_conditions(run: BatchRun) -> Tuple[str, str]:
    res = [r for r in run.usable_results() if r.get("erp")]
    common = _common_conditions(res) or all_conditions(run)
    a = run.settings["analysis"].get("condition_a") or (common[0] if common else "")
    b = run.settings["analysis"].get("condition_b") or (
        next((c for c in common if c != a), "") if common else "")
    return a, b


def _sem(x: np.ndarray, axis=0):
    n = x.shape[axis]
    if n < 2:
        return np.zeros(x.shape[1 - axis] if x.ndim == 2 else ())
    return x.std(axis=axis, ddof=1) / np.sqrt(n)


def _paired_stats(a: List[float], b: List[float]) -> Dict[str, Any]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    out = {"n": n, "mean_a": float(a.mean()) if n else None,
           "mean_b": float(b.mean()) if n else None,
           "mean_diff": float(d.mean()) if n else None,
           "sd_diff": None, "t": None, "df": None, "p": None, "dz": None}
    if n >= 2:
        sd = float(d.std(ddof=1))
        out["sd_diff"] = sd
        out["df"] = n - 1
        if sd > 0:
            t = float(d.mean() / (sd / np.sqrt(n)))
            out["t"] = t
            out["dz"] = float(d.mean() / sd)
            try:
                from scipy import stats
                out["p"] = float(2 * stats.t.sf(abs(t), n - 1))
            except Exception:
                out["p"] = None
    return out


def compute_group(run: BatchRun) -> Dict[str, Any]:
    allres = run.ordered_results()
    res = run.usable_results()
    g = config.get_section("grades")
    cond_a, cond_b = resolve_conditions(run)
    lo, hi = run.settings["analysis"]["window_lo_ms"], run.settings["analysis"]["window_hi_ms"]

    out: Dict[str, Any] = {
        "n_files": len(run.files),
        "n_processed": len(allres),
        "n_failed": sum(1 for r in allres if r["status"] == "error"),
        "n_excluded": sum(1 for r in allres if r["status"] != "error" and not r.get("include", True)),
        "n_included": len(res),
        "cond_a": cond_a, "cond_b": cond_b, "window": (lo, hi),
    }

    # --- quality -------------------------------------------------------
    scores = [r["quality_score"] for r in res if r.get("quality_score") is not None]
    grades: Dict[str, int] = {}
    for r in res:
        grades[r.get("grade") or "—"] = grades.get(r.get("grade") or "—", 0) + 1
    bad_freq: Dict[str, int] = {}
    for r in res:
        for ch in r.get("bad_channels", []):
            bad_freq[ch] = bad_freq.get(ch, 0) + 1
    kept = [r["epochs"]["pct_kept"] for r in res if r.get("epochs")]
    out["quality"] = {
        "scores": scores,
        "mean": float(np.mean(scores)) if scores else None,
        "min": float(np.min(scores)) if scores else None,
        "max": float(np.max(scores)) if scores else None,
        "grade_counts": grades,
        "review": [r["name"] for r in res
                   if r.get("quality_score") is not None and r["quality_score"] < g.get("acceptable", 60)],
        "mean_bad_channels": float(np.mean([len(r.get("bad_channels", [])) for r in res])) if res else None,
        "bad_channel_frequency": dict(sorted(bad_freq.items(), key=lambda kv: -kv[1])),
        "mean_ica_excluded": float(np.mean([len(r.get("ica_excluded", [])) for r in res])) if res else None,
        "mean_pct_kept": float(np.mean(kept)) if kept else None,
    }

    # --- grand-average ERP ---------------------------------------------
    grand = {}
    ref_times = None
    for cond in [c for c in (cond_a, cond_b) if c] + [c for c in all_conditions(run) if c not in (cond_a, cond_b)]:
        waves, names = [], []
        for r in res:
            e = r.get("erp", {}).get(cond)
            if not e:
                continue
            t = np.asarray(e["times"])
            if ref_times is None:
                ref_times = t
            y = np.asarray(e["mean_uv"])
            if len(t) != len(ref_times) or not np.allclose(t, ref_times):
                y = np.interp(ref_times, t, y)
            waves.append(y)
            names.append(r["name"])
        if waves:
            W = np.vstack(waves)
            grand[cond] = {"times": ref_times.tolist(), "mean": W.mean(axis=0).tolist(),
                           "sem": _sem(W).tolist() if len(waves) > 1 else [0.0] * W.shape[1],
                           "n_subjects": len(waves), "subjects": names}
    out["grand_erp"] = grand

    # --- difference wave + window statistics ---------------------------
    diffs, a_vals, b_vals, pair_names = [], [], [], []
    for r in res:
        ea, eb = r.get("erp", {}).get(cond_a), r.get("erp", {}).get(cond_b)
        if ea and eb and ref_times is not None:
            ya = np.interp(ref_times, ea["times"], ea["mean_uv"])
            yb = np.interp(ref_times, eb["times"], eb["mean_uv"])
            diffs.append(ya - yb)
        wa, wb = r.get("window", {}).get(cond_a), r.get("window", {}).get(cond_b)
        if wa is not None and wb is not None:
            a_vals.append(wa)
            b_vals.append(wb)
            pair_names.append(r["name"])
    if diffs:
        D = np.vstack(diffs)
        out["difference"] = {"times": ref_times.tolist(), "mean": D.mean(axis=0).tolist(),
                             "sem": _sem(D).tolist() if len(diffs) > 1 else [0.0] * D.shape[1],
                             "n_subjects": len(diffs)}
    else:
        out["difference"] = None
    stats = _paired_stats(a_vals, b_vals)
    out["not_in_stats"] = [r["name"] for r in res if r["name"] not in pair_names]
    stats.update({"subjects": pair_names, "a_values": a_vals, "b_values": b_vals})
    out["window_stats"] = stats

    # --- band power ----------------------------------------------------
    bp = {}
    for cond in [c for c in (cond_a, cond_b) if c]:
        rows = [r["band_power"][cond] for r in res if cond in r.get("band_power", {})]
        if rows:
            bp[cond] = {band: {"mean": float(np.mean([x[band] for x in rows])),
                               "sem": float(np.std([x[band] for x in rows], ddof=1) / np.sqrt(len(rows)))
                               if len(rows) > 1 else 0.0,
                               "n": len(rows)}
                        for band in BANDS}
    out["band_power"] = bp
    band_stats = {}
    if cond_a in bp and cond_b in bp:
        for band in BANDS:
            pa, pb = [], []
            for r in res:
                x = r.get("band_power", {})
                if cond_a in x and cond_b in x:
                    pa.append(x[cond_a][band])
                    pb.append(x[cond_b][band])
            band_stats[band] = _paired_stats(pa, pb)
    out["band_stats"] = band_stats
    return out


# ---------------------------------------------------------------------------
# Run comparison
# ---------------------------------------------------------------------------

def compare_runs(rx: BatchRun, ry: BatchRun) -> Dict[str, Any]:
    gx, gy = compute_group(rx), compute_group(ry)
    paths = list(dict.fromkeys(rx.files + ry.files))

    def eff(run, group, r):
        if not r or r["status"] == "error":
            return None
        a = r.get("window", {}).get(group["cond_a"])
        b = r.get("window", {}).get(group["cond_b"])
        return (a - b) if (a is not None and b is not None) else None

    def delta(x, y):
        return (y - x) if (x is not None and y is not None) else None

    rows = []
    for p in paths:
        a, b = rx.results.get(p), ry.results.get(p)
        ok_a = a and a["status"] != "error"
        ok_b = b and b["status"] != "error"
        row = {
            "name": os.path.basename(p), "path": p,
            "status_x": a["status"] if a else "—", "status_y": b["status"] if b else "—",
            "score_x": a.get("quality_score") if ok_a else None,
            "score_y": b.get("quality_score") if ok_b else None,
            "bads_x": len(a.get("bad_channels", [])) if ok_a else None,
            "bads_y": len(b.get("bad_channels", [])) if ok_b else None,
            "ica_x": len(a.get("ica_excluded", [])) if ok_a else None,
            "ica_y": len(b.get("ica_excluded", [])) if ok_b else None,
            "kept_x": a["epochs"]["pct_kept"] if ok_a and a.get("epochs") else None,
            "kept_y": b["epochs"]["pct_kept"] if ok_b and b.get("epochs") else None,
            "effect_x": eff(rx, gx, a), "effect_y": eff(ry, gy, b),
        }
        row["d_score"] = delta(row["score_x"], row["score_y"])
        row["d_effect"] = delta(row["effect_x"], row["effect_y"])
        rows.append(row)

    return {"run_x": rx.name, "run_y": ry.name, "group_x": gx, "group_y": gy,
            "settings_diff": settings_diff(rx.settings, ry.settings), "rows": rows}


# ---------------------------------------------------------------------------
# Group methods paragraph
# ---------------------------------------------------------------------------

def group_methods_text(run: BatchRun, group: Dict[str, Any]) -> str:
    s = run.settings
    pre, ica, ep, an = s["preprocessing"], s["ica"], s["epochs"], s["analysis"]
    parts = [f"{group['n_included']} EEG recording(s) were processed with an identical automated pipeline."]
    filt = []
    if pre["run_bandpass"]:
        filt.append(f"bandpass filtered ({pre['l_freq']}–{pre['h_freq']} Hz, zero-phase FIR)")
    if pre["run_notch"]:
        filt.append(f"notch filtered at {pre['notch_freq']} Hz")
    if filt:
        parts.append("Continuous data were " + " and ".join(filt) + ".")
    parts.append(
        f"Bad channels were identified as noisy (robust z-score of signal spread above "
        f"{pre['variance_z_threshold']} and more than twice the median channel) "
        f"or flat (standard deviation below {pre['flat_std_threshold']} V)"
        + (" and interpolated using spherical splines." if pre["interpolate_bads"] else ".")
    )
    if pre["run_reference"]:
        parts.append("Data were then re-referenced to the common average.")
    q = group.get("quality", {})
    if q.get("mean_bad_channels") is not None:
        parts.append(f"On average {q['mean_bad_channels']:.1f} channel(s) per recording were flagged.")
    if ica["fit"]:
        txt = f"Independent component analysis (FastICA, up to {ica['n_components']} components) was fitted."
        if ica["exclusion_mode"] == "auto":
            txt += (" Ocular components were identified automatically by correlation with "
                    + ("EOG channels" if not ica.get("eog_proxy") else f"EOG or frontal proxy channels ({ica['eog_proxy']})")
                    + f" (maximum {ica['max_auto_exclude']} per recording) and removed")
            if q.get("mean_ica_excluded") is not None:
                txt += f" (mean {q['mean_ica_excluded']:.1f} per recording)"
            txt += "."
        elif ica["exclusion_mode"] == "fixed":
            txt += f" Components {ica['fixed_components']} were removed from every recording."
        else:
            txt += " No components were removed."
        parts.append(txt)
    if ep["enabled"]:
        parts.append(
            f"Epochs were extracted from {ep['tmin']} to {ep['tmax']} s around event onset, "
            f"baseline-corrected ({ep['baseline_start']} to {ep['baseline_end']} s), and rejected "
            f"when the peak-to-peak amplitude exceeded {ep['reject_uv']} µV on any EEG channel"
            + (f" (mean retention {q['mean_pct_kept']:.1f}%)." if q.get("mean_pct_kept") is not None else ".")
        )
        ws = group.get("window_stats", {})
        if group.get("cond_a") and group.get("cond_b"):
            roi = an.get("roi_channels") or "all EEG channels"
            parts.append(
                f"Mean amplitude between {an['window_lo_ms']} and {an['window_hi_ms']} ms over {roi} "
                f"was compared between {group['cond_a']} and {group['cond_b']} with a paired t-test "
                f"across recordings (n = {ws.get('n', 0)})."
            )
    return " ".join(parts)


def format_p(p: Optional[float]) -> str:
    if p is None:
        return "n/a"
    return "< .001" if p < 0.001 else f"= {p:.3f}"
