"""
Ground-truth self-test.

Builds synthetic EEG with known faults and a known ERP effect, runs it through
the batch pipeline, and reports what was recovered.

    python selftest.py            # 5 simulated recordings
    python selftest.py --seeds 20

Exit code 0 if every check passes, 1 otherwise. The data are deliberately
simple: passing shows the processing steps work, not that results on real
recordings are accurate.
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import warnings

import mne
import numpy as np

import batch_processor as bp

SFREQ = 250
N_TRIALS = 60                      # per condition
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2",
            "FC6", "T7", "C3", "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6",
            "P7", "P3", "Pz", "P4", "P8", "PO3", "PO4", "O1", "Oz", "O2"]
FLAT, NOISY = "FC5", "CP6"
ROI = ["Pz", "P3", "P4"]
ERP_UV, ERP_PEAK_S, ERP_WIDTH_S = 6.0, 0.35, 0.06
WINDOW_MS = (300, 400)


def _spread(pos, centre, width=0.05):
    """Scalp pattern: Gaussian fall-off from one electrode."""
    d = np.linalg.norm(pos - pos[CHANNELS.index(centre)], axis=1)
    return np.exp(-0.5 * (d / width) ** 2)


def make_recording(seed, faults=True):
    """Return (raw, blink signal, true target-standard effect in µV)."""
    rng = np.random.default_rng(seed)
    montage = mne.channels.make_standard_montage("standard_1020")
    pos = np.array([montage.get_positions()["ch_pos"][c] for c in CHANNELS])
    n = SFREQ * (2 * N_TRIALS + 4)
    t = np.arange(n) / SFREQ

    # background: independent sources plus sensor noise (µV)
    data = np.zeros((len(CHANNELS), n))
    for centre in ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "T7", "T8"]:
        data += np.outer(_spread(pos, centre), rng.laplace(0, 3.0, n))
    data += rng.normal(0, 1.5, data.shape)

    # blinks, strongest at Fp1/Fp2
    blink = np.zeros(n)
    pulse = 120.0 * np.hanning(int(0.3 * SFREQ))
    for start in rng.choice(n - len(pulse), 50, replace=False):
        blink[start:start + len(pulse)] += pulse
    frontal = 0.5 * (_spread(pos, "Fp1") + _spread(pos, "Fp2"))
    data += np.outer(frontal / frontal.max(), blink)

    # ERP on target trials only, centred over Pz
    erp_t = np.arange(int(0.8 * SFREQ)) / SFREQ
    erp = ERP_UV * np.exp(-0.5 * ((erp_t - ERP_PEAK_S) / ERP_WIDTH_S) ** 2)
    pattern = _spread(pos, "Pz", 0.07)
    labels = rng.permutation(["target"] * N_TRIALS + ["standard"] * N_TRIALS)
    onsets = 2.0 + np.arange(2 * N_TRIALS)
    for onset, label in zip(onsets, labels):
        if label == "target":
            i = int(round(onset * SFREQ))
            data[:, i:i + len(erp)] += np.outer(pattern, erp)

    # truth, expressed against an average of the intact channels
    ref_pattern = pattern - pattern.mean()
    in_win = (erp_t * 1000 >= WINDOW_MS[0]) & (erp_t * 1000 <= WINDOW_MS[1])
    truth = float(np.mean([ref_pattern[CHANNELS.index(c)] for c in ROI]) * erp[in_win].mean())

    data += 5.0 * np.sin(2 * np.pi * 50 * t)          # line noise
    if faults:
        data[CHANNELS.index(NOISY)] += rng.normal(0, 100, n)
        data[CHANNELS.index(FLAT)] = 0.0

    info = mne.create_info(CHANNELS, SFREQ, "eeg")
    raw = mne.io.RawArray(data * 1e-6, info, verbose=False)
    raw.set_montage(montage, verbose=False)
    raw.set_annotations(mne.Annotations(onsets, 0.0, labels))
    return raw, blink, truth


def run_one(seed, folder, faults=True):
    raw, blink, truth = make_recording(seed, faults)
    path = os.path.join(folder, f"synthetic_{seed}_raw.fif")
    raw.save(path, overwrite=True, verbose=False)

    settings = bp.default_settings()
    settings["epochs"]["reject_uv"] = 150.0
    settings["analysis"].update(condition_a="target", condition_b="standard",
                                roi_channels=",".join(ROI),
                                window_lo_ms=WINDOW_MS[0], window_hi_ms=WINDOW_MS[1])
    with contextlib.redirect_stdout(io.StringIO()):
        res, cleaned = bp.process_file(path, settings)
    if res["status"] == "error" or res["epoch_note"]:
        raise RuntimeError(res["error"] or res["epoch_note"])

    bads = set(res["bad_channels"])
    fp1 = cleaned.get_data(picks=["Fp1"])[0]
    return {
        "bads": len(bads),
        "flat": FLAT in bads,
        "noisy": NOISY in bads,
        "false_bads": len(bads - {FLAT, NOISY}),
        "blink_r": abs(float(np.corrcoef(fp1, blink)[0, 1])),
        "truth": truth,
        "effect": res["window"]["target"] - res["window"]["standard"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, default=5, help="number of simulated recordings")
    n = ap.parse_args().seeds
    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore", message="FastICA did not converge")

    with tempfile.TemporaryDirectory() as folder:
        rows = [run_one(s, folder) for s in range(n)]
        # blinks but no faults: nothing should be flagged
        clean = [run_one(s, folder, faults=False) for s in range(n)]

    col = lambda k: np.array([r[k] for r in rows], float)
    truth, effect = col("truth").mean(), col("effect").mean()
    error = 100 * (effect - truth) / truth
    checks = [
        ("Flat channel found", f"{int(col('flat').sum())}/{n}", col("flat").all()),
        ("Noisy channel found", f"{int(col('noisy').sum())}/{n}", col("noisy").all()),
        ("Good channels wrongly flagged", f"{int(col('false_bads').sum())}", col("false_bads").mean() <= 1),
        ("Flags on fault-free blinky data", f"{sum(r['bads'] for r in clean)}", not any(r["bads"] for r in clean)),
        ("Blink left at Fp1 (|r|, worst)", f"{col('blink_r').max():.2f}", col("blink_r").max() < 0.3),
        ("ERP effect recovered", f"{effect:.2f} of {truth:.2f} µV ({error:+.0f}%)", abs(error) <= 35),
    ]
    for name, value, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<32} {value}")
    return 0 if all(ok for _, _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
