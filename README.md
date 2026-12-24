# EEG Analysis Tool

A desktop app (PySide6 + MNE-Python) for cleaning, checking and analysing EEG recordings.
It has two modes:

- **Single-file analysis**: load one EEGLAB `.set` recording, step through preprocessing and
  ICA, read a plain-language quality report, create epochs, and write up a hypothesis report.
- **Batch automation**: run the same pipeline over many recordings at once, look at group-level
  results, tweak parameters and re-run, compare runs, and export a report.

Every report can be written for one of three audiences: **Researcher**, **Clinician** or **General**.

---

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Running the app](#running-the-app)
- [Single-file analysis](#single-file-analysis)
- [Batch automation](#batch-automation)
- [Settings and configuration](#settings-and-configuration)
- [Supported file formats](#supported-file-formats)
- [Project structure](#project-structure)
- [How it works](#how-it-works)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)

---

## Requirements

- Python 3.10 or newer (developed on 3.14)
- PySide6
- MNE-Python
- NumPy, SciPy, Matplotlib
- scikit-learn (MNE uses it for FastICA)
- *Optional:* `pymatreader`, needed only for `.set` files saved in MATLAB v7.3 (HDF5) format

## Installation

```bash
pip install PySide6 mne numpy scipy matplotlib scikit-learn
# optional, for MATLAB v7.3 .set files:
pip install pymatreader
```

## Running the app

From the project folder:

```bash
python main.py
```

The window opens full-screen. Press **Esc** to switch to a normal maximised window.

---

### Self-test

```bash
python selftest.py
```

Runs the batch pipeline on synthetic recordings with a known flat channel, noisy channel, blinks
and ERP effect, and reports what was recovered.

---

## Single-file analysis

This is the screen the app opens on.

### Typical workflow

1. **Import .set File**: choose an EEGLAB recording.
2. **⚙ Pipeline Options** *(optional)*: choose which steps run and set their parameters.
3. **Run Preprocessing**: runs in the background; progress shows in the status bar.
4. Read the **Preprocessing Report**, **Interpretation** and **Methods Text** tabs.
5. *(Optional)* Use **ICA ▼** to inspect and remove artifact components.
6. Go to **Epoch Analysis** to create epochs and plot ERPs.
7. Go to **Hypothesis Report** to generate a structured report for two conditions.
8. **Export** the cleaned data (`.fif`) and/or the report (`.json`).

### Preprocessing pipeline

| # | Step | Can be turned off? |
|---|------|--------------------|
| 1 | Load `.set` file | No |
| 2 | Bandpass filter (default 1–40 Hz) | Yes |
| 3 | Notch filter (default 50 Hz) | Yes |
| 4 | Bad-channel detection (flat channels, or noisy ones judged by a spread that ignores blinks) | No |
| 5 | Interpolate bad channels | Yes |
| 6 | Average reference | No |
| 7 | Fit ICA (default 20 components) | Yes |
| 8 | Artifact metrics (RMS, peak-to-peak) | No |

### Toolbar

| Button | What it does |
|--------|--------------|
| Import .set File | Choose the recording. Starts a fresh session if one has already been run. |
| Run Preprocessing | Runs the pipeline above. |
| ⚙ Pipeline Options | Turns steps on/off and sets filter, notch and ICA values for this session. |
| Plot Raw Channel / Plot PSD | Shows the first channel's signal / the average power spectrum in the Interpretation tab. |
| ICA ▼ | Plot components, sources and properties; auto-detect blink/heartbeat components; apply exclusions. |
| Plot Comparison Graph | Compares any two processing snapshots (PSD, raw overlay, difference signal, band power). |
| ⚡ Automate | Opens [Batch automation](#batch-automation). |
| History | Lists every processing snapshot and its parameters. |
| Export | Saves cleaned EEG (`.fif`) or the preprocessing report (`.json`). |
| ⚙ Settings | Edits quality thresholds, scoring and pipeline defaults (see below). |

### Tabs

- **Preprocessing Report**: plain-text log of every step, the bad channels, metrics and ICA status.
- **Interpretation**: a 0–100 quality score and grade, data-quality findings, noise findings
  from ICA, and the processing steps. Plots appear on the right.
- **Methods Text**: an auto-generated methods paragraph you can paste into a paper.
- **Epoch Analysis**: load events, choose conditions and the epoch window, create epochs, then plot
  ERPs, ERP comparisons, a trial-by-time heatmap or band power. The trial browser steps through
  single trials.
- **Hypothesis Report**: enter a hypothesis, two conditions and a time window. The report covers
  trial quality, a verdict, ERP components, band power, limits, next steps and a methods paragraph.
  The hypothesis text is a label only; the tool does not interpret its wording.

If you apply a new ICA exclusion after creating epochs, the epochs are marked as out of date and
must be re-created.

---

## Batch automation

Click **⚡ Automate** on the main screen. **← Single-file analysis** takes you back; the two modes
keep separate state.

### 1. Files & Settings

- **Add Files…** or **Add Folder…** (optionally including sub-folders). Untick a file to skip it.
- Set one parameter set for every recording:

| Group | Settings |
|-------|----------|
| Preprocessing | Bandpass, notch, average reference, bad-channel thresholds, interpolation, apply a standard 10-20 montage if the file has none |
| ICA | Number of components, removal mode (*auto-detect*, *fixed list* or *none*), EOG stand-in channels (default `Fp1,Fp2`), maximum components auto-removed per file, muscle detection, fit decimation |
| Epochs | Events to use (blank = all), epoch window, baseline, peak-to-peak rejection threshold |
| Analysis | Condition A and B, time window (ms), region-of-interest (ROI) channels, report audience |
| Output | Keep cleaned data in memory, save cleaned `.fif` files, output folder, recordings processed in parallel |

- **Save preset… / Load preset…** store settings as JSON so you can reuse them.
- Press **▶ Run Batch**. The log shows one line per file. A file that fails is marked as an error;
  the rest of the batch keeps going. **■ Cancel** stops after the files already in progress.

### 2. Results

- A table with one row per recording: status, channels, duration, bad channels, removed ICA
  components, quality score, trials kept, and mean amplitude in the window for conditions A and B.
- A group summary: headline numbers, a paired t-test on window amplitude (t, p, Cohen's d<sub>z</sub>)
  and paired band-power comparisons.
- Plots: grand-average ERP with difference wave, window amplitude per recording, per-recording ERPs,
  band power, quality scores, trial retention, and how often each channel was flagged bad.
- **Instant changes, no re-run needed:**
  - Untick **Incl.** to drop a recording from the group results.
  - Switch conditions **A** / **B** at the top.
- **Double-click** a row for that recording's full detail and ERP plot.
- **✎ Tweak settings & re-run** loads that run's settings back into the form.
  - If only **Epochs** or **Analysis** settings change, the cleaned data is reused, so the re-run
    takes seconds.
  - If **Preprocessing** or **ICA** settings change, every file is fully re-processed.
  - The panel tells you which kind of re-run it will be before you press Run.
- **Save results… / Open results…** store a whole run as JSON, so you can reload it in a later
  session (re-runs of a loaded run are full re-runs, because cleaned data isn't stored in the file).

### 3. Compare

Pick any two runs (for example, before and after a tweak) to see:

- which settings changed;
- group numbers side by side;
- per-recording changes in quality score, bad channels, ICA removals, trial retention and effect size;
- overlay plots (difference waves, grand-average ERPs, paired quality/effect plots).

### 4. Report

- Choose the run, a title and author, the sections to include, and optionally a second run to
  compare against.
- **Preview report** shows it in the app.
- **Export HTML…** writes a single self-contained file with the figures embedded. To get a PDF, open
  it in a browser and use *Print → Save as PDF*.
- **Export CSV…** writes one row per recording (all metrics, window amplitudes and band powers).
- **Export JSON…** writes the full run.

---

## Settings and configuration

**⚙ Settings** on the main screen edits values that are saved to `eeg_config.json` in the
project folder. The file is created the first time you save; if it's missing or unreadable, the
defaults in `config.py` are used.

| Section | Controls |
|---------|----------|
| Quality thresholds | Bad-channel ratio, mean RMS, maximum peak-to-peak and duration boundaries for good / medium / poor |
| Score deductions | Points taken off the 100-point quality score for each issue |
| Grade boundaries | Minimum score for *Good*, *Acceptable* and *Poor* |
| Pipeline defaults | Starting values for the filters, ICA components and bad-channel thresholds |

The batch panel's settings start from these pipeline defaults, but changes made in the batch panel
are not written back to `eeg_config.json`. Use presets to save them.

---

## Supported file formats

| Mode | Formats |
|------|---------|
| Single-file | EEGLAB `.set` |
| Batch | `.set`, `.edf`, `.bdf`, `.fif`, `.fif.gz`, BrainVision `.vhdr` |

Events must be stored as annotations (EEGLAB events are converted automatically) for epoch
analysis to work.

---

## Project structure

| File | Role |
|------|------|
| `main.py` | Entry point. Starts the Qt app. |
| `EEG_app.py` | Main window. Switches between the single-file and batch pages. |
| **Single-file mode** | |
| `analysis_widget.py` | Main screen: toolbar, tabs, ICA / history / comparison / export dialogs. |
| `epoch_panel.py` | Epoch Analysis tab. |
| `hypothesis_panel.py` | Hypothesis Report tab. |
| `settings_panel.py` | Settings dialog. |
| **Batch mode** | |
| `automate_panel.py` | Batch Automation page (all four tabs). |
| `batch_processor.py` | Runs the pipeline over many files, computes group statistics, compares runs. |
| `batch_plots.py` | Group and comparison figures. |
| `batch_report.py` | HTML, CSV and JSON export. |
| **Shared processing (no GUI)** | |
| `preprocessing.py` | `EEGPreprocessor`: loading, filtering, referencing, bad channels, ICA, metrics. |
| `history_manager.py` | Snapshots of the data after each step. |
| `interpreter.py` | Quality score, findings and methods text, per audience. |
| `epoch_analyzer.py` | Events, epochs, ERPs, band power, trial quality, ERP component detection. |
| `hypothesis_reporter.py` | Hypothesis report logic. |
| `visualisation.py` | Single-file plots. |
| `config.py` | Default settings and the `eeg_config.json` loader. |

---

## How it works

- **Processing is kept separate from the GUI.** `preprocessing.py`, `interpreter.py`,
  `epoch_analyzer.py`, `hypothesis_reporter.py` and `batch_processor.py` contain no Qt code, so they
  can be used from scripts or notebooks too.
- **Long jobs run in background threads.** Results come back to the window through Qt signals, so
  the interface stays responsive.
- **Batch mode reuses the single-file classes.** It uses a lightweight history (no per-step
  snapshots) to save memory and fits ICA on decimated data (every 3rd sample by default), which is
  roughly 3× faster and finds the same components.
- **Group statistics treat each recording as one observation.** The window value is the mean
  amplitude over the chosen time window and ROI channels. Band power is the trial-averaged Hann
  spectrum, so it includes induced as well as evoked activity.

### Using the batch engine from a script

```python
import batch_processor as bp

settings = bp.default_settings()
settings["analysis"]["roi_channels"] = "Pz,P3,P4"
run = bp.BatchRun("Run 1", settings, bp.find_files("path/to/data"))
bp.execute_run(run)

group = bp.compute_group(run)
print(group["window_stats"])   # n, means, t, p, dz
```

---

## Known limitations

- **Bad channels are detected on the recording's original reference.** An online reference channel
  stored as all zeros will be flagged as flat and interpolated.
- **Single-file mode reads `.set` files only.** The import dialog also lists `.edf/.csv/.txt`,
  but those will fail to load. Batch mode supports more formats.
- **Brief bursts don't mark a channel bad.** Noisy-channel detection looks at typical signal
  spread; short artifacts are left to epoch rejection.
- **Single-file quality score isn't updated after ICA.** Applying an ICA exclusion doesn't
  recompute the artifact metrics. Batch mode recomputes them.
- **Statistics are descriptive.** There is one paired t-test per run and no correction for multiple
  comparisons. If several files come from the same participant, they are not independent
  observations.
- **Automatic ICA removal is approximate.** It relies on EOG channels or frontal stand-ins
  (`Fp1/Fp2`); check a sample of recordings by hand.
- **Memory.** *Keep cleaned data in memory* makes re-runs fast but holds every cleaned recording in
  RAM. Untick it for large datasets, or save cleaned `.fif` files instead.

---

## Troubleshooting

| Problem | What to try |
|---------|-------------|
| `ModuleNotFoundError` on start-up | Install the packages under [Installation](#installation). |
| A `.set` file won't load | It may be a MATLAB v7.3 file: `pip install pymatreader`. |
| "No events found" | The recording has no annotations, or MNE can't read its event format. |
| All trials rejected | Raise the rejection threshold, or check that the data are in volts (MNE's unit). |
| "Interpolation failed" warning | The file has no electrode positions. Keep *Apply standard 10-20 montage* on, and check channel names follow 10-20 naming. |
| Auto ICA removed nothing | There's no EOG channel and the stand-in channels aren't present. Set *EOG proxy channels* to frontal channels in your montage. |
| Batch run is slow | Increase *Recordings processed in parallel*, raise ICA *fit decimation*, or reduce ICA components. |
