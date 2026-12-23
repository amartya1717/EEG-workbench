"""
Automate Panel (PySide6)
------------------------
Batch processing page, reached from the "⚡ Automate" button on the main
analysis screen. The single-file workflow is untouched; this page has its
own state.

Tabs
    1. Files & Settings  — choose recordings, set one parameter set for all, run
    2. Results           — per-file table, group summary, group plots,
                           include/exclude files, quick condition switch,
                           "Tweak settings & re-run"
    3. Compare           — any two runs side by side (settings diff,
                           per-file deltas, overlay plots)
    4. Report            — HTML preview, export HTML / CSV / JSON

Processing runs on a worker thread; results come back through Qt signals.
Re-running after a tweak that only touches epoch / analysis settings reuses
the cleaned data in memory, so it takes seconds instead of minutes.
"""

import json
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QTabWidget, QListWidget, QListWidgetItem, QFileDialog, QMessageBox,
    QCheckBox, QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, QGroupBox,
    QScrollArea, QSplitter, QProgressBar, QPlainTextEdit, QTableWidget,
    QTableWidgetItem, QHeaderView, QTextBrowser, QDialog, QAbstractItemView,
)
from PySide6.QtCore import QObject, Qt, Signal, QUrl
from PySide6.QtGui import QFont, QColor, QImage, QDesktopServices

import batch_processor as bproc
import batch_plots as bplots
import batch_report as breport
from batch_processor import BatchRun


# ---------------------------------------------------------------------------
# Worker → GUI signals
# ---------------------------------------------------------------------------

class _Signals(QObject):
    progress = Signal(int, int, str)
    file_done = Signal(str, object)
    finished = Signal(object, str)      # run, error message ("" if fine)


class _ReportBrowser(QTextBrowser):
    """QTextBrowser that serves report figures from memory."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.images: Dict[str, bytes] = {}

    def loadResource(self, rtype, url):
        name = url.toString()
        if name in self.images:
            return QImage.fromData(self.images[name])
        return super().loadResource(rtype, url)


def _num_item(value, fmt="{:.2f}") -> QTableWidgetItem:
    item = QTableWidgetItem()
    if value is None:
        item.setText("—")
    else:
        item.setData(Qt.ItemDataRole.DisplayRole, float(fmt.format(value)) if fmt else value)
    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


STATUS_COLOURS = {"ok": "#2e7d32", "warning": "#e65100", "error": "#b71c1c"}
BTN_PRIMARY = (
    "QPushButton { background-color: #1565c0; color: white; font-weight: bold; "
    "padding: 6px 14px; border-radius: 3px; }"
    "QPushButton:hover { background-color: #1976d2; }"
    "QPushButton:disabled { background-color: #9e9e9e; }"
)


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

class AutomatePanel(QWidget):

    def __init__(self, on_back=None, parent=None):
        super().__init__(parent)
        self.on_back = on_back
        self.files: List[str] = []
        self.runs: List[BatchRun] = []
        self.current_run: Optional[BatchRun] = None
        self._group: Optional[Dict[str, Any]] = None
        self._cmp: Optional[Dict[str, Any]] = None
        self._fields: Dict[tuple, tuple] = {}      # (sec, key) -> (getter, setter)
        self._widgets: Dict[tuple, QWidget] = {}
        self._running = False
        self._cancel = threading.Event()
        self._last_export = ""

        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self._signals.file_done.connect(self._on_file_done)
        self._signals.finished.connect(self._on_finished)

        self._build_ui()
        self._apply_settings(bproc.default_settings())

    # =======================================================================
    # UI construction
    # =======================================================================

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Report-style HTML views use dark text, so give them a fixed light page
        # instead of the OS theme's (possibly dark) base colour. Cascades to the
        # per-file detail dialog too, since it is a child of this panel.
        self.setStyleSheet(
            "QTextBrowser { background-color: #ffffff; color: #191919; "
            "selection-background-color: #bbdefb; selection-color: #191919; }"
        )

        top = QHBoxLayout()
        back = QPushButton("← Single-file analysis")
        back.clicked.connect(self._go_back)
        top.addWidget(back)
        title = QLabel("Batch Automation")
        f = QFont("Arial", 20)
        f.setBold(True)
        title.setFont(f)
        top.addSpacing(12)
        top.addWidget(title)
        top.addStretch()
        self.status_label = QLabel("No runs yet.")
        self.status_label.setStyleSheet("color: #8a8a8a;")
        top.addWidget(self.status_label)
        root.addLayout(top)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, stretch=1)
        self.tabs.addTab(self._build_setup_tab(), "1. Files && Settings")
        self.tabs.addTab(self._build_results_tab(), "2. Results")
        self.tabs.addTab(self._build_compare_tab(), "3. Compare")
        self.tabs.addTab(self._build_report_tab(), "4. Report")

    # -----------------------------------------------------------------------
    # Tab 1 — files & settings
    # -----------------------------------------------------------------------

    def _build_setup_tab(self) -> QWidget:
        tab = QWidget()
        lay = QHBoxLayout(tab)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        lay.addWidget(splitter)

        # ---- left: files + run controls -------------------------------
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(4, 4, 4, 4)

        hdr = QLabel("Recordings")
        hdr.setFont(self._bold(11))
        ll.addWidget(hdr)
        hint = QLabel("Supported: " + ", ".join(bproc.SUPPORTED_EXTENSIONS) +
                      ". Unticked files are skipped.")
        hint.setStyleSheet("color: #8a8a8a;")
        hint.setWordWrap(True)
        ll.addWidget(hint)

        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        ll.addWidget(self.file_list, stretch=2)

        row = QHBoxLayout()
        for text, slot in (("Add Files…", self._add_files), ("Add Folder…", self._add_folder),
                           ("Remove", self._remove_files), ("Clear", self._clear_files)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        ll.addLayout(row)
        row2 = QHBoxLayout()
        self.recursive_cb = QCheckBox("Include sub-folders")
        self.recursive_cb.setChecked(True)
        row2.addWidget(self.recursive_cb)
        row2.addStretch()
        self.file_count = QLabel("0 files")
        row2.addWidget(self.file_count)
        ll.addLayout(row2)

        run_box = QGroupBox("Run")
        rl = QVBoxLayout(run_box)
        nrow = QHBoxLayout()
        nrow.addWidget(QLabel("Run name:"))
        self.run_name = QLineEdit()
        self.run_name.setPlaceholderText("Run 1")
        nrow.addWidget(self.run_name)
        rl.addLayout(nrow)
        self.mode_hint = QLabel("")
        self.mode_hint.setWordWrap(True)
        self.mode_hint.setStyleSheet("color: #3d8be0;")
        rl.addWidget(self.mode_hint)
        brow = QHBoxLayout()
        self.run_btn = QPushButton("▶  Run Batch")
        self.run_btn.setStyleSheet(BTN_PRIMARY)
        self.run_btn.clicked.connect(self._start_run)
        brow.addWidget(self.run_btn)
        self.cancel_btn = QPushButton("■  Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_run)
        brow.addWidget(self.cancel_btn)
        rl.addLayout(brow)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        rl.addWidget(self.progress)
        self.progress_msg = QLabel("Idle.")
        self.progress_msg.setStyleSheet("color: #8a8a8a;")
        rl.addWidget(self.progress_msg)
        ll.addWidget(run_box)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setPlaceholderText("Processing log…")
        ll.addWidget(self.log, stretch=1)
        splitter.addWidget(left)

        # ---- right: settings ------------------------------------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        sl = QVBoxLayout(inner)
        sl.setContentsMargins(6, 4, 6, 4)
        scroll.setWidget(inner)
        scroll.setMinimumWidth(480)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([700, 700])

        shdr = QLabel("Settings applied to every recording")
        shdr.setFont(self._bold(11))
        sl.addWidget(shdr)

        g, f = self._group_box(sl, "Preprocessing")
        self._add_field(f, "preprocessing", "run_bandpass", "Bandpass filter", "bool")
        self._add_field(f, "preprocessing", "l_freq", "Low cutoff", "float", lo=0, hi=100, dec=2, suffix="Hz")
        self._add_field(f, "preprocessing", "h_freq", "High cutoff", "float", lo=1, hi=1000, dec=1, suffix="Hz")
        self._add_field(f, "preprocessing", "run_notch", "Notch filter", "bool")
        self._add_field(f, "preprocessing", "notch_freq", "Notch frequency", "float", lo=1, hi=1000, dec=1, suffix="Hz")
        self._add_field(f, "preprocessing", "run_reference", "Average reference", "bool")
        self._add_field(f, "preprocessing", "variance_z_threshold", "Bad channel variance z", "float",
                        lo=0.5, hi=20, dec=2, step=0.25)
        self._add_field(f, "preprocessing", "flat_std_threshold", "Flat channel std (V)", "sci")
        self._add_field(f, "preprocessing", "interpolate_bads", "Interpolate bad channels", "bool")
        self._add_field(f, "preprocessing", "apply_montage_if_missing",
                        "Apply standard 10-20 montage when file has none", "bool")

        g, f = self._group_box(sl, "ICA")
        self._add_field(f, "ica", "fit", "Fit ICA", "bool")
        self._add_field(f, "ica", "n_components", "Components", "int", lo=2, hi=256)
        self._add_field(f, "ica", "exclusion_mode", "Component removal", "choice",
                        choices=[("auto", "Auto-detect (EOG / proxy channels)"),
                                 ("fixed", "Fixed list for every file"),
                                 ("none", "None (fit only)")])
        self._add_field(f, "ica", "eog_proxy", "EOG proxy channels", "text", placeholder="Fp1,Fp2")
        self._add_field(f, "ica", "max_auto_exclude", "Max auto-removed / file", "int", lo=0, hi=20)
        self._add_field(f, "ica", "detect_muscle", "Also detect muscle components", "bool")
        self._add_field(f, "ica", "fixed_components", "Fixed components", "text", placeholder="0,1")
        self._add_field(f, "ica", "fit_decim", "Fit on every Nth sample (speed)", "int", lo=1, hi=20)

        g, f = self._group_box(sl, "Epochs")
        self._add_field(f, "epochs", "enabled", "Create epochs", "bool")
        self._add_field(f, "epochs", "event_labels", "Events to epoch", "text",
                        placeholder="blank = all events, or e.g. target,distractor")
        self._add_field(f, "epochs", "tmin", "Epoch start", "float", lo=-10, hi=10, dec=3, step=0.05, suffix="s")
        self._add_field(f, "epochs", "tmax", "Epoch end", "float", lo=-10, hi=10, dec=3, step=0.05, suffix="s")
        self._add_field(f, "epochs", "baseline_start", "Baseline start", "float", lo=-10, hi=10, dec=3, step=0.05, suffix="s")
        self._add_field(f, "epochs", "baseline_end", "Baseline end", "float", lo=-10, hi=10, dec=3, step=0.05, suffix="s")
        self._add_field(f, "epochs", "reject_uv", "Reject above (peak-to-peak)", "float",
                        lo=1, hi=10000, dec=0, step=10, suffix="µV")

        g, f = self._group_box(sl, "Analysis")
        self._add_field(f, "analysis", "condition_a", "Condition A", "cond")
        self._add_field(f, "analysis", "condition_b", "Condition B", "cond")
        self._add_field(f, "analysis", "window_lo_ms", "Window from", "float", lo=-10000, hi=10000, dec=0, step=10, suffix="ms")
        self._add_field(f, "analysis", "window_hi_ms", "Window to", "float", lo=-10000, hi=10000, dec=0, step=10, suffix="ms")
        self._add_field(f, "analysis", "roi_channels", "ROI channels", "text",
                        placeholder="blank = all EEG, or e.g. Pz,CPz,Cz")
        self._add_field(f, "analysis", "audience", "Interpretation style", "choice",
                        choices=[("researcher", "Researcher"), ("clinician", "Clinician"),
                                 ("general", "General")])

        g, f = self._group_box(sl, "Output")
        self._add_field(f, "output", "keep_in_memory",
                        "Keep cleaned data in memory (fast re-analysis after tweaks)", "bool")
        self._add_field(f, "output", "save_cleaned", "Save cleaned recordings as .fif", "bool")
        self._add_field(f, "output", "output_folder", "Output folder", "folder")
        self._add_field(f, "output", "parallel_files", "Recordings processed in parallel", "int",
                        lo=1, hi=max(1, (os.cpu_count() or 2)))

        prow = QHBoxLayout()
        for text, slot in (("Save preset…", self._save_preset), ("Load preset…", self._load_preset),
                           ("Reset to defaults", lambda: self._apply_settings(bproc.default_settings()))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            prow.addWidget(b)
        prow.addStretch()
        sl.addLayout(prow)
        sl.addStretch()
        return tab

    # -----------------------------------------------------------------------
    # Tab 2 — results
    # -----------------------------------------------------------------------

    def _build_results_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)

        top = QHBoxLayout()
        top.addWidget(QLabel("Run:"))
        self.res_run_combo = QComboBox()
        self.res_run_combo.setMinimumWidth(200)
        self.res_run_combo.currentIndexChanged.connect(self._on_result_run_selected)
        top.addWidget(self.res_run_combo)
        top.addSpacing(10)
        top.addWidget(QLabel("A:"))
        self.res_cond_a = QComboBox()
        self.res_cond_a.setMinimumWidth(120)
        top.addWidget(self.res_cond_a)
        top.addWidget(QLabel("B:"))
        self.res_cond_b = QComboBox()
        self.res_cond_b.setMinimumWidth(120)
        top.addWidget(self.res_cond_b)
        self.res_cond_a.activated.connect(self._on_result_conditions_changed)
        self.res_cond_b.activated.connect(self._on_result_conditions_changed)
        top.addStretch()
        for text, slot, primary in (("✎  Tweak settings && re-run", self._tweak, True),
                                    ("Open results…", self._open_results, False),
                                    ("Save results…", self._save_results, False)):
            b = QPushButton(text)
            if primary:
                b.setStyleSheet(BTN_PRIMARY)
            b.clicked.connect(slot)
            top.addWidget(b)
        lay.addLayout(top)

        self.res_info = QLabel("")
        self.res_info.setStyleSheet("color: #8a8a8a;")
        lay.addWidget(self.res_info)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        lay.addWidget(vsplit, stretch=1)

        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.cellDoubleClicked.connect(self._show_file_detail)
        vsplit.addWidget(self.table)

        hsplit = QSplitter(Qt.Orientation.Horizontal)
        self.res_summary = QTextBrowser()
        hsplit.addWidget(self.res_summary)

        plot_w = QWidget()
        pl = QVBoxLayout(plot_w)
        pl.setContentsMargins(0, 0, 0, 0)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Plot:"))
        self.res_plot_combo = QComboBox()
        self.res_plot_combo.addItems(bplots.RESULT_PLOTS)
        self.res_plot_combo.currentIndexChanged.connect(self._draw_result_plot)
        prow.addWidget(self.res_plot_combo, stretch=1)
        sb = QPushButton("Save figure…")
        sb.clicked.connect(lambda: self._save_figure(self._res_fig))
        prow.addWidget(sb)
        pl.addLayout(prow)
        self.res_plot_host = QWidget()
        self.res_plot_host.setStyleSheet("background: white;")
        self.res_plot_layout = QVBoxLayout(self.res_plot_host)
        self.res_plot_layout.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.res_plot_host, stretch=1)
        hsplit.addWidget(plot_w)
        hsplit.setStretchFactor(0, 2)
        hsplit.setStretchFactor(1, 3)
        vsplit.addWidget(hsplit)
        vsplit.setStretchFactor(0, 2)
        vsplit.setStretchFactor(1, 3)
        vsplit.setSizes([300, 540])

        hint = QLabel("Untick “Incl.” to drop a recording from group results (instant). "
                      "Double-click a row for that recording’s full detail.")
        hint.setStyleSheet("color: #8a8a8a;")
        lay.addWidget(hint)
        self._res_fig = None
        return tab

    # -----------------------------------------------------------------------
    # Tab 3 — compare
    # -----------------------------------------------------------------------

    def _build_compare_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        top = QHBoxLayout()
        top.addWidget(QLabel("Run X:"))
        self.cmp_x = QComboBox()
        self.cmp_x.setMinimumWidth(200)
        top.addWidget(self.cmp_x)
        top.addWidget(QLabel("vs   Run Y:"))
        self.cmp_y = QComboBox()
        self.cmp_y.setMinimumWidth(200)
        top.addWidget(self.cmp_y)
        b = QPushButton("Compare")
        b.setStyleSheet(BTN_PRIMARY)
        b.clicked.connect(self._do_compare)
        top.addWidget(b)
        top.addStretch()
        lay.addLayout(top)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        lay.addWidget(vsplit, stretch=1)

        upper = QSplitter(Qt.Orientation.Horizontal)
        self.cmp_summary = QTextBrowser()
        upper.addWidget(self.cmp_summary)
        self.cmp_table = QTableWidget()
        self.cmp_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cmp_table.setAlternatingRowColors(True)
        upper.addWidget(self.cmp_table)
        upper.setStretchFactor(0, 2)
        upper.setStretchFactor(1, 3)
        vsplit.addWidget(upper)

        plot_w = QWidget()
        pl = QVBoxLayout(plot_w)
        pl.setContentsMargins(0, 0, 0, 0)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Plot:"))
        self.cmp_plot_combo = QComboBox()
        self.cmp_plot_combo.addItems(bplots.COMPARE_PLOTS)
        self.cmp_plot_combo.currentIndexChanged.connect(self._draw_compare_plot)
        prow.addWidget(self.cmp_plot_combo, stretch=1)
        sb = QPushButton("Save figure…")
        sb.clicked.connect(lambda: self._save_figure(self._cmp_fig))
        prow.addWidget(sb)
        pl.addLayout(prow)
        self.cmp_plot_host = QWidget()
        self.cmp_plot_host.setStyleSheet("background: white;")
        self.cmp_plot_layout = QVBoxLayout(self.cmp_plot_host)
        self.cmp_plot_layout.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.cmp_plot_host, stretch=1)
        vsplit.addWidget(plot_w)
        vsplit.setStretchFactor(0, 2)
        vsplit.setStretchFactor(1, 3)
        vsplit.setSizes([320, 520])
        self._cmp_fig = None
        return tab

    # -----------------------------------------------------------------------
    # Tab 4 — report
    # -----------------------------------------------------------------------

    def _build_report_tab(self) -> QWidget:
        tab = QWidget()
        lay = QHBoxLayout(tab)
        split = QSplitter(Qt.Orientation.Horizontal)
        lay.addWidget(split)

        left = QWidget()
        left.setMaximumWidth(380)
        ll = QVBoxLayout(left)
        form = QFormLayout()
        self.rep_title = QLineEdit(breport.DEFAULT_OPTIONS["title"])
        form.addRow("Title:", self.rep_title)
        self.rep_author = QLineEdit()
        form.addRow("Author:", self.rep_author)
        self.rep_run = QComboBox()
        form.addRow("Run:", self.rep_run)
        self.rep_cmp = QComboBox()
        form.addRow("Compare with:", self.rep_cmp)
        ll.addLayout(form)

        box = QGroupBox("Sections")
        bl = QVBoxLayout(box)
        self.rep_opts: Dict[str, QCheckBox] = {}
        for key, label in (("summary", "Summary"), ("settings", "Pipeline settings"),
                           ("group_stats", "Group statistics"), ("figures", "Figures"),
                           ("file_table", "Per-recording table"), ("file_details", "Per-recording notes"),
                           ("methods", "Methods paragraph"), ("limits", "Interpretation limits")):
            cb = QCheckBox(label)
            cb.setChecked(True)
            bl.addWidget(cb)
            self.rep_opts[key] = cb
        ll.addWidget(box)

        for text, slot, primary in (("Preview report", self._preview_report, True),
                                    ("Export HTML…", self._export_html, False),
                                    ("Export CSV (per-recording)…", self._export_csv, False),
                                    ("Export JSON (full results)…", self._save_results, False)):
            b = QPushButton(text)
            if primary:
                b.setStyleSheet(BTN_PRIMARY)
            b.clicked.connect(slot)
            ll.addWidget(b)
        self.rep_open_cb = QCheckBox("Open HTML in browser after export")
        self.rep_open_cb.setChecked(True)
        ll.addWidget(self.rep_open_cb)
        note = QLabel("The HTML report is self-contained (figures embedded). "
                      "Use your browser’s Print → Save as PDF for a PDF copy.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #8a8a8a;")
        ll.addWidget(note)
        ll.addStretch()
        split.addWidget(left)

        self.rep_preview = _ReportBrowser()
        self.rep_preview.setOpenExternalLinks(True)
        split.addWidget(self.rep_preview)
        split.setStretchFactor(1, 1)
        return tab

    # -----------------------------------------------------------------------
    # Field helpers
    # -----------------------------------------------------------------------

    def _bold(self, size):
        f = QFont("Arial", size)
        f.setBold(True)
        return f

    def _group_box(self, layout, title):
        box = QGroupBox(title)
        box.setFont(self._bold(10))
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(box)
        return box, form

    def _add_field(self, form: QFormLayout, sec: str, key: str, label: str, kind: str, **kw):
        if kind == "bool":
            w = QCheckBox(label)
            form.addRow(w)
            getter, setter, sig = w.isChecked, (lambda v, w=w: w.setChecked(bool(v))), w.toggled
        else:
            if kind == "float":
                w = QDoubleSpinBox()
                w.setRange(kw.get("lo", -1e6), kw.get("hi", 1e6))
                w.setDecimals(kw.get("dec", 2))
                w.setSingleStep(kw.get("step", 1.0))
                if kw.get("suffix"):
                    w.setSuffix(" " + kw["suffix"])
                getter, setter, sig = w.value, (lambda v, w=w: w.setValue(float(v))), w.valueChanged
            elif kind == "int":
                w = QSpinBox()
                w.setRange(kw.get("lo", 0), kw.get("hi", 1000))
                getter, setter, sig = w.value, (lambda v, w=w: w.setValue(int(v))), w.valueChanged
            elif kind == "sci":
                w = QLineEdit()
                getter = lambda w=w: float(w.text().strip())
                setter = lambda v, w=w: w.setText(f"{float(v):g}")
                sig = w.textChanged
            elif kind == "text":
                w = QLineEdit()
                w.setPlaceholderText(kw.get("placeholder", ""))
                getter, setter, sig = (lambda w=w: w.text().strip()), (lambda v, w=w: w.setText(str(v))), w.textChanged
            elif kind == "choice":
                w = QComboBox()
                for val, text in kw["choices"]:
                    w.addItem(text, val)
                getter = w.currentData
                setter = lambda v, w=w: w.setCurrentIndex(max(0, w.findData(v)))
                sig = w.currentIndexChanged
            elif kind == "cond":
                w = QComboBox()
                w.setEditable(True)
                w.lineEdit().setPlaceholderText("auto (first common event)")
                getter = lambda w=w: w.currentText().strip()
                setter = lambda v, w=w: w.setCurrentText(str(v))
                sig = w.currentTextChanged
            elif kind == "folder":
                w = QWidget()
                hl = QHBoxLayout(w)
                hl.setContentsMargins(0, 0, 0, 0)
                edit = QLineEdit()
                hl.addWidget(edit)
                b = QPushButton("Browse…")
                b.clicked.connect(lambda _=False, e=edit: self._browse_folder(e))
                hl.addWidget(b)
                getter, setter, sig = (lambda e=edit: e.text().strip()), (lambda v, e=edit: e.setText(str(v))), edit.textChanged
            else:
                raise ValueError(kind)
            form.addRow(label + ":", w)
        self._fields[(sec, key)] = (getter, setter)
        self._widgets[(sec, key)] = w
        sig.connect(self._on_settings_changed)

    def _browse_folder(self, edit: QLineEdit):
        d = QFileDialog.getExistingDirectory(self, "Choose output folder", edit.text() or "")
        if d:
            edit.setText(d)

    # =======================================================================
    # Settings <-> form
    # =======================================================================

    def _apply_settings(self, settings: Dict[str, Any]):
        for (sec, key), (_g, setter) in self._fields.items():
            if key in settings.get(sec, {}):
                try:
                    setter(settings[sec][key])
                except Exception:
                    pass
        self._on_settings_changed()

    def _read_settings(self):
        """Return (settings, errors)."""
        s = bproc.default_settings()
        errors = []
        for (sec, key), (getter, _s) in self._fields.items():
            try:
                s[sec][key] = getter()
            except ValueError:
                errors.append(f"{sec}.{key}: not a valid number")
        pre, ep, an = s["preprocessing"], s["epochs"], s["analysis"]
        if pre["run_bandpass"] and pre["l_freq"] >= pre["h_freq"]:
            errors.append("Bandpass low cutoff must be below the high cutoff.")
        if ep["enabled"]:
            if ep["tmin"] >= ep["tmax"]:
                errors.append("Epoch start must be before epoch end.")
            if not (ep["tmin"] <= ep["baseline_start"] < ep["baseline_end"] <= ep["tmax"]):
                errors.append("Baseline must lie inside the epoch window (start < end).")
        if an["window_lo_ms"] >= an["window_hi_ms"]:
            errors.append("Analysis window 'from' must be before 'to'.")
        if s["output"]["save_cleaned"] and not s["output"]["output_folder"]:
            errors.append("Choose an output folder to save cleaned recordings.")
        return s, errors

    def _on_settings_changed(self, *_):
        get = lambda sec, key: self._fields[(sec, key)][0]()
        try:
            deps = {
                ("preprocessing", "l_freq"): get("preprocessing", "run_bandpass"),
                ("preprocessing", "h_freq"): get("preprocessing", "run_bandpass"),
                ("preprocessing", "notch_freq"): get("preprocessing", "run_notch"),
            }
            ica_on = get("ica", "fit")
            mode = get("ica", "exclusion_mode")
            for k in ("n_components", "exclusion_mode", "fit_decim"):
                deps[("ica", k)] = ica_on
            for k in ("eog_proxy", "max_auto_exclude", "detect_muscle"):
                deps[("ica", k)] = ica_on and mode == "auto"
            deps[("ica", "fixed_components")] = ica_on and mode == "fixed"
            ep_on = get("epochs", "enabled")
            for k in ("event_labels", "tmin", "tmax", "baseline_start", "baseline_end", "reject_uv"):
                deps[("epochs", k)] = ep_on
            deps[("output", "output_folder")] = get("output", "save_cleaned")
            for k, en in deps.items():
                self._widgets[k].setEnabled(bool(en))
        except (KeyError, ValueError):
            pass
        self._update_mode_hint()

    def _update_mode_hint(self):
        base = self.current_run
        if base is None:
            self.mode_hint.setText("First run: every recording is fully processed.")
            return
        s, errors = self._read_settings()
        if errors:
            self.mode_hint.setText("")
            return
        if not bproc.needs_full_rerun(base.settings, s) and base.has_cache_for_all():
            self.mode_hint.setText(f"⚡ Fast re-analysis: only epoch/analysis settings differ from "
                                   f"“{base.name}”, so its cleaned data will be reused.")
        elif not bproc.needs_full_rerun(base.settings, s):
            self.mode_hint.setText(f"Full re-run: settings match “{base.name}” but its cleaned data "
                                   f"is no longer in memory.")
        else:
            changed = [d.split(":")[0] for d in bproc.settings_diff(base.settings, s)
                       if d.startswith(bproc.PREPROCESSING_SECTIONS)]
            self.mode_hint.setText("Full re-run: preprocessing/ICA changed (" + ", ".join(changed[:4]) +
                                   ("…" if len(changed) > 4 else "") + ").")

    def _set_condition_choices(self, conds: List[str]):
        for key in ("condition_a", "condition_b"):
            w: QComboBox = self._widgets[("analysis", key)]
            cur = w.currentText()
            w.blockSignals(True)
            w.clear()
            w.addItems([""] + conds)
            w.setCurrentText(cur)
            w.blockSignals(False)

    # =======================================================================
    # File list
    # =======================================================================

    def _add_paths(self, paths: List[str]):
        added = 0
        for p in paths:
            p = os.path.normpath(p)
            if p in self.files or not bproc.is_supported(p):
                continue
            self.files.append(p)
            item = QListWidgetItem(os.path.basename(p))
            item.setToolTip(p)
            item.setData(Qt.ItemDataRole.UserRole, p)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.file_list.addItem(item)
            added += 1
        self._update_file_count()
        return added

    def _add_files(self):
        pattern = " ".join("*" + e for e in bproc.SUPPORTED_EXTENSIONS)
        paths, _ = QFileDialog.getOpenFileNames(self, "Select EEG recordings", "",
                                                f"EEG files ({pattern});;All files (*.*)")
        if paths:
            self._add_paths(paths)

    def _add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Select folder of recordings")
        if not d:
            return
        found = bproc.find_files(d, recursive=self.recursive_cb.isChecked())
        n = self._add_paths(found)
        self._log(f"Added {n} file(s) from {d}" + ("" if found else " — no supported files found."))

    def _remove_files(self):
        for item in self.file_list.selectedItems():
            p = item.data(Qt.ItemDataRole.UserRole)
            if p in self.files:
                self.files.remove(p)
            self.file_list.takeItem(self.file_list.row(item))
        self._update_file_count()

    def _clear_files(self):
        self.files.clear()
        self.file_list.clear()
        self._update_file_count()

    def _checked_files(self) -> List[str]:
        out = []
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out

    def _update_file_count(self):
        self.file_count.setText(f"{self.file_list.count()} file(s)")

    # =======================================================================
    # Running
    # =======================================================================

    def _start_run(self):
        if self._running:
            return
        files = self._checked_files()
        if not files:
            QMessageBox.warning(self, "No files", "Add and tick at least one recording.")
            return
        settings, errors = self._read_settings()
        if errors:
            QMessageBox.critical(self, "Invalid settings", "\n".join(errors))
            return

        base = self.current_run
        name = self.run_name.text().strip() or f"Run {len(self.runs) + 1}"
        if any(r.name == name for r in self.runs):
            name = f"{name} ({len(self.runs) + 1})"
        run = BatchRun(name, settings, files, parent_name=base.name if base else "")

        reuse = (base is not None and not bproc.needs_full_rerun(base.settings, settings)
                 and base.has_cache_for_all())
        self._log("─" * 60)
        self._log(f"{name}: {len(files)} file(s) — "
                  + (f"fast re-analysis using cleaned data from “{base.name}”" if reuse else "full processing"))
        if base is not None:
            for d in bproc.settings_diff(base.settings, settings):
                self._log(f"   changed {d}")

        self._running = True
        self._cancel.clear()
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setMaximum(len(files))
        self.progress.setValue(0)

        def work():
            err = ""
            try:
                bproc.execute_run(run, base,
                                  progress=self._signals.progress.emit,
                                  file_done=self._signals.file_done.emit,
                                  cancel_event=self._cancel)
            except Exception as e:     # pragma: no cover — safety net
                err = f"{type(e).__name__}: {e}"
            self._signals.finished.emit(run, err)

        threading.Thread(target=work, daemon=True).start()

    def _cancel_run(self):
        if self._running:
            self._cancel.set()
            self.progress_msg.setText("Cancelling after the current file…")

    def _on_progress(self, i: int, total: int, msg: str):
        # Bar advances only on file_done (files may finish out of order when parallel)
        self.progress_msg.setText(f"[{min(i + 1, total)}/{total}] {msg}" if msg not in ("Done", "Cancelled") else msg)

    def _on_file_done(self, path: str, res: Dict[str, Any]):
        self.progress.setValue(self.progress.value() + 1)
        if res["status"] == "error":
            self._log(f"✗ {res['name']} — {res['error']}")
            return
        ep = res.get("epochs") or {}
        parts = [f"score {res.get('quality_score')} ({res.get('grade')})",
                 f"{len(res.get('bad_channels', []))} bad ch",
                 f"ICA removed {res.get('ica_excluded') or '—'}"]
        if ep:
            parts.append(f"{ep['n_kept']}/{ep['n_total']} trials")
        if res.get("epoch_note"):
            parts.append(res["epoch_note"])
        mark = "⚠" if res["status"] == "warning" else "✓"
        self._log(f"{mark} {res['name']} — " + ", ".join(parts) + f"  [{res['elapsed_sec']} s]")
        for w in res.get("warnings", []):
            self._log(f"     warning: {w}")

    def _on_finished(self, run: BatchRun, err: str):
        self._running = False
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        if err:
            self._log(f"✗ Run failed: {err}")
            QMessageBox.critical(self, "Batch error", err)
            return
        if not run.results:
            self._log("Run cancelled before any file finished.")
            return

        # Keep cleaned data only for the newest run (memory)
        for r in self.runs:
            if r.cache:
                r.free_cache()
        self.runs.append(run)
        self.current_run = run
        n_err = sum(1 for r in run.results.values() if r["status"] == "error")
        self._log(f"{run.name} finished: {len(run.results)} processed, {n_err} failed"
                  + (" (cancelled)" if run.cancelled else "") + f", mode: {run.mode}.")
        self.run_name.clear()
        self.run_name.setPlaceholderText(f"Run {len(self.runs) + 1}")
        self._set_condition_choices(bproc.all_conditions(run))
        self._refresh_run_lists(select=run)
        self.status_label.setText(f"{len(self.runs)} run(s). Viewing: {run.name}")
        self._update_mode_hint()
        self.tabs.setCurrentIndex(1)

    def _log(self, text: str):
        self.log.appendPlainText(text)

    # =======================================================================
    # Results tab
    # =======================================================================

    def _refresh_run_lists(self, select: Optional[BatchRun] = None):
        names = [r.name for r in self.runs]
        for combo in (self.res_run_combo, self.cmp_x, self.cmp_y, self.rep_run):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            combo.blockSignals(False)
        self.rep_cmp.clear()
        self.rep_cmp.addItems(["(none)"] + names)
        if select is not None:
            idx = self.runs.index(select)
            self.res_run_combo.setCurrentIndex(idx)
            self.rep_run.setCurrentIndex(idx)
            self.cmp_y.setCurrentIndex(idx)
            self.cmp_x.setCurrentIndex(max(0, idx - 1))
        self._on_result_run_selected()

    def _selected_result_run(self) -> Optional[BatchRun]:
        i = self.res_run_combo.currentIndex()
        return self.runs[i] if 0 <= i < len(self.runs) else None

    def _on_result_run_selected(self, *_):
        run = self._selected_result_run()
        if run is None:
            return
        self.current_run = run
        conds = bproc.all_conditions(run)
        a, b = bproc.resolve_conditions(run)
        for combo, cur in ((self.res_cond_a, a), (self.res_cond_b, b)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(conds)
            combo.setCurrentText(cur)
            combo.blockSignals(False)
        info = f"{run.name} · {run.created} · mode: {run.mode}"
        if run.parent_name:
            info += f" · tweaked from {run.parent_name}"
        info += " · cleaned data in memory" if run.cache else " · cleaned data not in memory"
        self.res_info.setText(info)
        self.status_label.setText(f"{len(self.runs)} run(s). Viewing: {run.name}")
        self._refresh_results()
        self._update_mode_hint()

    def _on_result_conditions_changed(self, *_):
        run = self._selected_result_run()
        if run is None:
            return
        run.settings["analysis"]["condition_a"] = self.res_cond_a.currentText()
        run.settings["analysis"]["condition_b"] = self.res_cond_b.currentText()
        self._refresh_results()

    def _refresh_results(self):
        run = self._selected_result_run()
        if run is None:
            return
        self._group = bproc.compute_group(run)
        self._fill_table(run, self._group)
        self._render_summary(run)
        self._draw_result_plot()

    def _render_summary(self, run: BatchRun):
        opts = {k: False for k in breport.DEFAULT_OPTIONS}
        opts.update(summary=True, group_stats=True, title="", author="")
        html, _ = breport.build_html(run, self._group, opts, image_mode="names")
        self.res_summary.setHtml(html)

    def _fill_table(self, run: BatchRun, group: Dict[str, Any]):
        a, b = group.get("cond_a") or "A", group.get("cond_b") or "B"
        cols = ["Incl.", "File", "Status", "Ch", "Dur (s)", "Bad ch", "ICA removed", "Score",
                "Grade", "Trials kept", "% kept", f"{a} (µV)", f"{b} (µV)", "A−B (µV)", "Time (s)", "Notes"]
        t = self.table
        t.blockSignals(True)
        t.setSortingEnabled(False)
        t.clear()
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        rows = run.ordered_results()
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            inc = QTableWidgetItem()
            inc.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            inc.setCheckState(Qt.CheckState.Checked if r.get("include", True) else Qt.CheckState.Unchecked)
            inc.setData(Qt.ItemDataRole.UserRole, r["path"])
            if r["status"] == "error":
                inc.setFlags(Qt.ItemFlag.ItemIsEnabled)
                inc.setCheckState(Qt.CheckState.Unchecked)
            t.setItem(i, 0, inc)
            name = QTableWidgetItem(r["name"])
            name.setToolTip(r["path"])
            name.setData(Qt.ItemDataRole.UserRole, r["path"])
            t.setItem(i, 1, name)
            st = QTableWidgetItem(r["status"])
            st.setForeground(QColor(STATUS_COLOURS.get(r["status"], "#333")))
            t.setItem(i, 2, st)
            ep = r.get("epochs") or {}
            wa, wb = r.get("window", {}).get(a), r.get("window", {}).get(b)
            t.setItem(i, 3, _num_item(r.get("n_channels"), None))
            t.setItem(i, 4, _num_item(r.get("duration_sec"), "{:.0f}"))
            t.setItem(i, 5, _num_item(len(r.get("bad_channels", [])) if r["status"] != "error" else None, None))
            t.setItem(i, 6, QTableWidgetItem(", ".join(map(str, r.get("ica_excluded", []))) or "—"))
            t.setItem(i, 7, _num_item(r.get("quality_score"), None))
            t.setItem(i, 8, QTableWidgetItem(r.get("grade") or "—"))
            t.setItem(i, 9, QTableWidgetItem(f"{ep['n_kept']}/{ep['n_total']}" if ep else "—"))
            t.setItem(i, 10, _num_item(ep.get("pct_kept") if ep else None, "{:.1f}"))
            t.setItem(i, 11, _num_item(wa))
            t.setItem(i, 12, _num_item(wb))
            t.setItem(i, 13, _num_item((wa - wb) if (wa is not None and wb is not None) else None))
            t.setItem(i, 14, _num_item(r.get("elapsed_sec"), "{:.1f}"))
            notes = r.get("error") or "; ".join(r.get("warnings", []) + ([r["epoch_note"]] if r.get("epoch_note") else []))
            n_item = QTableWidgetItem(notes)
            n_item.setToolTip(notes)
            t.setItem(i, 15, n_item)
        t.setSortingEnabled(True)
        hdr = t.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(len(cols) - 1, QHeaderView.ResizeMode.Stretch)
        t.blockSignals(False)

    def _on_table_item_changed(self, item: QTableWidgetItem):
        if item.column() != 0:
            return
        run = self._selected_result_run()
        path = item.data(Qt.ItemDataRole.UserRole)
        if run is None or path not in run.results:
            return
        run.results[path]["include"] = item.checkState() == Qt.CheckState.Checked
        self._group = bproc.compute_group(run)
        self._render_summary(run)
        self._draw_result_plot()

    def _draw_result_plot(self, *_):
        run = self._selected_result_run()
        if run is None or self._group is None:
            return
        try:
            fig = bplots.make_result_plot(self.res_plot_combo.currentText(), run.ordered_results(),
                                          self._group, run.settings)
        except Exception as e:
            fig = bplots._message(f"Plot error: {e}")
        self._res_fig = fig
        self._show_fig(self.res_plot_layout, fig)

    def _show_fig(self, layout: QVBoxLayout, fig: Figure):
        while layout.count():
            child = layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        canvas = FigureCanvasQTAgg(fig)
        layout.addWidget(canvas)
        canvas.draw()

    def _save_figure(self, fig: Optional[Figure]):
        if fig is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", "", "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if path:
            fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")

    def _show_file_detail(self, row: int, _col: int):
        run = self._selected_result_run()
        item = self.table.item(row, 1)
        if run is None or item is None:
            return
        r = run.results.get(item.data(Qt.ItemDataRole.UserRole))
        if not r:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(r["name"])
        dlg.resize(1000, 720)
        lay = QHBoxLayout(dlg)
        text = QTextBrowser()
        text.setHtml(self._detail_html(r))
        lay.addWidget(text, stretch=1)
        fig = self._file_erp_figure(r)
        canvas = FigureCanvasQTAgg(fig)
        lay.addWidget(canvas, stretch=1)
        canvas.draw()
        dlg.exec()

    def _detail_html(self, r: Dict[str, Any]) -> str:
        e = breport._e
        h = [f"<h2>{e(r['name'])}</h2><p style='color:#666'>{e(r['path'])}</p>"]
        h.append(f"<p>Status: <b style='color:{STATUS_COLOURS.get(r['status'], '#333')}'>{e(r['status'])}</b>"
                 f" · {r.get('elapsed_sec')} s</p>")
        if r.get("error"):
            h.append(f"<p style='color:#b71c1c'>{e(r['error'])}</p>")
            return "".join(h)
        h.append(f"<p>{r.get('n_channels')} channels · {r.get('sfreq')} Hz · "
                 f"{(r.get('duration_sec') or 0):.1f} s</p>")
        h.append(f"<p><b>Quality:</b> {r.get('quality_score')}/100 — {e(r.get('grade'))}</p>")
        interp = r.get("interpretation") or {}
        h.append("<h3>Findings</h3><ul>")
        for f in interp.get("quality", {}).get("findings", []):
            h.append(f"<li><b>{e(f['title'])}</b><br>{e(f['explanation'])}"
                     + (f"<br><i>→ {e(f['action'])}</i>" if f.get("action") else "") + "</li>")
        for f in interp.get("noise", {}).get("findings", []):
            h.append(f"<li><b>{e(f.get('name'))}</b> [{e(f.get('status'))}]<br>{e(f.get('explanation'))}</li>")
        h.append("</ul>")
        if r.get("warnings"):
            h.append("<h3>Warnings</h3><ul>" + "".join(f"<li>{e(w)}</li>" for w in r["warnings"]) + "</ul>")
        if r.get("notes"):
            h.append("<h3>Notes</h3><ul>" + "".join(f"<li>{e(n)}</li>" for n in r["notes"]) + "</ul>")
        h.append("<h3>Processing steps</h3><ol>")
        for s in r.get("report", {}).get("steps", []):
            h.append(f"<li>{e(s)}</li>")
        h.append("</ol>")
        if r.get("events"):
            h.append("<h3>Events</h3><p>" + ", ".join(f"{e(k)}: {v}" for k, v in r["events"].items()) + "</p>")
        ep = r.get("epochs")
        if ep:
            h.append(f"<p>Trials kept {ep['n_kept']}/{ep['n_total']} ({ep['pct_kept']}%) · ROI: {e(r.get('roi_used'))}</p>")
        for cond, erp in r.get("erp", {}).items():
            peaks = ", ".join(f"{p['name']} {p['latency_ms']:.0f} ms ({p['amplitude_uv']:.2f} µV)" for p in erp["peaks"])
            h.append(f"<p><b>{e(cond)}</b> (n={erp['n_trials']}): {e(peaks) or 'no components detected'}</p>")
        if r.get("epoch_note"):
            h.append(f"<p style='color:#e65100'>{e(r['epoch_note'])}</p>")
        h.append(f"<h3>Methods (this recording)</h3><p>{e(r.get('methods_text'))}</p>")
        return "".join(h)

    def _file_erp_figure(self, r: Dict[str, Any]) -> Figure:
        if not r.get("erp"):
            return bplots._message("No ERP data for this recording.")
        fig = Figure(figsize=(6, 4), dpi=100)
        ax = fig.add_subplot(111)
        a, b = (self._group or {}).get("cond_a"), (self._group or {}).get("cond_b")
        palette = [bplots.SERIES_A, bplots.SERIES_B, bplots.SERIES_C]
        order = [c for c in (a, b) if c in r["erp"]] + [c for c in r["erp"] if c not in (a, b)]
        for i, cond in enumerate(order[:3]):
            e = r["erp"][cond]
            ax.plot(np.asarray(e["times"]) * 1000, e["mean_uv"], color=palette[i], linewidth=2,
                    label=f"{cond} (n={e['n_trials']})")
        if self._group:
            bplots._shade_window(ax, self._group.get("window"))
        ax.axvline(0, color=bplots.TEXT_2, linewidth=0.8)
        ax.axhline(0, color=bplots.TEXT_2, linewidth=0.5)
        ax.legend(fontsize=8, frameon=False)
        bplots._style(ax, f"ERP — {r['name']}", "Time (ms)", "Amplitude (µV)")
        fig.tight_layout()
        return fig

    def _tweak(self):
        run = self._selected_result_run()
        if run is None:
            QMessageBox.information(self, "Nothing to tweak", "Run a batch first.")
            return
        self.current_run = run
        self._apply_settings(run.settings)
        self.run_name.setText(f"Run {len(self.runs) + 1}")
        self.tabs.setCurrentIndex(0)
        self._log(f"Loaded settings from “{run.name}”. Change anything and press Run Batch — "
                  f"epoch/analysis-only changes reuse the cleaned data.")

    def _save_results(self):
        run = self._selected_result_run() if self.tabs.currentIndex() != 3 else self._report_run()
        if run is None:
            QMessageBox.information(self, "No results", "Run a batch first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save results", f"{run.name}.json", "JSON (*.json)")
        if path:
            try:
                run.save_json(path)
                self._log(f"Saved {run.name} to {path}")
            except Exception as e:
                QMessageBox.critical(self, "Save error", str(e))

    def _open_results(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open saved results", "", "JSON (*.json)")
        if not path:
            return
        try:
            run = BatchRun.load_json(path)
        except Exception as e:
            QMessageBox.critical(self, "Open error", f"Could not read results:\n{e}")
            return
        if any(r.name == run.name for r in self.runs):
            run.name = f"{run.name} (loaded)"
        self.runs.append(run)
        self._add_paths(run.files)
        self._log(f"Loaded {run.name} ({len(run.results)} recordings) from {path}. "
                  f"Cleaned data is not stored in the file, so a re-run processes fully.")
        self._refresh_run_lists(select=run)
        self.tabs.setCurrentIndex(1)

    # =======================================================================
    # Compare tab
    # =======================================================================

    def _do_compare(self):
        ix, iy = self.cmp_x.currentIndex(), self.cmp_y.currentIndex()
        if not (0 <= ix < len(self.runs) and 0 <= iy < len(self.runs)):
            QMessageBox.information(self, "Compare", "You need at least one run.")
            return
        rx, ry = self.runs[ix], self.runs[iy]
        self._cmp = bproc.compare_runs(rx, ry)
        self._fill_compare(self._cmp)
        self._draw_compare_plot()

    def _fill_compare(self, cmp: Dict[str, Any]):
        e = breport._e
        gx, gy = cmp["group_x"], cmp["group_y"]
        h = [f"<h3>{e(cmp['run_x'])}  vs  {e(cmp['run_y'])}</h3>"]
        if cmp["run_x"] == cmp["run_y"]:
            h.append("<p style='color:#e65100'>Same run selected twice.</p>")
        if cmp["settings_diff"]:
            h.append("<p><b>Changed settings</b></p><ul>" +
                     "".join(f"<li>{e(d)}</li>" for d in cmp["settings_diff"]) + "</ul>")
        else:
            h.append("<p>Settings are identical.</p>")
        h.append("<table border='1' cellspacing='0' cellpadding='3'><tr><th></th>"
                 f"<th>{e(cmp['run_x'])}</th><th>{e(cmp['run_y'])}</th></tr>")

        def row(label, fx):
            h.append(f"<tr><td>{label}</td><td>{e(fx(gx))}</td><td>{e(fx(gy))}</td></tr>")
        n = breport._num
        row("Included", lambda g: g["n_included"])
        row("Conditions", lambda g: f"{g['cond_a']} vs {g['cond_b']}")
        row("Mean quality", lambda g: n(g["quality"].get("mean"), "{:.1f}"))
        row("Bad ch / file", lambda g: n(g["quality"].get("mean_bad_channels"), "{:.1f}"))
        row("ICA removed / file", lambda g: n(g["quality"].get("mean_ica_excluded"), "{:.1f}"))
        row("Trial retention", lambda g: n(g["quality"].get("mean_pct_kept"), "{:.1f}%"))
        row("Effect A−B (µV)", lambda g: n(g["window_stats"].get("mean_diff")))
        row("Paired t-test", lambda g: f"t = {n(g['window_stats'].get('t'))}, p {bproc.format_p(g['window_stats'].get('p'))}")
        row("dz", lambda g: n(g["window_stats"].get("dz")))
        h.append("</table>")
        self.cmp_summary.setHtml("".join(h))

        cols = ["File", "Score X", "Score Y", "Δ score", "Bad X", "Bad Y", "ICA X", "ICA Y",
                "% kept X", "% kept Y", "Effect X", "Effect Y", "Δ effect"]
        keys = [None, "score_x", "score_y", "d_score", "bads_x", "bads_y", "ica_x", "ica_y",
                "kept_x", "kept_y", "effect_x", "effect_y", "d_effect"]
        fmts = [None, None, None, None, None, None, None, None, "{:.1f}", "{:.1f}", "{:.2f}", "{:.2f}", "{:.2f}"]
        t = self.cmp_table
        t.setSortingEnabled(False)
        t.clear()
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setRowCount(len(cmp["rows"]))
        for i, r in enumerate(cmp["rows"]):
            t.setItem(i, 0, QTableWidgetItem(r["name"]))
            for j in range(1, len(cols)):
                item = _num_item(r[keys[j]], fmts[j])
                if keys[j].startswith("d_") and r[keys[j]] not in (None, 0):
                    item.setForeground(QColor("#1565c0"))
                t.setItem(i, j, item)
        t.setSortingEnabled(True)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

    def _draw_compare_plot(self, *_):
        if self._cmp is None:
            return
        try:
            fig = bplots.make_compare_plot(self.cmp_plot_combo.currentText(), self._cmp)
        except Exception as e:
            fig = bplots._message(f"Plot error: {e}")
        self._cmp_fig = fig
        self._show_fig(self.cmp_plot_layout, fig)

    # =======================================================================
    # Report tab
    # =======================================================================

    def _report_run(self) -> Optional[BatchRun]:
        i = self.rep_run.currentIndex()
        return self.runs[i] if 0 <= i < len(self.runs) else None

    def _report_parts(self, image_mode: str):
        run = self._report_run()
        if run is None:
            QMessageBox.information(self, "Report", "Run a batch first.")
            return None
        group = bproc.compute_group(run)
        opts = {k: cb.isChecked() for k, cb in self.rep_opts.items()}
        opts["title"] = self.rep_title.text().strip() or breport.DEFAULT_OPTIONS["title"]
        opts["author"] = self.rep_author.text().strip()
        cmp = None
        ci = self.rep_cmp.currentIndex() - 1
        if 0 <= ci < len(self.runs) and self.runs[ci] is not run:
            cmp = bproc.compare_runs(self.runs[ci], run)
        html, images = breport.build_html(run, group, opts, compare=cmp, image_mode=image_mode)
        return run, group, html, images

    def _preview_report(self):
        parts = self._report_parts("names")
        if parts is None:
            return
        _run, _g, html, images = parts
        self.rep_preview.images = images
        self.rep_preview.setHtml(html)

    def _export_html(self):
        run = self._report_run()
        if run is None:
            QMessageBox.information(self, "Report", "Run a batch first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export HTML report", f"{run.name}_report.html", "HTML (*.html)")
        if not path:
            return
        parts = self._report_parts("base64")
        if parts is None:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(parts[2])
        except Exception as e:
            QMessageBox.critical(self, "Export error", str(e))
            return
        self._log(f"Report written to {path}")
        if self.rep_open_cb.isChecked():
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        else:
            QMessageBox.information(self, "Exported", f"Report saved to:\n{path}")

    def _export_csv(self):
        run = self._report_run()
        if run is None:
            QMessageBox.information(self, "Export", "Run a batch first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", f"{run.name}_results.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            breport.export_csv(run, bproc.compute_group(run), path)
            self._log(f"CSV written to {path}")
            QMessageBox.information(self, "Exported", f"CSV saved to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Export error", str(e))

    # =======================================================================
    # Presets / navigation
    # =======================================================================

    def _save_preset(self):
        s, errors = self._read_settings()
        if errors:
            QMessageBox.critical(self, "Invalid settings", "\n".join(errors))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save settings preset", "batch_preset.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2)
            self._log(f"Preset saved to {path}")

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load settings preset", "", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._apply_settings(bproc.merge_settings(bproc.default_settings(), data))
            self._log(f"Preset loaded from {path}")
        except Exception as e:
            QMessageBox.critical(self, "Preset error", str(e))

    def _go_back(self):
        if self.on_back:
            self.on_back()
