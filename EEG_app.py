from PySide6.QtWidgets import QMainWindow, QStackedWidget
from PySide6.QtCore import Qt
from analysis_widget import AnalysisWidget
from automate_panel import AutomatePanel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EEG Analysis Tool")

        # Page 0: single-file analysis (unchanged). Page 1: batch automation.
        self.stack = QStackedWidget()
        self.analysis_widget = AnalysisWidget()
        self.automate_panel = AutomatePanel(on_back=self.show_analysis)
        self.analysis_widget.on_automate = self.show_automate
        self.stack.addWidget(self.analysis_widget)
        self.stack.addWidget(self.automate_panel)
        self.setCentralWidget(self.stack)

    def show_automate(self):
        self.stack.setCurrentWidget(self.automate_panel)
        self.setWindowTitle("EEG Analysis Tool — Batch Automation")

    def show_analysis(self):
        self.stack.setCurrentWidget(self.analysis_widget)
        self.setWindowTitle("EEG Analysis Tool")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.isFullScreen():
            self.showMaximized()
        super().keyPressEvent(event)
