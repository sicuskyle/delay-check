import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from delay_check.api import AnalysisResult
from delay_check.gui.windows import WINDOW_COLUMNS, load_comparison, window_rows
from delay_check.utils import AudioProcessingError, ms_to_timestamp, sec_to_ms


_REF_COLOR = "#2a78d6"
_DUB_COLOR = "#b26a00"


class _TimestampAxis(pg.AxisItem):
    """Bottom axis labelled with file timestamps, like the window list."""

    def tickStrings(self, values, scale, spacing):
        return [ms_to_timestamp(sec_to_ms(value)) for value in values]


class DetailsDialog(QDialog):
    """The analyzed windows as a list, and for the selected one the
    reference waveform above the dubbed one, either as they are in the
    files or with the dubbed audio shifted by that window's measured delay.
    The waveforms always belong to the selected row: picking another one
    redraws them in the mode currently chosen.
    """

    def __init__(self, result: AnalysisResult, parent=None):
        super().__init__(parent)
        self._result = result
        self.setWindowTitle("Analysis details")
        # A normal window rather than a fixed dialog: it can be minimized,
        # maximized and resized, and its contents follow.
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(520, 420)
        self.resize(900, 720)

        rows = window_rows(result)
        self._table = QTableWidget(len(rows), len(WINDOW_COLUMNS))
        self._table.setHorizontalHeaderLabels(WINDOW_COLUMNS)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, cells in enumerate(rows):
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._table.setItem(row, column, item)
        self._table.setMinimumHeight(110)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)

        # The two buttons are the comparison mode: one is always pressed,
        # and it applies to whichever window is selected.
        self._as_is = QPushButton("Compare as is")
        self._aligned = QPushButton("Compare with measured delay")
        modes = QButtonGroup(self)
        for button in (self._as_is, self._aligned):
            button.setCheckable(True)
            modes.addButton(button)
        self._as_is.setChecked(True)
        modes.buttonClicked.connect(self._compare)
        self._caption = QLabel("Select a window to compare its waveforms.")
        self._caption.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self._as_is)
        buttons.addWidget(self._aligned)
        buttons.addWidget(self._caption, 1)

        self._ref_plot, self._ref_curve = self._make_plot("Reference", _REF_COLOR)
        self._dub_plot, self._dub_curve = self._make_plot("Dubbed", _DUB_COLOR)
        # Zooming or panning one moves the other, so the same instant always
        # sits directly above/below.
        self._dub_plot.setXLink(self._ref_plot)

        comparison = QWidget()
        comparison_layout = QVBoxLayout(comparison)
        comparison_layout.setContentsMargins(0, 0, 0, 0)
        comparison_layout.addLayout(buttons)
        comparison_layout.addWidget(self._ref_plot, 1)
        comparison_layout.addWidget(self._dub_plot, 1)

        # The divider between the list and the waveforms can be dragged.
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._table)
        splitter.addWidget(comparison)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setChildrenCollapsible(False)
        # Start with the list tall enough for its rows; the stretch factors
        # above then share out any resize.
        splitter.setSizes([240, 480])

        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

    def _make_plot(self, title: str, color: str):
        palette = self.palette()
        text = palette.color(QPalette.ColorRole.WindowText)
        plot = pg.PlotWidget(axisItems={"bottom": _TimestampAxis(orientation="bottom")})
        plot.setBackground(palette.color(QPalette.ColorRole.Base))
        plot.setTitle(title, color=text)
        for side in ("left", "bottom"):
            plot.getAxis(side).setPen(text)
            plot.getAxis(side).setTextPen(text)
        # The wheel and drag only move through time; amplitude is fitted to
        # each waveform when it is loaded (see _show).
        plot.setMouseEnabled(x=True, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        curve = plot.plot(pen=pg.mkPen(color))
        # A window is millions of samples: draw only what is in view, as
        # min/max peaks at the current zoom.
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        return plot, curve

    def _show(self, plot, curve, times, audio, segment: dict):
        curve.setData(times, audio)
        plot.setLimits(xMin=segment["StartSec"], xMax=segment["EndSec"])
        # Fitted to this waveform's own peak, so a quiet track is still
        # readable: the two plots compare shape and timing, not loudness.
        peak = float(abs(audio).max()) if len(audio) else 0.0
        peak = peak or 1.0
        plot.setYRange(-peak, peak, padding=0.05)

    def _selected_row(self) -> int | None:
        rows = self._table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def _on_selection_changed(self):
        self._compare()

    def _compare(self, *_):
        row = self._selected_row()
        if row is None:
            # Nothing selected: never leave another window's waveform up.
            self._ref_curve.clear()
            self._dub_curve.clear()
            self._caption.setText("Select a window to compare its waveforms.")
            return
        segment = self._result.segments[row]
        aligned = self._aligned.isChecked()

        try:
            comparison = load_comparison(self._result, segment, aligned)
        except AudioProcessingError as e:
            self._ref_curve.clear()
            self._dub_curve.clear()
            self._caption.setText(
                f"Could not load the audio ({e}). If the cache was cleared, "
                "run the analysis again."
            )
            return

        self._show(
            self._ref_plot, self._ref_curve, comparison.ref_time, comparison.ref_audio, segment
        )
        self._show(
            self._dub_plot, self._dub_curve, comparison.dub_time, comparison.dub_audio, segment
        )
        self._ref_plot.setXRange(segment["StartSec"], segment["EndSec"], padding=0)

        if aligned:
            self._caption.setText(
                f"Window {row + 1}: dubbed shifted by {segment['Delay']:+d} ms "
                "(its measured delay)."
            )
        else:
            self._caption.setText(f"Window {row + 1}: both as they are in the files.")
