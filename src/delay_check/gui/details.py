import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from delay_check.api import AnalysisResult
from delay_check.gui.windows import (
    WHOLE_COLUMNS, WINDOW_COLUMNS, load_comparison, load_envelope, whole_audio_row,
    window_rows,
)
from delay_check.utils import AudioProcessingError, ms_to_timestamp, sec_to_ms


# Waveform colors as (on a light background, on a dark background).
_REF_COLORS = ("#2a78d6", "#5aa5f5")
_DUB_COLORS = ("#b26a00", "#e89a2e")

_AS_IS = "Compare as is"
_ALIGNED = "Compare with measured delay"


class _TimestampAxis(pg.AxisItem):
    """Bottom axis labelled with file timestamps, like the window list."""

    def tickStrings(self, values, scale, spacing):
        return [ms_to_timestamp(sec_to_ms(value)) for value in values]


class _EnvelopeLoader(QThread):
    """Reads both whole samples off the GUI thread: they are hundreds of MB
    for a full episode, too slow to load while the window is opening.
    """
    loaded = Signal(object, object)
    failed = Signal(str)

    def __init__(self, result: AnalysisResult, parent=None):
        super().__init__(parent)
        self._result = result

    def run(self):
        try:
            ref = load_envelope(self._result.ref_sample, self.isInterruptionRequested)
            dub = load_envelope(self._result.dub_sample, self.isInterruptionRequested)
        except AudioProcessingError as e:
            self.failed.emit(str(e))
            return
        if ref is not None and dub is not None:
            self.loaded.emit(ref, dub)


class DetailsDialog(QDialog):
    """From top to bottom: the whole audio as a one-row list with its
    controls, the list of analyzed windows with the controls for the
    selected one, and a single pair of plots (reference above dubbed) shared
    by both.

    The plots show one thing at a time: the whole audio after selecting its
    row or pressing one of its buttons, or a window after selecting it in
    the list. The highlighted row and the pressed button are always the ones
    that match what is drawn. "As is" shows the
    files as they are; "with measured delay" shifts the dubbed audio by the
    file's constant delay (whole audio) or the window's own delay (window).
    """

    def __init__(self, result: AnalysisResult, parent=None):
        super().__init__(parent)
        self._result = result
        # (ref, dub) outlines of the whole audio once loaded, or the error
        # message if they could not be.
        self._envelopes = None
        self._envelope_error = None
        # What the plots show: the whole audio or the selected window, and
        # for each of the two whether the dubbed audio is shifted.
        self._showing_whole = True
        self._whole_aligned = False
        self._window_aligned = False
        # What the plots currently hold ("whole" or a window's row), so that
        # switching between "as is" and "measured delay" on the same thing
        # keeps the zoom instead of going back to the full span.
        self._drawn = None
        self._view_before = None

        self.setWindowTitle("Analysis details")
        # A normal window rather than a fixed dialog: it can be minimized,
        # maximized and resized, and its contents follow.
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(520, 540)
        self.resize(900, 800)

        # ---- whole audio: its own section, apart from the windows
        self._whole_as_is = self._mode_button(_AS_IS, lambda: self._show_whole(False))
        self._whole_aligned_button = self._mode_button(
            _ALIGNED, lambda: self._show_whole(True)
        )
        if result.delay_ms is None:
            # Shifting the whole file only makes sense with one delay that
            # holds for all of it.
            self._whole_aligned_button.setEnabled(False)
            self._whole_aligned_button.setToolTip(
                "No constant delay was found, so there is no single delay to "
                "shift the whole audio by. Compare the windows one by one below."
            )

        # Its own one-row list, kept apart from the windows below.
        self._whole_table = self._make_table(WHOLE_COLUMNS, [whole_audio_row(result)])
        self._whole_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._whole_table.setFixedHeight(
            self._whole_table.horizontalHeader().sizeHint().height()
            + self._whole_table.rowHeight(0) + 2 * self._whole_table.frameWidth()
        )
        self._whole_table.itemSelectionChanged.connect(self._on_whole_selected)

        whole_row = QHBoxLayout()
        whole_row.addWidget(self._whole_as_is)
        whole_row.addWidget(self._whole_aligned_button)
        whole_row.addStretch(1)
        whole = QGroupBox("Whole audio")
        whole_layout = QVBoxLayout(whole)
        whole_layout.addWidget(self._whole_table)
        whole_layout.addLayout(whole_row)

        # ---- windows
        self._table = self._make_table(WINDOW_COLUMNS, window_rows(result))
        self._table.setMinimumHeight(90)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)

        self._window_as_is = self._mode_button(_AS_IS, lambda: self._show_window(False))
        self._window_aligned_button = self._mode_button(
            _ALIGNED, lambda: self._show_window(True)
        )
        window_row = QHBoxLayout()
        window_row.addWidget(self._window_as_is)
        window_row.addWidget(self._window_aligned_button)
        window_row.addStretch(1)

        windows = QGroupBox("Windows")
        windows_layout = QVBoxLayout(windows)
        windows_layout.addWidget(self._table, 1)
        windows_layout.addLayout(window_row)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(whole)
        controls_layout.addWidget(windows, 1)

        # ---- the one pair of plots
        self._caption = QLabel()
        self._caption.setWordWrap(True)
        self._ref_plot, self._ref_curve = self._make_plot()
        self._dub_plot, self._dub_curve = self._make_plot()
        # Zooming or panning one moves the other, so the same instant always
        # sits directly above/below.
        self._dub_plot.setXLink(self._ref_plot)

        plots = QWidget()
        plots_layout = QVBoxLayout(plots)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.addWidget(self._caption)
        plots_layout.addWidget(self._ref_plot, 1)
        plots_layout.addWidget(self._dub_plot, 1)

        # The divider between the controls and the waveforms can be dragged.
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(controls)
        splitter.addWidget(plots)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setChildrenCollapsible(False)
        # Starting split; the stretch factors above share out any resize.
        splitter.setSizes([380, 420])

        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        self._apply_theme()

        self._loader = _EnvelopeLoader(result, self)
        self._loader.loaded.connect(self._on_envelope_ready)
        self._loader.failed.connect(self._on_envelope_failed)
        self._loader.start()

        # Open on the whole audio.
        self._refresh()

    def _make_table(self, columns: list[str], rows: list[list[str]]) -> QTableWidget:
        table = QTableWidget(len(rows), len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, cells in enumerate(rows):
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row, column, item)
        return table

    def _mode_button(self, text: str, on_click) -> QPushButton:
        # Checkable only to show which comparison is on screen; the checks
        # are set in _refresh, never left to the click itself.
        button = QPushButton(text)
        button.setCheckable(True)
        button.clicked.connect(on_click)
        return button

    def _make_plot(self):
        plot = pg.PlotWidget(axisItems={"bottom": _TimestampAxis(orientation="bottom")})
        # The wheel and drag only move through time; amplitude is fitted to
        # each waveform when it is loaded (see _draw).
        plot.setMouseEnabled(x=True, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        curve = plot.plot()
        # A window is millions of samples: draw only what is in view, as
        # min/max peaks at the current zoom.
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        return plot, curve

    def _apply_theme(self):
        """Colors the plots from the current palette. pyqtgraph does not
        follow the system theme by itself, so this runs again whenever the
        palette changes (see changeEvent).
        """
        palette = self.palette()
        background = palette.color(QPalette.ColorRole.Base)
        text = palette.color(QPalette.ColorRole.WindowText)
        dark = background.lightness() < 128

        for plot, curve, title, colors in (
            (self._ref_plot, self._ref_curve, "Reference", _REF_COLORS),
            (self._dub_plot, self._dub_curve, "Dubbed", _DUB_COLORS),
        ):
            plot.setBackground(background)
            plot.setTitle(title, color=text)
            for side in ("left", "bottom"):
                plot.getAxis(side).setPen(text)
                plot.getAxis(side).setTextPen(text)
            curve.setPen(pg.mkPen(colors[dark]))

    def changeEvent(self, event):
        super().changeEvent(event)
        # Switching the system between light and dark while this is open.
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "_dub_curve"):
            self._apply_theme()

    def _stop_loader(self):
        # The loader reads the samples, which may be deleted right after
        # this window closes: it has to be finished first.
        self._loader.requestInterruption()
        self._loader.wait()

    def done(self, result):
        self._stop_loader()
        super().done(result)

    def closeEvent(self, event):
        self._stop_loader()
        super().closeEvent(event)

    # ---- what to show

    def _selected_row(self) -> int | None:
        rows = self._table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def _show_whole(self, aligned: bool):
        self._showing_whole = True
        self._whole_aligned = aligned
        # The window list keeps nothing highlighted while the plots show the
        # whole audio, so the two are never mistaken for each other.
        self._table.blockSignals(True)
        self._table.clearSelection()
        self._table.blockSignals(False)
        self._refresh()

    def _on_whole_selected(self):
        if self._whole_table.selectionModel().hasSelection():
            self._show_whole(self._whole_aligned)

    def _show_window(self, aligned: bool):
        self._window_aligned = aligned
        self._showing_whole = False
        self._refresh()

    def _on_selection_changed(self):
        if self._selected_row() is not None:
            self._showing_whole = False
        self._refresh()

    def _on_envelope_ready(self, ref, dub):
        self._envelopes = (ref, dub)
        if self._showing_whole:
            self._refresh()

    def _on_envelope_failed(self, message: str):
        self._envelope_error = message
        if self._showing_whole:
            self._refresh()

    def _refresh(self):
        row = self._selected_row()
        whole = self._showing_whole
        # Read before drawing: new data and limits can move the view.
        self._view_before = self._ref_plot.viewRange()[0]

        # Only one of the two lists is highlighted: the one being drawn.
        self._whole_table.blockSignals(True)
        if whole:
            self._whole_table.selectRow(0)
        else:
            self._whole_table.clearSelection()
        self._whole_table.blockSignals(False)

        self._whole_as_is.setChecked(whole and not self._whole_aligned)
        self._whole_aligned_button.setChecked(whole and self._whole_aligned)
        # The window buttons need a window to act on.
        for button, aligned in (
            (self._window_as_is, False), (self._window_aligned_button, True),
        ):
            button.setEnabled(row is not None)
            button.setChecked(not whole and row is not None and self._window_aligned == aligned)

        if whole:
            self._draw_whole_audio()
        elif row is None:
            self._clear("Select a window to compare its waveforms.")
        else:
            self._draw_window(row)

    # ---- drawing

    def _clear(self, caption: str):
        """Empties the plots: they never keep a previous comparison."""
        self._drawn = None
        self._ref_curve.clear()
        self._dub_curve.clear()
        self._caption.setText(caption)

    def _draw(self, plot, curve, times, audio, start: float, end: float):
        curve.setData(times, audio)
        plot.setLimits(xMin=start, xMax=end)
        # Fitted to this waveform's own peak, so a quiet track is still
        # readable: the two plots compare shape and timing, not loudness.
        peak = float(abs(audio).max()) if len(audio) else 0.0
        peak = peak or 1.0
        plot.setYRange(-peak, peak, padding=0.05)

    def _fit_time(self, subject, start: float, end: float):
        """Shows the full span of something newly drawn, but keeps the
        current zoom when the same thing is drawn again in the other mode.
        """
        if subject == self._drawn:
            low = max(self._view_before[0], start)
            high = min(self._view_before[1], end)
            if high > low:
                self._ref_plot.setXRange(low, high, padding=0)
                return
        self._drawn = subject
        self._ref_plot.setXRange(start, end, padding=0)

    def _draw_whole_audio(self):
        if self._envelope_error is not None:
            self._clear(
                f"Could not load the audio ({self._envelope_error}). If the cache "
                "was cleared, run the analysis again."
            )
            return
        if self._envelopes is None:
            self._clear("Loading the whole audio...")
            return

        (ref_time, ref_peaks), (dub_time, dub_peaks) = self._envelopes
        shift = self._result.delay_ms / 1000.0 if self._whole_aligned else 0.0

        start = min(0.0, shift)
        end = max(ref_time[-1], dub_time[-1] + shift)
        self._draw(self._ref_plot, self._ref_curve, ref_time, ref_peaks, start, end)
        self._draw(self._dub_plot, self._dub_curve, dub_time + shift, dub_peaks, start, end)
        self._fit_time("whole", start, end)

        if self._whole_aligned:
            self._caption.setText(
                f"Whole audio: dubbed shifted by {self._result.delay_ms:+d} ms "
                "(the constant delay)."
            )
        else:
            self._caption.setText("Whole audio: both as they are in the files.")

    def _draw_window(self, row: int):
        segment = self._result.segments[row]
        start, end = segment["StartSec"], segment["EndSec"]

        try:
            comparison = load_comparison(self._result, segment, self._window_aligned)
        except AudioProcessingError as e:
            self._clear(
                f"Could not load the audio ({e}). If the cache was cleared, "
                "run the analysis again."
            )
            return

        self._draw(
            self._ref_plot, self._ref_curve, comparison.ref_time, comparison.ref_audio, start, end
        )
        self._draw(
            self._dub_plot, self._dub_curve, comparison.dub_time, comparison.dub_audio, start, end
        )
        self._fit_time(row, start, end)

        if self._window_aligned:
            self._caption.setText(
                f"Window {row + 1}: dubbed shifted by {segment['Delay']:+d} ms "
                "(its measured delay)."
            )
        else:
            self._caption.setText(f"Window {row + 1}: both as they are in the files.")
