from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)

from delay_check import __version__, utils
from delay_check.config import get_config, ConfigError
from delay_check.fileinfo import FileInfo
from delay_check.gui.summary import describe, DETECTED, NOT_CONSTANT
from delay_check.gui.worker import AnalysisWorker
from delay_check.patches import list_patches, patch_paths, write_patches
from delay_check.plan import (
    PlanError, build_plan, default_plan_path, left_by_hand, why_no_plan, write_plan,
)
from delay_check.utils import (
    AudioProcessingError, clear_cache, discard_samples, format_audio_track,
    format_size, list_audio_tracks,
)


_TAG_BASE = "border-radius: 9px; padding: 2px 10px; font-weight: bold;"
# Outline for "nothing here" (pending, not detected), filled for a finding,
# so the two read apart without relying on color.
_TAG_OUTLINE = _TAG_BASE + " border: 1px solid #898781; color: #898781;"
_TAG_STYLES = {
    DETECTED: _TAG_BASE + " background: #2a78d6; color: white;",
    NOT_CONSTANT: _TAG_BASE + " background: #b26a00; color: white;",
}

_ZONE_SIZE = 220
_ZONE_STYLE = "DropZone {{ border: 2px dashed {color}; border-radius: 12px; }}"
_ZONE_IDLE = _ZONE_STYLE.format(color="#898781")
_ZONE_ACTIVE = _ZONE_STYLE.format(color="#2a78d6")


class DropZone(QFrame):
    """Square target that takes a file either dropped on it or picked from
    the file dialog it opens when clicked.
    """
    file_chosen = Signal(Path)

    def __init__(self, filetype: str, parent=None):
        super().__init__(parent)
        self._filetype = filetype
        self.setAcceptDrops(True)
        self.setFixedSize(_ZONE_SIZE, _ZONE_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(_ZONE_IDLE)

        self._label = QLabel("Drop a file here\nor click to browse")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self._label)

    def show_file(self, path: Path):
        # Zero-width spaces let a long name without spaces wrap inside the
        # square instead of being clipped.
        name = path.name.replace(".", ".​").replace("_", "_​").replace("-", "-​")
        self._label.setText(name)
        self.setToolTip(str(path))

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or not self.rect().contains(event.pos()):
            return
        extensions = " ".join(f"*{ext}" for ext in sorted(get_config().supported_extensions))
        chosen, _ = QFileDialog.getOpenFileName(
            self.window(), f"Select {self._filetype} file", "", f"Media files ({extensions})"
        )
        if chosen:
            self.file_chosen.emit(Path(chosen))

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() for url in event.mimeData().urls()):
            self.setStyleSheet(_ZONE_ACTIVE)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.setStyleSheet(_ZONE_IDLE)

    def dropEvent(self, event):
        self.setStyleSheet(_ZONE_IDLE)
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.file_chosen.emit(paths[0])


class FilePanel(QWidget):
    """One input file: a titled drop zone, the choice of which audio track
    to analyze, and that track's description.
    """
    changed = Signal()

    def __init__(self, title: str, filetype: str, parent=None):
        super().__init__(parent)
        self._filetype = filetype
        self._path: Path | None = None

        heading = QLabel(title)
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)

        self._zone = DropZone(filetype)
        self._zone.file_chosen.connect(self.set_path)

        # Always shown, even for a single track, so it is clear which audio
        # is being analyzed. The selector stays short; the full description
        # of the chosen track goes in a label that wraps with the window.
        self._tracks = QComboBox()
        self._tracks.setFixedWidth(_ZONE_SIZE)
        self._tracks.setPlaceholderText("Audio track")
        self._tracks.setEnabled(False)
        self._tracks.currentIndexChanged.connect(self._show_track_info)
        self._track_info = QLabel()
        self._track_info.setWordWrap(True)
        self._track_info.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self._track_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # Room for two lines up front, so loading a file does not push the
        # rest of the window down.
        self._track_info.setMinimumHeight(self._track_info.fontMetrics().lineSpacing() * 2)
        self._descriptions: list[str] = []

        layout = QVBoxLayout(self)
        center = Qt.AlignmentFlag.AlignHCenter
        layout.addWidget(heading, 0, center)
        layout.addWidget(self._zone, 0, center)
        layout.addWidget(self._tracks, 0, center)
        layout.addWidget(self._track_info)

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def track_number(self) -> int:
        return self._tracks.currentIndex() + 1

    def set_path(self, path: Path):
        config = get_config()
        if not config.is_supported(path.suffix):
            QMessageBox.warning(
                self.window(), "Unsupported file",
                f"'{path.suffix}' is not supported.\n"
                f"Supported: {', '.join(sorted(config.supported_extensions))}",
            )
            return

        try:
            tracks = list_audio_tracks(FileInfo(path, self._filetype, utils.temp_dir))
        except AudioProcessingError as e:
            QMessageBox.warning(self.window(), "Could not read file", str(e))
            return

        self._path = path
        self._zone.show_file(path)
        self._descriptions = [format_audio_track(track) for track in tracks]
        self._tracks.blockSignals(True)
        self._tracks.clear()
        for i, track in enumerate(tracks, start=1):
            name = " - ".join(filter(None, [f"Track {i}", track["language"], track["title"]]))
            self._tracks.addItem(name)
            self._tracks.setItemData(i - 1, self._descriptions[i - 1], Qt.ItemDataRole.ToolTipRole)
        self._tracks.blockSignals(False)
        self._tracks.setEnabled(True)
        self._tracks.setCurrentIndex(0)
        self._show_track_info(0)
        self.changed.emit()

    def _show_track_info(self, index: int):
        if 0 <= index < len(self._descriptions):
            self._track_info.setText(self._descriptions[index])


def _analyzed_file(path: Path, filetype: str, track_number: int) -> FileInfo:
    """The name and track a plan records for a file (see plan.build_plan)."""
    info = FileInfo(path, filetype, path.parent)
    info.track_index = track_number
    return info


_PATCHES_TIP = "The scenes to take from the reference and where they go, as labels for Audacity"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{get_config().app_name} {__version__}")
        self.resize(760, 640)
        self._worker: AnalysisWorker | None = None
        self._result = None
        self._details_dialog = None
        # The files and tracks the current result comes from: the panels
        # may change after the analysis, the plan must not.
        self._analyzed: tuple[FileInfo, FileInfo] | None = None

        self._ref = FilePanel("Reference", "reference")
        self._dub = FilePanel("Dubbed", "dubbed")
        self._ref.changed.connect(self._on_files_changed)
        self._dub.changed.connect(self._on_files_changed)
        files = QHBoxLayout()
        files.addWidget(self._ref, 1)
        files.addWidget(self._dub, 1)

        # One row per diagnosis, always in this order (see summary.describe):
        # name, tag, key figure.
        checklist = QGroupBox("Result")
        checklist_grid = QGridLayout(checklist)
        checklist_grid.setColumnStretch(2, 1)
        checklist_grid.setHorizontalSpacing(12)
        self._check_rows: list[tuple[QLabel, QLabel]] = []
        for row, name in enumerate(("Constant delay", "Timebase drift", "Progressive delay")):
            tag = QLabel()
            tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tag.setMinimumWidth(96)
            value = QLabel()
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            checklist_grid.addWidget(QLabel(name), row, 0)
            checklist_grid.addWidget(tag, row, 1)
            checklist_grid.addWidget(value, row, 2)
            self._check_rows.append((tag, value))
        self._reset_checklist()

        self._analyze = QPushButton("Analyze")
        self._analyze.setEnabled(False)
        self._analyze.clicked.connect(self._on_analyze_clicked)
        # Only for two versions of a film, where Analyze stops at the verdict.
        self._analyze_versions = QPushButton("Analyze versions")
        self._analyze_versions.setToolTip(
            "A guide to each change between the two versions; takes minutes on a long film"
        )
        self._analyze_versions.setVisible(False)
        self._analyze_versions.clicked.connect(self._on_analyze_versions)
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        self._status = QLabel("Select a reference and a dubbed file.")
        run = QHBoxLayout()
        run.addWidget(self._analyze)
        run.addWidget(self._analyze_versions)
        run.addWidget(self._progress, 1)
        run.addWidget(self._status)
        # The main window only states the verdict; the per-window data lives
        # in a separate window opened from here.
        self._show_details = QPushButton("Details...")
        self._show_details.setToolTip("Window list and waveform comparison")
        self._show_details.setEnabled(False)
        self._show_details.clicked.connect(self._open_details)
        run.addWidget(self._show_details)
        self._export_plan = QPushButton("Export plan...")
        self._export_plan.setToolTip("What delay-sync has to do to the dub, as a file it applies")
        self._export_plan.setEnabled(False)
        self._export_plan.clicked.connect(self._on_export_plan)
        run.addWidget(self._export_plan)
        self._export_patches = QPushButton("Export patches...")
        self._export_patches.setToolTip(_PATCHES_TIP)
        self._export_patches.setEnabled(False)
        self._export_patches.clicked.connect(self._on_export_patches)
        run.addWidget(self._export_patches)

        self._headline = QLabel()
        font = self._headline.font()
        font.setPointSizeF(font.pointSizeF() * 1.5)
        font.setBold(True)
        self._headline.setFont(font)
        self._headline.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._details = QLabel()
        self._details.setWordWrap(True)
        self._details.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self._settings = QGroupBox("Settings")
        self._keep_cache = QCheckBox("Keep extracted audio in cache")
        self._keep_cache.setToolTip(
            "Reuses the extracted audio the next time the same file is analyzed.\n"
            "When off, it is deleted as soon as each analysis ends."
        )
        self._keep_cache.setChecked(get_config().keep_cache)
        self._keep_cache.toggled.connect(self._on_keep_cache_toggled)
        clear = QPushButton("Clear cache")
        clear.clicked.connect(self._on_clear_cache)
        self._cache_status = QLabel()
        settings_row = QHBoxLayout(self._settings)
        settings_row.addWidget(self._keep_cache)
        settings_row.addStretch(1)
        settings_row.addWidget(self._cache_status)
        settings_row.addWidget(clear)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(files)
        layout.addLayout(run)
        layout.addWidget(self._headline)
        layout.addWidget(checklist)
        layout.addWidget(self._details, 1)
        layout.addWidget(self._settings)
        self.setCentralWidget(central)

    def _set_tag(self, tag: QLabel, text: str):
        tag.setText(text)
        tag.setStyleSheet(_TAG_STYLES.get(text, _TAG_OUTLINE))

    def _reset_checklist(self):
        for tag, value in self._check_rows:
            self._set_tag(tag, "Pending")
            value.clear()

    def _set_running(self, running: bool):
        self._ref.setEnabled(not running)
        self._dub.setEnabled(not running)
        # Clearing the cache mid-run would delete the samples being read.
        self._settings.setEnabled(not running)
        ready = self._ref.path is not None and self._dub.path is not None
        # The same button starts the analysis and, while it runs, cancels it.
        self._analyze.setText("Cancel" if running else "Analyze")
        self._analyze.setEnabled(running or ready)

    def _on_keep_cache_toggled(self, keep: bool):
        try:
            get_config().set_keep_cache(keep)
        except ConfigError as e:
            QMessageBox.warning(self, "Could not save setting", str(e))
            self._keep_cache.blockSignals(True)
            self._keep_cache.setChecked(not keep)
            self._keep_cache.blockSignals(False)

    def _on_clear_cache(self):
        removed, freed = clear_cache()
        if removed:
            self._cache_status.setText(f"Removed {removed} file(s), {format_size(freed)} freed.")
        else:
            self._cache_status.setText("Cache is already empty.")

    def _on_files_changed(self):
        # It goes on from the last result, which is of the files before.
        self._analyze_versions.setVisible(False)
        self._set_running(False)
        if self._analyze.isEnabled():
            self._status.setText("Ready.")

    def _on_analyze_clicked(self):
        if self._worker is None:
            self._start()
        else:
            self._cancel()

    def _on_analyze_versions(self):
        self._start(self._result)

    def _cancel(self):
        # Takes effect within moments during extraction (ffmpeg is killed)
        # and at the end of the current window during the analysis.
        self._worker.requestInterruption()
        self._analyze.setEnabled(False)
        self._status.setText("Cancelling...")

    def _release_result(self, keep_samples: bool = False):
        """Drops the current result: closes its details window and, with
        keep_cache off, deletes the samples that were kept for it, unless
        the next analysis reads them.
        """
        if self._details_dialog is not None:
            self._details_dialog.close()
            self._details_dialog = None
        if self._result is not None and not keep_samples and not get_config().keep_cache:
            discard_samples(self._result.ref_sample, self._result.dub_sample)
        self._result = None
        self._analyzed = None
        self._analyze_versions.setVisible(False)
        self._show_details.setEnabled(False)
        self._export_plan.setEnabled(False)
        self._export_patches.setEnabled(False)

    def _open_details(self):
        # Imported on first use: pyqtgraph is only needed for this window.
        from delay_check.gui.details import DetailsDialog

        if self._details_dialog is None:
            self._details_dialog = DetailsDialog(self._result, self)
        self._details_dialog.show()
        self._details_dialog.raise_()
        self._details_dialog.activateWindow()

    def _on_export_plan(self):
        ref, dub = self._analyzed
        try:
            plan = build_plan(self._result, ref, dub)
        except PlanError as e:
            QMessageBox.information(self, "No plan", str(e))
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export plan for delay-sync", str(default_plan_path(dub)), "Plan (*.json)",
        )
        if not chosen:
            return
        try:
            path = write_plan(plan, Path(chosen))
        except OSError as e:
            QMessageBox.warning(self, "Could not write the plan", str(e))
            return
        count = left_by_hand(plan)
        self._status.setText(
            f"Plan written: {path.name}"
            + (f" ({count} thing{'' if count == 1 else 's'} to do by hand first)" if count else "")
        )

    def _on_export_patches(self):
        _, dub = self._analyzed
        folder = QFileDialog.getExistingDirectory(
            self, "Folder for the patches", str(dub.path.parent),
        )
        if not folder:
            return
        paths = patch_paths(dub, Path(folder))
        existing = [path.name for path in paths if path.exists()]
        if existing and QMessageBox.question(
            self, "Replace the files?", "Already there:\n" + "\n".join(existing),
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            write_patches(self._result, paths)
        except OSError as e:
            QMessageBox.warning(self, "Could not write the patches", str(e))
            return
        self._status.setText(f"Patches written: {len(paths)} files")

    def _start(self, previous=None):
        """previous: the result to go on from (see AnalysisWorker)."""
        self._release_result(keep_samples=previous is not None)
        self._reset_checklist()
        self._headline.clear()
        self._details.clear()
        self._set_running(True)
        # Sample extraction with ffmpeg reports no progress, so the bar
        # stays indeterminate until the first window comes back.
        self._progress.setRange(0, 0)
        self._status.setText("Generating audio samples...")

        self._worker = AnalysisWorker(
            self._ref.path, self._ref.track_number,
            self._dub.path, self._dub.track_number, self, previous,
        )
        self._analyzed = (
            _analyzed_file(self._ref.path, "reference", self._ref.track_number),
            _analyzed_file(self._dub.path, "dubbed", self._dub.track_number),
        )
        self._worker.window_done.connect(self._on_window)
        self._worker.stage.connect(self._on_stage)
        self._worker.succeeded.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_window(self, index: int, total: int, segment: dict):
        self._progress.setRange(0, total)
        self._progress.setValue(index)
        self._status.setText(f"Analyzed window {index} of {total}")

    def _on_stage(self, message: str):
        # These stages report no progress of their own: a busy bar shows
        # the analysis is still running.
        self._progress.setRange(0, 0)
        self._status.setText(message)

    def _on_result(self, result):
        self._result = result
        self._show_details.setEnabled(True)
        self._analyze_versions.setVisible(result.at_a_glance)
        no_plan = why_no_plan(result)
        self._export_plan.setEnabled(no_plan is None)
        self._export_plan.setToolTip(
            "What delay-sync has to do to the dub, as a file it applies"
            if no_plan is None else f"No plan: {no_plan}."
        )
        has_patches = bool(list_patches(result))
        self._export_patches.setEnabled(has_patches)
        self._export_patches.setToolTip(
            _PATCHES_TIP if has_patches
            else "No patches: the scenes were not looked for."
            if result.at_a_glance
            else "No patches: no jump is a scene only the reference has."
        )
        summary = describe(result)
        self._headline.setText(summary.headline)
        for (tag, value), check in zip(self._check_rows, summary.checks):
            self._set_tag(tag, check.tag)
            value.setText(check.value)
        self._details.setText("\n".join(summary.details))
        self._status.setText("Done." if summary.ok else "Done, with warnings.")
        # The last stage left the bar busy: show it complete.
        self._progress.setRange(0, 1)
        self._progress.setValue(1)

    def _on_failed(self, message: str):
        self._headline.setText("Analysis failed")
        self._details.setText(message)
        self._status.setText("Failed.")

    def _on_cancelled(self):
        self._status.setText("Cancelled.")

    def _on_finished(self):
        self._worker = None
        if self._progress.maximum() == 0:
            self._progress.setRange(0, 1)
            self._progress.setValue(0)
        self._set_running(False)

    def closeEvent(self, event):
        if self._worker is not None:
            # Closing cancels the analysis. The thread has to end before the
            # window is destroyed, so hide first and wait out of sight.
            self._worker.requestInterruption()
            self.hide()
            self._worker.wait()
        self._release_result()
        event.accept()
