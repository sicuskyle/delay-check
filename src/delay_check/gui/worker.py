import asyncio
import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from delay_check.api import AnalysisResult, analyze
from delay_check.commons import AnalysisCancelled
from delay_check.utils import check_file, FileValidationError, AudioProcessingError


class AnalysisWorker(QThread):
    """Runs one analysis off the GUI thread. The pipeline is asyncio-based,
    so it gets its own event loop here; results come back as queued signals.
    Cancel it with requestInterruption(): the pipeline polls for it.

    With previous, a result that stopped at two versions of a film (see
    api.run), it goes on from its windows and looks at them in detail.
    """
    window_done = Signal(int, int, dict)
    # A stage without windows started (see api.analyze); the message to show.
    stage = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, ref_path: Path, ref_track: int, dub_path: Path, dub_track: int,
                 parent=None, previous: AnalysisResult | None = None):
        super().__init__(parent)
        self._ref_path = ref_path
        self._ref_track = ref_track
        self._dub_path = dub_path
        self._dub_track = dub_track
        self._previous = previous

    def run(self):
        previous = self._previous
        try:
            ref_info = check_file(self._ref_path, "reference", self._ref_track)
            dub_info = check_file(self._dub_path, "dubbed", self._dub_track)
            result = asyncio.run(
                analyze(
                    ref_info, dub_info, on_window=self.window_done.emit,
                    should_stop=self.isInterruptionRequested,
                    # The details window reads the samples after the
                    # analysis; MainWindow deletes them when keep_cache is off.
                    keep_samples=True,
                    on_stage=self.stage.emit,
                    versions_detail=previous is not None,
                    measured=(
                        None if previous is None else (previous.segments, previous.speed)
                    ),
                )
            )
        except AnalysisCancelled:
            logging.info("Delay check cancelled by user")
            self.cancelled.emit()
            return
        except (FileValidationError, AudioProcessingError) as e:
            logging.error(f"Delay check failed: {e}")
            self.failed.emit(str(e))
            return
        except Exception as e:
            logging.exception("Unexpected error during delay check")
            self.failed.emit(f"Unexpected error: {e}")
            return

        self.succeeded.emit(result)
