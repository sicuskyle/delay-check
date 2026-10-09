import asyncio
import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from delay_check.api import analyze
from delay_check.utils import check_file, FileValidationError, AudioProcessingError


class AnalysisWorker(QThread):
    """Runs one analysis off the GUI thread. The pipeline is asyncio-based,
    so it gets its own event loop here; results come back as queued signals.
    """
    window_done = Signal(int, int, dict)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, ref_path: Path, ref_track: int, dub_path: Path, dub_track: int,
                 parent=None):
        super().__init__(parent)
        self._ref_path = ref_path
        self._ref_track = ref_track
        self._dub_path = dub_path
        self._dub_track = dub_track

    def run(self):
        try:
            ref_info = check_file(self._ref_path, "reference", self._ref_track)
            dub_info = check_file(self._dub_path, "dubbed", self._dub_track)
            result = asyncio.run(
                analyze(ref_info, dub_info, on_window=self.window_done.emit)
            )
        except (FileValidationError, AudioProcessingError) as e:
            logging.error(f"Delay check failed: {e}")
            self.failed.emit(str(e))
            return
        except Exception as e:
            logging.exception("Unexpected error during delay check")
            self.failed.emit(f"Unexpected error: {e}")
            return

        self.succeeded.emit(result)
