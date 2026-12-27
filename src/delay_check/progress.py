"""The line that shows, in a terminal, what the analysis is doing.

There is only one: it is drawn over itself while the analysis runs and
erased when it ends, so what is left on the screen is the result.
"""
import itertools
import shutil
import sys
import threading
import time

REFRESH_SEC = 0.1
BAR_CELLS = 24
# With and without a console that can show the blocks.
_BARS = ("\u2588\u2591", "#-")


def clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def _bar_characters(stream) -> str:
    for characters in _BARS:
        try:
            characters.encode(getattr(stream, "encoding", None) or "ascii")
            return characters
        except (UnicodeEncodeError, LookupError):
            continue
    return _BARS[-1]


class Progress:
    """Used as `with Progress() as progress`; stage() and window() are the
    analysis' on_stage and on_window (see api.run).

    A thread of its own draws the line, so it keeps moving whatever the
    analysis does. When the output is not a terminal (a file, a pipe) there
    is nothing to draw over: each stage is written once, on its own line.
    """

    def __init__(self, stream=None):
        self._stream = stream if stream is not None else sys.stdout
        self._live = self._stream is not None and self._stream.isatty()
        self._full, self._empty = _bar_characters(self._stream)
        self._text = ""
        self._windows = None
        self._drawn = 0
        self._spinner = itertools.cycle("|/-\\")
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._keep_drawing, daemon=True)
        self._started = time.monotonic()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started

    def __enter__(self):
        if self._live:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._live:
            self._done.set()
            self._thread.join()
            self._write("")

    def stage(self, text: str) -> None:
        with self._lock:
            self._text, self._windows = text.rstrip("."), None
        if not self._live and self._stream is not None:
            print(f" {text}", file=self._stream)

    def window(self, index: int, total: int, segment: dict) -> None:
        with self._lock:
            self._text, self._windows = "Measuring the delay", (index, total)

    def line(self) -> str:
        """What is drawn now."""
        with self._lock:
            text, windows = self._text, self._windows
        parts = [f" {next(self._spinner)} {text}"]
        if windows is not None:
            index, total = windows
            full = BAR_CELLS * index // max(total, 1)
            parts.append(self._full * full + self._empty * (BAR_CELLS - full))
            parts.append(f"window {index} of {total}")
        parts.append(clock(self.elapsed))
        return "  ".join(parts)

    def _keep_drawing(self) -> None:
        while True:
            if self._text:
                self._write(self.line())
            if self._done.wait(REFRESH_SEC):
                return

    def _write(self, line: str) -> None:
        # Cut to the width of the terminal: a line that wraps can no longer
        # be drawn over. Blanks cover what is left of a longer one before.
        line = line[:max(shutil.get_terminal_size().columns - 1, 1)]
        blank = " " * max(self._drawn - len(line), 0)
        self._stream.write(f"\r{line}{blank}" + ("" if line else "\r"))
        self._stream.flush()
        self._drawn = len(line)
