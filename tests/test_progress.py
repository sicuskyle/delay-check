import io
import time

from delay_check import progress
from delay_check.progress import Progress, clock


class _Terminal(io.StringIO):
    """Keeps every write, and what a terminal would be showing."""

    def __init__(self, encoding="utf-8", tty=True):
        super().__init__()
        self._encoding, self._tty = encoding, tty
        self.widest = 0

    @property
    def encoding(self):
        return self._encoding

    def isatty(self):
        return self._tty

    def write(self, text):
        self.widest = max([self.widest, *map(len, text.split("\r"))])
        return super().write(text)

    def screen(self) -> str:
        shown = ""
        for part in self.getvalue().split("\r"):
            shown = part + shown[len(part):]
        return shown


def _wait_for(condition):
    end = time.monotonic() + 5
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    assert condition()


class TestProgress:
    def test_nothing_is_left_on_the_screen(self):
        terminal = _Terminal()
        with Progress(terminal) as shown:
            shown.stage("Checking the intro, the ending and the content...")
            _wait_for(lambda: "the content" in terminal.getvalue())
            shown.stage("Short")
            _wait_for(lambda: "Short" in terminal.getvalue())
            # The longer text before it does not show behind it.
            assert "content" not in terminal.screen()
        assert terminal.screen().strip() == ""
        assert terminal.getvalue().endswith("\r")

    def test_the_windows_fill_a_bar(self):
        shown = Progress(_Terminal())
        shown.window(6, 24, {})
        assert "\u2588" * 6 + "\u2591" * 18 + "  window 6 of 24" in shown.line()
        shown.window(24, 24, {})
        assert "\u2591" not in shown.line()

    def test_plain_characters_where_blocks_cannot_be_written(self):
        shown = Progress(_Terminal(encoding="cp1252"))
        shown.window(12, 24, {})
        assert "#" * 12 + "-" * 12 in shown.line()

    def test_never_wider_than_the_terminal(self, monkeypatch):
        monkeypatch.setattr(progress.shutil, "get_terminal_size", lambda: _Size(30))
        terminal = _Terminal()
        with Progress(terminal) as shown:
            shown.stage("Checking the intro, the ending and the content...")
            _wait_for(lambda: "Checking" in terminal.getvalue())
        assert terminal.widest == 29

    def test_each_stage_once_when_it_is_not_a_terminal(self):
        file = _Terminal(tty=False)
        with Progress(file) as shown:
            shown.stage("Locating the jumps...")
            shown.window(1, 10, {})
        assert file.getvalue() == " Locating the jumps...\n"

    def test_the_line_goes_when_the_analysis_fails(self):
        terminal = _Terminal()
        try:
            with Progress(terminal) as shown:
                shown.stage("Extracting the audio...")
                _wait_for(lambda: "Extracting" in terminal.getvalue())
                raise ValueError
        except ValueError:
            pass
        assert terminal.screen().strip() == ""

    def test_clock(self):
        assert [clock(s) for s in (0.4, 65, 600)] == ["0:00", "1:05", "10:00"]


class _Size:
    def __init__(self, columns):
        self.columns = columns
