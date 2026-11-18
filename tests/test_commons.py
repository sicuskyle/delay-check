import sys
import time

import pytest

from delay_check import commons
from delay_check.commons import (
    AnalysisCancelled, CommandError, echo, load_spinner, run_cmd, run_in_threads,
)


_SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


class TestConsoleOutput:
    def test_echo_prints_by_default(self, capsys):
        echo("hello")
        assert capsys.readouterr().out == "hello\n"

    def test_echo_and_titles_are_silent_when_turned_off(self, monkeypatch, capsys):
        monkeypatch.setattr(commons, "_console_output", False)

        echo("hello")
        commons.print_Title("title")
        commons.print_subt("subtitle")

        assert capsys.readouterr().out == ""

    def test_missing_stdout_counts_as_off(self, monkeypatch):
        monkeypatch.setattr(sys, "stdout", None)
        assert commons.console_enabled() is False

    @pytest.mark.asyncio
    async def test_spinner_writes_nothing_when_turned_off(self, monkeypatch, capsys):
        monkeypatch.setattr(commons, "_console_output", False)

        result = await load_spinner(lambda a, b: a + b, 2, 3, message="Adding")

        assert result == 5
        assert capsys.readouterr().out == ""


class TestRunCmd:
    def test_returns_the_output_of_a_successful_command(self):
        result = run_cmd([sys.executable, "-c", "print('ok')"])
        assert result.returncode == 0
        assert result.stdout.strip() == "ok"

    def test_failing_command_raises(self):
        with pytest.raises(CommandError):
            run_cmd([sys.executable, "-c", "raise SystemExit(3)"])

    def test_should_stop_kills_the_command_without_waiting_for_it(self):
        started = time.monotonic()

        with pytest.raises(AnalysisCancelled):
            run_cmd(_SLEEP, should_stop=lambda: time.monotonic() - started > 0.5)

        assert time.monotonic() - started < 15

    def test_should_stop_that_stays_false_lets_the_command_finish(self):
        result = run_cmd([sys.executable, "-c", "print('ok')"], should_stop=lambda: False)
        assert result.stdout.strip() == "ok"


class TestRunInThreads:
    @pytest.mark.asyncio
    async def test_results_keep_the_order_of_the_items(self):
        def slower_first(n):
            time.sleep((5 - n) * 0.01)
            return n * n

        assert await run_in_threads(slower_first, range(5), workers=3) == [0, 1, 4, 9, 16]

    @pytest.mark.asyncio
    async def test_should_stop_cancels(self):
        with pytest.raises(AnalysisCancelled):
            await run_in_threads(lambda n: n, range(5), should_stop=lambda: True)

    @pytest.mark.asyncio
    async def test_an_error_in_one_item_is_raised(self):
        def fails_on_three(n):
            if n == 3:
                raise ValueError("three")
            return n

        with pytest.raises(ValueError, match="three"):
            await run_in_threads(fails_on_three, range(5))

    @pytest.mark.asyncio
    async def test_no_items(self):
        assert await run_in_threads(lambda n: n, []) == []
