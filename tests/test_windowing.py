from pathlib import Path

import pytest

from delay_check import windowing
from delay_check.commons import AnalysisCancelled
from delay_check.windowing import (
    segments_times, window_count, _expected_delays_ms, _predict_delay_ms, _shifted_starts,
    _clamp_start, _window_delay_ms,
    segment_delays,
)


class TestSegmentsTimes:
    def test_yields_n_evenly_spaced_segments(self):
        # span = max(100-20,0)=80, starts at i/(n-1) for i=0..3 -> 0, 80/3, 160/3, 80
        result = list(segments_times(100, 20, n_segments=4))
        assert result == [
            (1, 0.0),
            (2, 80 / 3),
            (3, 160 / 3),
            (4, 80.0),
        ]

    def test_first_window_always_starts_at_zero(self):
        for duration, window, n in [(480, 60, 8), (1800, 60, 8), (100, 20, 4), (75, 75, 3)]:
            first_start = next(iter(segments_times(duration, window, n)))[1]
            assert first_start == 0.0

    def test_last_window_ends_at_file_end(self):
        result = list(segments_times(480, 60, n_segments=8))
        assert result[-1][1] + 60 == 480

    def test_segment_count_matches_n_segments(self):
        result = list(segments_times(480, 60, n_segments=8))
        assert len(result) == 8
        assert [idx for idx, _ in result] == list(range(1, 9))

    def test_single_segment_starts_at_zero(self):
        assert list(segments_times(480, 60, n_segments=1)) == [(1, 0.0)]

    def test_times_are_strictly_increasing_before_clamping(self):
        result = list(segments_times(1000, 10, n_segments=5))
        times = [t for _, t in result]
        assert times == sorted(times)
        assert len(set(times)) == len(times)

    def test_all_segments_clamp_to_zero_when_max_sec_exceeds_duration(self):
        # max_sec bigger than max_duration_sec -> every window clamps to 0
        result = list(segments_times(10, 20, n_segments=4))
        assert all(time == 0 for _, time in result)


class TestPredictDelayMs:
    def test_no_anchors_returns_zero(self):
        assert _predict_delay_ms([], 100.0) == 0.0

    def test_single_anchor_is_zero_order_hold(self):
        # With only one confirmed point, the prediction ignores t entirely
        # and just carries the last known delay forward.
        assert _predict_delay_ms([(10.0, 500.0)], 999.0) == 500.0

    def test_two_or_more_anchors_extrapolate_linearly(self):
        # Exact line: delay = -100 + 2*t -- anchors at t=0 and t=45.
        anchors = [(0.0, -100.0), (45.0, -10.0)]
        predicted = _predict_delay_ms(anchors, 90.0)
        assert predicted == pytest.approx(80.0)


class TestExpectedDelaysMs:
    def test_nothing_is_expected_before_the_first_anchor(self):
        assert _expected_delays_ms([], 900.0, 12_000.0) == []

    def test_a_steady_trend_is_followed(self):
        # 0.1% of speed difference over three windows.
        anchors = [(0.0, 0.0), (300.0, 300.0), (600.0, 600.0)]
        assert _expected_delays_ms(anchors, 900.0, 12.0) == [pytest.approx(900.0)]

    def test_after_a_scene_the_last_window_goes_first(self):
        # The line over a step points at neither of its two delays.
        anchors = [(0.0, 0.0), (300.0, 0.0), (600.0, 0.0), (900.0, 90_000.0)]
        first, second = _expected_delays_ms(anchors, 1500.0, 12_000.0)
        assert first == 90_000.0
        assert second != first

    def test_a_line_too_steep_to_be_speed_is_not_trusted(self):
        # Two steps of the same size: the line passes right by the last window.
        anchors = [(0.0, 0.0), (300.0, 100_000.0), (600.0, 200_000.0)]
        assert _expected_delays_ms(anchors, 900.0, 12_000.0) == [
            200_000.0, pytest.approx(300_000.0),
        ]


class TestShiftedStarts:
    def test_zero_predicted_delay_keeps_both_at_nominal(self):
        assert _shifted_starts(100.0, 0.0) == (100.0, 100.0)

    def test_positive_predicted_delay_reads_the_dub_earlier(self):
        # The dub's content comes earlier -> read the dub that much before;
        # the reference stays at the planned time.
        ref_start, dub_start = _shifted_starts(100.0, 2500.0)
        assert ref_start == 100.0
        assert dub_start == pytest.approx(97.5)

    def test_moves_the_reference_instead_when_the_dub_would_start_before_zero(self):
        ref_start, dub_start = _shifted_starts(1.0, 2500.0)
        assert ref_start == pytest.approx(2.5)
        assert dub_start == 0.0


class TestWindowCount:
    def test_short_file_gets_the_minimum(self):
        assert window_count(1200.0, 60.0, minimum=8, spacing_sec=300) == 8

    def test_long_file_gets_one_window_per_spacing(self):
        # 108 min: 6460 s of span / 300 s -> 22 gaps, 23 windows.
        assert window_count(6520.0, 60.0, minimum=8, spacing_sec=300) == 23

    def test_spacing_zero_keeps_the_minimum(self):
        assert window_count(6520.0, 60.0, minimum=8, spacing_sec=0) == 8


class TestClampStart:
    def test_inside_the_file_is_kept(self):
        assert _clamp_start(100.0, 3000.0, 60.0) == 100.0

    def test_past_the_end_is_pulled_back_so_the_read_fits(self):
        # The 23.976 -> 25 fps crash: a tracked read beyond the end of the file.
        assert _clamp_start(2990.0, 3000.0, 60.0) == 2940.0

    def test_negative_is_clamped_to_zero(self):
        assert _clamp_start(-3.0, 3000.0, 60.0) == 0.0

    def test_file_shorter_than_the_read_starts_at_zero(self):
        assert _clamp_start(10.0, 30.0, 60.0) == 0.0


class TestWindowDelayMs:
    def test_same_speed_is_read_offset_plus_lag(self):
        assert _window_delay_ms(100.0, 97.5, 350, 60.0, 1.0) == 2850

    def test_faster_dub_matches_the_window_middle(self):
        # Dub 25/24 faster, in sync at 0: reference 130 s (window middle) is
        # dub 124.8 s, so the delay there is 5200 ms. Reading the dub at
        # 100/ratio = 96 s, its middle content lands exactly on the
        # reference's middle -> zero residual lag.
        ratio = 25 / 24
        assert _window_delay_ms(100.0, 100.0 / ratio, 0, 60.0, ratio) == 5200

    def test_residual_lag_is_on_the_reference_scale(self):
        ratio = 25 / 24
        base = _window_delay_ms(100.0, 96.0, 0, 60.0, ratio)
        assert _window_delay_ms(100.0, 96.0, 480, 60.0, ratio) - base == 461

    def test_negative_predicted_delay_shifts_dub_forward(self):
        # dub leads -> dub reads further into itself, ref stays put.
        ref_start, dub_start = _shifted_starts(100.0, -2500.0)
        assert ref_start == 100.0
        assert dub_start == pytest.approx(102.5)


class _FakeConfig:
    segments_to_analyze = 3
    window_spacing_sec = 0
    confidence_threshold = 20.0


class _ScriptedCorrelate:
    """Stand-in for _correlate_window: returns queued (delay_ms, score)
    responses in call order and records the (ref_start, dub_start) each
    call was made with, so tests can assert both the decision (retry or
    not) and the exact shifted read positions used.
    """

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.margins = []

    async def __call__(
        self, ref_sample, dub_sample, ref_start, dub_start, max_sec, speed_ratio=1.0,
        margin_sec=0.0,
    ):
        self.calls.append((ref_start, dub_start))
        self.margins.append(margin_sec)
        return self.responses.pop(0)


class TestSegmentDelaysTracking:
    """Exercises segment_delays' retry-on-divergence logic in isolation,
    with _correlate_window and get_duration mocked out -- no real audio
    files or correlation math involved.
    """

    @pytest.mark.asyncio
    async def test_window_that_does_not_correlate_is_searched_wide(self, monkeypatch):
        # Even the first window, with no trend to compare against: a recap
        # only on one side puts the delay beyond what the naive read sees.
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        scripted = _ScriptedCorrelate([
            (99999, 5.0),    # window1 naive -- did not correlate, no trend yet
            (-30000, 60.0),  # window1 wide search -> anchor at -30 s
            (-30000, 85.0),  # window2 naive: on the trend
            (-30000, 80.0),  # window3 naive: on the trend
        ])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert scripted.margins == [0.0, windowing.WIDE_SEARCH_SEC, 0.0, 0.0]
        # Wide read starts at 0 (clamped); delay = 5 s - (5 s - lag) = lag.
        assert results[0]["Delay"] == -30000
        assert results[0]["Score"] == 60.0
        assert results[0]["Retried"]

    @pytest.mark.asyncio
    async def test_wide_search_is_kept_only_when_it_matches_better(self, monkeypatch):
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        scripted = _ScriptedCorrelate([
            (99999, 5.0),   # window1 naive -- did not correlate
            (12345, 4.0),   # window1 wide search -- no better
            (-140, 85.0),
            (-150, 80.0),
        ])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert results[0]["Delay"] == 99999
        assert results[0]["Score"] == 5.0

    @pytest.mark.asyncio
    async def test_on_window_is_called_once_per_window_with_its_result(self, monkeypatch):
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        scripted = _ScriptedCorrelate([(-150, 90.0), (-140, 85.0), (-150, 80.0)])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)
        progress = []

        results = await segment_delays(
            Path("ref.wav"), Path("dub.wav"), max_sec=10,
            on_window=lambda index, total, segment: progress.append((index, total, segment)),
        )

        assert [(index, total) for index, total, _ in progress] == [(1, 3), (2, 3), (3, 3)]
        assert [segment for _, _, segment in progress] == results

    @pytest.mark.asyncio
    async def test_naive_result_within_tolerance_is_not_retried(self, monkeypatch):
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        scripted = _ScriptedCorrelate([
            (-100, 90.0),  # window1 naive -> becomes an anchor
            (-140, 85.0),  # window2 naive -- close enough to the -100 trend
            (-150, 80.0),  # window3 naive
        ])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert len(scripted.calls) == 3  # never retried
        assert [s["Delay"] for s in results] == [-100, -140, -150]

    @pytest.mark.asyncio
    async def test_diverging_window_is_first_read_where_the_trend_puts_it(self, monkeypatch):
        # Content that repeats can outscore the right match in a wide
        # search; a read where the trend says it is cannot be fooled by that.
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        # max_sec=10 -> deviation_cap_ms = 10*1000*0.2 = 2000
        scripted = _ScriptedCorrelate([
            (-100, 90.0),  # window1 naive -> anchor
            (3000, 10.0),  # window2 naive: |3000 - (-100)| = 3100 > 2000 -> retry
            (350, 40.0),   # window2 read on the trend: matches -> no wide search
            (-140, 85.0),  # window3 naive
        ])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert scripted.margins == [0.0, 0.0, 0.0, 0.0]
        # The dub is read 0.1 s later, where the -100 ms trend puts it.
        assert scripted.calls[2] == (45.0, 45.1)
        # Delay = predicted (-100) + residual (350) = 250.
        assert results[1]["Delay"] == 250
        assert results[1]["Score"] == 40.0

    @pytest.mark.asyncio
    async def test_wide_search_when_the_trend_read_fails(self, monkeypatch):
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        scripted = _ScriptedCorrelate([
            (-100, 90.0),     # window1 naive -> anchor
            (3000, 10.0),     # window2 naive: diverges
            (7000, 8.0),      # window2 read on the trend: no match either
            (-44750, 40.0),   # window2 wide search
            (-140, 85.0),     # window3 naive
        ])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert scripted.margins == [0.0, 0.0, 0.0, windowing.WIDE_SEARCH_SEC, 0.0]
        # The reference stays at the planned t=45; the dub is read from
        # WIDE_SEARCH_SEC before where the trend puts it, clamped to 0 here.
        assert scripted.calls[3] == (45.0, 0.0)
        # Delay at the window middle: (45 + 5) - (0 + 5 - 44.75) = 0.25 s.
        assert results[1]["Delay"] == 250
        assert results[1]["Score"] == 40.0

    @pytest.mark.asyncio
    async def test_low_score_window_is_not_used_as_an_anchor(self, monkeypatch):
        # A window scoring below confidence_threshold must not corrupt the
        # trend used to sanity-check later windows, even if its own naive
        # delay happens to look plausible.
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        scripted = _ScriptedCorrelate([
            (-100, 90.0),  # window1 naive -> anchor
            (5000, 5.0),   # window2 naive: diverges -> retry
            (10, 5.0),     # window2 read on the trend: still below threshold
            (7, 4.0),      # window2 wide search: no better -> NOT an anchor
            (-105, 90.0),  # window3 naive: checked only against window1's anchor
                           # (window2 never qualified), well within tolerance
        ])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert len(scripted.calls) == 5
        assert results[2]["Delay"] == -105
        assert results[2]["Score"] == 90.0


class TestLargeStartDelay:
    """A recap only one file has: the naive read overlaps little or nothing."""

    def _patch(self, monkeypatch, responses, lengths=(100_000, 100_000)):
        scripted = _ScriptedCorrelate(responses)
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(
            windowing, "get_duration", lambda path: lengths[0 if path.name == "ref.wav" else 1]
        )
        monkeypatch.setattr(windowing, "_correlate_window", scripted)
        return scripted

    @pytest.mark.asyncio
    async def test_little_overlap_is_searched_wide_even_if_it_correlates(self, monkeypatch):
        # Repeated music scored 45 over 3 s of overlap; the right place, 30
        # over the whole window, is the one to keep.
        scripted = self._patch(monkeypatch, [
            (-7000, 45.0), (0, 5.0), (-9000, 30.0), (-9000, 80.0), (-9000, 80.0),
        ])
        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)
        assert scripted.margins == [0.0, 0.0, windowing.WIDE_SEARCH_SEC, 0.0, 0.0]
        assert (results[0]["Delay"], results[0]["Score"]) == (-9000, 30.0)
        assert not results[0]["Partial"]

    @pytest.mark.asyncio
    async def test_little_overlap_is_confirmed_by_the_whole_window(self, monkeypatch):
        # Read where it says it is, the whole window correlates: no wide search.
        scripted = self._patch(monkeypatch, [
            (-7000, 45.0), (-20, 60.0), (-7000, 80.0), (-7000, 80.0),
        ])
        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)
        assert scripted.margins == [0.0] * 4
        assert scripted.calls[1] == (0.0, 7.0)
        assert (results[0]["Delay"], results[0]["Score"]) == (-7020, 60.0)
        assert not results[0]["Partial"]

    @pytest.mark.asyncio
    async def test_unconfirmed_little_overlap_does_not_guide_the_next_windows(self, monkeypatch):
        # A dub that is silent under a recap: the first window matched by
        # chance over a few seconds, and every other one was then misread.
        scripted = self._patch(monkeypatch, [
            (-7000, 21.0), (7000, 23.0), (-8000, 7.0),
            (3, 80.0), (5, 80.0),
        ])
        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)
        assert len(scripted.calls) == 5
        assert [s["Partial"] for s in results] == [True, False, False]
        assert [s["Delay"] for s in results[1:]] == [3, 5]

    @pytest.mark.asyncio
    async def test_little_overlap_keeps_the_read_when_wide_does_not_correlate(self, monkeypatch):
        self._patch(monkeypatch, [
            (-7000, 45.0), (0, 5.0), (-9000, 10.0),
            (-7000, 80.0), (0, 80.0),
            (-7000, 80.0),
        ])
        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)
        assert results[0]["Delay"] == -7000
        assert [s["Partial"] for s in results] == [True, False, False]

    @pytest.mark.asyncio
    async def test_little_overlap_away_from_the_trend_is_read_on_it(self, monkeypatch):
        # 1.5 s off is inside the trend's cap, but not to be trusted here.
        scripted = self._patch(monkeypatch, [
            (-7000, 5.0), (-7000, 60.0),
            (-5500, 45.0), (0, 70.0),
            (-7000, 80.0),
        ])
        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)
        assert scripted.calls[3] == (45.0, 52.0)
        assert results[1]["Delay"] == -7000

    @pytest.mark.asyncio
    async def test_one_more_window_reaches_the_shared_end(self, monkeypatch):
        # 100 s of dub that start 8 s into the reference end at 108 s.
        self._patch(
            monkeypatch,
            [(8000, 80.0), (0, 80.0), (8000, 80.0), (8000, 80.0), (0, 80.0)],
            lengths=(110_000, 100_000),
        )
        progress = []
        results = await segment_delays(
            Path("ref.wav"), Path("dub.wav"), max_sec=10,
            on_window=lambda index, total, segment: progress.append((index, total)),
        )
        assert progress == [(1, 3), (2, 3), (3, 4), (4, 4)]
        assert results[-1]["EndSec"] == pytest.approx(108.0)
        assert results[-1]["Delay"] == 8000

    @pytest.mark.asyncio
    async def test_windows_reach_the_end_of_a_dub_that_lacks_scenes(self, monkeypatch):
        # 100 s of dub against 300 s of reference. By the last planned window
        # the dub runs 100 s behind; the first one added finds 150 s, which
        # moves the end both share again, from 200 to 250 s.
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(
            windowing, "get_duration", lambda path: 300_000 if path.name == "ref.wav" else 100_000
        )

        async def correlate(ref, dub, ref_start, dub_start, max_sec, ratio=1.0, margin_sec=0.0):
            true_ms = 0 if ref_start < 40 else 100_000 if ref_start < 100 else 150_000
            lag_ms = true_ms - (ref_start - dub_start) * 1000
            return (lag_ms, 80.0) if abs(lag_ms) <= margin_sec * 2000 + 5000 else (0, 1.0)

        monkeypatch.setattr(windowing, "_correlate_window", correlate)
        monkeypatch.setattr(
            windowing, "_window_delay_ms",
            lambda ref_start, dub_start, lag_ms, max_sec, ratio=1.0:
                (ref_start - dub_start) * 1000 + lag_ms,
        )

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        starts = [s["StartSec"] for s in results]
        assert starts[:3] == [0.0, 45.0, 90.0]
        assert all(0 < b - a <= 45.0 for a, b in zip(starts, starts[1:]))
        assert results[-1]["EndSec"] == pytest.approx(250.0)

    @pytest.mark.asyncio
    async def test_windows_follow_a_dub_that_lacks_long_scenes(self, monkeypatch):
        # The delay stays at 0 for half of the film and then goes up by three
        # scenes of 230 s each. A line over all the windows falls behind, and
        # past the second scene the wide search around it does not reach.
        steps = [(1500, 230_000), (1900, 460_000), (2300, 690_000)]

        class Config(_FakeConfig):
            window_spacing_sec = 100

        monkeypatch.setattr(windowing, "config", Config())
        monkeypatch.setattr(
            windowing, "get_duration",
            lambda path: 3_000_000 if path.name == "ref.wav" else 2_310_000,
        )

        def true_ms(t):
            return max([0] + [ms for at, ms in steps if t >= at])

        async def correlate(ref, dub, ref_start, dub_start, max_sec, ratio=1.0, margin_sec=0.0):
            lag_ms = true_ms(ref_start) - (ref_start - dub_start) * 1000
            # A wide read starts margin_sec earlier in the dub.
            within = -margin_sec * 2000 - 5000 <= lag_ms <= 5000
            return (lag_ms, 80.0) if within else (0, 1.0)

        monkeypatch.setattr(windowing, "_correlate_window", correlate)
        monkeypatch.setattr(
            windowing, "_window_delay_ms",
            lambda ref_start, dub_start, lag_ms, max_sec, ratio=1.0:
                (ref_start - dub_start) * 1000 + lag_ms,
        )

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        lost = [s["StartSec"] for s in results if s["Delay"] != true_ms(s["StartSec"])]
        assert lost == []

    def _dub_without_the_start(self, monkeypatch, true_ms, differs=lambda ref_start: False):
        """100 s of dub against 300 s of reference; true_ms(dub_sec) is its
        delay there. A window correlates when read within 5 s of the right
        place, or searching wide, and not before the dub starts."""
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(
            windowing, "get_duration", lambda path: 300_000 if path.name == "ref.wav" else 100_000
        )
        self.reads = []

        async def correlate(ref, dub, ref_start, dub_start, max_sec, ratio=1.0, margin_sec=0.0):
            self.reads.append((ref_start, margin_sec))
            fits = [
                ms for ms in {true_ms(sec) for sec in range(100)}
                if ref_start - ms / 1000 >= -5 and true_ms(max(ref_start - ms / 1000, 0)) == ms
            ]
            if not fits or differs(ref_start):
                return 0, 1.0
            lag_ms = fits[0] - (ref_start - dub_start) * 1000
            return (lag_ms, 80.0) if abs(lag_ms) <= margin_sec * 2000 + 5000 else (0, 1.0)

        monkeypatch.setattr(windowing, "_correlate_window", correlate)
        monkeypatch.setattr(
            windowing, "_window_delay_ms",
            lambda ref_start, dub_start, lag_ms, max_sec, ratio=1.0:
                int((ref_start - dub_start) * 1000 + lag_ms),
        )

    @pytest.mark.asyncio
    async def test_a_window_where_the_dub_starts(self, monkeypatch):
        # It starts 26 s into the reference, and from its second 15 on it is
        # 4 s later: the window at 45 s is already past that.
        self._dub_without_the_start(monkeypatch, lambda sec: 26_000 if sec < 15 else 30_000)
        progress = []

        results = await segment_delays(
            Path("ref.wav"), Path("dub.wav"), max_sec=10,
            on_window=lambda index, total, segment: progress.append(segment["StartSec"]),
        )

        assert [(s["StartSec"], s["Delay"]) for s in results][:3] == [
            (30.0, 26_000), (45.0, 30_000), (90.0, 30_000)
        ]
        assert results[-1]["EndSec"] == pytest.approx(130.0)
        assert progress[:4] == [0.0, 45.0, 30.0, 90.0]

    @pytest.mark.asyncio
    async def test_a_dub_that_starts_with_something_else(self, monkeypatch):
        # The window placed there still measures nothing: it is tried once,
        # and stays, for the intro to be pointed out where it is.
        self._dub_without_the_start(
            monkeypatch, lambda sec: 30_000, differs=lambda ref_start: ref_start < 40
        )

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert [s["StartSec"] for s in results][:2] == [30.0, 45.0]
        assert results[0]["Score"] < 20

    @pytest.mark.asyncio
    async def test_no_window_is_added_at_the_start_without_need(self, monkeypatch):
        # A first window that measures nothing with the dub already playing.
        self._dub_without_the_start(
            monkeypatch, lambda sec: 2_000, differs=lambda ref_start: ref_start < 40
        )

        results = await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)

        assert [s["StartSec"] for s in results] == [0.0, 45.0, 90.0]

    @pytest.mark.asyncio
    async def test_no_extra_window_for_a_small_delay(self, monkeypatch):
        self._patch(monkeypatch, [(4000, 80.0)] * 3, lengths=(110_000, 100_000))
        assert len(await segment_delays(Path("ref.wav"), Path("dub.wav"), max_sec=10)) == 3


class TestSegmentDelaysCancellation:
    @pytest.mark.asyncio
    async def test_should_stop_ends_the_analysis_before_the_next_window(self, monkeypatch):
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        scripted = _ScriptedCorrelate([(-140, 85.0), (-140, 85.0), (-140, 85.0)])
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        with pytest.raises(AnalysisCancelled):
            await segment_delays(
                Path("ref.wav"), Path("dub.wav"), max_sec=10,
                should_stop=lambda: len(scripted.calls) >= 1,
            )

        assert len(scripted.calls) == 1


class TestSegmentDelaysSpeedRatio:
    @pytest.mark.asyncio
    async def test_reads_the_dub_where_the_speed_puts_the_reference(self, monkeypatch):
        monkeypatch.setattr(windowing, "config", _FakeConfig())
        monkeypatch.setattr(windowing, "get_duration", lambda path: 100_000)
        ratio = 1.25
        scripted = _ScriptedCorrelate([(0, 50.0)] * 3)
        monkeypatch.setattr(windowing, "_correlate_window", scripted)

        results = await segment_delays(
            Path("ref.wav"), Path("dub.wav"), max_sec=10, speed_ratio=ratio
        )

        # The dub lasts 100 s, i.e. 125 s of reference time, so the windows
        # span the whole 100 s reference; each one reads the dub at t/ratio.
        assert [call[0] for call in scripted.calls] == [0.0, 45.0, 90.0]
        assert [call[1] for call in scripted.calls] == pytest.approx([0.0, 36.0, 72.0])
        # Zero residual lag -> the delay is what the speed alone predicts at
        # each window's middle: t * (1 - 1/ratio).
        assert [s["Delay"] for s in results] == [1000, 10000, 19000]
