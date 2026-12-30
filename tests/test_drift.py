import pytest

from delay_check.drift import (
    analyze_timebase_drift, linear_fit, detect_progressive_delay,
    describe_step, print_jumps, print_progressive_delay, name_conversion, drift_from_fit,
    KNOWN_CONVERSIONS,
)


def _segments_with_delays(delays, start_sec=100.0, step_sec=281.75, window_sec=60.0):
    results = []
    for i, delay in enumerate(delays):
        start = start_sec + i * step_sec
        results.append({
            "Start": f"{start}",
            "End": f"{start + window_sec}",
            "StartSec": start,
            "EndSec": start + window_sec,
            "Delay": delay,
            "Score": 50.0,
        })
    return results


class TestLinearFit:
    def test_exact_positive_slope(self):
        xs = [0.0, 1.0, 2.0, 3.0]
        ys = [10.0, 13.0, 16.0, 19.0]
        slope, intercept, r2 = linear_fit(xs, ys)
        assert slope == pytest.approx(3.0)
        assert intercept == pytest.approx(10.0)
        assert r2 == pytest.approx(1.0)

    def test_constant_series_has_zero_slope(self):
        xs = [0.0, 1.0, 2.0]
        ys = [5.0, 5.0, 5.0]
        slope, intercept, r2 = linear_fit(xs, ys)
        assert slope == 0.0
        assert intercept == 5.0
        assert r2 == 1.0


class TestAnalyzeTimebaseDrift:
    def test_detects_dub_faster_linear_drift(self):
        # +430 ms every 281.75 s -> rate = 430 / 281750 ms/s ~ 0.001526
        # ~0.153% (1530 ppm) faster
        delays = [464, 894, 1324, 1754, 2184, 2614, 3044, 3474]
        drift = analyze_timebase_drift(_segments_with_delays(delays))
        assert drift is not None
        assert drift["direction"] == "FASTER"
        expected_rate = 430 / 281.75 / 1000.0
        assert drift["percent"] == pytest.approx(expected_rate * 100, rel=0.01)
        assert drift["ppm"] == pytest.approx(expected_rate * 1_000_000, rel=0.01)
        assert drift["r_squared"] > 0.99
        assert drift["atempo"] < 1.0

    def test_detects_dub_slower_linear_drift(self):
        delays = [3474, 3044, 2614, 2184, 1754, 1324, 894, 464]
        drift = analyze_timebase_drift(_segments_with_delays(delays))
        assert drift is not None
        assert drift["direction"] == "SLOWER"
        assert drift["percent"] > 0
        assert drift["atempo"] > 1.0

    def test_constant_delay_is_not_drift(self):
        delays = [1970, 1975, 1965, 1972, 1968, 1971, 1969, 1974]
        assert analyze_timebase_drift(_segments_with_delays(delays)) is None

    def test_random_scatter_is_not_drift(self):
        delays = [-48169, -50085, 50791, 47219, -16635, -46711, -17228, 4649]
        assert analyze_timebase_drift(_segments_with_delays(delays)) is None

    def test_too_few_segments_returns_none(self):
        delays = [100, 500, 900]
        assert analyze_timebase_drift(_segments_with_delays(delays)[:2]) is None

    def test_missing_timestamps_returns_none(self):
        results = [{"Delay": 100, "Score": 50.0}] * 4
        assert analyze_timebase_drift(results) is None

    def test_atempo_formula_for_faster_dub(self):
        # dub faster by rate r -> slow it down: atempo = 1 / (1 + r)
        delays = [0, 1526, 3052, 4578, 6104, 7630, 9156, 10682]
        drift = analyze_timebase_drift(_segments_with_delays(delays))
        assert drift is not None
        rate = drift["percent"] / 100.0
        assert drift["atempo"] == pytest.approx(1.0 / (1.0 + rate), rel=1e-4)

    def test_progressive_step_pattern_is_not_drift(self):
        # Real case (an episode with pauses added to the dub): a constant
        # initial delay plus 5 localized ~2000ms jumps, not a continuous rate
        # change. Even though
        # a whole-file linear fit lands on a reasonably straight line, the
        # mix of flat and moving intervals must rule this out as drift --
        # see TestDetectProgressiveDelay for the positive detection side.
        starts = [0, 379.945, 759.890, 1139.835, 1519.780, 1899.725, 2279.670, 2659.615]
        delays = [1666, 1666, 3668, 5670, 5668, 7673, 9672, 11692]
        segment_results = [
            {"StartSec": s, "EndSec": s + 60, "Delay": d, "Score": 50.0}
            for s, d in zip(starts, delays)
        ]
        assert analyze_timebase_drift(segment_results) is None

    def test_slow_drift_is_found_however_far_apart_the_windows_are(self):
        # 0.05 % over windows 17 minutes apart: each interval moves ~510 ms,
        # which the old per-second rate threshold treated as flat.
        starts = [i * 1020.0 for i in range(8)]
        segments = [
            {"StartSec": s, "EndSec": s + 60, "Delay": round(0.5 * (s + 30)), "Score": 50.0}
            for s in starts
        ]
        drift = analyze_timebase_drift(segments)
        assert drift is not None
        assert drift["percent"] == pytest.approx(0.05, rel=0.01)

    def test_regular_staircase_is_not_drift(self):
        # Close to a line overall (every window within 100 ms of it), but the
        # intervals alternate between flat and +300 ms.
        delays = [0, 0, 300, 300, 600, 600, 900, 900]
        assert analyze_timebase_drift(_segments_with_delays(delays)) is None

    def test_line_that_moves_less_than_the_tolerance_is_not_drift(self):
        delays = [100, 110, 120, 130, 140, 150, 160, 170]
        assert analyze_timebase_drift(_segments_with_delays(delays)) is None

    def test_force_describes_any_line(self):
        delays = [1000, 1500]
        drift = analyze_timebase_drift(_segments_with_delays(delays), force=True)
        assert drift is not None
        assert drift["direction"] == "FASTER"


class TestDriftFromFit:
    def test_exact_ratio_and_atempo_for_a_pal_speedup(self):
        ratio = 25 / (24000 / 1001)
        drift = drift_from_fit(1000 * (1 - 1 / ratio), -10.0, 1.0)
        assert drift["ratio"] == pytest.approx(ratio)
        assert drift["percent"] == pytest.approx((ratio - 1) * 100)
        assert drift["atempo"] == pytest.approx(1 / ratio)
        assert drift["conversion"] == "23.976 -> 25 fps"

    def test_delay_left_after_the_tempo_correction(self):
        # The dub, sped up by `ratio`, starts 2 s late. Once slowed back by
        # atempo = 1/ratio that 2 s grows by the same ratio.
        ratio = 25 / 24
        drift = drift_from_fit(1000 * (1 - 1 / ratio), -2000.0, 1.0)
        assert drift["delay_after_tempo_ms"] == round(-2000 * ratio)


class TestNameConversion:
    @pytest.mark.parametrize("label, ratio", KNOWN_CONVERSIONS.items())
    def test_every_known_conversion_is_named(self, label, ratio):
        assert name_conversion(ratio) == label

    def test_nearest_neighbours_are_told_apart(self):
        assert name_conversion(25 / 24) == "24 -> 25 fps"
        assert name_conversion(25 / (24000 / 1001)) == "23.976 -> 25 fps"

    def test_unknown_speed_has_no_name(self):
        assert name_conversion(1.02) is None


class TestDetectProgressiveDelay:
    def test_real_case_finds_all_five_steps(self):
        # Same dataset as
        # TestAnalyzeTimebaseDrift.test_progressive_step_pattern_is_not_drift.
        starts = [0, 379.945, 759.890, 1139.835, 1519.780, 1899.725, 2279.670, 2659.615]
        delays = [1666, 1666, 3668, 5670, 5668, 7673, 9672, 11692]
        segment_results = [
            {"StartSec": s, "EndSec": s + 60, "Delay": d, "Score": 50.0}
            for s, d in zip(starts, delays)
        ]

        progressive = detect_progressive_delay(segment_results)

        assert progressive is not None
        assert len(progressive["steps"]) == 5
        jumps = [round(s["jump_ms"]) for s in progressive["steps"]]
        assert jumps == [2002, 2002, 2005, 1999, 2020]
        assert progressive["total_jump_ms"] == pytest.approx(sum(jumps), abs=1)

    def test_constant_delay_has_no_steps(self):
        delays = [1970, 1975, 1965, 1972, 1968, 1971, 1969, 1974]
        assert detect_progressive_delay(_segments_with_delays(delays)) is None

    def test_continuous_drift_has_no_steps(self):
        # Every interval moves at the same rate -- that's drift, not
        # localized steps, so this must not also fire as progressive.
        delays = [464, 894, 1324, 1754, 2184, 2614, 3044, 3474]
        assert detect_progressive_delay(_segments_with_delays(delays)) is None

    def test_negative_jump_recommends_removal_not_insertion(self):
        starts = [0.0, 100.0, 200.0, 300.0]
        delays = [5000, 5000, 2000, 2000]
        segment_results = [
            {"StartSec": s, "EndSec": s + 60, "Delay": d, "Score": 50.0}
            for s, d in zip(starts, delays)
        ]

        progressive = detect_progressive_delay(segment_results)

        assert progressive is not None
        assert len(progressive["steps"]) == 1
        assert progressive["steps"][0]["jump_ms"] == pytest.approx(-3000.0)

    def test_too_few_segments_returns_none(self):
        delays = [100, 500]
        assert detect_progressive_delay(_segments_with_delays(delays)) is None

    def test_a_jump_smaller_than_half_a_second_is_found(self):
        # 200 ms between windows 17 minutes apart: under the old ms-per-second
        # threshold this counted as flat.
        starts = [i * 1020.0 for i in range(8)]
        delays = [120, 120, 120, 120, 320, 320, 320, 320]
        segments = [
            {"StartSec": s, "EndSec": s + 60, "Delay": d, "Score": 50.0}
            for s, d in zip(starts, delays)
        ]
        progressive = detect_progressive_delay(segments)
        assert progressive is not None
        assert [s["jump_ms"] for s in progressive["steps"]] == [200]

    def test_jitter_within_tolerance_is_not_a_jump(self):
        delays = [120, 180, 90, 140, 120, 200, 110, 150]
        assert detect_progressive_delay(_segments_with_delays(delays)) is None

    def test_a_single_window_leaving_and_coming_back_is_not_a_jump(self):
        delays = [500, 500, 500, 1800, 500, 500, 500, 500]
        assert detect_progressive_delay(_segments_with_delays(delays)) is None

    def test_isolated_window_is_set_aside_around_a_real_jump(self):
        delays = [500, 500, 1800, 500, 500, 900, 900, 900]
        progressive = detect_progressive_delay(_segments_with_delays(delays))
        assert progressive is not None
        assert [s["jump_ms"] for s in progressive["steps"]] == [400]
        assert len(progressive["isolated_times_sec"]) == 1


class TestPrintProgressiveDelay:
    _UNLOCATED = {
        "before_time_sec": 60.0, "after_time_sec": 120.0,
        "before_delay_ms": 1000.0, "after_delay_ms": 3000.0, "jump_ms": 2000.0,
    }

    def _located(self, **changes):
        step = dict(
            self._UNLOCATED, ref_sec=90.5, dub_sec=89.5, action="insert",
            span_ref_sec=(90.45, 90.6), span_dub_sec=(89.45, 89.6),
        )
        step.update(changes)
        return step

    def test_unlocated_jump_is_only_bracketed(self, capsys):
        print_progressive_delay({"total_jump_ms": 2000.0, "steps": [self._UNLOCATED]})
        out = capsys.readouterr().out
        assert "+2000 ms somewhere between 00:01:00.000 and 00:02:00.000" in out
        assert "(1000 -> 3000 ms)" in out

    def test_start_delay_comes_first(self, capsys):
        progressive = {
            "start_delay_ms": 1685.0, "total_jump_ms": 2000.0, "steps": [self._located()],
        }
        print_progressive_delay(progressive)
        out = capsys.readouterr().out
        assert "First, apply a delay of 1685 ms to the whole dub." in out
        assert out.index("First,") < out.index(" 1 silence")

    def test_says_which_times_hold_once_the_delay_is_applied(self, capsys):
        progressive = {
            "start_delay_ms": -233.0, "total_jump_ms": 2000.0, "steps": [self._located()],
        }
        print_progressive_delay(progressive)
        out = " ".join(capsys.readouterr().out.split())
        assert "Then fix each jump, in order, at its time in the reference:" in out
        assert "Original dub: its place in the file before any fix, the delay included" in out

    def test_located_positive_jump_says_where_to_insert(self, capsys):
        # Reference time first: where it lands once the fixes before it are
        # applied; then where it is in the untouched dub.
        assert describe_step(self._located()) == (
            "insert 2000 ms of silence at 00:01:30.500, anywhere from 00:01:30.450 to "
            "00:01:30.600 (original dub: 00:01:29.500, from 00:01:29.450 to 00:01:29.600)"
        )
        print_jumps([self._located()])
        out = capsys.readouterr().out
        assert " 1 silence    2000 ms  00:01:30.500      00:01:29.500   -0.05  +0.10\n" in out

    def test_located_negative_jump_says_where_to_cut(self, capsys):
        step = self._located(after_delay_ms=-2000.0, jump_ms=-3000.0, action="cut")
        assert describe_step(step).startswith("cut 3000 ms at 00:01:30.500, anywhere from")
        print_jumps([step])
        assert " 1 cut        3000 ms  00:01:30.500" in capsys.readouterr().out

    def test_a_scene_gives_the_stretch_to_take(self, capsys):
        print_jumps([self._located(), self._located(patch=True)])
        out = capsys.readouterr().out
        assert " 2 scene      2000 ms  00:01:30.500 - 00:01:32.500  00:01:29.500" in out

    def test_the_table_fits_in_80_columns(self, capsys):
        # A long film, and a jump of more than 15 minutes.
        step = self._located(
            jump_ms=1665303.0, patch=True, ref_sec=9000.0, dub_sec=8000.0,
            span_ref_sec=(8900.5, 9050.0), span_dub_sec=(7980.5, 8050.0),
        )
        print_jumps([step] * 12)
        assert max(map(len, capsys.readouterr().out.splitlines())) < 80

    def test_only_the_fixes_in_the_table_are_explained(self, capsys):
        print_jumps([self._located()])
        out = capsys.readouterr().out
        assert "Silence: insert" in out and "Scene:" not in out and "Cut:" not in out

    def test_two_versions_are_called_so(self, capsys):
        progressive = {"total_jump_ms": 2000.0, "steps": [self._located(patch=True)]}
        print_progressive_delay(progressive, "The dub lacks a scene the reference has.")
        out = capsys.readouterr().out
        assert "TWO DIFFERENT VERSIONS" in out and "THE DELAY JUMPS" not in out
        assert "The dub lacks a scene the reference has. The delay jumps at one point" in out


class TestStartDelay:
    def test_progressive_reports_the_delay_before_the_first_jump(self):
        delays = [1666, 1666, 3668, 5670, 5668, 7673, 9672, 11692]
        progressive = detect_progressive_delay(_segments_with_delays(delays))
        assert progressive["start_delay_ms"] == 1666
