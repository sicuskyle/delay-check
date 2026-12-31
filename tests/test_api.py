import pytest

from delay_check import api
from delay_check.api import AnalysisResult, Verdict, evaluate
from delay_check.drift import KNOWN_CONVERSIONS
from delay_check.utils import AudioProcessingError


_SEGMENTS = [
    {"Delay": 5000, "Score": 90.0, "StartSec": 0.0, "EndSec": 60.0},
    {"Delay": 5000, "Score": 90.0, "StartSec": 60.0, "EndSec": 120.0},
]

# A 2 h file analyzed with 8 windows: one every 1020 s.
_STARTS = [i * 1020.0 for i in range(8)]


def _windows(delays, scores=None):
    scores = scores or [40.0] * len(delays)
    return [
        {"StartSec": start, "EndSec": start + 60, "Delay": delay, "Score": score}
        for start, delay, score in zip(_STARTS, delays, scores)
    ]


def _verdict(delays, scores=None, speed=None):
    return evaluate(_windows(delays, scores), speed)


class TestEvaluate:
    def test_constant_exposes_the_delay(self):
        result = _verdict([120] * 8)

        assert result.verdict is Verdict.CONSTANT
        assert result.delay_ms == 120
        assert result.confidence_percent == 100.0

    def test_windows_that_measured_nothing_do_not_break_a_constant_delay(self):
        # Used to come out as progressive: each bad window read as two jumps.
        delays = [120, 120, -3400, 120, 120, 880, 120, 120]
        scores = [40, 40, 5, 40, 40, 6, 40, 40]

        result = _verdict(delays, scores)

        assert result.verdict is Verdict.CONSTANT
        assert result.delay_ms == 120
        assert result.correlated_delays == [120] * 6

    def test_jitter_within_tolerance_is_constant(self):
        assert _verdict([120, 160, 80, 120, 150, 90, 120, 130]).verdict is Verdict.CONSTANT

    def test_marks_which_windows_are_reliable(self):
        segments = _windows(
            [120, 120, -3400, 120, 120, 120, 120, 120], [40, 40, 5, 40, 40, 40, 40, 40]
        )

        evaluate(segments)

        assert [s["Reliable"] for s in segments] == [True, True, False] + [True] * 5

    def test_low_scores_that_agree_with_each_other_are_reliable(self):
        # Real dubbed content often scores low: only music and effects match.
        result = _verdict([700] * 8, [12.0] * 8)

        assert result.verdict is Verdict.CONSTANT
        assert result.delay_ms == 700

    def test_a_small_jump_is_progressive(self):
        result = _verdict([120, 120, 120, 120, 320, 320, 320, 320])

        assert result.verdict is Verdict.PROGRESSIVE
        assert [s["jump_ms"] for s in result.progressive["steps"]] == [200]
        assert result.delay_ms is None

    def test_several_jumps_are_progressive(self):
        result = _verdict([0, 0, 300, 300, 600, 600, 900, 900])

        assert result.verdict is Verdict.PROGRESSIVE
        assert len(result.progressive["steps"]) == 3

    def test_steady_drift_survives_a_window_that_measured_nothing(self):
        delays = [round(1.0 * (s + 30)) for s in _STARTS]
        delays[3] = -2000
        scores = [40, 40, 40, 5, 40, 40, 40, 40]

        result = _verdict(delays, scores)

        assert result.verdict is Verdict.DRIFT
        assert result.drift["percent"] == pytest.approx(0.1, rel=0.01)

    def test_one_window_slightly_off_is_constant_and_pointed_out(self):
        # Real case (an in-sync film): 1:16:54 is dialogue only, no shared music or
        # effects, and lines up English and Spanish syllables 113 ms off.
        delays = [11, 11, 11, 10, 10, -102, 11, 11]
        scores = [89.9, 27.5, 66.6, 47.3, 35.8, 36.3, 40.5, 89.4]

        result = _verdict(delays, scores)

        assert result.verdict is Verdict.CONSTANT
        assert result.delay_ms == 11
        assert result.out_of_sync == []
        [window] = result.isolated_windows
        assert window["delay_ms"] == -102
        assert window["off_by_ms"] == -113
        assert window["start_sec"] == _STARTS[5]

    def test_constant_without_odd_windows_points_out_none(self):
        assert _verdict([120] * 8).isolated_windows == []

    def test_a_slightly_off_window_at_the_edge_is_not_set_aside(self):
        # Only one neighbour: no way to tell it apart from a jump at the end.
        result = _verdict([11, 11, 11, 11, 11, 11, 11, -102])

        assert result.verdict is not Verdict.CONSTANT

    def test_one_window_leaving_the_delay_is_not_constant(self):
        result = _verdict([500, 500, 500, 1800, 500, 500, 500, 500])

        assert result.verdict is Verdict.NOT_CONSTANT
        assert result.median_delay_ms == 500
        assert [s["segment_index"] for s in result.out_of_sync] == [4]

    def test_a_delay_seen_in_too_few_windows_is_not_constant(self):
        delays = [500, 500, 500, -9000, 21000, -33000, 4000, 47000]
        scores = [40, 40, 40, 5, 5, 5, 5, 5]

        assert _verdict(delays, scores).verdict is Verdict.NOT_CONSTANT

    def test_random_delays_are_unrelated(self):
        result = _verdict([-4000, 2210, 15, -870, 3300, -120, 990, -2500], [8.0] * 8)

        assert result.verdict is Verdict.UNRELATED
        assert result.median_delay_ms is None
        assert result.confidence_percent is None

    def test_two_windows_landing_near_each_other_by_chance_are_unrelated(self):
        # Real case (two different series): it used to come out progressive.
        delays = [-28121, 47901, 47846, -5932, -10249, -2454, -48469, 26259]
        scores = [6.22, 12.5, 6.09, 9.89, 4.66, 6.86, 7.9, 6.78]

        assert _verdict(delays, scores).verdict is Verdict.UNRELATED


class TestUnmatchedEdges:
    def test_intro_that_does_not_match_is_reported(self):
        # A dubbed opening song: the first window measures nothing.
        delays = [-50089, -10, -11, -9, -10, -10, -9, -9]
        scores = [17.3, 21.2, 39.0, 94.5, 25.0, 32.9, 82.8, 97.0]

        result = _verdict(delays, scores)

        assert result.verdict is Verdict.CONSTANT
        assert result.unmatched_edges == [{"edge": "start", "start_sec": 0.0, "end_sec": 60.0}]

    def test_ending_that_does_not_match_is_reported(self):
        delays = [120] * 7 + [33000]
        scores = [40] * 7 + [6]

        result = _verdict(delays, scores)

        assert [edge["edge"] for edge in result.unmatched_edges] == ["end"]

    def test_matching_edges_report_nothing(self):
        assert _verdict([120] * 8).unmatched_edges == []

    def test_unrelated_audio_reports_no_edges(self):
        # Nothing matches anywhere: the edges say nothing particular.
        result = _verdict([-4000, 2210, 15, -870, 3300, -120, 990, -2500], [8.0] * 8)

        assert result.unmatched_edges == []


class TestEvaluateWithSpeed:
    _PAL = 25 / (24000 / 1001)

    def _speed(self):
        return {"ratio": self._PAL, "label": "25/23.976", "scores": {}}

    def test_a_frame_rate_conversion_is_drift_with_its_name(self):
        slope = 1 - 1 / self._PAL
        delays = [round(slope * (s + 30) * 1000) - 10 for s in _STARTS]

        result = _verdict(delays, speed=self._speed())

        assert result.verdict is Verdict.DRIFT
        assert result.drift["conversion"] == "23.976 -> 25 fps"
        assert result.drift["delay_after_tempo_ms"] == pytest.approx(-10, abs=1)
        assert result.delay_ms is None

    def test_conversion_without_enough_windows_still_reports_the_speed(self):
        delays = [-4000, 2210, 15, -870, 3300, -120, 990, -2500]

        result = _verdict(delays, [5.0] * 8, speed=self._speed())

        assert result.verdict is Verdict.DRIFT
        assert result.drift["ratio"] == pytest.approx(self._PAL)
        assert "delay_after_tempo_ms" not in result.drift

    def test_picks_the_neighbour_conversion_that_fits(self):
        # The probes picked 25/24, but the dub is 25/23.976: 0.1% apart, they
        # probe almost alike. Only the right one leaves a flat rest.
        slope = 1 - 1 / self._PAL
        delays = [round(slope * (s + 30) * 1000) for s in _STARTS]
        speed = {"ratio": 25 / 24, "label": "25/24", "scores": {}}

        result = _verdict(delays, speed=speed)

        assert result.drift["conversion"] == "23.976 -> 25 fps"
        assert result.progressive is None

    def test_an_edit_on_top_of_the_conversion_is_reported_as_a_jump(self):
        # 1 s of silence added to the sped-up dub halfway through.
        slope = 1 - 1 / self._PAL
        delays = [
            round(slope * (s + 30) * 1000) - 10 - (1000 if s > 3500 else 0) for s in _STARTS
        ]

        result = _verdict(delays, speed=self._speed())

        assert result.verdict is Verdict.DRIFT
        # The line is the conversion's own, not bent by the jump.
        assert result.drift["ratio"] == pytest.approx(self._PAL)
        assert result.drift["conversion"] == "23.976 -> 25 fps"
        assert result.drift["delay_after_tempo_ms"] == pytest.approx(-10, abs=1)
        # Sized for the dub once slowed back: 1000 ms becomes 1043 ms.
        [step] = result.progressive["steps"]
        assert step["jump_ms"] == pytest.approx(-1000 * self._PAL, abs=1)

    @staticmethod
    def _at_speed(rest, ratio):
        """Windows every 290 s with these delays plus what the speed adds."""
        return [
            {"StartSec": i * 290.0, "EndSec": i * 290.0 + 60, "Score": 40.0,
             "Delay": round(delay + (i * 290.0 + 30) * (1 - 1 / ratio) * 1000)}
            for i, delay in enumerate(rest)
        ]

    # A real episode's delays: 5 jumps of about 2 s in 9 intervals.
    _FIVE_JUMPS = [1693, 1691, 3696, 3692, 5699, 5696, 7697, 7699, 9705, 11703]

    @pytest.mark.parametrize("label", list(KNOWN_CONVERSIONS))
    def test_jumps_in_most_intervals_do_not_change_the_conversion(self, label):
        # The median change is then a jump, at any speed. The probes only
        # tell the conversions 4% apart, and find none for the 0.1% ones.
        ratio = KNOWN_CONVERSIONS[label]
        speed = {"ratio": ratio, "label": label} if abs(ratio - 1) > 0.01 else None

        result = evaluate(self._at_speed(self._FIVE_JUMPS, ratio), speed)

        assert result.verdict is Verdict.DRIFT
        assert result.drift["conversion"] == label
        jumps = [step["jump_ms"] for step in result.progressive["steps"]]
        assert jumps == pytest.approx([2005 * ratio] * 5, abs=15)

    def test_jumps_alone_are_not_taken_for_a_small_conversion(self):
        result = evaluate(self._at_speed(self._FIVE_JUMPS, 1.0))

        assert result.verdict is Verdict.PROGRESSIVE
        assert len(result.progressive["steps"]) == 5

    def test_a_few_intervals_that_hold_are_not_enough_for_a_small_conversion(self):
        ratio = KNOWN_CONVERSIONS["23.976 -> 24 fps"]
        rest = [0, 0, 3000, 7000, 7000, -2000, 4000, 9000]

        result = evaluate(self._at_speed(rest, ratio))

        assert result.verdict is Verdict.NOT_CONSTANT

    def test_no_conversion_found_classifies_as_usual(self):
        speed = {"ratio": 1.0, "label": None, "scores": {}}

        assert _verdict([120] * 8, speed=speed).verdict is Verdict.CONSTANT


class TestResult:
    def test_delay_is_only_given_for_a_constant_verdict(self):
        constant = AnalysisResult(segments=[], verdict=Verdict.CONSTANT, median_delay_ms=120)
        not_constant = AnalysisResult(
            segments=[], verdict=Verdict.NOT_CONSTANT, median_delay_ms=120
        )

        assert constant.delay_ms == 120
        assert not_constant.delay_ms is None

    def test_default_verdict_is_unrelated(self):
        assert AnalysisResult(segments=[]).verdict is Verdict.UNRELATED


async def _no_conversion(ref_sample, dub_sample, should_stop=None):
    return {"ratio": 1.0, "label": None, "scores": {}}


class TestAnalyze:
    @pytest.mark.asyncio
    async def test_runs_samples_then_windows_and_forwards_the_callbacks(self, monkeypatch):
        seen = {}

        def fake_sample_pair(ref_file, dub_file, should_stop=None):
            seen["sample_should_stop"] = should_stop
            return f"{ref_file}.wav", f"{dub_file}.wav"

        async def fake_speed(ref_sample, dub_sample, should_stop=None):
            seen["speed_should_stop"] = should_stop
            return {"ratio": 1.0, "label": None, "scores": {}}

        async def fake_segment_delays(
            ref_sample, dub_sample, max_sec=None, on_window=None, should_stop=None,
            speed_ratio=1.0,
        ):
            seen["samples"] = (ref_sample, dub_sample)
            seen["on_window"] = on_window
            seen["window_should_stop"] = should_stop
            seen["speed_ratio"] = speed_ratio
            return [
                {"Delay": 5000, "Score": 90.0, "StartSec": i * 60.0, "EndSec": i * 60.0 + 60}
                for i in range(4)
            ]

        monkeypatch.setattr(api, "get_sample_pair", fake_sample_pair)
        monkeypatch.setattr(api, "detect_speed_ratio", fake_speed)
        monkeypatch.setattr(api, "segment_delays", fake_segment_delays)

        def on_window(index, total, segment):
            pass

        def should_stop():
            return False

        stages = []

        result = await api.analyze(
            "ref", "dub", on_window=on_window, should_stop=should_stop, on_stage=stages.append
        )

        assert stages == [api.STAGE_SPEED, api.STAGE_CONTENT]
        assert seen["samples"] == ("ref.wav", "dub.wav")
        assert seen["on_window"] is on_window
        assert seen["sample_should_stop"] is should_stop
        assert seen["speed_should_stop"] is should_stop
        assert seen["window_should_stop"] is should_stop
        assert seen["speed_ratio"] == 1.0
        assert result.delay_ms == 5000
        assert result.speed["label"] is None
        assert (result.ref_sample, result.dub_sample) == ("ref.wav", "dub.wav")

    @pytest.mark.asyncio
    async def test_a_found_conversion_is_applied_to_the_windows(self, monkeypatch):
        seen = {}

        async def fake_speed(ref_sample, dub_sample, should_stop=None):
            return {"ratio": 25 / 24, "label": "25/24", "scores": {}}

        async def fake_segment_delays(ref_sample, dub_sample, speed_ratio=1.0, **kwargs):
            seen["speed_ratio"] = speed_ratio
            return list(_SEGMENTS)

        monkeypatch.setattr(api, "get_sample_pair", lambda ref, dub, should_stop=None: (ref, dub))
        monkeypatch.setattr(api, "detect_speed_ratio", fake_speed)
        async def not_told(*args):
            return None

        monkeypatch.setattr(api, "segment_delays", fake_segment_delays)
        monkeypatch.setattr(api, "settle_ratio", not_told)

        result = await api.analyze("ref", "dub")

        assert seen["speed_ratio"] == 25 / 24
        assert result.verdict is Verdict.DRIFT


class TestRun:
    _STEPPED = [
        {"Delay": d, "Score": 50.0, "StartSec": s, "EndSec": s + 60}
        for s, d in zip(_STARTS, [0, 0, 0, 0, 2000, 2000, 2000, 2000])
    ]

    def _patch(self, monkeypatch, segments, locate, speed=None):
        speed = speed or {"ratio": 1.0, "label": None, "scores": {}}

        async def fake_measure(
            ref_sample, dub_sample, on_window=None, should_stop=None, on_stage=None
        ):
            return [dict(s) for s in segments], speed

        monkeypatch.setattr(api, "measure", fake_measure)
        monkeypatch.setattr(api, "locate_steps", locate)
        monkeypatch.setattr(api, "_Files", lambda ref, dub, ratio=1.0: ratio)
        monkeypatch.setattr(api, "needs_patch", lambda files, step: False)

        async def edges_match(files, edge, delay_ms):
            return True, (0.0, 20.0)

        monkeypatch.setattr(api, "edge_matches", edges_match)

        async def nothing_differs(files, delay_ms, should_stop=None):
            return [], []

        monkeypatch.setattr(api, "sweep_content", nothing_differs)
        self.uncovered_calls = []

        def record_uncovered(files, start_delay_ms, end_delay_ms):
            self.uncovered_calls.append((files, start_delay_ms, end_delay_ms))
            return []

        monkeypatch.setattr(api, "uncovered_sound", record_uncovered)
        monkeypatch.setattr(api, "leftover_sound", lambda files, start, end: [])
        monkeypatch.setattr(api, "_common_span", lambda files, delay_ms: (0.0, 3600.0))
        self.silent_dub, self.silent_dub_calls = [], []

        async def silent_dub(files, stretches, should_stop=None):
            self.silent_dub_calls.append(stretches)
            return self.silent_dub

        monkeypatch.setattr(api, "silent_dub_sound", silent_dub)

    @pytest.mark.asyncio
    async def test_a_jump_says_when_its_place_is_not_sure(self, monkeypatch):
        async def locate(ref_sample, dub_sample, progressive, should_stop=None, ratio=1.0):
            return [dict(s, ref_sec=200.0, dub_sec=200.0) for s in progressive["steps"]]

        async def unsure(files, steps, index, should_stop=None):
            return (100.0, 400.0)

        self._patch(monkeypatch, self._STEPPED, locate)
        monkeypatch.setattr(api, "unsure_stretch", unsure)
        steps = (await api.run("ref.wav", "dub.wav")).progressive["steps"]

        assert [step["unsure_ref_sec"] for step in steps] == [(100.0, 400.0)]

    @pytest.mark.asyncio
    async def test_not_constant_when_no_jump_is_left(self, monkeypatch):
        async def locate(ref_sample, dub_sample, progressive, should_stop=None, ratio=1.0):
            return []

        self._patch(monkeypatch, self._STEPPED, locate)
        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.NOT_CONSTANT
        assert result.progressive is None

    @pytest.mark.asyncio
    async def test_judged_again_with_the_windows_measured_again(self, monkeypatch):
        async def locate(*args, **kwargs):
            raise AssertionError("there is no jump left to locate")

        async def recheck(ref_sample, dub_sample, segments, progressive, should_stop=None):
            assert len(progressive["steps"]) == 1
            return [dict(s, Delay=0) for s in segments]

        self._patch(monkeypatch, self._STEPPED, locate)
        monkeypatch.setattr(api, "recheck_windows", recheck)
        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.CONSTANT
        assert [s["Delay"] for s in result.segments] == [0] * 8

    @pytest.mark.asyncio
    async def test_the_total_is_that_of_the_jumps_left(self, monkeypatch):
        async def locate(ref_sample, dub_sample, progressive, should_stop=None, ratio=1.0):
            return [dict(progressive["steps"][0], jump_ms=1990)]

        self._patch(monkeypatch, self._STEPPED, locate)
        result = await api.run("ref.wav", "dub.wav")

        assert result.progressive["total_jump_ms"] == 1990

    def test_only_the_speed_is_left_without_jumps_on_a_conversion(self):
        result = AnalysisResult(
            segments=[], verdict=Verdict.DRIFT, drift={"ratio": 1.04},
            progressive={"start_delay_ms": 120.4, "steps": [{}], "total_jump_ms": 180},
        )
        api._set_steps(result, [])

        assert result.verdict is Verdict.DRIFT
        assert result.progressive is None
        assert result.drift["delay_after_tempo_ms"] == 120

    @pytest.mark.asyncio
    async def test_a_jump_says_whether_it_is_a_scene(self, monkeypatch):
        async def locate(ref_sample, dub_sample, progressive, should_stop=None, ratio=1.0):
            return [dict(s, ref_sec=200.0, dub_sec=200.0) for s in progressive["steps"]]

        self._patch(monkeypatch, self._STEPPED, locate)
        monkeypatch.setattr(api, "needs_patch", lambda files, step: step["jump_ms"] == 2000)
        monkeypatch.setattr(api, "quiet_point", lambda files, step: step["ref_sec"] + 0.5)
        monkeypatch.setattr(api, "sound_beside", lambda files, steps, i: [(202.0, 203.0)])

        result = await api.run("ref.wav", "dub.wav")

        assert [step["patch"] for step in result.progressive["steps"]] == [True]
        [step] = result.progressive["steps"]
        assert step["beside"] == [(202.0, 203.0)]
        # Moved to the quiet, in both files.
        assert (step["ref_sec"], step["dub_sec"]) == (200.5, 200.5)

    @pytest.mark.asyncio
    async def test_content_that_differs_is_noted_unless_an_edge_note_covers_it(
        self, monkeypatch
    ):
        constant = [dict(s, Delay=120) for s in self._STEPPED]
        self._patch(monkeypatch, constant, None)

        async def ending_differs(files, edge, delay_ms):
            return edge == "start", (7130.0, 7150.0)

        async def two_stretches(files, delay_ms, should_stop=None):
            return (
                [(3000.0, 3060.0), (7100.0, 7150.0)],
                [(4000.0, 4060.0, -297.4), (7100.0, 7150.0, 120.0)],
            )

        monkeypatch.setattr(api, "edge_matches", ending_differs)
        monkeypatch.setattr(api, "sweep_content", two_stretches)

        result = await api.run("ref.wav", "dub.wav")

        assert result.differing == [{"start_sec": 3000.0, "end_sec": 3060.0}]
        assert result.shifted == [{"start_sec": 4000.0, "end_sec": 4060.0, "off_ms": -297}]

    @pytest.mark.asyncio
    async def test_sound_the_dub_lacks_is_checked_at_the_constant_delay(self, monkeypatch):
        constant = [dict(s, Delay=120) for s in self._STEPPED]
        self._patch(monkeypatch, constant, None)

        await api.run("ref.wav", "dub.wav")
        assert self.uncovered_calls == [(1.0, 120, 120)]

        def logo_at_the_start(files, start_delay_ms, end_delay_ms):
            return [{"edge": "start", "start_sec": 0.0, "end_sec": 0.12}]

        monkeypatch.setattr(api, "uncovered_sound", logo_at_the_start)
        result = await api.run("ref.wav", "dub.wav")
        assert result.uncovered == [{"edge": "start", "start_sec": 0.0, "end_sec": 0.12}]

    async def _run_with_a_recap(self, monkeypatch, recap_sec, matches, uncovered=True):
        """A first window that measured nothing, `recap_sec` of sound only the
        reference has, and whether the 20 s after it match."""
        segments = [dict(s, Delay=recap_sec * 1000) for s in self._STEPPED]
        segments[0] = dict(segments[0], Delay=-43157, Score=12.0)
        self._patch(monkeypatch, segments, None)
        probed = []

        async def probe(files, edge, delay_ms):
            if edge == "start":
                probed.append(delay_ms)
                return matches, (float(recap_sec), recap_sec + 20.0)
            return True, (7130.0, 7150.0)

        monkeypatch.setattr(api, "edge_matches", probe)
        if uncovered:
            monkeypatch.setattr(api, "uncovered_sound", lambda files, start, end: [
                {"edge": "start", "start_sec": 1.7, "end_sec": float(recap_sec)}
            ])
        return await api.run("ref.wav", "dub.wav"), probed

    @pytest.mark.asyncio
    async def test_a_recap_the_dub_lacks_is_not_an_intro_that_differs(self, monkeypatch):
        result, probed = await self._run_with_a_recap(monkeypatch, 52, matches=True)
        assert probed == [52000]
        assert result.unmatched_edges == []
        assert [stretch["edge"] for stretch in result.uncovered] == ["start"]

    @pytest.mark.asyncio
    async def test_an_intro_that_differs_after_the_recap_is_still_noted(self, monkeypatch):
        result, _ = await self._run_with_a_recap(monkeypatch, 52, matches=False)
        assert [edge["edge"] for edge in result.unmatched_edges] == ["start"]

    @pytest.mark.asyncio
    async def test_a_short_logo_does_not_explain_the_whole_window(self, monkeypatch):
        # 5 s of logo, and only 20 of the 55 s left are known to match.
        result, _ = await self._run_with_a_recap(monkeypatch, 5, matches=True)
        assert [edge["edge"] for edge in result.unmatched_edges] == ["start"]

    @pytest.mark.asyncio
    async def test_an_intro_that_differs_is_noted_without_a_recap(self, monkeypatch):
        result, probed = await self._run_with_a_recap(
            monkeypatch, 52, matches=True, uncovered=False
        )
        assert [edge["edge"] for edge in result.unmatched_edges] == ["start"]
        assert probed == []

    @pytest.mark.asyncio
    async def test_sound_left_over_in_the_dub_is_noted(self, monkeypatch):
        constant = [dict(s, Delay=-5000) for s in self._STEPPED]
        self._patch(monkeypatch, constant, None)
        seen = []
        stretch = {
            "edge": "start", "start_sec": 0.0, "end_sec": 1.0,
            "dub_start_sec": 5.0, "dub_end_sec": 6.0,
        }

        def leftover(files, start_delay_ms, end_delay_ms):
            seen.append((start_delay_ms, end_delay_ms))
            return [stretch]

        monkeypatch.setattr(api, "leftover_sound", leftover)
        result = await api.run("ref.wav", "dub.wav")

        assert seen == [(-5000, -5000)]
        assert result.leftover == [stretch]

    @pytest.mark.asyncio
    async def test_sound_the_dub_lacks_is_checked_after_every_jump(self, monkeypatch):
        async def fake_locate(ref, dub, progressive, should_stop=None, ratio=1.0):
            return progressive["steps"]

        self._patch(monkeypatch, self._STEPPED, fake_locate)

        await api.run("ref.wav", "dub.wav")

        assert self.uncovered_calls == [(1.0, 0, 2000)]

    @pytest.mark.asyncio
    async def test_silent_dub_is_looked_for_outside_the_jumps(self, monkeypatch):
        async def fake_locate(ref, dub, progressive, should_stop=None, ratio=1.0):
            return [dict(s, span_ref_sec=(3000.0, 3001.0)) for s in progressive["steps"]]

        self._patch(monkeypatch, self._STEPPED, fake_locate)

        await api.run("ref.wav", "dub.wav")

        # The pause the jump inserts (2 s) is left out too.
        assert self.silent_dub_calls == [[(0.0, 3000.0, 0), (3003.0, 3600.0, 2000)]]

    @pytest.mark.asyncio
    async def test_a_silent_stretch_is_not_also_content_that_differs(self, monkeypatch):
        constant = [dict(s, Delay=0) for s in self._STEPPED]
        self._patch(monkeypatch, constant, None)

        async def two_differ(files, delay_ms, should_stop=None):
            return [(600.0, 680.0), (1200.0, 1260.0)], []

        monkeypatch.setattr(api, "sweep_content", two_differ)
        self.silent_dub = [{"edge": "middle", "start_sec": 612.0, "end_sec": 664.0}]

        result = await api.run("ref.wav", "dub.wav")

        assert result.silent_dub == self.silent_dub
        assert result.differing == [{"start_sec": 1200.0, "end_sec": 1260.0}]

    @pytest.mark.asyncio
    async def test_sound_the_dub_lacks_is_not_checked_without_a_correction(self, monkeypatch):
        unrelated = [
            dict(s, Score=3.0, Delay=1000 * i) for i, s in enumerate(self._STEPPED)
        ]
        self._patch(monkeypatch, unrelated, None)

        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.UNRELATED
        assert self.uncovered_calls == []

    def test_a_conversion_is_checked_on_the_corrected_dub(self):
        result = api.AnalysisResult(
            segments=[], verdict=Verdict.DRIFT,
            drift={"ratio": 25 / 24, "delay_after_tempo_ms": -40},
        )

        assert api._applied_delays(result) == (-40, -40, 25 / 24)

    @pytest.mark.asyncio
    async def test_stages_after_the_windows_are_announced_in_order(self, monkeypatch):
        async def fake_locate(ref, dub, progressive, should_stop=None, ratio=1.0):
            return progressive["steps"]

        self._patch(monkeypatch, self._STEPPED, fake_locate)
        stages = []

        await api.run("ref.wav", "dub.wav", on_stage=stages.append)

        assert stages == [api.STAGE_JUMPS, api.STAGE_CONTENT]

    @pytest.mark.asyncio
    async def test_a_constant_delay_only_announces_the_content_check(self, monkeypatch):
        constant = [dict(s, Delay=120) for s in self._STEPPED]
        self._patch(monkeypatch, constant, None)
        stages = []

        await api.run("ref.wav", "dub.wav", on_stage=stages.append)

        assert stages == [api.STAGE_CONTENT]

    @pytest.mark.asyncio
    async def test_only_a_constant_delay_is_checked_for_content_that_differs(
        self, monkeypatch
    ):
        async def fake_locate(ref, dub, progressive, should_stop=None, ratio=1.0):
            return progressive["steps"]

        async def unexpected(*args, **kwargs):
            raise AssertionError("should not be called")

        self._patch(monkeypatch, self._STEPPED, fake_locate)
        monkeypatch.setattr(api, "sweep_content", unexpected)

        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.PROGRESSIVE
        assert result.differing == []

    _VERSIONS = _windows([0, 0, 40000, 95000, 95000, 97000, 137000, 177000])

    @pytest.mark.asyncio
    async def test_two_versions_stop_at_the_windows(self, monkeypatch):
        async def locate(*args, **kwargs):
            raise AssertionError("nothing is located unless asked for")

        self._patch(monkeypatch, self._VERSIONS, locate)
        stages = []
        result = await api.run("ref.wav", "dub.wav", on_stage=stages.append)

        assert result.verdict is Verdict.PROGRESSIVE
        assert result.at_a_glance
        jumps = [step["jump_ms"] for step in result.progressive["steps"]]
        assert jumps == [40000, 55000, 2000, 40000, 40000]
        assert stages == []

    @pytest.mark.asyncio
    async def test_two_versions_in_detail_go_on_from_the_windows(self, monkeypatch):
        located = []

        async def locate(ref_sample, dub_sample, progressive, should_stop=None, ratio=1.0):
            located.append(progressive)
            return progressive["steps"]

        self._patch(monkeypatch, self._VERSIONS, locate)
        first = await api.run("ref.wav", "dub.wav")

        async def measure(*args, **kwargs):
            raise AssertionError("already measured")

        monkeypatch.setattr(api, "measure", measure)
        monkeypatch.setattr(api, "needs_patch", lambda files, step: False)
        result = await api.run(
            "ref.wav", "dub.wav", versions_detail=True, measured=(first.segments, first.speed),
        )

        assert len(located) == 1
        assert not result.at_a_glance

    async def _run_with_jumps(self, monkeypatch, jumps_ms, swept, spans=None):
        """run() on a progressive delay located with these jumps, the sweep
        between them finding `swept`; also the number of sweeps."""
        async def located(ref, dub, progressive, should_stop=None, ratio=1.0):
            return [
                {"jump_ms": ms, "ref_sec": 1000.0 * i, "dub_sec": 1000.0 * i, "action": "insert",
                 "span_ref_sec": (1000.0 * i, 1000.0 * i), "before_delay_ms": 0,
                 "after_delay_ms": ms, "span_dub_sec": (spans or {}).get(i, (1000.0 * i,) * 2)}
                for i, ms in enumerate(jumps_ms, start=1)
            ]

        sweeps = []

        async def sweep(files, progressive, should_stop=None):
            sweeps.append(progressive)
            return swept

        self._patch(monkeypatch, self._STEPPED, located)
        monkeypatch.setattr(api, "sweep_between_jumps", sweep)
        return await api.run("ref.wav", "dub.wav"), len(sweeps)

    @pytest.mark.asyncio
    async def test_short_jumps_are_not_swept(self, monkeypatch):
        # Longer pauses, as in most episodes: no time spent on them.
        result, sweeps = await self._run_with_jumps(monkeypatch, [2000, 1400], None)
        assert sweeps == 0
        assert result.jumps_doubt is None

    @pytest.mark.asyncio
    async def test_a_little_that_does_not_match_is_noted_without_doubting_the_jumps(
        self, monkeypatch
    ):
        result, sweeps = await self._run_with_jumps(
            monkeypatch, [2000, 40_000], ([(500.0, 560.0)], 4000.0)
        )
        assert sweeps == 1
        assert result.differing == [{"start_sec": 500.0, "end_sec": 560.0}]
        assert result.jumps_doubt is None

    @pytest.mark.asyncio
    async def test_too_much_that_does_not_match_puts_the_jumps_in_doubt(self, monkeypatch):
        result, _ = await self._run_with_jumps(
            monkeypatch, [40_000, 25_000], ([(500.0, 700.0), (1500.0, 1700.0)], 4000.0)
        )
        assert result.jumps_doubt.startswith("10% of the reference still does not match")

    @pytest.mark.asyncio
    async def test_jumps_that_contradict_each_other_are_in_doubt(self, monkeypatch):
        result, _ = await self._run_with_jumps(
            monkeypatch, [2000, 1500], ([], 4000.0), spans={2: (900.0, 950.0)}
        )
        assert "contradict each other" in result.jumps_doubt

    @pytest.mark.asyncio
    async def test_an_ending_that_differs_inside_a_matching_window_is_noted(
        self, monkeypatch
    ):
        constant = [dict(s, Delay=120) for s in self._STEPPED]
        self._patch(monkeypatch, constant, None)
        probed = []

        async def ending_differs(files, edge, delay_ms):
            probed.append((edge, delay_ms))
            return edge == "start", (7000.0, 7020.0)

        monkeypatch.setattr(api, "edge_matches", ending_differs)

        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.CONSTANT
        assert probed == [("start", 120), ("end", 120)]
        assert result.unmatched_edges == [{"edge": "end", "start_sec": 7000.0, "end_sec": 7020.0}]

    @pytest.mark.asyncio
    async def test_an_edge_window_that_measured_nothing_is_not_probed(self, monkeypatch):
        segments = [dict(s, Delay=120) for s in self._STEPPED]
        segments[-1] = dict(segments[-1], Delay=55555, Score=3.0)
        self._patch(monkeypatch, segments, None)
        probed = []

        async def record(files, edge, delay_ms):
            probed.append(edge)
            return True, (0.0, 20.0)

        monkeypatch.setattr(api, "edge_matches", record)

        result = await api.run("ref.wav", "dub.wav")

        assert probed == ["start"]
        assert [edge["edge"] for edge in result.unmatched_edges] == ["end"]

    @pytest.mark.asyncio
    async def test_progressive_jumps_are_located(self, monkeypatch):
        async def fake_locate(ref, dub, progressive, should_stop=None, ratio=1.0):
            return [dict(step, dub_sec=3500.0, action="insert") for step in progressive["steps"]]

        self._patch(monkeypatch, self._STEPPED, fake_locate)

        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.PROGRESSIVE
        assert result.progressive["steps"][0]["dub_sec"] == 3500.0

    @pytest.mark.asyncio
    async def test_jumps_on_top_of_a_conversion_are_located_at_its_speed(self, monkeypatch):
        ratio = 25 / 24
        seen = {}

        async def fake_locate(ref, dub, progressive, should_stop=None, ratio=1.0):
            seen["ratio"] = ratio
            return [dict(step, dub_sec=3500.0, action="cut") for step in progressive["steps"]]

        # The conversion's own drift, plus 1 s the dub has extra halfway.
        segments = [
            dict(s, Delay=round((s["StartSec"] + 30) * (1 - 1 / ratio) * 1000)
                 - (1000 if s["StartSec"] > 3500 else 0))
            for s in self._STEPPED
        ]
        speed = {"ratio": ratio, "label": "25/24", "scores": {}}
        self._patch(monkeypatch, segments, fake_locate, speed)

        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.DRIFT
        assert seen["ratio"] == pytest.approx(ratio)
        assert result.progressive["steps"][0]["dub_sec"] == 3500.0

    @pytest.mark.asyncio
    async def test_a_failed_location_keeps_the_verdict_and_the_brackets(self, monkeypatch):
        async def failing_locate(ref, dub, progressive, should_stop=None, ratio=1.0):
            raise AudioProcessingError("boom")

        self._patch(monkeypatch, self._STEPPED, failing_locate)

        result = await api.run("ref.wav", "dub.wav")

        assert result.verdict is Verdict.PROGRESSIVE
        assert "dub_sec" not in result.progressive["steps"][0]

    @pytest.mark.asyncio
    async def test_other_verdicts_locate_nothing(self, monkeypatch):
        async def unexpected_locate(*args, **kwargs):
            raise AssertionError("should not be called")

        constant = [dict(s, Delay=120) for s in self._STEPPED]
        self._patch(monkeypatch, constant, unexpected_locate)

        assert (await api.run("ref.wav", "dub.wav")).verdict is Verdict.CONSTANT


class _KeepCacheOff:
    keep_cache = False


class _Source:
    def __init__(self, name):
        self._name = name

    def get_sample_path(self):
        return self._name


class TestAnalyzeSampleCleanup:
    """With keep_cache off, who deletes the samples and when."""

    def _patch(self, monkeypatch, *, fail=False):
        discarded = []

        async def fake_segment_delays(ref_sample, dub_sample, **kwargs):
            if fail:
                raise AudioProcessingError("boom")
            return _SEGMENTS

        monkeypatch.setattr(api, "get_config", lambda: _KeepCacheOff())
        monkeypatch.setattr(
            api, "get_sample_pair",
            lambda ref, dub, should_stop=None: (ref.get_sample_path(), dub.get_sample_path()),
        )
        monkeypatch.setattr(api, "detect_speed_ratio", _no_conversion)
        monkeypatch.setattr(api, "segment_delays", fake_segment_delays)
        monkeypatch.setattr(api, "discard_samples", lambda *paths: discarded.extend(paths))
        monkeypatch.setattr(
            api, "evaluate", lambda segments, speed=None: AnalysisResult(segments=segments)
        )
        return discarded

    @pytest.mark.asyncio
    async def test_deleted_before_returning_by_default(self, monkeypatch):
        discarded = self._patch(monkeypatch)

        await api.analyze(_Source("ref.wav"), _Source("dub.wav"))

        assert discarded == ["ref.wav", "dub.wav"]

    @pytest.mark.asyncio
    async def test_left_for_the_caller_with_keep_samples(self, monkeypatch):
        discarded = self._patch(monkeypatch)

        result = await api.analyze(_Source("ref.wav"), _Source("dub.wav"), keep_samples=True)

        assert discarded == []
        assert (result.ref_sample, result.dub_sample) == ("ref.wav", "dub.wav")

    @pytest.mark.asyncio
    async def test_keep_samples_does_not_apply_to_a_failed_analysis(self, monkeypatch):
        discarded = self._patch(monkeypatch, fail=True)

        with pytest.raises(AudioProcessingError):
            await api.analyze(_Source("ref.wav"), _Source("dub.wav"), keep_samples=True)

        assert discarded == ["ref.wav", "dub.wav"]


class TestTwoVersions:
    """Told from the windows alone, and not from one that measured wrong."""

    @staticmethod
    def _told(delays):
        segments = [
            {"Delay": delay, "Score": 90.0, "StartSec": 300.0 * i, "EndSec": 300.0 * i + 60,
             "Retried": False}
            for i, delay in enumerate(delays)
        ]
        return api.two_versions(api.evaluate(segments))

    @pytest.mark.parametrize("delays", [
        [0, 0, 40000, 40000, 95000, 95000, 125000, 125000],
        [0, 0, -40000, -40000, -95000, -95000, -125000, -125000],  # only in the dub
        [0, 54000, 261000, 335000, 335000, 479000],                # nearly every window
    ])
    def test_scenes(self, delays):
        assert self._told(delays)

    @pytest.mark.parametrize("delays", [
        [0, 2000, 2000, 4000, 4000, 6000, 8000, 10000],  # pauses
        [0, 0, 6400, 6400, 12100, 12100],                # short scenes
        [0, 0, 2000, 57000, 4000, 4000, 6000, 6000],     # one window off
        [57000, 0, 0, 2000, 57000, 4000, 4000],          # two of them
        [0, 0, 90000, 90000, 90000, 92000, 92000],       # the opening is missing
        [0, 0, 90000, 90000, 90000, 150000, 150000],     # and the ending
        [0, 0, 2000, 2000, 4000, -57000],                # the last one
        [0, 0, 0, 0, 0],
    ])
    def test_anything_else(self, delays):
        assert not self._told(delays)


class TestSettleConversion:
    """Which of two conversions 0.1% apart it is, when the windows alone do
    not tell."""

    _PAL = KNOWN_CONVERSIONS["23.976 -> 25 fps"]
    _NEAR = KNOWN_CONVERSIONS["24 -> 25 fps"]

    def _segments(self, pauses_ms):
        """Windows every 326 s of a dub 25/23.976 faster, with the pauses
        found so far in each."""
        return [
            {
                "StartSec": 326.0 * i, "EndSec": 326.0 * i + 60, "Score": 40.0,
                "Delay": (326 * i + 30) * (1 - 1 / self._PAL) * 1000 + pause,
            }
            for i, pause in enumerate(pauses_ms)
        ]

    def _patch(self, monkeypatch, answer):
        asked = []

        async def settle(ref, dub, windows, *near_and_stop):
            asked.append(near_and_stop[:2])
            return answer

        monkeypatch.setattr(api, "settle_ratio", settle)
        return asked

    @pytest.mark.asyncio
    async def test_not_asked_when_the_windows_tell(self, monkeypatch):
        asked = self._patch(monkeypatch, None)
        speed = {"ratio": self._NEAR, "label": "25/24"}
        await api._settle_conversion("ref", "dub", self._segments([0] * 9), speed)
        assert asked == []
        assert "settled" not in speed

    @pytest.mark.asyncio
    async def test_regular_pauses_look_like_the_other_one(self, monkeypatch):
        # The pauses of a real dub, 375 ms each: at nearly every window, where
        # the 0.1% moves the delay 312 ms the other way.
        segments = self._segments([0, 0, 0, -375, -750, -1125, -1500, -1875, -2250])
        asked = self._patch(monkeypatch, self._PAL)
        speed = {"ratio": self._PAL, "label": "25/23.976"}
        for segment in segments:
            segment["Reliable"] = True
        near = (self._PAL, self._NEAR)
        assert min(near, key=lambda ratio: api._unevenness(
            api._without_speed(segments, ratio), 100
        )) == self._NEAR

        await api._settle_conversion("ref", "dub", segments, speed)

        assert [set(pair) for pair in asked] == [set(near)]
        assert speed["settled"] == self._PAL
        assert evaluate(segments, speed).drift["conversion"] == "23.976 -> 25 fps"

    @pytest.mark.asyncio
    async def test_nothing_to_settle_without_a_conversion(self, monkeypatch):
        asked = self._patch(monkeypatch, None)
        await api._settle_conversion("ref", "dub", _SEGMENTS, {"ratio": 1.0, "label": None})
        assert asked == []
