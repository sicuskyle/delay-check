from delay_check.api import AnalysisResult, Verdict
from delay_check.gui.summary import describe, DETECTED, NOT_DETECTED, NOT_CONSTANT


_SEGMENTS = [{"Delay": 5000, "Score": 90.0, "StartSec": 0.0, "EndSec": 60.0}]

_DRIFT = {
    "slope_ms_per_s": -42.7,
    "r_squared": 0.99,
    "percent": 4.27,
    "ppm": 42700,
    "direction": "SLOWER",
    "atempo": 1.04465,
}

_PROGRESSIVE = {
    "total_jump_ms": 2000.0,
    "steps": [{
        "before_time_sec": 60.0, "after_time_sec": 120.0,
        "before_delay_ms": 1000.0, "after_delay_ms": 3000.0,
        "jump_ms": 2000.0,
    }],
}


def _tags(summary) -> list[str]:
    """Tags in checklist order: constant delay, timebase drift, progressive."""
    return [check.tag for check in summary.checks]


def _text(summary) -> str:
    return "\n".join(summary.details)


class TestDescribe:
    """Same outcome table as TestDelayCheckOutcomes in test_cli, for the
    GUI's checklist. summary.py imports no Qt, so neither does this test.
    """

    def test_constant_delay_is_the_only_ok_outcome(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=100.0,
        ))

        assert summary.ok
        assert _tags(summary) == [DETECTED, NOT_DETECTED, NOT_DETECTED]
        assert "5000 ms" in summary.checks[0].value

    def test_constant_delay_does_not_report_other_findings(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=100.0, progressive=_PROGRESSIVE,
        ))

        assert _tags(summary) == [DETECTED, NOT_DETECTED, NOT_DETECTED]

    def test_no_median_with_drift(self):
        summary = describe(AnalysisResult(segments=_SEGMENTS, verdict=Verdict.DRIFT, drift=_DRIFT))

        assert not summary.ok
        assert _tags(summary) == [NOT_DETECTED, DETECTED, NOT_DETECTED]
        assert "4.270% slower" in summary.checks[1].value
        assert "atempo=1.044650" in _text(summary)

    def test_a_pitch_that_moved_with_the_speed_is_corrected_too(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.DRIFT, drift=dict(_DRIFT, pitch="moved"),
        ))

        assert "sounds that much lower" in _text(summary)
        assert "asetrate=50143," in _text(summary)
        assert "atempo" not in _text(summary)

    def test_no_median_with_progressive(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.PROGRESSIVE, progressive=_PROGRESSIVE
        ))

        assert not summary.ok
        assert _tags(summary) == [NOT_DETECTED, NOT_DETECTED, DETECTED]
        assert summary.checks[2].value == "1 jump(s), from 1000 to 3000 ms"
        # Only that it was detected -- no per-window breakdown in the GUI.
        assert "00:01:00.000" not in _text(summary)
        assert len(summary.details) == 1

    def test_nothing_detected_points_at_unrelated_or_recut_content(self):
        summary = describe(AnalysisResult(segments=_SEGMENTS))

        assert not summary.ok
        assert _tags(summary) == [NOT_DETECTED, NOT_DETECTED, NOT_DETECTED]
        assert summary.headline == "No reliable delay found"
        assert "cuts/versions" in _text(summary)

    def test_low_confidence_recommends_review_without_listing_windows(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.NOT_CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=40.0,
            out_of_sync=[{"segment_index": 3, "delay_found": 9000, "drift_amount": 4000}],
        ))

        assert not summary.ok
        assert _tags(summary) == [NOT_CONSTANT, NOT_DETECTED, NOT_DETECTED]
        assert "5000 ms" in summary.checks[0].value
        assert "9000" not in _text(summary)
        assert "Review the audio files visually" in _text(summary)

    def test_low_confidence_with_drift_does_not_recommend_visual_review(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.DRIFT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=40.0, drift=_DRIFT,
        ))

        assert _tags(summary) == [NOT_CONSTANT, DETECTED, NOT_DETECTED]
        assert "Review the audio files visually" not in _text(summary)

    def test_located_jumps_say_what_to_do(self):
        located = dict(
            _PROGRESSIVE["steps"][0], ref_sec=90.5, dub_sec=89.5, action="insert",
            span_ref_sec=(90.45, 90.6), span_dub_sec=(89.45, 89.6),
        )
        progressive = dict(_PROGRESSIVE, start_delay_ms=1685.0, steps=[located])
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.PROGRESSIVE, progressive=progressive,
        ))

        text = _text(summary)
        assert "Start: apply a delay of 1685 ms to the whole dub first." in text
        assert ("Jump 1: insert 2000 ms of silence at 00:01:30.500, anywhere from 00:01:30.450 "
                "to 00:01:30.600 (original dub: 00:01:29.500, from 00:01:29.450 "
                "to 00:01:29.600).") in text
        assert text.index("Start:") < text.index("Jump 1:")

    def test_two_versions_at_a_glance(self):
        step = dict(_PROGRESSIVE["steps"][0], jump_ms=54300.0)
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.PROGRESSIVE, at_a_glance=True,
            progressive={"start_delay_ms": -233, "total_jump_ms": 54300.0, "steps": [step]},
        ))
        assert summary.headline == "Two different versions"
        assert summary.checks[2].value.startswith("at least 1 jump(s)")
        text = _text(summary)
        assert "lacks at least 00:00:54.300" in text
        assert "00:01:00 - 00:02:00  the dub lacks 54.3 s" in text
        assert '"Analyze versions"' in text

    def test_a_jump_whose_place_is_not_sure_is_pointed_out(self):
        step = {
            "before_delay_ms": 1048, "after_delay_ms": 791, "jump_ms": -257, "action": "cut",
            "before_time_sec": 228.0, "after_time_sec": 755.0, "ref_sec": 395.0, "dub_sec": 394.0,
            "span_ref_sec": (394.0, 396.0), "span_dub_sec": (393.0, 395.0),
            "unsure_ref_sec": (380.0, 716.0),
        }
        text = _text(describe(AnalysisResult(
            segments=[], verdict=Verdict.PROGRESSIVE,
            progressive={"start_delay_ms": 1048, "steps": [step], "total_jump_ms": -257},
        )))
        assert "could be anywhere between 00:06:20.000 and 00:11:56.000" in text

    def test_a_scene_is_taken_from_the_reference(self):
        scene = dict(
            _PROGRESSIVE["steps"][0], ref_sec=90.5, dub_sec=89.5, action="insert", patch=True,
            span_ref_sec=(90.45, 90.6), span_dub_sec=(89.45, 89.6),
        )
        text = _text(describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.PROGRESSIVE,
            progressive=dict(_PROGRESSIVE, start_delay_ms=1685.0, steps=[scene]),
        )))
        assert "insert 2000 ms of the reference (00:01:30.500 - 00:01:32.500) at" in text
        assert "ms of silence" not in text
        assert "The dub lacks a scene the reference has (00:00:02.000 in all)." in text
        assert "Silence would leave those scenes mute" in text

    def test_window_slightly_off_is_pointed_out(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=11,
            correlated_delays=[11], confidence_percent=100.0,
            isolated_windows=[{
                "start_sec": 4614.08, "end_sec": 4674.08, "delay_ms": -102, "off_by_ms": -113,
            }],
        ))

        assert summary.ok
        assert "measured -102 ms (-113 ms off)" in _text(summary)

    def test_unmatched_intro_is_pointed_out(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=100.0,
            unmatched_edges=[{"edge": "start", "start_sec": 0.0, "end_sec": 60.0}],
        ))

        assert summary.ok
        assert "The intro does not match (00:00:00.000 - 00:01:00.000)" in _text(summary)

    def test_content_that_differs_is_pointed_out(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=100.0,
            differing=[{"start_sec": 3000.0, "end_sec": 3060.0}],
        ))

        assert summary.ok
        assert "00:50:00.000 - 00:51:00.000 does not match at this delay" in _text(summary)

    def test_jumps_in_doubt_say_so_and_list_what_does_not_match(self):
        summary = describe(AnalysisResult(
            segments=[], verdict=Verdict.PROGRESSIVE,
            progressive={"start_delay_ms": 0, "total_jump_ms": 40_000, "steps": [{
                "before_time_sec": 0.0, "after_time_sec": 60.0, "before_delay_ms": 0,
                "after_delay_ms": 40_000, "jump_ms": 40_000,
            }]},
            jumps_doubt="two of the jumps contradict each other",
            differing=[{"start_sec": 3000.0, "end_sec": 3060.0}],
        ))
        doubt, stretch = summary.details[-2:]
        assert doubt.startswith("Do not apply these jumps as they are: two of the jumps")
        assert "does not match at 00:50:00.000 - 00:51:00.000" in stretch

    def test_a_shifted_stretch_is_pointed_out(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=100.0,
            shifted=[{"start_sec": 3000.0, "end_sec": 3060.0, "off_ms": 150}],
        ))

        assert summary.ok
        assert "00:50:00.000 - 00:51:00.000 the dub plays 150 ms early" in _text(summary)

    def test_only_a_barely_late_stretch_is_marked(self):
        for off_ms, marked in ((-70, True), (-99, True), (-100, False), (70, False)):
            text = _text(describe(AnalysisResult(
                segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=5000,
                correlated_delays=[5000], confidence_percent=100.0,
                shifted=[{"start_sec": 3000.0, "end_sec": 3060.0, "off_ms": off_ms}],
            )))
            assert f"the dub plays {abs(off_ms)} ms" in text
            assert ("probably not noticeable" in text) is marked

    def test_sound_only_the_reference_has_is_pointed_out(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=100.0,
            uncovered=[{"edge": "end", "start_sec": 3000.0, "end_sec": 3060.0}],
        ))

        assert summary.ok
        assert "sound at 00:50:00.000 - 00:51:00.000, after the dub ends" in _text(summary)

    def test_sound_the_dub_is_silent_under_is_for_information(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=0,
            correlated_delays=[0], confidence_percent=100.0,
            silent_dub=[{"edge": "end", "start_sec": 3000.0, "end_sec": 3005.0}],
        ))

        assert summary.ok
        assert "sound at 00:50:00.000 - 00:50:05.000 while the dub is silent" in _text(summary)

    def test_a_silence_in_the_middle_is_to_be_filled_by_hand(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=0,
            correlated_delays=[0], confidence_percent=100.0,
            silent_dub=[{"edge": "middle", "start_sec": 600.0, "end_sec": 630.0}],
        ))

        assert "sound at 00:10:00.000 - 00:10:30.000 while the dub is silent" in _text(summary)
        assert "The dub lacks that part: add it by hand." in _text(summary)

    def test_sound_left_over_in_the_dub_is_pointed_out(self):
        summary = describe(AnalysisResult(
            segments=_SEGMENTS, verdict=Verdict.CONSTANT, median_delay_ms=-5000,
            correlated_delays=[-5000], confidence_percent=100.0,
            leftover=[{
                "edge": "start", "start_sec": 0.0, "end_sec": 1.0,
                "dub_start_sec": 5.0, "dub_end_sec": 6.0,
            }],
        ))

        assert "The dub has sound at 00:00:05.000 - 00:00:06.000" in _text(summary)
        assert "clean start" in _text(summary)

    def test_drift_names_the_conversion_and_the_delay_left_after_it(self):
        drift = dict(_DRIFT, conversion="25 -> 23.976 fps", delay_after_tempo_ms=-40)
        summary = describe(AnalysisResult(segments=_SEGMENTS, verdict=Verdict.DRIFT, drift=drift))

        assert "(25 -> 23.976 fps)" in summary.checks[1].value
        assert "Then apply a delay of -40 ms." in _text(summary)
