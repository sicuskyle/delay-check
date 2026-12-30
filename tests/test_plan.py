import json

import pytest

from delay_check.api import AnalysisResult, Verdict
from delay_check.fileinfo import FileInfo
from delay_check.plan import (
    PlanError, build_plan, default_plan_path, left_by_hand, why_no_plan, write_plan,
)


def _files(tmp_path, ref="ref.dts", dub="dub.eac3"):
    return (
        FileInfo(tmp_path / ref, "reference", tmp_path),
        FileInfo(tmp_path / dub, "dubbed", tmp_path),
    )


def _constant(**fields):
    fields.setdefault("ref_length_sec", 2712.2561)
    return AnalysisResult(segments=[], verdict=Verdict.CONSTANT, median_delay_ms=-5029, **fields)


_LOCATED = {
    "before_time_sec": 480.0, "after_time_sec": 540.0,
    "before_delay_ms": 1685, "after_delay_ms": 3690, "jump_ms": 2005,
    "ref_sec": 515.574, "dub_sec": 513.8894, "action": "insert",
    "span_ref_sec": (513.8, 517.0), "span_dub_sec": (512.1151, 515.3149),
}


def _progressive(*steps):
    return AnalysisResult(
        segments=[], verdict=Verdict.PROGRESSIVE, ref_length_sec=2712.256,
        progressive={"start_delay_ms": 1685, "steps": list(steps),
                     "total_jump_ms": sum(s["jump_ms"] for s in steps)},
    )


class TestBuild:
    def test_a_constant_delay(self, tmp_path):
        plan = build_plan(_constant(), *_files(tmp_path))
        assert plan["plan"] == "delay-sync" and plan["version"] == 1
        assert plan["verdict"] == "constant"
        assert plan["delay_ms"] == -5029 and plan["jumps"] == []
        assert plan["reference"] == {"file": "ref.dts", "length_sec": 2712.256}
        assert plan["dub"] == {"file": "dub.eac3"}

    def test_each_jump_in_the_original_dub(self, tmp_path):
        cut = dict(_LOCATED, jump_ms=-480.4, action="cut", dub_sec=1870.5,
                   span_dub_sec=(1869.9, 1871.2))
        plan = build_plan(_progressive(_LOCATED, cut), *_files(tmp_path))
        assert plan["delay_ms"] == 1685
        assert plan["jumps"] == [
            {"action": "insert", "at_sec": 513.889, "amount_ms": 2005,
             "span_sec": [512.115, 515.315]},
            {"action": "cut", "at_sec": 1870.5, "amount_ms": 480, "span_sec": [1869.9, 1871.2]},
        ]

    def test_a_scene_says_what_to_take_from_the_reference(self, tmp_path):
        scene = dict(_LOCATED, patch=True)
        plan = build_plan(_progressive(_LOCATED, scene), *_files(tmp_path))
        assert "patch_ref_sec" not in plan["jumps"][0]
        assert plan["jumps"][1]["patch_ref_sec"] == [515.574, 517.579]
        [note] = plan["notes"]
        assert note["text"].startswith("1 of the 2 jumps (#2) is a scene the dub lacks")
        assert "only puts silence there" in note["text"]
        assert note["by_hand"]

    def test_what_to_mute_in_the_original_dub(self, tmp_path):
        leftover = [{"edge": "start", "start_sec": 0.0, "end_sec": 0.993,
                     "dub_start_sec": 5.0294, "dub_end_sec": 6.0221}]
        plan = build_plan(_constant(leftover=leftover), *_files(tmp_path))
        assert plan["mutes"] == [{"edge": "start", "start_sec": 5.029, "end_sec": 6.022}]

    def test_what_it_does_not_fix_goes_in_the_notes(self, tmp_path):
        result = _constant(
            differing=[{"start_sec": 600.0, "end_sec": 660.0}],
            shifted=[{"start_sec": 900.0, "end_sec": 960.0, "off_ms": -300}],
            uncovered=[{"edge": "start", "start_sec": 0.0, "end_sec": 4.0}],
            unmatched_edges=[{"edge": "end", "start_sec": 2650.0, "end_sec": 2710.0}],
            isolated_windows=[
                {"start_sec": 300.0, "end_sec": 360.0, "delay_ms": -5200, "off_by_ms": -171},
            ],
        )
        notes = build_plan(result, *_files(tmp_path))["notes"]
        assert len(notes) == 5
        assert any("00:10:00.000 - 00:11:00.000" in note["text"] for note in notes)

    def test_only_what_has_to_be_done_by_hand_is_marked(self, tmp_path):
        stretch = {"start_sec": 900.0, "end_sec": 960.0}
        edge = {"edge": "start", "start_sec": 0.0, "end_sec": 52.0}
        for fields in ({"differing": [stretch]}, {"uncovered": [edge]}, {"unmatched_edges": [edge]},
                       {"shifted": [{**stretch, "off_ms": -300}]},
                       {"shifted": [{**stretch, "off_ms": 60}]},
                       {"silent_dub": [{"edge": "start", "start_sec": 0.0, "end_sec": 10.0}]},
                       {"silent_dub": [{"edge": "middle", **stretch}]}):
            assert left_by_hand(build_plan(_constant(**fields), *_files(tmp_path))) == 1, fields
        logo = {"edge": "end", "start_sec": 2700.0, "end_sec": 2705.0}
        for fields in ({}, {"shifted": [{**stretch, "off_ms": -70}]}, {"silent_dub": [logo]},
                       {"isolated_windows": [{**stretch, "delay_ms": -5200, "off_by_ms": -171}]}):
            assert left_by_hand(build_plan(_constant(**fields), *_files(tmp_path))) == 0, fields

    def test_a_jump_whose_place_is_not_sure_is_by_hand(self, tmp_path):
        unsure = dict(_LOCATED, jump_ms=-257, action="cut", unsure_ref_sec=(380.0, 716.0))
        plan = build_plan(_progressive(_LOCATED, unsure), *_files(tmp_path))
        assert left_by_hand(plan) == 1
        assert plan["notes"][0]["text"].startswith(
            "Jump 2 (-257 ms) could be anywhere between 00:06:20.000 and 00:11:56.000"
        )

    def test_a_barely_late_stretch_is_marked(self, tmp_path):
        result = _constant(shifted=[{"start_sec": 900.0, "end_sec": 960.0, "off_ms": -70}])
        notes = build_plan(result, *_files(tmp_path))["notes"]
        assert len(notes) == 1
        assert "70 ms late" in notes[0]["text"]
        assert "Probably not noticeable" in notes[0]["text"]

    def test_the_track_of_a_video(self, tmp_path):
        ref, dub = _files(tmp_path, "ref.mkv", "dub.mkv")
        ref.track_index, dub.track_index = 2, 1
        plan = build_plan(_constant(), ref, dub)
        assert plan["reference"]["track"] == 2 and plan["dub"]["track"] == 1


class TestNoPlan:
    @pytest.mark.parametrize("verdict, why", [
        (Verdict.DRIFT, "another speed"),
        (Verdict.NOT_CONSTANT, "not constant"),
        (Verdict.UNRELATED, "no delay"),
    ])
    def test_verdicts_delay_sync_cannot_apply(self, tmp_path, verdict, why):
        result = AnalysisResult(segments=[], verdict=verdict, ref_length_sec=60.0)
        assert why in why_no_plan(result)
        with pytest.raises(PlanError):
            build_plan(result, *_files(tmp_path))

    def test_a_jump_that_was_not_located(self, tmp_path):
        bracket = {k: _LOCATED[k] for k in
                   ("before_time_sec", "after_time_sec", "before_delay_ms", "after_delay_ms",
                    "jump_ms")}
        assert "could not be located" in why_no_plan(_progressive(_LOCATED, bracket))

    def test_two_versions_not_looked_at_in_detail(self):
        result = _progressive(_LOCATED)
        result.at_a_glance = True
        assert "two different versions" in why_no_plan(result)

    def test_jumps_in_doubt(self, tmp_path):
        result = _progressive(_LOCATED)
        result.jumps_doubt = "two of the jumps contradict each other"
        assert why_no_plan(result) == "two of the jumps contradict each other"
        with pytest.raises(PlanError, match="contradict"):
            build_plan(result, *_files(tmp_path))

    def test_a_stretch_the_jumps_do_not_explain_is_a_note(self, tmp_path):
        result = _progressive(_LOCATED)
        result.differing = [{"start_sec": 1620.0, "end_sec": 1680.0}]
        [note] = build_plan(result, *_files(tmp_path))["notes"]
        assert note["text"].startswith("00:27:00.000 - 00:28:00.000 in the reference does not")
        assert "a jump is missing" in note["text"]

    def test_without_the_reference_length(self):
        assert "length" in why_no_plan(_constant(ref_length_sec=None))

    def test_a_plan_is_made(self):
        assert why_no_plan(_constant()) is None
        assert why_no_plan(_progressive(_LOCATED)) is None


class TestWrite:
    def test_next_to_the_dub_with_its_name(self, tmp_path):
        _, dub = _files(tmp_path, dub="episode.dub.eac3")
        assert default_plan_path(dub) == tmp_path / "episode.dub.json"

    def test_round_trip(self, tmp_path):
        plan = build_plan(_constant(), *_files(tmp_path))
        path = write_plan(plan, tmp_path / "p.json")
        assert json.loads(path.read_text(encoding="utf-8")) == plan
