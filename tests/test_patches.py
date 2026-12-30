from delay_check.api import AnalysisResult, Verdict
from delay_check.fileinfo import FileInfo
from delay_check.patches import (
    describe_patches, describe_versions, label_files, list_patches, patch_paths, write_patches,
)

_PAUSE = {
    "jump_ms": 2000.0, "ref_sec": 60.0, "dub_sec": 61.0, "action": "insert",
    "span_ref_sec": (59.9, 60.2), "span_dub_sec": (60.9, 61.2), "patch": False,
}
_SCENE = {
    "jump_ms": 37202.0, "ref_sec": 570.773, "dub_sec": 571.796, "action": "insert",
    "span_ref_sec": (570.445, 571.508), "span_dub_sec": (571.468, 572.531), "patch": True,
}


def _result(*steps):
    return AnalysisResult(
        segments=[], verdict=Verdict.PROGRESSIVE,
        progressive={"steps": list(steps), "total_jump_ms": sum(s["jump_ms"] for s in steps)},
    )


class TestListPatches:
    def test_only_the_scenes_with_the_number_of_their_jump(self):
        [patch] = list_patches(_result(_PAUSE, _SCENE))
        assert patch["jump"] == 2
        assert patch["from_sec"] == 570.773
        assert round(patch["to_sec"], 3) == 607.975
        assert patch["at_sec"] == 571.796

    def test_nothing_without_jumps_or_before_they_are_located(self):
        assert list_patches(AnalysisResult(segments=[])) == []
        assert list_patches(_result({"jump_ms": 2000.0})) == []


class TestDescribePatches:
    def test_which_jumps_and_how_much(self):
        assert describe_patches(_result(_PAUSE, _SCENE)) == (
            "1 of the 2 jumps (#2) is a scene the dub lacks and the reference has with sound, "
            "00:00:37.202 in all"
        )

    def test_several(self):
        assert describe_patches(_result(_SCENE, _PAUSE, _SCENE)).startswith(
            "2 of the 3 jumps (#1, #3) are scenes"
        )

    def test_all_of_them(self):
        assert describe_patches(_result(_SCENE, _SCENE)).startswith("all 2 jumps are scenes")
        assert describe_patches(_result(_SCENE)).startswith("the jump is a scene")

    def test_none(self):
        assert describe_patches(_result(_PAUSE)) is None


class TestDescribeVersions:
    _CUT = {
        "jump_ms": -24000.0, "ref_sec": 900.0, "dub_sec": 940.0, "action": "cut",
        "span_ref_sec": (899.9, 900.1), "span_dub_sec": (939.9, 940.1), "patch": False,
    }

    def test_scenes_the_dub_lacks(self):
        assert describe_versions(_result(_PAUSE, _SCENE)) == (
            "The dub lacks a scene the reference has (00:00:37.202 in all)."
        )
        assert "lacks 2 scenes" in describe_versions(_result(_SCENE, _SCENE))

    def test_scenes_only_the_dub_has(self):
        assert describe_versions(_result(self._CUT, dict(_PAUSE, jump_ms=-2000.0))) == (
            "The dub has 00:00:26.000 the reference lacks."
        )

    def test_both(self):
        text = describe_versions(_result(_SCENE, self._CUT))
        assert "lacks a scene the reference has" in text
        assert text.endswith("and has 00:00:24.000 the reference lacks.")

    def test_from_the_windows_alone(self):
        result = _result({"jump_ms": 54300.0}, {"jump_ms": 2000.0}, {"jump_ms": -12000.0})
        result.at_a_glance = True
        assert describe_versions(result) == (
            "The dub lacks at least 00:00:56.300 the reference has and has at least "
            "00:00:12.000 the reference lacks."
        )

    def test_not_when_they_are_only_pauses(self):
        assert describe_versions(_result(_PAUSE, dict(_PAUSE, jump_ms=-2000.0))) is None
        assert describe_versions(AnalysisResult(segments=[])) is None


class TestLabelFiles:
    def test_one_label_to_take_and_two_to_place(self):
        reference, dub = label_files(_result(_SCENE))
        assert reference == (
            "570.773000\t607.975000\tPatch 1: 37.202 s, goes at 00:09:31.796 of the original "
            "dub\n"
        )
        assert dub.splitlines() == [
            "571.468000\t572.531000\tPatch 1: anywhere here",
            "571.796000\t571.796000\tPatch 1: 37.202 s, from 00:09:30.773 of the reference",
        ]

    def test_the_pauses_are_there_too(self):
        reference, dub = label_files(_result(_PAUSE, _SCENE))
        assert reference.splitlines()[0] == (
            "60.000000\t62.000000\tSilence 1: 2.000 s, goes at 00:01:01.000 of the original dub"
        )
        assert dub.splitlines()[1] == "61.000000\t61.000000\tSilence 1: 2.000 s"
        assert "Patch 2" in reference

    def test_what_to_cut_is_a_stretch_of_the_dub(self):
        cut = dict(_PAUSE, jump_ms=-2000.0, action="cut")
        reference, dub = label_files(_result(cut))
        assert reference == (
            "60.000000\t60.000000\tCut 1: cut 2.000 s here, 00:01:01.000 of the original dub\n"
        )
        assert dub.splitlines()[1] == "61.000000\t63.000000\tCut 1: cut 2.000 s"

    def test_the_cut_is_as_long_as_it_is_in_the_file_of_another_speed(self):
        result = _result(dict(_PAUSE, jump_ms=-2000.0, action="cut"))
        result.verdict, result.drift = Verdict.DRIFT, {"ratio": 1.25}
        assert "61.000000\t62.600000\tCut 1" in label_files(result)[1]

    def test_what_goes_on_past_a_patch_replaces_the_dub(self):
        scene = dict(_SCENE, beside=[(569.773, 570.773), (607.975, 609.475)])
        reference, dub = label_files(_result(scene))
        assert [line.split("\t")[:2] for line in reference.splitlines()[1:]] == [
            ["569.773000", "570.773000"], ["607.975000", "609.475000"],
        ]
        assert "replace, do not insert" in reference
        # The untouched dub has nothing inserted: both meet at the point.
        assert [line.split("\t")[:2] for line in dub.splitlines()[2:]] == [
            ["570.796000", "571.796000"], ["571.796000", "573.296000"],
        ]

    def test_a_jump_that_was_not_located_has_no_label(self):
        assert label_files(_result({"jump_ms": 2000.0})) == ("", "")

    def test_next_to_the_dub_or_in_a_folder(self, tmp_path):
        dub = FileInfo(tmp_path / "episode.dub.eac3", "dubbed", tmp_path)
        assert patch_paths(dub) == (
            tmp_path / "episode.dub_patches_reference.txt",
            tmp_path / "episode.dub_patches_dub.txt",
        )
        assert patch_paths(dub, tmp_path / "labels")[0].parent == tmp_path / "labels"

    def test_written(self, tmp_path):
        paths = (tmp_path / "a.txt", tmp_path / "b.txt")
        write_patches(_result(_SCENE), paths)
        assert paths[0].read_text(encoding="utf-8") == label_files(_result(_SCENE))[0]
        assert paths[1].read_text(encoding="utf-8").count("\n") == 2
