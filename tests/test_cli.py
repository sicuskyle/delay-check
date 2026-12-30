import json
from types import SimpleNamespace

import pytest

from delay_check import cli
from delay_check.api import AnalysisResult, Verdict
from delay_check.cli import initargs
from delay_check.fileinfo import FileInfo


class _FakeFileInfo:
    def __init__(self, path="fake.mkv"):
        self.path = path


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


_SEGMENTS = [{"Delay": 1000, "Score": 50.0, "StartSec": 0.0, "EndSec": 60.0}]


def _patch_pipeline(
    monkeypatch, verdict=Verdict.CONSTANT, plan=None, patches=None, details=False,
    segments=_SEGMENTS, versions=False, **fields,
):
    """Patches every delay_check() collaborator except the printing under
    test: the analysis "finds" an AnalysisResult with the given verdict, so
    each outcome can be exercised without real files, ffmpeg or correlation.
    """
    monkeypatch.setattr(cli, "initargs", lambda: SimpleNamespace(
        reference="ref.mkv", dubbed="dub.mkv", plan=plan, patches=patches, details=details,
        versions=versions,
    ))
    monkeypatch.setattr(
        cli, "get_file_data",
        lambda ref, dub: (_FakeFileInfo("ref.mkv"), _FakeFileInfo("dub.mkv")),
    )

    async def fake_audio_samples(ref_info, dub_info):
        return "ref_sample.wav", "dub_sample.wav"

    runs = []

    async def fake_run(
        ref_sample, dub_sample, on_window=None, on_stage=None, versions_detail=False,
    ):
        runs.append(versions_detail)
        return AnalysisResult(segments=segments, verdict=verdict, **fields)

    monkeypatch.setattr(cli, "audio_samples", fake_audio_samples)
    monkeypatch.setattr(cli, "run", fake_run)
    return runs


def _printed(capsys) -> str:
    """What was printed, whatever lines the sentences were cut into."""
    out = capsys.readouterr().out
    has_paths = "Apply it with" in out or ".txt" in out
    assert has_paths or max(map(len, out.splitlines()), default=0) < 80
    return " ".join(out.split())


class TestDelayCheckOutcomes:
    """One test per verdict: only a constant delay returns a usable value;
    every other verdict returns None, told apart by what it prints.
    """

    @pytest.mark.asyncio
    async def test_drift_returns_none(self, monkeypatch, capsys):
        _patch_pipeline(monkeypatch, Verdict.DRIFT, drift=_DRIFT)

        result = await cli.delay_check()

        assert result is None
        out = _printed(capsys)
        assert "THE DUB PLAYS AT ANOTHER SPEED" in out
        assert "no single one corrects it" in out

    @pytest.mark.asyncio
    async def test_drift_names_the_conversion_and_the_delay_after_it(self, monkeypatch, capsys):
        drift = dict(_DRIFT, conversion="25 -> 23.976 fps", delay_after_tempo_ms=-40)
        _patch_pipeline(monkeypatch, Verdict.DRIFT, drift=drift)

        await cli.delay_check()

        out = _printed(capsys)
        assert "25 -> 23.976 fps" in out
        assert "Then apply a delay of -40 ms" in out

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pitch, expected, missing", [
        ("moved", ["the pitch moved with the speed", "Correct the speed and the pitch",
                   "asetrate=50143,"], "atempo"),
        ("kept", ["Its pitch is right", "Correct the speed: ", "atempo=1.044650"], "asetrate"),
        ("unknown", ["too little sound to tell", "atempo=1.044650", "asetrate=50143,"], "is right"),
    ])
    async def test_drift_corrects_the_pitch_only_when_it_moved(
        self, monkeypatch, capsys, pitch, expected, missing
    ):
        _patch_pipeline(monkeypatch, Verdict.DRIFT, drift=dict(_DRIFT, pitch=pitch))

        await cli.delay_check()

        out = _printed(capsys)
        assert all(text in out for text in expected)
        assert missing not in out

    @pytest.mark.asyncio
    async def test_progressive_returns_none(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.PROGRESSIVE, median_delay_ms=1000, progressive=_PROGRESSIVE
        )

        result = await cli.delay_check()

        assert result is None
        out = _printed(capsys)
        assert "THE DELAY JUMPS" in out
        assert "no fixed delay nor tempo change corrects it" in out
        assert "DIFFERENT VERSIONS" not in out
        assert "by hand" not in out

    @pytest.mark.asyncio
    async def test_constant_with_an_unmatched_intro_still_returns_the_delay(
        self, monkeypatch, capsys
    ):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=-10,
            correlated_delays=[-10] * 7, confidence_percent=100.0,
            unmatched_edges=[{"edge": "start", "start_sec": 0.0, "end_sec": 60.0}],
        )

        result = await cli.delay_check()

        assert result == -10
        out = _printed(capsys)
        assert "intro (00:00:00.000 - 00:01:00.000) does not match" in out
        assert "likely differs" in out

    @pytest.mark.asyncio
    async def test_constant_with_content_that_differs_still_returns_the_delay(
        self, monkeypatch, capsys
    ):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=-10,
            correlated_delays=[-10] * 7, confidence_percent=100.0,
            differing=[{"start_sec": 3000.0, "end_sec": 3060.0}],
        )

        result = await cli.delay_check()

        assert result == -10
        out = _printed(capsys)
        assert "00:50:00.000 - 00:51:00.000 does not match at this delay" in out

    @pytest.mark.asyncio
    async def test_jumps_in_doubt_say_so_and_list_what_does_not_match(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.PROGRESSIVE, median_delay_ms=1000, progressive=_PROGRESSIVE,
            jumps_doubt="two of the jumps contradict each other",
            differing=[{"start_sec": 3000.0, "end_sec": 3060.0},
                       {"start_sec": 3600.0, "end_sec": 3640.0}],
        )

        assert await cli.delay_check() is None
        out = _printed(capsys)
        assert "do not apply these jumps as they are: two of the jumps contradict" in out
        assert "different cuts" in out
        assert out.count("still does not match at:") == 1
        assert "00:50:00.000 - 00:51:00.000" in out and "01:00:00.000 - 01:00:40.000" in out

    @pytest.mark.asyncio
    async def test_a_shifted_stretch_is_pointed_out(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=-10,
            correlated_delays=[-10] * 7, confidence_percent=100.0,
            shifted=[{"start_sec": 3000.0, "end_sec": 3060.0, "off_ms": -297}],
        )

        assert await cli.delay_check() == -10
        out = _printed(capsys)
        assert "around 00:50:00.000 - 00:51:00.000 the dub plays 297 ms late" in out
        assert "check it by hand" in out

    @pytest.mark.asyncio
    async def test_a_barely_late_stretch_is_marked(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=-10,
            correlated_delays=[-10] * 7, confidence_percent=100.0,
            shifted=[{"start_sec": 3000.0, "end_sec": 3060.0, "off_ms": -70}],
        )

        await cli.delay_check()
        out = _printed(capsys)
        assert "the dub plays 70 ms late" in out
        assert "probably not noticeable" in out
        assert "check it by hand" not in out

    @pytest.mark.asyncio
    async def test_sound_only_the_reference_has_is_pointed_out(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000] * 7, confidence_percent=100.0,
            uncovered=[{"edge": "start", "start_sec": 2.0, "end_sec": 5.0}],
        )

        result = await cli.delay_check()

        assert result == 5000
        out = _printed(capsys)
        assert "sound at 00:00:02.000 - 00:00:05.000, before the dub starts" in out

    @pytest.mark.asyncio
    async def test_sound_the_dub_is_silent_under_is_for_information(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=0,
            correlated_delays=[0] * 7, confidence_percent=100.0,
            silent_dub=[{"edge": "start", "start_sec": 0.0, "end_sec": 30.0},
                        {"edge": "end", "start_sec": 3000.0, "end_sec": 3005.0}],
        )

        await cli.delay_check()

        out = _printed(capsys)
        assert "Note: the reference has sound at 00:00:00.000 - 00:00:30.000 while" in out
        assert out.count("by hand") == 1
        assert "Info: the reference has sound at 00:50:00.000 - 00:50:05.000" in out
        assert out.count("does not affect the result") == 1

    @pytest.mark.asyncio
    async def test_a_silence_in_the_middle_is_to_be_filled_by_hand(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=0,
            correlated_delays=[0] * 7, confidence_percent=100.0,
            silent_dub=[{"edge": "middle", "start_sec": 600.0, "end_sec": 630.0}],
        )

        await cli.delay_check()

        out = _printed(capsys)
        assert "Note: the reference has sound at 00:10:00.000 - 00:10:30.000 while" in out
        assert "The dub lacks that part: add it by hand." in out
        assert "recap" not in out

    @pytest.mark.asyncio
    async def test_sound_left_over_in_the_dub_is_pointed_out(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=-5000,
            correlated_delays=[-5000] * 7, confidence_percent=100.0,
            leftover=[{
                "edge": "start", "start_sec": 0.0, "end_sec": 1.0,
                "dub_start_sec": 5.0, "dub_end_sec": 6.0,
            }],
        )

        await cli.delay_check()

        out = _printed(capsys)
        assert "the dub has sound at 00:00:05.000 - 00:00:06.000" in out
        assert "(00:00:00.000 - 00:00:01.000 once corrected)" in out

    @pytest.mark.asyncio
    async def test_plan_is_written_next_to_the_dub(self, monkeypatch, capsys, tmp_path):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, plan="", median_delay_ms=-5000,
            correlated_delays=[-5000] * 7, confidence_percent=100.0, ref_length_sec=60.0,
        )
        monkeypatch.setattr(
            cli, "get_file_data",
            lambda ref, dub: (FileInfo(tmp_path / "ref.dts", "reference", tmp_path),
                              FileInfo(tmp_path / "dub.eac3", "dubbed", tmp_path)),
        )

        await cli.delay_check()

        plan = json.loads((tmp_path / "dub.json").read_text(encoding="utf-8"))
        assert plan["delay_ms"] == -5000 and plan["reference"]["length_sec"] == 60.0
        out = capsys.readouterr().out
        assert "Plan written" in out and "by hand" not in out

    @pytest.mark.asyncio
    async def test_a_plan_that_leaves_something_by_hand_says_delay_sync_stops(
        self, monkeypatch, capsys, tmp_path
    ):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, plan="", median_delay_ms=52000,
            correlated_delays=[52000] * 7, confidence_percent=100.0, ref_length_sec=600.0,
            uncovered=[{"edge": "start", "start_sec": 0.0, "end_sec": 52.0}],
        )
        monkeypatch.setattr(
            cli, "get_file_data",
            lambda ref, dub: (FileInfo(tmp_path / "ref.dts", "reference", tmp_path),
                              FileInfo(tmp_path / "dub.eac3", "dubbed", tmp_path)),
        )

        await cli.delay_check()

        [note] = json.loads((tmp_path / "dub.json").read_text(encoding="utf-8"))["notes"]
        assert note["by_hand"]
        out = _printed(capsys)
        assert "1 thing to do by hand: delay-sync lists it and writes nothing" in out

    @pytest.mark.asyncio
    async def test_two_versions_at_a_glance(self, monkeypatch, capsys):
        steps = [
            dict(_PROGRESSIVE["steps"][0], jump_ms=54300.0),
            dict(_PROGRESSIVE["steps"][0], jump_ms=-12000.0),
        ]
        _patch_pipeline(
            monkeypatch, Verdict.PROGRESSIVE, at_a_glance=True,
            progressive={"start_delay_ms": -233, "total_jump_ms": 42300.0, "steps": steps},
        )

        assert await cli.delay_check() is None

        out = _printed(capsys)
        assert "TWO DIFFERENT VERSIONS" in out
        assert "The dub lacks at least 00:00:54.300 the reference has and has at least " in out
        assert "At the first window the delay is -233 ms" in out
        assert "00:01:00 - 00:02:00 the dub lacks 54.3 s" in out
        assert "00:01:00 - 00:02:00 the reference lacks 12.0 s" in out
        assert "Add --versions for a guide" in out

    @pytest.mark.asyncio
    @pytest.mark.parametrize("asked, detail", [
        ({}, False), ({"versions": True}, True), ({"plan": ""}, True), ({"patches": ""}, True),
    ])
    async def test_what_looks_at_the_versions_in_detail(self, monkeypatch, asked, detail):
        monkeypatch.setattr(cli, "_export_plan", lambda *args: None)
        monkeypatch.setattr(cli, "_export_patches", lambda *args: None)
        runs = _patch_pipeline(monkeypatch, median_delay_ms=0, confidence_percent=99.0, **asked)

        await cli.delay_check()

        assert runs == [detail]

    @pytest.mark.asyncio
    async def test_scenes_only_the_reference_has_are_listed_and_written(
        self, monkeypatch, capsys, tmp_path
    ):
        step = dict(
            _PROGRESSIVE["steps"][0], ref_sec=90.0, dub_sec=89.0, action="insert", patch=True,
            span_ref_sec=(89.9, 90.1), span_dub_sec=(88.9, 89.1),
        )
        _patch_pipeline(
            monkeypatch, Verdict.PROGRESSIVE, patches=str(tmp_path),
            progressive={"start_delay_ms": 1000, "total_jump_ms": 2000.0, "steps": [step]},
        )
        monkeypatch.setattr(
            cli, "get_file_data",
            lambda ref, dub: (FileInfo(tmp_path / "ref.dts", "reference", tmp_path),
                              FileInfo(tmp_path / "dub.eac3", "dubbed", tmp_path)),
        )

        await cli.delay_check()

        out = _printed(capsys)
        assert "TWO DIFFERENT VERSIONS" in out
        assert "The dub lacks a scene the reference has (00:00:02.000 in all)" in out
        assert "1 scene 2000 ms 00:01:30.000 - 00:01:32.000 00:01:29.000 -0.10 +0.10" in out
        written = (tmp_path / "dub_patches_reference.txt").read_text(encoding="utf-8")
        assert written.startswith("90.000000\t92.000000\tPatch 1:")
        assert (tmp_path / "dub_patches_dub.txt").exists()

    @pytest.mark.asyncio
    async def test_no_patches_when_every_jump_is_a_pause(self, monkeypatch, capsys, tmp_path):
        _patch_pipeline(
            monkeypatch, Verdict.PROGRESSIVE, patches=str(tmp_path), progressive=_PROGRESSIVE,
        )

        await cli.delay_check()

        assert "No patches" in capsys.readouterr().out
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_no_plan_for_a_drift(self, monkeypatch, capsys, tmp_path):
        _patch_pipeline(monkeypatch, Verdict.DRIFT, plan=str(tmp_path / "p.json"), drift=_DRIFT)

        await cli.delay_check()

        assert "No plan: the dub plays at another speed" in capsys.readouterr().out
        assert not (tmp_path / "p.json").exists()

    @pytest.mark.asyncio
    async def test_constant_with_a_window_slightly_off_points_it_out(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=11,
            correlated_delays=[11] * 7, confidence_percent=100.0,
            isolated_windows=[{
                "start_sec": 4614.08, "end_sec": 4674.08, "delay_ms": -102, "off_by_ms": -113,
            }],
        )

        result = await cli.delay_check()

        assert result == 11
        out = _printed(capsys)
        assert "the window 01:16:54.080 - 01:17:54.080 measured -102 ms (-113 ms off)" in out
        assert "dialogue only" in out

    @pytest.mark.asyncio
    async def test_unrelated_returns_none(self, monkeypatch, capsys):
        _patch_pipeline(monkeypatch, Verdict.UNRELATED)

        result = await cli.delay_check()

        assert result is None
        out = _printed(capsys)
        assert "NO RELIABLE DELAY FOUND" in out
        assert "Only 0 of 1 windows correlated" in out

    @pytest.mark.asyncio
    async def test_constant_returns_the_delay(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=100.0,
        )

        result = await cli.delay_check()

        assert result == 5000
        out = _printed(capsys)
        assert "CONSTANT DELAY" in out and "Delay 5000 ms (5.0 s)" in out

    @pytest.mark.asyncio
    async def test_not_constant_returns_none_and_recommends_a_review(self, monkeypatch, capsys):
        _patch_pipeline(
            monkeypatch, Verdict.NOT_CONSTANT, median_delay_ms=5000,
            correlated_delays=[5000], confidence_percent=40.0,
        )

        result = await cli.delay_check()

        assert result is None
        out = _printed(capsys)
        assert "THE DELAY IS NOT CONSTANT" in out
        assert "Review those parts by hand" in out
        assert "already ruled out" in out

    @pytest.mark.asyncio
    async def test_only_the_windows_that_leave_the_delay_are_listed(self, monkeypatch, capsys):
        segments = [
            {"Delay": 5000, "Score": 50.0, "StartSec": 0.0, "EndSec": 60.0, "Reliable": True},
            {"Delay": 9000, "Score": 45.5, "StartSec": 300.0, "EndSec": 360.0, "Reliable": True},
            {"Delay": 5001, "Score": 3.2, "StartSec": 600.0, "EndSec": 660.0, "Reliable": False},
        ]
        _patch_pipeline(
            monkeypatch, Verdict.NOT_CONSTANT, segments=segments, median_delay_ms=5000,
            correlated_delays=[5000, 9000], confidence_percent=40.0,
        )

        await cli.delay_check()

        out = _printed(capsys)
        assert "00:05:00.000 - 00:06:00.000 9000 ms +4000 ms 45.5%" in out
        assert "00:10:00.000 - 00:11:00.000 5001 ms +1 ms 3.2% not correlated" in out
        assert "00:00:00.000 - 00:01:00.000" not in out

    @pytest.mark.asyncio
    @pytest.mark.parametrize("details", [False, True])
    async def test_the_windows_are_only_listed_when_asked(self, monkeypatch, capsys, details):
        _patch_pipeline(
            monkeypatch, Verdict.CONSTANT, details=details, median_delay_ms=1000,
            correlated_delays=[1000], confidence_percent=100.0,
        )

        await cli.delay_check()

        assert ("00:00:00.000 - 00:01:00.000 1000 ms 50.0%" in _printed(capsys)) is details


class TestInitargs:
    def test_missing_both_files_exits(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["delay-check"])
        with pytest.raises(SystemExit):
            initargs()
        assert "reference file not specified" in capsys.readouterr().err

    def test_missing_dubbed_file_exits(self, monkeypatch, tmp_path, capsys):
        ref = tmp_path / "ref.wav"
        ref.touch()
        monkeypatch.setattr("sys.argv", ["delay-check", str(ref)])
        with pytest.raises(SystemExit):
            initargs()
        assert "dubbed file not specified" in capsys.readouterr().err

    def test_nonexistent_file_exits(self, monkeypatch, tmp_path, capsys):
        ref = tmp_path / "ref.wav"
        ref.touch()
        missing = tmp_path / "does_not_exist.wav"
        monkeypatch.setattr("sys.argv", ["delay-check", str(ref), str(missing)])
        with pytest.raises(SystemExit):
            initargs()
        assert "does not exist" in capsys.readouterr().err

    def test_unsupported_extension_exits(self, monkeypatch, tmp_path, capsys):
        ref = tmp_path / "ref.wav"
        ref.touch()
        dub = tmp_path / "dub.txt"
        dub.touch()
        monkeypatch.setattr("sys.argv", ["delay-check", str(ref), str(dub)])
        with pytest.raises(SystemExit):
            initargs()
        assert "is not supported" in capsys.readouterr().err

    def test_valid_files_returns_both_paths(self, monkeypatch, tmp_path):
        ref = tmp_path / "ref.wav"
        dub = tmp_path / "dub.wav"
        ref.touch()
        dub.touch()
        monkeypatch.setattr("sys.argv", ["delay-check", str(ref), str(dub)])
        args = initargs()
        assert (args.reference, args.dubbed) == (str(ref), str(dub))
        assert (args.plan, args.patches, args.details) == (None, None, False)
        assert args.versions is False
        monkeypatch.setattr("sys.argv", ["delay-check", str(ref), str(dub), "--versions"])
        assert initargs().versions is True

    @pytest.mark.parametrize("extra, plan", [
        (["--plan"], ""), (["--plan", "out.json"], "out.json"), (["--plan=out.json"], "out.json"),
    ])
    def test_plan_alone_or_with_a_file(self, monkeypatch, tmp_path, extra, plan):
        ref = tmp_path / "ref.wav"
        dub = tmp_path / "dub.wav"
        ref.touch()
        dub.touch()
        monkeypatch.setattr("sys.argv", ["delay-check", str(ref), str(dub), *extra])
        args = initargs()
        assert (args.dubbed, args.plan, args.patches) == (str(dub), plan, None)

    def test_patches_alone_or_with_a_folder(self, monkeypatch, tmp_path, capsys):
        ref = tmp_path / "ref.wav"
        dub = tmp_path / "dub.wav"
        ref.touch()
        dub.touch()
        files = ["delay-check", str(ref), str(dub)]
        for extra, folder in ([], ""), ([str(tmp_path)], str(tmp_path)):
            monkeypatch.setattr("sys.argv", [*files, "--patches", *extra])
            args = initargs()
            assert (args.dubbed, args.plan, args.patches) == (str(dub), None, folder)
        monkeypatch.setattr("sys.argv", [*files, "--patches", str(tmp_path / "missing")])
        with pytest.raises(SystemExit):
            initargs()
        assert "does not exist" in capsys.readouterr().err


class TestClearCacheFlag:
    def test_clears_the_cache_and_exits_without_needing_files(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["delay-check", "--clear-cache"])
        monkeypatch.setattr(cli, "clear_cache", lambda: (3, 2 * 1024 ** 2))

        with pytest.raises(SystemExit) as exit_info:
            initargs()

        assert exit_info.value.code == 0
        assert "3 file(s), 2.0 MB freed" in capsys.readouterr().out


class TestKeepCacheOff:
    @pytest.mark.asyncio
    async def test_samples_are_discarded_after_the_analysis(self, monkeypatch):
        _patch_pipeline(monkeypatch, median_delay_ms=5000, correlated_delays=[5000])
        discarded = []
        monkeypatch.setattr(cli, "discard_samples", lambda *paths: discarded.extend(paths))
        monkeypatch.setattr(type(cli.config), "keep_cache", property(lambda self: False))

        await cli.delay_check()

        assert discarded == ["ref_sample.wav", "dub_sample.wav"]

    @pytest.mark.asyncio
    async def test_samples_are_kept_by_default(self, monkeypatch):
        _patch_pipeline(monkeypatch, median_delay_ms=5000, correlated_delays=[5000])
        discarded = []
        monkeypatch.setattr(cli, "discard_samples", lambda *paths: discarded.extend(paths))

        await cli.delay_check()

        assert discarded == []
