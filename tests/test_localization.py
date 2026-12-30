from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from delay_check import localization
from delay_check.localization import (
    _Files, _join_split_jumps, _read, _with_silence, background_span, edge_matches,
    jumps_out_of_order, leftover_sound, locate_step, locate_steps, needs_patch, quiet_point,
    recheck_windows, silent_dub_sound, sound_beside, split_silent_dub, split_step,
    sweep_between_jumps, sweep_content, switch_scores, switch_span,
    uncovered_sound, uninformative_span, unsure_stretch,
)
from delay_check.commons import AnalysisCancelled

SR = 44100


class TestSwitchScores:
    def test_best_frame_is_where_a_gives_way_to_b(self):
        sim_a = np.r_[np.ones(100), np.zeros(100)]
        sim_b = np.r_[np.zeros(100), np.ones(100)]

        assert int(np.argmax(switch_scores(sim_a, sim_b, 0))) == 100

    def test_gap_frames_count_for_neither(self):
        # A until 100, nothing for 50 frames (only the reference has them),
        # B from 150 on: the switch is at 100, not in the middle of the gap.
        sim_a = np.r_[np.ones(100), np.zeros(150)]
        sim_b = np.r_[np.zeros(150), np.ones(100)]

        assert int(np.argmax(switch_scores(sim_a, sim_b, 50))) == 100

    def test_a_pause_where_neither_matches_does_not_move_the_switch(self):
        # A until 100, then a pause of 50 frames only the reference has: the
        # dub at A is still faint for 20 frames (nothing to tell) before its
        # next scene is a mismatch, and at B it still plays the first scene,
        # a mismatch all along. B failing is no evidence for A.
        sim_a = np.r_[np.ones(100), np.zeros(20), -np.ones(30), np.zeros(100)]
        sim_b = np.r_[np.zeros(100), -np.ones(50), np.zeros(20), np.ones(80)]

        scores = switch_scores(sim_a, sim_b, 50)

        assert int(np.argmax(scores)) == 100
        assert scores[150] < scores[100]

    def test_one_score_per_possible_switch(self):
        assert len(switch_scores(np.zeros(200), np.zeros(200), 30)) == 171


class TestSwitchSpan:
    def test_sharp_peak_gives_a_single_frame(self):
        scores = np.array([0.0, 1.0, 5.0, 1.0, 0.0])
        assert switch_span(scores, noise=0.5) == (2, 2, 2)

    def test_flat_top_widens_the_span(self):
        scores = np.array([0.0, 4.8, 5.0, 4.9, 0.0])
        assert switch_span(scores, noise=0.5) == (2, 1, 3)


class TestUninformativeSpan:
    def test_informative_point_stays_put(self):
        info = np.array([0.0, 0.0, 0.9, 0.0])
        assert uninformative_span(info, 2, minimum=0.25) == (2, 2)

    def test_extends_over_frames_where_nothing_matches(self):
        info = np.array([0.9, 0.1, 0.0, 0.1, 0.9])
        assert uninformative_span(info, 2, minimum=0.25) == (1, 3)


class TestWithSilence:
    def test_silence_against_sound_is_a_mismatch(self):
        sim = np.array([0.9, 0.9, 0.9, 0.9])
        ref_db = np.array([-20.0, -90.0, -20.0, -90.0])
        dub_db = np.array([-25.0, -20.0, -90.0, -80.0])

        assert list(_with_silence(sim, ref_db, dub_db)) == [0.9, -1.0, -1.0, 0.0]

    def test_quiet_against_barely_less_quiet_is_left_as_measured(self):
        # A pause in the dialogue just under the silence level against
        # ambience just over it says nothing about the alignment.
        sim = np.array([0.4])

        assert list(_with_silence(sim, np.array([-52.0]), np.array([-58.0]))) == [0.4]


class TestRead:
    def test_pads_before_the_start_and_after_the_end(self, tmp_path):
        path = tmp_path / "a.wav"
        sf.write(path, np.ones(SR, dtype=np.float32) * 0.5, SR)

        audio = _read(path, -0.5, 2.0, 1.0, SR)

        assert len(audio) == 2 * SR
        assert np.all(audio[: SR // 2] == 0)
        assert np.allclose(audio[SR // 2 + 10: SR + SR // 2 - 10], 0.5, atol=1e-3)
        assert np.all(audio[SR + SR // 2 + 10:] == 0)

    def test_entirely_outside_the_file_is_silence(self, tmp_path):
        path = tmp_path / "a.wav"
        sf.write(path, np.ones(SR, dtype=np.float32), SR)

        assert not np.any(_read(path, 5.0, 1.0, 1.0, SR))


def _programme(seconds: float, seed: int = 0) -> np.ndarray:
    """Noise shaped by a random envelope, so every stretch sounds different
    and only the right alignment matches."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    envelope = np.repeat(rng.uniform(0.05, 1.0, int(seconds * 8) + 1), SR // 8)[:n]
    tone = np.sin(2 * np.pi * rng.uniform(200, 2000) * np.arange(n) / SR)
    return ((rng.standard_normal(n) * 0.3 + tone * 0.2) * envelope).astype(np.float32)


def _pair(tmp_path, edit):
    """A 120 s reference and a dub edited at 60 s."""
    ref = _programme(120.0)
    cut = 60 * SR
    if edit > 0:      # the dub lacks `edit` s the reference has
        dub = np.r_[ref[:cut], ref[cut + int(edit * SR):]]
    else:             # the dub has -edit s of silence the reference lacks
        dub = np.r_[ref[:cut], np.zeros(int(-edit * SR), dtype=np.float32), ref[cut:]]
    ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
    sf.write(ref_path, ref, SR)
    sf.write(dub_path, dub, SR)
    return ref_path, dub_path


def _step(jump_ms):
    return {
        "before_time_sec": 20.0, "after_time_sec": 100.0,
        "before_delay_ms": 0.0, "after_delay_ms": float(jump_ms), "jump_ms": float(jump_ms),
    }


class TestLocateStep:
    @pytest.mark.asyncio
    async def test_finds_where_the_dub_has_extra_audio(self, tmp_path):
        # 0.5 s of silence in the dub at 60 s: cut it there.
        ref, dub = _pair(tmp_path, -0.5)

        step = await locate_step(ref, dub, _step(-500))

        assert step["action"] == "cut"
        assert step["dub_sec"] == pytest.approx(60.0, abs=0.1)
        first, last = step["span_dub_sec"]
        assert last - first <= 1.0

    @pytest.mark.asyncio
    async def test_finds_where_the_dub_lacks_audio(self, tmp_path):
        # 2 s of the reference missing from the dub at 60 s: insert there.
        ref, dub = _pair(tmp_path, 2.0)

        step = await locate_step(ref, dub, _step(2000))

        assert step["action"] == "insert"
        assert step["dub_sec"] == pytest.approx(60.0, abs=0.1)
        first, last = step["span_dub_sec"]
        assert first - 0.05 <= 60.0 <= last + 0.05

    @pytest.mark.asyncio
    async def test_pause_between_scenes_only_the_reference_has(self, tmp_path):
        # Real pattern: a scene fades, the reference pauses 2 s in digital
        # silence, the dub goes straight on with a quiet next scene. The
        # pause must not "match" the quiet scene: insert right where the
        # first scene ends.
        first = _programme(60.0, seed=1)
        second = _programme(60.0, seed=2) * 0.05     # quiet ambience
        pause = np.zeros(2 * SR, dtype=np.float32)
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, np.r_[first, pause, second], SR)
        sf.write(dub_path, np.r_[first, second], SR)

        step = await locate_step(ref_path, dub_path, _step(2000))

        assert step["action"] == "insert"
        assert step["ref_sec"] == pytest.approx(60.0, abs=0.15)

    @pytest.mark.parametrize("edit", [-1.0, 2.0])
    @pytest.mark.asyncio
    async def test_on_top_of_a_frame_rate_conversion(self, tmp_path, edit):
        # The dub, edited at 60 s, then sped up from 23.976 to 25 fps: the
        # jump is found on the dub with its tempo corrected, and given where
        # it is in the file as it is.
        ratio = 25 / (24000 / 1001)
        ref_path, edited_path = _pair(tmp_path, edit)
        edited, _ = sf.read(edited_path, dtype="float32")
        positions = np.arange(int(len(edited) / ratio)) * ratio
        sped_up = np.interp(positions, np.arange(len(edited)), edited).astype(np.float32)
        dub_path = tmp_path / "sped_up.wav"
        sf.write(dub_path, sped_up, SR)

        step = await locate_step(ref_path, dub_path, _step(edit * 1000), ratio=ratio)

        assert step["action"] == ("insert" if edit > 0 else "cut")
        assert step["ref_sec"] == pytest.approx(60.0, abs=0.1)
        assert step["dub_sec"] == pytest.approx(60.0 / ratio, abs=0.1)
        first, last = step["span_dub_sec"]
        assert last - first <= 1.0

    @pytest.mark.asyncio
    async def test_keeps_what_the_step_already_had(self, tmp_path):
        ref, dub = _pair(tmp_path, -0.5)

        step = await locate_step(ref, dub, _step(-500))

        assert step["jump_ms"] == -500.0
        assert step["before_time_sec"] == 20.0

    @pytest.mark.asyncio
    async def test_should_stop_cancels_before_the_next_jump(self, tmp_path):
        ref, dub = _pair(tmp_path, -0.5)

        with pytest.raises(AnalysisCancelled):
            await locate_steps(ref, dub, {"steps": [_step(-500)]}, should_stop=lambda: True)


class TestEdgeMatches:
    def _files(self, tmp_path, ref, dub):
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, ref, SR)
        sf.write(dub_path, dub, SR)
        return _Files(ref_path, dub_path)

    @pytest.mark.asyncio
    async def test_same_ending_matches(self, tmp_path):
        programme = _programme(120.0)
        files = self._files(tmp_path, programme, programme)

        matches, (start, end) = await edge_matches(files, "end", 0.0)

        assert matches
        assert (start, end) == pytest.approx((100.0, 120.0), abs=0.01)

    @pytest.mark.asyncio
    async def test_ending_replaced_for_less_than_a_window(self, tmp_path):
        # The last 30 s differ: a window over the last minute still matches
        # on its first half, the outermost probe does not.
        programme = _programme(120.0)
        dub = np.r_[programme[: 90 * SR], _programme(30.0, seed=7)]
        files = self._files(tmp_path, programme, dub)

        matches, _ = await edge_matches(files, "end", 0.0)

        assert not matches

    @pytest.mark.asyncio
    async def test_probes_where_both_files_have_content(self, tmp_path):
        # The dub starts 5 s into the reference (delay +5000): the start is
        # probed from there, not over the 5 s only the reference has.
        programme = _programme(120.0)
        files = self._files(tmp_path, programme, programme[5 * SR:])

        matches, (start, _) = await edge_matches(files, "start", 5000.0)

        assert matches
        assert start == pytest.approx(5.0)

    @pytest.mark.asyncio
    async def test_silence_on_both_sides_tells_nothing(self, tmp_path):
        programme = _programme(120.0)
        silent_end = np.r_[programme[: 90 * SR], np.zeros(30 * SR, dtype=np.float32)]
        files = self._files(tmp_path, silent_end, silent_end.copy())

        matches, _ = await edge_matches(files, "end", 0.0)

        assert matches


class TestSweepContent:
    def _files(self, tmp_path, ref, dub):
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, ref, SR)
        sf.write(dub_path, dub, SR)
        return _Files(ref_path, dub_path)

    @pytest.mark.asyncio
    async def test_same_content_has_none(self, tmp_path):
        programme = _programme(180.0)
        files = self._files(tmp_path, programme, programme)

        assert await sweep_content(files, 0.0) == ([], [])

    @pytest.mark.asyncio
    async def test_replaced_minute_in_the_middle(self, tmp_path):
        # 60 s replaced from 60 s on, with the same content on both sides of
        # it: the windows at the edges would still match.
        programme = _programme(180.0)
        dub = np.r_[programme[: 60 * SR], _programme(60.0, seed=9), programme[120 * SR:]]
        files = self._files(tmp_path, programme, dub)

        stretches, shifted = await sweep_content(files, 0.0)

        assert shifted == []
        assert len(stretches) == 1
        start, end = stretches[0]
        assert 55.0 <= start <= 65.0 and 115.0 <= end <= 125.0

    @pytest.mark.asyncio
    async def test_a_single_probe_is_not_enough(self, tmp_path):
        programme = _programme(180.0)
        dub = np.r_[programme[: 60 * SR], _programme(20.0, seed=9), programme[80 * SR:]]
        files = self._files(tmp_path, programme, dub)

        assert await sweep_content(files, 0.0) == ([], [])

    def _shifted(self, tmp_path, start, end, ms):
        """The dub plays `ms` late (early when negative) from start to end (s)."""
        programme = _programme(240.0)
        a, b, n = start * SR, end * SR, abs(ms) * SR // 1000
        silence = np.zeros(n, dtype=np.float32)
        parts = (
            (programme[:a], silence, programme[a:b], programme[b + n:]) if ms > 0
            else (programme[:a], programme[a + n:b], silence, programme[b:])
        )
        return self._files(tmp_path, programme, np.concatenate(parts))

    @pytest.mark.parametrize("ms", [150, -300, 800])
    @pytest.mark.asyncio
    async def test_a_minute_shifted_that_comes_back(self, tmp_path, ms):
        files = self._shifted(tmp_path, 80, 150, ms)

        differing, [(start, end, off_ms)] = await sweep_content(files, 0.0)

        # Further than SWEEP_OFF_MS it is still the same content, not other.
        assert differing == []
        assert off_ms == pytest.approx(-ms, abs=5)
        assert start == pytest.approx(80, abs=20) and end == pytest.approx(150, abs=20)

    @pytest.mark.asyncio
    async def test_a_short_one_counts_after_a_closer_look(self, tmp_path):
        files = self._shifted(tmp_path, 80, 112, 300)

        _, [(start, end, off_ms)] = await sweep_content(files, 0.0)

        assert off_ms == pytest.approx(-300, abs=5)

    @pytest.mark.asyncio
    async def test_should_stop_cancels(self, tmp_path):
        programme = _programme(60.0)
        files = self._files(tmp_path, programme, programme)

        with pytest.raises(AnalysisCancelled):
            await sweep_content(files, 0.0, should_stop=lambda: True)


class TestSweepBetweenJumps:
    """The dub lacks 60-75 s and 150-170 s of a 300 s programme."""

    def _files(self, tmp_path):
        programme = _programme(300.0)
        dub = np.r_[programme[: 60 * SR], programme[75 * SR: 150 * SR], programme[170 * SR:]]
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, programme, SR)
        sf.write(dub_path, dub, SR)
        return _Files(ref_path, dub_path)

    @pytest.mark.asyncio
    async def test_right_jumps_explain_everything(self, tmp_path):
        progressive = {"start_delay_ms": 0, "steps": [
            {"ref_sec": 60.0, "jump_ms": 15_000}, {"ref_sec": 150.0, "jump_ms": 20_000},
        ]}

        stretches, probed_sec = await sweep_between_jumps(self._files(tmp_path), progressive)

        assert stretches == []
        assert 200.0 <= probed_sec <= 265.0

    @pytest.mark.asyncio
    async def test_two_jumps_seen_as_one_leave_a_stretch_that_does_not_match(self, tmp_path):
        progressive = {"start_delay_ms": 0, "steps": [{"ref_sec": 60.0, "jump_ms": 35_000}]}

        [(start, end)], _ = await sweep_between_jumps(self._files(tmp_path), progressive)

        assert start == pytest.approx(95.0, abs=1) and 150.0 <= end <= 175.0

    @pytest.mark.asyncio
    async def test_a_cut_goes_on_right_where_it_is(self, tmp_path):
        # Swapped, the same two scenes are cut from the dub.
        files = self._files(tmp_path)
        files = _Files(tmp_path / "dub.wav", tmp_path / "ref.wav")
        progressive = {"start_delay_ms": 0, "steps": [
            {"ref_sec": 60.0, "jump_ms": -15_000}, {"ref_sec": 135.0, "jump_ms": -20_000},
        ]}

        assert (await sweep_between_jumps(files, progressive))[0] == []


class TestJumpsOutOfOrder:
    def _step(self, jump_ms, first, last):
        return {"jump_ms": jump_ms, "span_dub_sec": (first, last)}

    def test_a_jump_before_the_one_it_follows(self):
        # Observed between two cuts of a film: a window matched another scene.
        steps = [self._step(179_020, 3802.1, 3802.2), self._step(-112_368, 3645.2, 3665.1)]
        assert jumps_out_of_order(steps)

    def test_a_jump_inside_what_the_one_before_cuts(self):
        steps = [self._step(-30_000, 100.0, 101.0), self._step(2000, 115.0, 116.0)]
        assert jumps_out_of_order(steps)

    def test_in_order(self):
        steps = [self._step(-30_000, 100.0, 101.0), self._step(2000, 131.0, 140.0)]
        assert not jumps_out_of_order(steps)
        assert not jumps_out_of_order(steps[:1])

    def test_two_close_jumps_can_swap_within_their_spans(self):
        steps = [self._step(2000, 100.0, 110.0), self._step(1500, 98.0, 105.0)]
        assert not jumps_out_of_order(steps)


class TestShiftedStretches:
    async def _find(self, monkeypatch, offs, confirmed=False, run_gain=0.076):
        """offs: where each probe peaks; confirmed: what the closer look says
        (a list: the starts it confirms); run_gain: how much more alike the
        frames of a run are there."""
        monkeypatch.setattr(
            localization, "_shift_confirmed",
            lambda files, start, *args: start in confirmed if isinstance(confirmed, list)
            else confirmed,
        )
        monkeypatch.setattr(localization, "_similarity_gain", lambda *args: run_gain)
        probes = [(20.0 * i, off) for i, off in enumerate(offs)]
        return await localization._shifted_stretches(None, probes, 0.0)

    @pytest.mark.asyncio
    async def test_three_that_agree_need_no_closer_look(self, monkeypatch):
        assert await self._find(monkeypatch, [0, -300, -298, -301, 0]) == [(20.0, 80.0, -300.0)]

    @pytest.mark.asyncio
    async def test_three_that_agree_by_chance_are_not_a_shift(self, monkeypatch):
        # A real pair in sync, over dialogue: no more alike there.
        assert await self._find(monkeypatch, [0, 104, 101, 98, 0], run_gain=-0.01) == []

    @pytest.mark.asyncio
    async def test_fewer_need_a_closer_look(self, monkeypatch):
        offs = [0, 123, 121, 0]
        assert await self._find(monkeypatch, offs) == []
        assert await self._find(monkeypatch, offs, confirmed=True) == [(20.0, 60.0, 122.0)]

    @pytest.mark.asyncio
    async def test_probes_that_do_not_agree_are_not_a_shift(self, monkeypatch):
        assert await self._find(monkeypatch, [0, 120, -180, 240, 170, 0]) == []

    @pytest.mark.asyncio
    async def test_one_odd_probe_does_not_split_a_stretch(self, monkeypatch):
        offs = [0, -147, -147, -147, -190, -148, -147, -147, 0]
        assert await self._find(monkeypatch, offs) == [(20.0, 160.0, -147.0)]

    @pytest.mark.asyncio
    async def test_two_odd_probes_do_not_split_a_stretch(self, monkeypatch):
        # As measured on a synthetic pair shifted from 657 to 777 s.
        offs = [1, -147, -147, -175, -148, -147, -147, -3]
        assert await self._find(monkeypatch, offs, confirmed=[20.0]) == [(20.0, 140.0, -147.0)]

    @pytest.mark.asyncio
    async def test_back_at_the_delay_splits_a_stretch(self, monkeypatch):
        offs = [0, 300, 300, 300, 0, 300, 300, 300, 0]
        assert await self._find(monkeypatch, offs) == [(20.0, 80.0, 300.0), (100.0, 160.0, 300.0)]

    @pytest.mark.asyncio
    async def test_silence_breaks_a_run(self, monkeypatch):
        assert await self._find(monkeypatch, [0, 300, 300, None, 300, 0]) == []

    @pytest.mark.parametrize("gain, near, expected", [
        (0.3, [300, 301, 299, 0], True),
        (0.17, [300, 301, 0, -40], False),     # a real pair in sync, over dialogue
        (0.11, [300, 300, 300, 300], False),
    ])
    def test_the_closer_look(self, monkeypatch, gain, near, expected):
        peaks = iter(near)
        monkeypatch.setattr(localization, "_similarity_gain", lambda *args: gain)
        monkeypatch.setattr(localization, "_peak_off_ms", lambda *args: next(peaks))
        assert localization._shift_confirmed(None, 100.0, 300, 0.0) is expected


class TestUncoveredSound:
    def _files(self, tmp_path, ref, dub):
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, ref, SR)
        sf.write(dub_path, dub, SR)
        return _Files(ref_path, dub_path)

    def test_a_logo_only_the_reference_has(self, tmp_path):
        # 2 s of silence, then a 3 s logo, then the programme both have:
        # the dub starts 5 s into the reference (delay +5000).
        programme = _programme(60.0)
        logo = _programme(3.0, seed=5)
        ref = np.r_[np.zeros(2 * SR, dtype=np.float32), logo, programme]
        files = self._files(tmp_path, ref, programme)

        [stretch] = uncovered_sound(files, 5000.0, 5000.0)

        assert stretch["edge"] == "start"
        assert stretch["start_sec"] == pytest.approx(2.0, abs=0.05)
        assert stretch["end_sec"] == pytest.approx(5.0, abs=0.05)

    def test_silence_the_dub_lacks_is_not_reported(self, tmp_path):
        programme = _programme(60.0)
        ref = np.r_[np.zeros(5 * SR, dtype=np.float32), programme]
        files = self._files(tmp_path, ref, programme)

        assert uncovered_sound(files, 5000.0, 5000.0) == []

    def test_an_ending_only_the_reference_has(self, tmp_path):
        programme = _programme(60.0)
        files = self._files(tmp_path, programme, programme[: 50 * SR])

        [stretch] = uncovered_sound(files, 0.0, 0.0)

        assert stretch["edge"] == "end"
        assert stretch["start_sec"] == pytest.approx(50.0, abs=0.05)
        assert stretch["end_sec"] == pytest.approx(60.0, abs=0.05)

    def test_what_only_the_dub_has_is_cut_and_not_reported(self, tmp_path):
        # Negative delay: the dub has 5 s the reference lacks at the start,
        # and runs on after the reference ends.
        programme = _programme(60.0)
        files = self._files(tmp_path, programme[5 * SR: 50 * SR], programme)

        assert uncovered_sound(files, -5000.0, -5000.0) == []

    def test_the_end_follows_the_last_delay(self, tmp_path):
        # The dub is 2 s shorter, and a jump of +2000 accounts for it: the
        # reference has nothing left over at the end.
        programme = _programme(60.0)
        dub = np.r_[programme[: 30 * SR], programme[32 * SR:]]
        files = self._files(tmp_path, programme, dub)

        assert uncovered_sound(files, 0.0, 2000.0) == []


class TestNeedsPatch:
    """What the dub lacks at 30 s: a pause (silence is right) or a scene."""

    @staticmethod
    def _files(tmp_path, missing):
        around = _programme(30.0, seed=3)
        path = tmp_path / "ref.wav"
        sf.write(path, np.concatenate([around, missing, around]), SR)
        return _Files(path, path)

    @staticmethod
    def _step(length, first=30.0, last=30.0, at=30.0):
        return {"jump_ms": length * 1000, "ref_sec": at, "span_ref_sec": (first, last)}

    def test_a_scene_does(self, tmp_path):
        files = self._files(tmp_path, _programme(8.0, seed=4))
        assert needs_patch(files, self._step(8.0)) is True

    def test_silence_does_not(self, tmp_path):
        files = self._files(tmp_path, np.zeros(2 * SR, dtype=np.float32))
        assert needs_patch(files, self._step(2.0)) is False

    def test_a_pause_placed_late_in_its_span_does_not(self, tmp_path):
        # From the point given on there is 0.8 s of the next scene, but the
        # span reaches back to where the pause starts.
        files = self._files(tmp_path, np.zeros(2 * SR, dtype=np.float32))
        assert needs_patch(files, self._step(2.0, first=30.0, last=30.9, at=30.8)) is False

    def test_ambience_under_the_silence_level_does_not(self, tmp_path):
        noise = np.random.default_rng(5).normal(0, 10 ** (-65 / 20), 2 * SR)
        files = self._files(tmp_path, noise.astype(np.float32))
        assert needs_patch(files, self._step(2.0)) is False

    def test_the_shortest_that_counts(self, tmp_path):
        files = self._files(tmp_path, _programme(0.7, seed=4))
        assert needs_patch(files, self._step(0.7)) is True
        assert needs_patch(files, self._step(0.4)) is False

    def test_what_only_the_dub_has_does_not(self, tmp_path):
        files = self._files(tmp_path, _programme(8.0, seed=4))
        assert needs_patch(files, self._step(-8.0)) is False


class TestLeftoverSound:
    def _files(self, tmp_path, ref, dub):
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, ref, SR)
        sf.write(dub_path, dub, SR)
        return _Files(ref_path, dub_path)

    @staticmethod
    def _silence(seconds):
        return np.zeros(int(seconds * SR), dtype=np.float32)

    def test_the_tail_of_an_intro_only_the_dub_has(self, tmp_path):
        # The reference: 1 s of silence, then the programme. The dub: a 6 s
        # intro of its own, then the programme (delay -5000). Once 5 s are
        # cut, the intro's last second plays over the reference's silence.
        programme = _programme(60.0)
        ref = np.r_[self._silence(1.0), programme]
        dub = np.r_[_programme(6.0, seed=5), programme]
        files = self._files(tmp_path, ref, dub)

        [stretch] = leftover_sound(files, -5000.0, -5000.0)

        assert stretch["edge"] == "start"
        assert (stretch["start_sec"], stretch["end_sec"]) == pytest.approx((0.0, 1.0), abs=0.05)
        assert (stretch["dub_start_sec"], stretch["dub_end_sec"]) == pytest.approx(
            (5.0, 6.0), abs=0.05
        )

    def test_stops_where_the_dub_falls_quiet_before_its_content(self, tmp_path):
        # The dub's intro ends at 5.8 s, a pause, and its content starts at
        # 6 s, 0.1 s before the reference's first sound lands there: the
        # stretch stops inside the pause, not at the reference's first sound.
        programme = _programme(60.0)
        ref = np.r_[self._silence(1.1), programme[int(0.1 * SR):]]
        dub = np.r_[_programme(5.8, seed=5), self._silence(0.2), programme]
        files = self._files(tmp_path, ref, dub)

        [stretch] = leftover_sound(files, -5000.0, -5000.0)

        assert stretch["dub_start_sec"] == pytest.approx(5.0, abs=0.05)
        assert 5.85 < stretch["dub_end_sec"] < 5.95

    def test_an_ending_starts_inside_the_dub_pause(self, tmp_path):
        # The mirror: the dub's content ends 0.1 s after the reference's
        # last sound, a pause, then sound of its own until the end.
        programme = _programme(60.0)
        ref = np.r_[programme[: int(59.9 * SR)], self._silence(1.1)]
        dub = np.r_[programme, self._silence(0.2), _programme(0.8, seed=5)]
        files = self._files(tmp_path, ref, dub)

        [stretch] = leftover_sound(files, 0.0, 0.0)

        assert 60.05 < stretch["dub_start_sec"] < 60.15
        assert stretch["dub_end_sec"] == pytest.approx(61.0, abs=0.05)

    def test_silence_in_both_is_not_reported(self, tmp_path):
        programme = _programme(60.0)
        ref = np.r_[self._silence(1.0), programme]
        dub = np.r_[_programme(5.0, seed=5), self._silence(1.0), programme]
        files = self._files(tmp_path, ref, dub)

        assert leftover_sound(files, -5000.0, -5000.0) == []

    def test_an_ending_the_dub_runs_on_with(self, tmp_path):
        # The reference ends in 2 s of silence; the dub keeps sounding there.
        programme = _programme(60.0)
        ref = np.r_[programme, self._silence(2.0)]
        dub = np.r_[programme, _programme(2.0, seed=5)]
        files = self._files(tmp_path, ref, dub)

        [stretch] = leftover_sound(files, 0.0, 0.0)

        assert stretch["edge"] == "end"
        assert (stretch["start_sec"], stretch["end_sec"]) == pytest.approx((60.0, 62.0), abs=0.05)

    def test_an_ending_that_fades_out_a_little_later_is_left_alone(self, tmp_path):
        # Both end on the same sound; the dub's fade lasts 0.5 s longer, with
        # a click's worth of sound after it. Muting would cut the fade.
        programme = _programme(60.0)
        fade = _programme(0.5, seed=5) * np.logspace(0, -4, int(0.5 * SR), dtype=np.float32)
        ref = np.r_[programme, self._silence(2.0)]
        dub = np.r_[
            programme, fade, self._silence(0.4), _programme(0.1, seed=6), self._silence(1.0),
        ]
        files = self._files(tmp_path, ref, dub)

        assert leftover_sound(files, 0.0, 0.0) == []

    def test_a_louder_dub_in_a_fade_both_share_is_not_reported(self, tmp_path):
        # The same slow fade in and out, the dub 8 dB louder: it is over the
        # floor for longer than the reference, with nothing of its own.
        gain_db = np.interp(np.arange(60 * SR) / SR, [0, 10, 50, 60], [-90, 0, 0, -90])
        programme = _programme(60.0) * (10 ** (gain_db / 20)).astype(np.float32)
        files = self._files(tmp_path, programme * 0.4, programme)

        assert leftover_sound(files, 0.0, 0.0) == []

    def test_an_ending_is_muted_to_the_end_of_the_file(self, tmp_path):
        # Sound of its own after the pause, whose faint remainder (under
        # LEFTOVER_DBFS) must not play on after the mute.
        programme = _programme(60.0)
        ref = np.r_[programme, self._silence(3.0)]
        dub = np.r_[
            programme, self._silence(0.5), _programme(1.0, seed=5),
            _programme(1.5, seed=6) * 0.0005,
        ]
        files = self._files(tmp_path, ref, dub)

        [stretch] = leftover_sound(files, 0.0, 0.0)

        assert 60.0 < stretch["dub_start_sec"] < 60.5
        assert stretch["dub_end_sec"] == pytest.approx(63.0, abs=0.05)

    def test_a_silent_reference_has_nothing_to_compare(self, tmp_path):
        files = self._files(tmp_path, self._silence(10.0), _programme(10.0))

        assert leftover_sound(files, 0.0, 0.0) == []


class TestSilentDubSound:
    def _files(self, tmp_path, ref, dub):
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, ref, SR)
        sf.write(dub_path, dub, SR)
        return _Files(ref_path, dub_path)

    @staticmethod
    def _muted(audio, *spans):
        audio = audio.copy()
        for start, end in spans:
            audio[int(start * SR):int(end * SR)] = 0.0
        return audio

    @pytest.mark.asyncio
    async def test_sound_near_the_end_the_dub_is_silent_under(self, tmp_path):
        ref = _programme(200.0)
        files = self._files(tmp_path, ref, self._muted(ref, (190.0, 195.0)))

        [stretch] = await silent_dub_sound(files, [(0.0, 200.0, 0.0)])

        assert stretch["edge"] == "end"
        assert (stretch["start_sec"], stretch["end_sec"]) == pytest.approx(
            (190.0, 195.0), abs=0.1
        )

    @pytest.mark.asyncio
    async def test_short_silences_are_not_reported(self, tmp_path):
        ref = _programme(200.0)
        files = self._files(tmp_path, ref, self._muted(ref, (90.0, 93.0), (190.0, 190.6)))

        assert await silent_dub_sound(files, [(0.0, 200.0, 0.0)]) == []

    @pytest.mark.asyncio
    async def test_a_silence_in_the_middle(self, tmp_path):
        # In the reference, 2 s later than in the dub.
        ref = _programme(202.0)
        files = self._files(tmp_path, ref, self._muted(ref[2 * SR:], (90.0, 100.0)))

        [stretch] = await silent_dub_sound(files, [(2.0, 202.0, 2000.0)])

        assert stretch["edge"] == "middle"
        assert (stretch["start_sec"], stretch["end_sec"]) == pytest.approx(
            (92.0, 102.0), abs=0.1
        )

    @pytest.mark.asyncio
    async def test_only_the_sound_under_a_silence_in_the_middle_counts(self, tmp_path):
        # 10 s of silence, with 3 s of sound under it in one and 6 in the
        # other, in pieces.
        for quiet, expected in ([(93.0, 100.0)], []), ([(92.0, 94.0), (96.0, 98.0)], [(90, 100)]):
            ref = self._muted(_programme(200.0), *quiet)
            files = self._files(tmp_path, ref, self._muted(ref, (90.0, 100.0)))

            found = await silent_dub_sound(files, [(0.0, 200.0, 0.0)])

            assert [(round(s["start_sec"]), round(s["end_sec"])) for s in found] == expected

    @pytest.mark.asyncio
    async def test_a_silence_that_leaves_the_start_is_one(self, tmp_path):
        # 7 s of it in the first 60 s and 7 after: neither half is much.
        ref = _programme(200.0)
        files = self._files(tmp_path, ref, self._muted(ref, (53.0, 67.0)))

        [stretch] = await silent_dub_sound(files, [(0.0, 200.0, 0.0)])

        assert stretch["edge"] == "start"
        assert (stretch["start_sec"], stretch["end_sec"]) == pytest.approx((53.0, 67.0), abs=0.1)
        assert split_silent_dub([stretch]) == ([stretch], [])

    @pytest.mark.asyncio
    async def test_a_silence_across_two_blocks_is_one(self, tmp_path, monkeypatch):
        monkeypatch.setattr(localization, "SILENCE_BLOCK_SEC", 7.0)
        ref = _programme(200.0)
        files = self._files(tmp_path, ref, self._muted(ref, (90.0, 110.0)))

        [stretch] = await silent_dub_sound(files, [(0.0, 200.0, 0.0)])

        assert (stretch["start_sec"], stretch["end_sec"]) == pytest.approx((90.0, 110.0), abs=0.1)

    @pytest.mark.asyncio
    async def test_a_silence_in_a_dub_at_another_speed(self, tmp_path):
        # The dub plays 25/24 faster: 96 to 105.6 s in it is 100 to 110 s.
        ratio = 25 / 24
        ref = _programme(200.0)
        faster = np.interp(np.arange(0, len(ref), ratio), np.arange(len(ref)), ref)
        files = self._files(tmp_path, ref, self._muted(faster, (96.0, 105.6)))
        files = _Files(files.ref, files.dub, ratio)

        [stretch] = await silent_dub_sound(files, [(0.0, 200.0, 0.0)])

        assert stretch["edge"] == "middle"
        assert (stretch["start_sec"], stretch["end_sec"]) == pytest.approx(
            (100.0, 110.0), abs=0.1
        )

    @pytest.mark.asyncio
    async def test_silence_in_both_is_not_reported(self, tmp_path):
        ref = self._muted(_programme(200.0), (5.0, 10.0), (90.0, 100.0), (190.0, 195.0))

        files = self._files(tmp_path, ref, ref)
        assert await silent_dub_sound(files, [(0.0, 200.0, 0.0)]) == []

    @pytest.mark.asyncio
    async def test_a_jump_is_not_a_silent_dub(self, tmp_path):
        # Neither delay holds next to the jump, wherever it is.
        ref = _programme(200.0)
        for start, last in ((160.0, 170.0), (90.0, 100.0)):
            files = self._files(tmp_path, ref, self._muted(ref, (start, start + 5)))

            async def found(end_of_the_jump):
                return await silent_dub_sound(
                    files, [(0.0, start - 5, 0.0), (end_of_the_jump, 200.0, 0.0)]
                )

            assert await found(last) == []
            assert len(await found(start - 5)) == 1

    @pytest.mark.asyncio
    async def test_can_be_cancelled(self, tmp_path):
        ref = _programme(130.0)
        with pytest.raises(AnalysisCancelled):
            await silent_dub_sound(
                self._files(tmp_path, ref, ref), [(0.0, 130.0, 0.0)], lambda: True
            )

    def test_two_short_ones_in_the_middle_are_not_added_up(self):
        short = [{"edge": "middle", "start_sec": t, "end_sec": t + 5} for t in (600.0, 900.0)]
        long = {"edge": "middle", "start_sec": 1200.0, "end_sec": 1210.0}

        assert split_silent_dub(short) == ([], short)
        assert split_silent_dub([*short, long]) == ([long], short)

    def test_a_short_logo_is_told_from_a_recap(self):
        logo = {"edge": "end", "start_sec": 2700.0, "end_sec": 2705.0}
        recap = [{"edge": "start", "start_sec": 1.0, "end_sec": 6.0},
                 {"edge": "start", "start_sec": 7.0, "end_sec": 12.0}]

        assert split_silent_dub([logo]) == ([], [logo])
        assert split_silent_dub([*recap, logo]) == (
            [{"edge": "start", "start_sec": 1.0, "end_sec": 12.0}], [logo]
        )
        assert split_silent_dub([]) == ([], [])


class TestSplitStep:
    def _files(self, tmp_path, ref, dub):
        ref_path, dub_path = tmp_path / "ref.wav", tmp_path / "dub.wav"
        sf.write(ref_path, ref, SR)
        sf.write(dub_path, dub, SR)
        return _Files(ref_path, dub_path)

    @staticmethod
    def _with_pauses(programme, at_sec):
        """programme with 2 s of silence inserted at each of at_sec."""
        parts, cursor = [], 0
        for at in at_sec:
            parts += [programme[cursor:int(at * SR)], np.zeros(2 * SR, dtype=np.float32)]
            cursor = int(at * SR)
        return np.concatenate(parts + [programme[cursor:]])

    @staticmethod
    def _step(before, after, delay_a, delay_b):
        return {
            "before_time_sec": before, "after_time_sec": after,
            "before_delay_ms": delay_a, "after_delay_ms": delay_b,
            "jump_ms": delay_b - delay_a,
        }

    @pytest.mark.asyncio
    async def test_two_jumps_seen_as_one_are_split(self, tmp_path):
        # Pauses only the reference has at 80 s and 160 s: the delay goes
        # 0 -> 2000 -> 4000, but the windows (at 40 s and 200 s) see one
        # jump of 4000.
        programme = _programme(240.0)
        files = self._files(tmp_path, self._with_pauses(programme, (80, 160)), programme)

        parts = await split_step(files, self._step(40.0, 200.0, 0.0, 4000.0))

        assert [round(p["jump_ms"], -1) for p in parts] == [2000, 2000]
        assert parts[0]["after_delay_ms"] == parts[1]["before_delay_ms"]
        assert parts[0]["after_time_sec"] > 80 and parts[1]["before_time_sec"] < 162

    @pytest.mark.asyncio
    async def test_a_single_jump_is_left_alone(self, tmp_path):
        programme = _programme(240.0)
        files = self._files(tmp_path, self._with_pauses(programme, (120,)), programme)
        step = self._step(40.0, 200.0, 0.0, 2000.0)

        assert await split_step(files, step) == [step]

    @staticmethod
    def _probes(monkeypatch, delays_ms):
        """Every probe reliable, measuring these delays in order."""
        measured = dict(zip([50.0 + 20 * i for i in range(len(delays_ms))], delays_ms))
        monkeypatch.setattr(
            localization, "_measure", lambda files, center, low, high: (measured[center], 80.0)
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("delays_ms", [
        # Dialogue measured 157 ms short of the delay after the jump...
        [0, 6000, 6000, 5843, 6000, 5843, 6000, 6000],
        # ... or off the delay before it.
        [0, 0, 157, 0, 157, 0, 0, 6000],
    ])
    async def test_dialogue_a_little_off_one_delay_is_not_a_jump(self, monkeypatch, delays_ms):
        self._probes(monkeypatch, delays_ms)
        step = self._step(40.0, 200.0, 0.0, 6000.0)

        assert await split_step(None, step) == [step]

    @pytest.mark.asyncio
    async def test_a_small_jump_next_to_a_large_one_is_split(self, monkeypatch):
        self._probes(monkeypatch, [0, 0, 5843, 5843, 5843, 6000, 6000, 6000])

        parts = await split_step(None, self._step(40.0, 200.0, 0.0, 6000.0))

        assert [p["jump_ms"] for p in parts] == [5843, 157]

    @pytest.mark.asyncio
    async def test_a_split_jump_is_located_twice(self, tmp_path):
        programme = _programme(240.0)
        files = self._files(tmp_path, self._with_pauses(programme, (80, 160)), programme)
        progressive = {"steps": [self._step(40.0, 200.0, 0.0, 4000.0)]}

        located = await locate_steps(files.ref, files.dub, progressive)

        assert len(located) == 2
        assert located[0]["span_ref_sec"][0] - 0.1 <= 80 <= located[0]["span_ref_sec"][1] + 0.1
        assert located[1]["span_ref_sec"][0] - 0.1 <= 162 <= located[1]["span_ref_sec"][1] + 0.1


class TestScenesCloseTogether:
    """Two jumps too close for two probes of split_step in a row between
    them, which makes them one; what is beside a located jump tells."""

    _files = TestSplitStep._files
    _step = staticmethod(TestSplitStep._step)

    @staticmethod
    def _with_scenes(programme, scenes):
        """programme with other content put in at each (at_sec, seconds)."""
        parts, cursor = [], 0
        for n, (at, seconds) in enumerate(scenes):
            parts += [programme[cursor:int(at * SR)], _programme(seconds, seed=50 + n)]
            cursor = int(at * SR)
        return np.concatenate(parts + [programme[cursor:]])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("extra_in, at", [("ref", 90), ("dub", 98)])
    async def test_two_scenes_24_s_apart_are_told_apart(self, tmp_path, extra_in, at):
        programme = _programme(240.0)
        longer = self._with_scenes(programme, [(at, 8), (at + 24, 6)])
        in_ref = extra_in == "ref"
        files = self._files(tmp_path, *((longer, programme) if in_ref else (programme, longer)))
        sign = 1 if in_ref else -1
        progressive = {"steps": [self._step(40.0, 200.0, 0.0, sign * 14000.0)]}

        located = await locate_steps(files.ref, files.dub, progressive)

        assert [round(s["jump_ms"], -1) for s in located] == [sign * 8000, sign * 6000]
        # The second one is 8 s further in the file that has the first scene.
        for step, place in zip(located, (at, at + 32 if in_ref else at + 24)):
            assert step["span_ref_sec"][0] - 0.1 <= place <= step["span_ref_sec"][1] + 0.1

    @pytest.mark.asyncio
    async def test_other_content_beside_a_scene_is_not_a_second_jump(self, tmp_path):
        programme = _programme(240.0)
        dub = programme.copy()
        dub[100 * SR:120 * SR] = _programme(20.0, seed=99)
        files = self._files(tmp_path, self._with_scenes(programme, [(100, 14)]), dub)
        progressive = {"steps": [self._step(40.0, 200.0, 0.0, 14000.0)]}

        located = await locate_steps(files.ref, files.dub, progressive)

        assert [round(s["jump_ms"], -1) for s in located] == [14000]

    @pytest.mark.asyncio
    async def test_the_pauses_of_an_episode_are_not_looked_at_again(self, tmp_path, monkeypatch):
        async def never(*args):
            raise AssertionError("only between two cuts of a film")

        monkeypatch.setattr(localization, "_between_beside", never)
        programme = _programme(240.0)
        files = self._files(tmp_path, TestSplitStep._with_pauses(programme, (120,)), programme)
        progressive = {"steps": [self._step(40.0, 200.0, 0.0, 2000.0)]}

        assert len(await locate_steps(files.ref, files.dub, progressive)) == 1


class TestRecheckWindows:
    """Windows every 200 s, 60 s long, their middles at 100, 300 and 500 s;
    the one at 300 s scored low and makes a small jump."""

    @staticmethod
    def _segments(*delays, score=22.0):
        return [
            {
                "StartSec": 70.0 + 200 * i, "EndSec": 130.0 + 200 * i, "Start": "", "End": "",
                "Delay": delay, "Score": score if i == 1 else 60.0, "Retried": False,
                "Partial": False, "Reliable": True,
            }
            for i, delay in enumerate(delays)
        ]

    @staticmethod
    def _steps(segments):
        middles = [(s["StartSec"] + s["EndSec"]) / 2 for s in segments]
        return {"steps": [
            {
                "before_time_sec": middles[i], "after_time_sec": middles[i + 1],
                "jump_ms": b["Delay"] - a["Delay"],
            }
            for i, (a, b) in enumerate(zip(segments, segments[1:]))
            if abs(b["Delay"] - a["Delay"]) > 100
        ]}

    async def _recheck(self, monkeypatch, segments, delay_at, score_at=lambda center: 50.0):
        self.probed = []

        def measure(files, center, low_ms, high_ms, length_sec=20.0):
            self.probed.append((center, length_sec))
            return delay_at(center), score_at(center)

        monkeypatch.setattr(localization, "_measure", measure)
        monkeypatch.setattr(
            localization, "_Files", lambda ref, dub: SimpleNamespace(ref_sec=600.0)
        )
        return await recheck_windows("ref", "dub", segments, self._steps(segments))

    @pytest.mark.asyncio
    async def test_a_window_off_over_dialogue_is_measured_beside(self, monkeypatch):
        segments = self._segments(1048, 570, 966)
        # Dialogue swings; from 320 s on there is shared sound.
        spoken = {240: 663, 250: 834, 260: 885, 270: 620, 280: 601, 290: 607, 300: 552, 310: 554}
        found = await self._recheck(
            monkeypatch, segments, lambda t: spoken.get(t, 993),
            lambda t: 85.0 if t == 340 else 25.0,
        )

        assert [s["Delay"] for s in found] == [1048, 993, 966]
        # Where its delay was seen, not where it was planned.
        assert (found[1]["StartSec"], found[1]["EndSec"]) == (310.0, 370.0)
        assert (found[1]["Start"], found[1]["Retried"]) == ("00:05:10.000", True)
        assert segments[1]["Delay"] == 570

    @pytest.mark.asyncio
    async def test_a_delay_that_holds_is_kept(self, monkeypatch):
        # A real stretch at 570, with the next delay as strong beside it.
        segments = self._segments(1048, 570, 966)

        assert await self._recheck(
            monkeypatch, segments, lambda t: 570 if 280 <= t <= 310 else 966
        ) is None

    @pytest.mark.asyncio
    async def test_marked_when_no_delay_holds(self, monkeypatch):
        segments = self._segments(1048, 570, 966)
        found = await self._recheck(monkeypatch, segments, lambda t: 300 + 4 * t)

        assert found == [segments[0], {**segments[1], "Unheld": True}, segments[2]]

    @pytest.mark.asyncio
    async def test_the_windows_that_back_one_off_are_looked_at_too(self, monkeypatch):
        # Two over dialogue that agree: only the second one makes the jump.
        segments = self._segments(619, 617, 990)
        segments[0]["Score"] = 15.0
        found = await self._recheck(
            monkeypatch, segments, lambda t: 1048 if 60 <= t <= 100 else 300 + 4 * t
        )

        assert [s["Delay"] for s in found] == [1048, 617, 990]
        assert [bool(s.get("Unheld")) for s in found] == [False, True, False]

    @pytest.mark.asyncio
    async def test_marked_when_the_window_does_not_measure_the_same(self, monkeypatch):
        segments = self._segments(1048, 570, 966)

        def scores(center):
            return 50.0 if self.probed[-1][1] == 20.0 else 15.0

        found = await self._recheck(monkeypatch, segments, lambda t: 993, scores)

        assert found[1] == {**segments[1], "Unheld": True}

    @pytest.mark.parametrize("segments", [
        _segments(0, 2000, 4000),              # pauses of seconds
        _segments(1048, 570, 966, score=45.0),  # a window that correlates well
        _segments(1000, 1010, 1020),           # no jump at all
    ])
    @pytest.mark.asyncio
    async def test_the_rest_take_no_time(self, monkeypatch, segments):
        assert await self._recheck(monkeypatch, segments, lambda t: 0) is None
        assert self.probed == []


class TestUnsureStretch:
    """A jump put at 1000 s, from 1048 to 791 ms, between two others."""

    @staticmethod
    def _steps(jump_ms=-257, first=100.0, last=2000.0):
        def step(ref_sec, before, after):
            return {
                "ref_sec": ref_sec, "before_delay_ms": before, "after_delay_ms": after,
                "jump_ms": after - before,
            }
        return [step(first, 0, 1048), step(1000.0, 1048, 1048 + jump_ms), step(last, 791, 0)]

    async def _unsure(self, monkeypatch, steps, delay_at, score_at=lambda center: 50.0):
        self.probed = []

        def measure(files, center, low_ms, high_ms):
            self.probed.append(center)
            return delay_at(center), score_at(center)

        monkeypatch.setattr(localization, "_measure", measure)
        monkeypatch.setattr(localization, "_common_span", lambda files, delay: (0.0, 3000.0))
        return await unsure_stretch(None, steps, 1)

    @pytest.mark.asyncio
    async def test_sure_when_each_delay_shows_close_by(self, monkeypatch):
        assert await self._unsure(
            monkeypatch, self._steps(), lambda t: 1048 if t < 1000 else 791
        ) is None
        assert len(self.probed) == 8

    @pytest.mark.asyncio
    async def test_a_bit_of_dialogue_around_is_still_sure(self, monkeypatch):
        # Up to 50 s more on each side.
        assert await self._unsure(
            monkeypatch, self._steps(),
            lambda t: 1048 if t <= 940 else 791 if t >= 1060 else 600,
        ) is None

    @pytest.mark.asyncio
    async def test_put_long_before_its_place(self, monkeypatch):
        # The delay before it still shows after the point given.
        assert await self._unsure(
            monkeypatch, self._steps(), lambda t: 1048 if t < 1290 else 791
        ) == (980.0, 1300.0)

    @pytest.mark.asyncio
    async def test_nothing_shared_around(self, monkeypatch):
        # As far as the jumps on either side.
        assert await self._unsure(
            monkeypatch, self._steps(), lambda t: 791, lambda t: 12.0
        ) == (100.0, 2000.0)

    @pytest.mark.asyncio
    async def test_little_room_between_two_jumps_is_sure_enough(self, monkeypatch):
        assert await self._unsure(
            monkeypatch, self._steps(first=950.0, last=1060.0), lambda t: 0, lambda t: 12.0
        ) is None

    @pytest.mark.asyncio
    async def test_larger_jumps_are_not_probed(self, monkeypatch):
        assert await self._unsure(monkeypatch, self._steps(jump_ms=2000), lambda t: 0) is None
        assert self.probed == []


class TestJoinSplitJumps:
    """Windows at 100, 200 and 400 s; the middle one measured something else
    than both, so the steps meet at it."""

    @staticmethod
    def _steps(before, own, after):
        def step(start, end, a, b):
            return {
                "before_time_sec": start, "after_time_sec": end,
                "before_delay_ms": a, "after_delay_ms": b, "jump_ms": b - a,
            }
        return [step(100.0, 200.0, before, own), step(200.0, 400.0, own, after)]

    @staticmethod
    def _probes(monkeypatch, delay_at, score_at=lambda center: 50.0):
        centers = []

        def measure(files, center, low_ms, high_ms):
            centers.append(center)
            return delay_at(center), score_at(center)

        monkeypatch.setattr(localization, "_measure", measure)
        return centers

    @pytest.mark.asyncio
    async def test_a_window_off_over_dialogue_after_the_jump(self, monkeypatch):
        # One jump of 1377 at 155 s; dialogue reads 187 ms less at 200-210 s.
        self._probes(
            monkeypatch,
            lambda t: 0 if t < 155 else 1190 if 200 <= t <= 210 else 1377,
        )
        joined = await _join_split_jumps(None, self._steps(0, 1190, 1377))

        assert len(joined) == 1
        assert joined[0]["jump_ms"] == 1377
        assert (joined[0]["before_delay_ms"], joined[0]["after_delay_ms"]) == (0, 1377)
        # The probes also bring the ends closer to the jump.
        assert (joined[0]["before_time_sec"], joined[0]["after_time_sec"]) == (150.0, 160.0)

    @pytest.mark.asyncio
    async def test_a_window_off_over_dialogue_before_the_jump(self, monkeypatch):
        self._probes(
            monkeypatch,
            lambda t: 1377 if t > 245 else -187 if 190 <= t <= 200 else 0,
        )
        joined = await _join_split_jumps(None, self._steps(0, -187, 1377))

        assert [step["jump_ms"] for step in joined] == [1377]
        assert (joined[0]["before_time_sec"], joined[0]["after_time_sec"]) == (240.0, 250.0)

    @pytest.mark.asyncio
    async def test_two_real_jumps_are_kept(self, monkeypatch):
        # The same delays, but each one after the other.
        self._probes(monkeypatch, lambda t: 0 if t < 165 else 1190 if t < 225 else 1377)
        steps = self._steps(0, 1190, 1377)

        assert await _join_split_jumps(None, steps) == steps

    @pytest.mark.asyncio
    async def test_kept_when_nothing_else_measures(self, monkeypatch):
        # Dialogue all around: no sign that the window was off.
        self._probes(monkeypatch, lambda t: 1377, score_at=lambda center: 12.0)
        steps = self._steps(0, 1190, 1377)

        assert await _join_split_jumps(None, steps) == steps

    @pytest.mark.asyncio
    async def test_one_probe_is_not_enough(self, monkeypatch):
        self._probes(monkeypatch, lambda t: 1377 if t in (170, 260) else 1190)
        steps = self._steps(0, 1190, 1377)

        assert await _join_split_jumps(None, steps) == steps

    @pytest.mark.asyncio
    async def test_no_jump_when_the_delay_comes_back(self, monkeypatch):
        # Dialogue reads -175 at the window and near it, never for long.
        self._probes(monkeypatch, lambda t: -175 if t in (140, 200, 230, 240) else 0)
        steps = self._steps(0, -175, 1)
        following = {
            "before_time_sec": 450.0, "after_time_sec": 600.0,
            "before_delay_ms": 1, "after_delay_ms": 380, "jump_ms": 379,
        }

        assert await _join_split_jumps(None, steps) == []
        # The next jump starts from the delay that held.
        joined = await _join_split_jumps(None, [*steps, following])
        assert joined == [{**following, "before_delay_ms": 0, "jump_ms": 380}]

    @pytest.mark.asyncio
    async def test_a_stretch_that_leaves_the_delay_and_holds_is_kept(self, monkeypatch):
        self._probes(monkeypatch, lambda t: -175 if 180 <= t <= 220 else 0)
        steps = self._steps(0, -175, 0)

        assert await _join_split_jumps(None, steps) == steps

    @pytest.mark.asyncio
    async def test_two_large_jumps_are_not_even_probed(self, monkeypatch):
        centers = self._probes(monkeypatch, lambda t: 0)
        steps = self._steps(0, 2000, 4000)

        assert await _join_split_jumps(None, steps) == steps
        assert centers == []

    @pytest.mark.asyncio
    async def test_a_delay_that_two_windows_hold_is_not_probed(self, monkeypatch):
        centers = self._probes(monkeypatch, lambda t: 0)
        steps = self._steps(0, 1190, 1377)
        steps[1]["before_time_sec"] = 300.0

        assert await _join_split_jumps(None, steps) == steps
        assert centers == []

    @pytest.mark.asyncio
    async def test_the_small_half_can_come_merged_with_the_next_jump(self, monkeypatch):
        # The windows say 1190 and then 1567: the 187 left of the first jump
        # and the next one, of 1380, which split_step tells apart.
        self._probes(
            monkeypatch,
            lambda t: 0 if t < 155 else 1190 if 200 <= t <= 210 else 1377,
        )
        first, second = self._steps(0, 1190, 2757)

        async def split(files, step, should_stop=None):
            if step is first:
                return [step]
            small = {**step, "after_time_sec": 300.0, "after_delay_ms": 1377, "jump_ms": 187}
            return [small, {
                **step, "before_time_sec": 340.0, "before_delay_ms": 1377, "jump_ms": 1380,
            }]

        async def locate(ref, dub, step, files):
            return step

        monkeypatch.setattr(
            localization, "_Files", lambda ref, dub, ratio: SimpleNamespace(ref=ref, dub=dub)
        )
        monkeypatch.setattr(localization, "split_step", split)
        monkeypatch.setattr(localization, "locate_step", locate)

        located = await locate_steps("ref", "dub", {"steps": [first, second]})

        assert [step["jump_ms"] for step in located] == [1377, 1380]


class TestBackgroundSpan:
    """The dub lacks 3 s of the reference from 20 s on, under a quiet
    background both files share."""

    SR = 44100
    GAP = 3.0
    JUMP = 20.0

    def _files(self, ref, dub, ratio=1.0):
        def reader(audio):
            def read(start, duration):
                out = np.zeros(int(round(duration * self.SR)), dtype=np.float32)
                begin = int(round(start * self.SR))
                part = audio[max(begin, 0):max(begin + len(out), 0)]
                offset = max(-begin, 0)
                out[offset:offset + len(part)] = part
                return out
            return read
        return SimpleNamespace(
            sr=self.SR, ratio=ratio, ref_audio=reader(ref), dub_audio=reader(dub),
        )

    def _pair(self, background):
        jump, gap = int(self.JUMP * self.SR), int(self.GAP * self.SR)
        rng = np.random.default_rng(1)
        ref = background + 0.0003 * rng.standard_normal(len(background))
        # What the dub lacks: a loud line.
        ref[jump:jump + gap] += 0.05 * rng.standard_normal(gap)
        dub = np.concatenate((background[:jump], background[jump + gap:]))
        return ref.astype(np.float32), dub.astype(np.float32)

    def _noise(self):
        # Slow enough to be left after decimating.
        noise = np.random.default_rng(0).standard_normal(50 * self.SR)
        return 0.002 * np.convolve(noise, np.ones(12) / np.sqrt(12), "same")

    def _span(self, files, first=10.0, last=40.0, point=JUMP):
        return background_span(files, point, first, last, 0.0, self.GAP * 1000)

    def test_leaves_out_where_the_background_already_matches(self):
        first, last = self._span(self._files(*self._pair(self._noise())))
        # Up to the jump, and what a fade between scenes can take.
        assert self.JUMP - 2.5 <= first <= self.JUMP - 1
        assert self.JUMP + 1 <= last <= self.JUMP + 2.5

    def test_a_background_that_leaves_the_point_out_changes_nothing(self):
        files = self._files(*self._pair(self._noise()))
        assert self._span(files, point=30.0) == (10.0, 40.0)

    def test_a_background_that_says_nothing_changes_nothing(self):
        ref, _ = self._pair(self._noise())
        other = np.random.default_rng(5).standard_normal(len(ref)).astype(np.float32) * 0.002
        assert self._span(self._files(ref, other)) == (10.0, 40.0)

    def test_a_hum_matches_both_delays_and_tells_nothing(self):
        hum = 0.01 * np.sin(2 * np.pi * 50 * np.arange(50 * self.SR) / self.SR)
        assert self._span(self._files(*self._pair(hum))) == (10.0, 40.0)

    def test_digital_silence_tells_nothing(self):
        silence = np.zeros(50 * self.SR, dtype=np.float32)
        assert self._span(self._files(silence, silence)) == (10.0, 40.0)

    def test_a_contradiction_changes_nothing(self):
        # The delay after the jump shows first, and the one before it later.
        ref = self._noise().astype(np.float32)
        middle, gap = 25 * self.SR, int(self.GAP * self.SR)
        dub = np.zeros_like(ref)
        dub[:middle - gap] = ref[gap:middle]
        dub[middle:] = ref[middle:]
        assert self._span(self._files(ref, dub)) == (10.0, 40.0)

    def test_a_short_span_and_a_conversion_are_left_as_they_are(self):
        pair = self._pair(self._noise())
        assert self._span(self._files(*pair), 19.0, 20.5) == (19.0, 20.5)
        assert self._span(self._files(*pair, ratio=1.04)) == (10.0, 40.0)


class TestSoundBeside:
    """The dub lacks 3 s of the reference from 20 s on. The reference has a
    line there, over a background both share."""

    SR = 44100

    def _files(self, line, dub_line=None, level=0.0003, dub_gain=1.0):
        """line: (start, end) of the line in the reference; dub_line, of
        another one in the dub, both in reference seconds."""
        rng = np.random.default_rng(0)
        ref = level * rng.standard_normal(40 * self.SR)
        dub = ref.copy()
        for audio, stretch, gain in ((ref, line, 1.0), (dub, dub_line, dub_gain)):
            if stretch:
                begin, end = (int(sec * self.SR) for sec in stretch)
                audio[begin:end] += 0.05 * gain * rng.standard_normal(end - begin)

        def ref_audio(start, duration):
            return ref[int(round(start * self.SR)):][:int(round(duration * self.SR))]

        def dub_audio(start, duration):
            # As the file is: 3 s less from the jump on.
            cut = np.concatenate((dub[:20 * self.SR], dub[23 * self.SR:]))
            return cut[int(round(start * self.SR)):][:int(round(duration * self.SR))]

        return SimpleNamespace(
            sr=self.SR, hop=512, ratio=1.0, ref_sec=40.0,
            ref_audio=ref_audio, dub_audio=dub_audio,
        )

    def _found(self, files, *others):
        step = {
            "ref_sec": 20.0, "jump_ms": 3000.0, "before_delay_ms": 0.0, "after_delay_ms": 3000.0,
        }
        return sound_beside(files, [step, *others], 0)

    def test_a_line_that_goes_on_after_the_patch(self):
        [(start, end)] = self._found(self._files((21.0, 24.2)))
        assert start == 23.0 and 24.1 <= end <= 24.9

    def test_a_line_that_starts_before_it(self):
        [(start, end)] = self._found(self._files((18.8, 22.0)))
        assert end == 20.0 and 18.1 <= start <= 18.9

    def test_nothing_when_the_patch_has_the_whole_line(self):
        assert self._found(self._files((20.5, 22.5))) == []

    def test_nothing_when_the_dub_speaks_there_too(self):
        assert self._found(self._files((21.0, 24.2), (23.0, 24.2))) == []

    def test_a_softer_line_of_the_dub_is_not_replaced(self):
        # 12 dB under the one in the reference, but a line all the same.
        files = self._files((21.0, 24.2), (23.0, 24.2), dub_gain=0.25)
        assert self._found(files) == []

    def test_nothing_for_a_line_apart_from_the_patch(self):
        assert self._found(self._files((24.0, 26.0))) == []

    def test_not_past_the_next_jump(self):
        following = {"ref_sec": 24.0, "jump_ms": 1000.0}
        [(start, end)] = self._found(self._files((21.0, 26.0)), following)
        assert start == 23.0 and end <= 24.0


class TestQuietPoint:
    """The same pair: where to put the patch so that no edge cuts a line."""

    _files = TestSoundBeside._files
    SR = TestSoundBeside.SR

    def _point(self, files, span=(18.0, 22.0), **step):
        return quiet_point(files, {
            "ref_sec": 20.0, "jump_ms": 3000.0, "before_delay_ms": 0.0, "patch": True,
            "span_ref_sec": span, **step,
        })

    def test_moves_past_the_end_of_a_line_it_cuts(self):
        assert 20.2 <= self._point(self._files((21.2, 23.2))) <= 20.5

    def test_stays_when_nothing_is_cut(self):
        assert self._point(self._files((21.0, 22.5))) == 20.0

    def test_never_out_of_the_span(self):
        assert self._point(self._files((21.2, 23.2)), span=(19.9, 20.1)) == 20.0

    def test_not_further_than_the_limit(self):
        assert abs(self._point(self._files((17.0, 26.0))) - 20.0) <= 1.0

    def test_a_line_of_the_dub_is_not_split(self):
        point = self._point(self._files(None, (19.0, 20.0)), ref_sec=19.7)
        assert point > 20.1

    def _with_rumble(self, files, word):
        """The same with a low rumble in both, 26 dB over the background, and
        a word only the reference has, too soft to change its whole level."""
        t = np.arange(40 * self.SR) / self.SR
        rumble = 0.2 * np.sin(2 * np.pi * 60 * t)
        begin, end = (int(sec * self.SR) for sec in word)
        spoken = np.zeros(len(t))
        spoken[begin:end] = 0.01 * np.sin(2 * np.pi * 1000 * t[begin:end])

        def read(audio, extra):
            def reader(start, duration):
                first = int(round(start * self.SR))
                part = audio(start, duration)
                return part + extra[first:first + len(part)]
            return reader

        return SimpleNamespace(**{
            **vars(files), "ref_audio": read(files.ref_audio, rumble + spoken),
            "dub_audio": read(files.dub_audio, rumble),
        })

    def test_a_word_under_a_rumble_is_not_left_out(self):
        # As loud as a whole with it as without, so its level says nothing.
        files = self._with_rumble(self._files(None), (19.5, 19.95))
        assert 19.0 <= self._point(files) <= 19.5

    def test_the_word_stays_out_when_the_span_does_not_reach_it(self):
        files = self._with_rumble(self._files(None), (19.5, 19.95))
        assert self._point(files, span=(19.9, 20.1)) >= 19.9

    def test_a_pause_is_not_left_for_a_place_that_cuts_more(self):
        # Before the word there is another line, in both files.
        files = self._with_rumble(self._files((17.0, 19.45), (17.0, 19.45)), (19.5, 19.95))
        assert self._point(files) == 20.0

    def test_for_a_pause_only_the_dub_counts(self):
        assert self._point(self._files((21.2, 23.2)), patch=False) == 20.0

    def test_a_cut_stays(self):
        assert self._point(self._files((21.2, 23.2)), jump_ms=-3000.0) == 20.0
