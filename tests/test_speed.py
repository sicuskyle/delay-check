import numpy as np
import pytest

from delay_check import speed
from delay_check.confidence import mark_reliable
from delay_check.fgp import stretch_frames
from delay_check.speed import (
    CANDIDATE_RATIOS, MORE_POSITIONS, PROBE_POSITIONS, choose_by_slopes, choose_ratio,
    delays_agree, detect_speed_ratio, settle_ratio,
)


class TestStretchFrames:
    def test_factor_one_returns_the_same_matrix(self):
        features = np.arange(12, dtype=np.float32).reshape(2, 6)
        assert stretch_frames(features, 1.0) is features

    def test_longer_by_the_factor(self):
        features = np.zeros((13, 1000), dtype=np.float32)
        assert stretch_frames(features, 1.25).shape == (13, 1250)
        assert stretch_frames(features, 0.8).shape == (13, 800)

    def test_linear_ramp_stays_a_ramp_on_the_new_time_scale(self):
        # Frame i of the original sits at i * factor once stretched.
        features = np.arange(100, dtype=np.float64)[None, :]
        stretched = stretch_frames(features, 2.0)
        assert stretched[0, 50] == pytest.approx(25.0)
        assert stretched[0, 51] == pytest.approx(25.5)

    def test_undoes_a_speed_up(self):
        # A dub played 25/24 faster is shorter; stretching it by the same
        # ratio puts its frames back where the reference has them.
        ratio = 25 / 24
        ref = np.sin(np.linspace(0, 40, 2400))[None, :]
        dub = np.interp(np.arange(0, 2400, ratio), np.arange(2400), ref[0])[None, :]
        restored = stretch_frames(dub, ratio)
        n = min(restored.shape[1], ref.shape[1]) - 2
        assert np.max(np.abs(restored[0, :n] - ref[0, :n])) < 0.01


class TestChooseRatio:
    def _scores(self, unconverted, **others):
        scores = {"1": unconverted, **{label: 12.0 for label in CANDIDATE_RATIOS}}
        scores.update({label.replace("_", "/"): score for label, score in others.items()})
        return scores

    def test_unconverted_pair_applies_nothing(self):
        # Observed on the in-sync pair: 52 unconverted, 10-15 for the rest.
        assert choose_ratio(self._scores(52.3), threshold=20) is None

    def test_clear_conversion_is_applied(self):
        scores = self._scores(12.7)
        scores["25/23.976"] = 51.9
        scores["25/24"] = 48.9
        assert choose_ratio(scores, threshold=20) == "25/23.976"

    def test_unrelated_audio_applies_nothing(self):
        # Every candidate low: nothing clears the threshold.
        scores = self._scores(6.3)
        scores["24/25"] = 11.8
        assert choose_ratio(scores, threshold=20) is None

    def test_a_small_gain_is_not_enough(self):
        scores = self._scores(30.0)
        scores["25/24"] = 40.0
        assert choose_ratio(scores, threshold=20) is None


class TestDetectSpeedRatio:
    def _patch(self, monkeypatch, narrow, wide):
        """narrow/wide: the score of each candidate; returns the ratios
        searched wide."""
        searched = []

        def label(ratio):
            return next((k for k, r in CANDIDATE_RATIOS.items() if r == ratio), "1")

        def wide_score(ref, dub, ref_sec, dub_sec, ratio, max_sec, position):
            searched.append(label(ratio))
            return wide[label(ratio)]

        monkeypatch.setattr(speed, "get_duration", lambda path: 2_500_000)
        # Each place measures another delay, as with no conversion.
        monkeypatch.setattr(
            speed, "_probe", lambda *a: (a[6] * 1000, narrow.get(label(a[4]), 10.0))
        )
        monkeypatch.setattr(speed, "_wide_probe_score", wide_score)
        return searched

    @pytest.mark.asyncio
    async def test_a_recap_is_not_taken_for_a_conversion(self, monkeypatch):
        # Observed with a 52 s recap: 25/24 brought the content closer.
        self._patch(monkeypatch, {"1": 15.6, "25/24": 25.3}, {"1": 35.0, "25/24": 25.3})
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["ratio"] == 1.0

    @pytest.mark.asyncio
    async def test_a_conversion_is_checked_against_the_unconverted_dub_only(self, monkeypatch):
        searched = self._patch(monkeypatch, {"1": 12.7, "25/24": 50.0}, {"1": 16.0})
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] == "25/24"
        assert set(searched) == {"1"}

    @pytest.mark.asyncio
    async def test_a_conversion_with_a_recap_is_searched_wide_too(self, monkeypatch):
        self._patch(monkeypatch, {"1": 12.0, "25/24": 22.0}, {"1": 16.0, "25/24": 50.0})
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] == "25/24"

    @pytest.mark.asyncio
    async def test_no_wide_search_without_a_suspected_conversion(self, monkeypatch):
        searched = self._patch(monkeypatch, {"1": 50.0}, {})
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] is None
        assert searched == []


class TestDetectSpeedRatioWithScenesMissing:
    """One file lacks minutes of scenes: the unconverted dub is out of reach
    at most of the places probed."""

    def _patch(self, monkeypatch, narrow, wide):
        """narrow/wide: (label, position) -> score; returns the probes made."""
        made = []

        def scored(name, table):
            def score(ref, dub, ref_sec, dub_sec, ratio, max_sec, position):
                label = next((k for k, r in CANDIDATE_RATIOS.items() if r == ratio), "1")
                made.append((name, label, position))
                return table(label, position)
            return score

        monkeypatch.setattr(speed, "get_duration", lambda path: 2_500_000)
        score = scored("narrow", narrow)
        monkeypatch.setattr(speed, "_probe", lambda *a: (a[6] * 1000, score(*a)))
        monkeypatch.setattr(speed, "_wide_probe_score", scored("wide", wide))
        return made

    @pytest.mark.asyncio
    async def test_music_that_wins_at_three_places_is_not_a_conversion(self, monkeypatch):
        made = self._patch(
            monkeypatch,
            lambda label, position:
                30.0 if label == "25/24" and position in speed.PROBE_POSITIONS else 10.0,
            lambda label, position: 10.0,
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] is None
        assert "wide" not in {name for name, _, _ in made}

    @pytest.mark.asyncio
    async def test_the_unconverted_dub_is_looked_for_where_it_is_near(self, monkeypatch):
        # Within reach of a wide search only in the first half of the file.
        self._patch(
            monkeypatch,
            lambda label, position: 30.0 if label == "25/24" else 10.0,
            lambda label, position: 50.0 if label == "1" and position < 0.5 else 10.0,
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] is None

    @pytest.mark.asyncio
    async def test_a_conversion_is_still_seen(self, monkeypatch):
        self._patch(
            monkeypatch,
            lambda label, position: 30.0 if label == "25/24" else 12.0,
            lambda label, position: 17.0,
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] == "25/24"

    @pytest.mark.asyncio
    async def test_no_more_places_without_a_suspected_conversion(self, monkeypatch):
        made = self._patch(
            monkeypatch,
            lambda label, position: 50.0 if label == "1" else 15.0,
            lambda label, position: 0.0,
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] is None
        assert {position for _, _, position in made} == set(speed.PROBE_POSITIONS)


class TestDelaysAgree:
    _EPISODE = 2700.0
    _RATIO = 25 / 24
    _PLACES = sorted(PROBE_POSITIONS + MORE_POSITIONS)

    def _agree(self, delays, score=30.0, span_sec=_EPISODE):
        return delays_agree([(d, score) for d in delays], self._RATIO, span_sec, threshold=20)

    def test_a_real_conversion_holds_its_delay(self):
        assert self._agree([-0.5] * 12)

    def test_pauses_on_top_of_it_move_the_delay_a_little(self):
        assert self._agree([0, 0, 0, 2, 2, 2, 4, 4, 6, 6, 8, 8])

    @pytest.mark.parametrize("span_sec", [300.0, 1300.0, 2700.0, 9000.0])
    def test_a_false_one_moves_it_along_the_file(self, span_sec):
        delays = [place * span_sec * (self._RATIO - 1) for place in self._PLACES]
        assert not self._agree(delays, span_sec=span_sec)

    def test_places_that_measured_nothing_do_not_count(self):
        assert not self._agree([-0.5] * 12, score=15.0)

    def test_a_few_places_are_not_enough(self):
        assert not self._agree([0.0] * 5 + [100.0 * i for i in range(1, 8)])


class TestDetectSpeedRatioByLength:
    """A conversion too weak to win at three places, or not clearly enough
    over the unconverted dub."""

    def _patch(self, monkeypatch, score, delay, dub_ms=2_400_000):
        """score(label, position) and delay(label, position) of each probe;
        returns the probes made. The reference lasts 2 500 000 ms, 25/24 of
        what the dub does by default."""
        made = []

        def probe(ref, dub, ref_sec, dub_sec, ratio, max_sec, position):
            label = next((k for k, r in CANDIDATE_RATIOS.items() if r == ratio), "1")
            made.append((label, position))
            return delay(label, position), score(label, position)

        def wide(*args):
            made.append(("wide", args[6]))
            return 26.0

        monkeypatch.setattr(
            speed, "get_duration", lambda path: 2_500_000 if path == "ref" else dub_ms
        )
        monkeypatch.setattr(speed, "_probe", probe)
        monkeypatch.setattr(speed, "_wide_probe_score", wide)
        return made

    @staticmethod
    def _weak_at_first(label, position):
        if label != "25/24":
            return 14.0
        return 17.0 if position in PROBE_POSITIONS else 30.0

    @pytest.mark.asyncio
    async def test_the_length_makes_it_look_at_more_places(self, monkeypatch):
        # Observed on a dub with little shared sound: 17 at three places, 27
        # over the twelve.
        made = self._patch(monkeypatch, self._weak_at_first, lambda label, position: -1.0)
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] == "25/24"
        assert "wide" not in {label for label, _ in made}

    @pytest.mark.asyncio
    async def test_not_when_the_length_says_nothing(self, monkeypatch):
        made = self._patch(
            monkeypatch, self._weak_at_first, lambda label, position: -1.0, dub_ms=2_500_000
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] is None
        assert {position for _, position in made} == set(PROBE_POSITIONS)

    @pytest.mark.asyncio
    async def test_not_when_the_unconverted_dub_already_matches(self, monkeypatch):
        # A dub without the opening is as much shorter as a converted one.
        made = self._patch(
            monkeypatch, lambda label, position: 48.0 if label == "1" else 13.0,
            lambda label, position: -1.0,
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] is None
        assert {position for _, position in made} == set(PROBE_POSITIONS)

    @pytest.mark.asyncio
    async def test_places_that_agree_are_enough(self, monkeypatch):
        # Observed with pauses on top: 36 against 26 for the unconverted dub
        # searched wide, under the 1.5 times it takes otherwise.
        self._patch(
            monkeypatch, lambda label, position: 36.0 if label == "25/24" else 14.0,
            lambda label, position: 2.0 if position < 0.5 else 4.0,
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] == "25/24"

    @pytest.mark.asyncio
    async def test_the_length_alone_is_not_enough(self, monkeypatch):
        self._patch(
            monkeypatch, lambda label, position: 28.0 if label == "25/24" else 14.0,
            lambda label, position: position * 100,
        )
        assert (await detect_speed_ratio("ref", "dub", max_sec=60))["label"] is None


class TestSettleRatio:
    _PAL = CANDIDATE_RATIOS["25/23.976"]
    _NEAR = CANDIDATE_RATIOS["25/24"]

    def test_the_delay_holds_with_the_right_one(self):
        # Observed with pauses on top: two pairs have one between them.
        slopes = [0.0, 0.01, -0.02, 0.0, 3.4, 1.9]
        assert choose_by_slopes(slopes, self._PAL, self._NEAR) == self._PAL

    def test_it_moves_one_ms_per_second_with_the_other(self):
        slopes = [1.0, 1.03, 0.98, 1.0, 4.3]
        assert choose_by_slopes(slopes, self._NEAR, self._PAL) == self._PAL
        # The other way round it moves back.
        assert choose_by_slopes([-s for s in slopes], self._PAL, self._NEAR) == self._NEAR

    @pytest.mark.parametrize("slopes", [
        [], [0.0, 0.0], [2.5, -1.8, 3.4, 5.0], [0.0, 0.0, 0.0, -1.0, -1.0],
    ])
    def test_not_told_by_few_pairs_or_when_they_disagree(self, slopes):
        assert choose_by_slopes(slopes, self._PAL, self._NEAR) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("true", [_PAL, _NEAR])
    async def test_measures_around_each_window(self, monkeypatch, true):
        class Files:
            def __init__(self, ref, dub, ratio):
                self.ratio = ratio

        def near(files, center, delay_sec):
            # The dub, brought back with files.ratio, 2 s late.
            delay = center - (center - 2.0) / true * files.ratio
            assert abs(delay - delay_sec) < 0.2
            return delay, 50.0

        monkeypatch.setattr(speed, "_Files", Files)
        monkeypatch.setattr(speed, "_delay_near", near)
        windows = [
            {"StartSec": t, "EndSec": t + 60, "Score": 50.0,
             "Delay": (t + 30 - (t + 28) / true) * 1000}
            for t in (300.0, 600.0)
        ]
        assert await settle_ratio("ref", "dub", windows, self._PAL, self._NEAR) == true


class TestMarkReliable:
    def test_high_score_is_reliable_on_its_own(self):
        segments = [{"Delay": 100, "Score": 50.0}, {"Delay": 9000, "Score": 5.0}]
        assert mark_reliable(segments, threshold=20, tolerance=25) == [True, False]

    def test_low_scores_that_agree_are_reliable(self):
        segments = [
            {"Delay": 700, "Score": 12.0}, {"Delay": 712, "Score": 9.0},
            {"Delay": -3000, "Score": 9.0},
        ]
        assert mark_reliable(segments, threshold=20, tolerance=25) == [True, True, False]

    def test_near_but_outside_the_tolerance_is_not_agreement(self):
        # Two different series: two windows 55 ms apart by chance.
        segments = [{"Delay": 47901, "Score": 12.5}, {"Delay": 47846, "Score": 6.09}]
        assert mark_reliable(segments, threshold=20, tolerance=25) == [False, False]

    def test_little_overlap_is_no_evidence_on_its_own(self):
        # Observed: 20.46 over 13 s, where the dub is silent under a recap.
        segments = [{"Delay": -47022, "Score": 20.46, "Partial": True}, {"Delay": 3, "Score": 74.0}]
        assert mark_reliable(segments, threshold=20, tolerance=25) == [False, True]

    def test_little_overlap_counts_when_another_window_agrees(self):
        segments = [
            {"Delay": 45000, "Score": 58.0, "Partial": True}, {"Delay": 45001, "Score": 9.0},
        ]
        assert mark_reliable(segments, threshold=20, tolerance=25) == [True, True]

    def test_two_windows_over_little_overlap_do_not_vouch_for_each_other(self):
        # Observed: chance peaks gather where the overlap is smallest.
        segments = [
            {"Delay": -50960, "Score": 36.4, "Partial": True},
            {"Delay": -50966, "Score": 12.1, "Partial": True},
        ]
        assert mark_reliable(segments, threshold=20, tolerance=25) == [False, False]
