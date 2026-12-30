import numpy as np
import pytest

from delay_check import api, pitch
from delay_check.api import AnalysisResult, Verdict
from delay_check.pitch import KEPT, MOVED, UNKNOWN, moved_margin, pitch_change


SR = 44100
PAL = 25 / (24000 / 1001)
SECONDS = 12


def _music(speed: float = 1.0, pitch_factor: float = 1.0) -> np.ndarray:
    """A new chord every two seconds, played `speed` times faster and with
    its notes at pitch_factor times their frequency."""
    rng = np.random.default_rng(1)
    chords = rng.uniform(250, 3500, (SECONDS // 2, 6))
    t = np.arange(int(SECONDS / speed * SR)) / SR
    which = np.minimum((t * speed / 2).astype(int), len(chords) - 1)
    return sum(
        np.sin(2 * np.pi * chords[which, note] * pitch_factor * t) for note in range(6)
    ) * 0.05


def _voices(samples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.02, samples)


def _pair(speed: float, pitch_factor: float) -> tuple[np.ndarray, np.ndarray]:
    ref, dub = _music(), _music(speed, pitch_factor)
    return ref + _voices(len(ref), 2), dub + _voices(len(dub), 3)


class TestMovedMargin:
    @pytest.mark.parametrize("speed", [PAL, 1 / PAL, 25 / 24, 24 / 25])
    def test_tells_the_two_apart(self, speed):
        assert moved_margin(*_pair(speed, speed), SR, speed) > 0.3
        assert moved_margin(*_pair(speed, 1.0), SR, speed) < -0.3

    def test_nothing_shared_favours_neither(self):
        ref, dub = _voices(SECONDS * SR, 2), _voices(int(SECONDS / PAL * SR), 3)
        assert abs(moved_margin(ref, dub, SR, PAL)) < pitch.MIN_MARGIN

    def test_silence_favours_neither(self):
        ref, dub = np.zeros(SECONDS * SR), np.zeros(int(SECONDS / PAL * SR))
        assert moved_margin(ref, dub, SR, PAL) == pytest.approx(0)


class TestPitchChange:
    def _patch(self, monkeypatch, ref, dub):
        files = {"ref": ref, "dub": dub}

        def load(name, start, length):
            assert start >= 0
            return files[name][int(round(start * SR)):][:int(round(length * SR))]

        monkeypatch.setattr(pitch, "load_audio_sf", load)

    def _window(self, delay_ms, score=50.0, reliable=True):
        return {"StartSec": 0.0, "EndSec": float(SECONDS), "Delay": delay_ms, "Score": score,
                "Reliable": reliable}

    def _delay(self, extra_sec=0.0):
        """The delay at the middle of the window, with extra_sec of the
        dub's start missing."""
        return (SECONDS / 2 * (1 - 1 / PAL) + extra_sec) * 1000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("factor, expected", [(PAL, MOVED), (1.0, KEPT)])
    async def test_reads_the_dub_where_the_window_is(self, monkeypatch, factor, expected):
        self._patch(monkeypatch, *_pair(PAL, factor))
        assert await pitch_change("ref", "dub", [self._window(self._delay())], PAL) == expected

    @pytest.mark.asyncio
    async def test_a_window_that_starts_before_the_dub(self, monkeypatch):
        ref, dub = _pair(PAL, PAL)
        self._patch(monkeypatch, ref, dub[3 * SR:])
        assert await pitch_change("ref", "dub", [self._window(self._delay(3.0))], PAL) == MOVED

    @pytest.mark.asyncio
    async def test_unknown_without_shared_sound(self, monkeypatch):
        self._patch(monkeypatch, _voices(SECONDS * SR, 2), _voices(SECONDS * SR, 3))
        assert await pitch_change("ref", "dub", [self._window(self._delay())], PAL) == UNKNOWN

    @pytest.mark.asyncio
    async def test_windows_that_measured_nothing_do_not_count(self, monkeypatch):
        self._patch(monkeypatch, *_pair(PAL, PAL))
        windows = [self._window(self._delay(), reliable=False)]
        assert await pitch_change("ref", "dub", windows, PAL) == UNKNOWN


class TestCheckPitch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("verdict, ratio, checked", [
        (Verdict.DRIFT, PAL, True),
        (Verdict.DRIFT, 1.001, False),
        (Verdict.CONSTANT, None, False),
    ])
    async def test_only_for_a_speed_that_can_be_heard(self, monkeypatch, verdict, ratio, checked):
        async def moved(*args):
            return MOVED

        monkeypatch.setattr(api, "pitch_change", moved)
        drift = {"ratio": ratio} if ratio else None
        result = AnalysisResult(segments=[], verdict=verdict, drift=drift)

        await api._check_pitch("ref", "dub", result)

        assert (result.drift or {}).get("pitch") == (MOVED if checked else None)
