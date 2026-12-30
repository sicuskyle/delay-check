"""Tells whether the pitch of a dub that plays at another speed moved with it.

A frame-rate conversion can just play the file faster or slower, which moves
the pitch as much (25 fps from 23.976 sounds 4.3 % higher), or keep the pitch
as it was. Each one is undone with a different ffmpeg filter, and the wrong
one leaves the voices high or low.

The music and the effects are in both files, so their notes are compared at
the same moment, both as they are and with the dub's moved back by the speed
difference. Only one of the two can match.
"""
import statistics
from pathlib import Path

import numpy as np

from delay_check.commons import run_in_threads
from delay_check.config import get_config
from delay_check.utils import load_audio_sf


MOVED = "moved"
KEPT = "kept"
UNKNOWN = "unknown"

# Speed differences smaller than this are not checked: at 0.1 % (24 vs
# 23.976) the pitch moves by less than 2 cents, which nobody hears.
MIN_SPEED_DIFFERENCE = 0.01

# How many windows are compared, the ones that correlated best: those have
# the most music and effects in common, and dialogue says nothing here.
MAX_WINDOWS = 5

# One spectrum per second of the window, long enough to tell notes 4 % apart.
FRAME_STEP_SEC = 1.0
FRAME_SAMPLES = 16384

# Notes are compared from 200 to 5000 Hz in steps of 0.2 %, each against the
# level around it (0.2 is about a third of an octave), so that how bright each
# mix is does not count.
BAND_HZ = (200.0, 5000.0)
LOG_STEP = 0.002
AROUND = 0.2

# How much better one of the two has to match. Over 26 stretches of six real
# dubs, two of them with little shared sound, the right one won by 0.02 to
# 0.95, and by 0.09 or more in the median of each dub; in unrelated audio they
# are at most 0.02 apart.
MIN_MARGIN = 0.05


def _notes(audio: np.ndarray, sr: int, at_sec: float, factor: float) -> np.ndarray | None:
    """The spectrum around at_sec, on a logarithmic scale and normalized,
    with every frequency read `factor` times higher. None outside audio."""
    first = int(round(at_sec * sr)) - FRAME_SAMPLES // 2
    if first < 0 or first + FRAME_SAMPLES > len(audio):
        return None
    frame = audio[first:first + FRAME_SAMPLES] * np.hanning(FRAME_SAMPLES)
    level = 20 * np.log10(np.abs(np.fft.rfft(frame)) + 1e-4)
    wanted = np.exp(np.arange(*np.log(BAND_HZ), LOG_STEP)) * factor
    level = np.interp(wanted, np.fft.rfftfreq(FRAME_SAMPLES, 1 / sr), level)
    width = 2 * int(round(AROUND / LOG_STEP / 2)) + 1
    around = np.convolve(
        np.pad(level, width // 2, mode="edge"), np.ones(width) / width, "valid"
    )
    level = level - around
    return (level - level.mean()) / (level.std() + 1e-9)


def moved_margin(ref: np.ndarray, dub: np.ndarray, sr: int, ratio: float) -> float:
    """How much better the notes match if the dub's pitch moved with its
    speed than if it did not, from -1 to 1. Both start at the same moment and
    the dub plays `ratio` times faster."""
    margins = []
    for at_sec in np.arange(FRAME_STEP_SEC / 2, len(ref) / sr, FRAME_STEP_SEC):
        notes = _notes(ref, sr, at_sec, 1.0)
        moved = _notes(dub, sr, at_sec / ratio, ratio)
        kept = _notes(dub, sr, at_sec / ratio, 1.0)
        if notes is not None and moved is not None and kept is not None:
            margins.append(float(notes @ moved - notes @ kept) / len(notes))
    return statistics.fmean(margins) if margins else 0.0


async def pitch_change(
    ref_sample: Path, dub_sample: Path, segments: list[dict], ratio: float, should_stop=None,
) -> str:
    """MOVED when the pitch of a dub that plays `ratio` times faster moved
    with the speed, KEPT when it did not, UNKNOWN when the windows share too
    little sound to tell."""
    sr = get_config().sample_rate
    windows = sorted(
        (s for s in segments if s["Reliable"]), key=lambda s: s["Score"], reverse=True
    )[:MAX_WINDOWS]
    if not windows:
        return UNKNOWN

    def margin(window: dict) -> float:
        start, end = window["StartSec"], window["EndSec"]
        # A window's delay is the one in its middle (see windowing.py).
        middle = (start + end) / 2
        dub_start = middle - window["Delay"] / 1000 - (middle - start) / ratio
        # What comes before the dub's first sound is not there to compare.
        skipped = max(-dub_start, 0.0) * ratio
        length = end - start - skipped
        if length <= 0:
            return 0.0
        return moved_margin(
            load_audio_sf(ref_sample, start + skipped, length),
            load_audio_sf(dub_sample, max(dub_start, 0.0), length / ratio),
            sr, ratio,
        )

    found = statistics.median(await run_in_threads(margin, windows, should_stop))
    if abs(found) < MIN_MARGIN:
        return UNKNOWN
    return MOVED if found > 0 else KEPT
