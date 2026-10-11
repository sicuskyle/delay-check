from dataclasses import dataclass

import numpy as np

from delay_check.api import AnalysisResult
from delay_check.config import get_config
from delay_check.utils import load_audio_sf


@dataclass
class Comparison:
    """The reference and dubbed audio of one window, each with the time
    (seconds, on the reference's timeline) of every sample, ready to plot.
    """
    ref_time: np.ndarray
    ref_audio: np.ndarray
    dub_time: np.ndarray
    dub_audio: np.ndarray


def window_rows(result: AnalysisResult) -> list[list[str]]:
    """One row of text per analyzed window, kept free of Qt so it can be
    tested without a display. Columns match WINDOW_COLUMNS.
    """
    threshold = get_config().confidence_threshold
    return [
        [
            str(index),
            segment["Start"],
            segment["End"],
            f"{segment['Delay']} ms",
            f"{segment['Score']}%",
            "Yes" if segment["Score"] >= threshold else "No",
            "Yes" if segment.get("Retried") else "",
        ]
        for index, segment in enumerate(result.segments, start=1)
    ]


WINDOW_COLUMNS = ["#", "Start", "End", "Delay", "Score", "Correlated", "Retried"]


def dub_shift_sec(segment: dict, aligned: bool) -> float:
    """How far the dubbed audio is moved on the reference's timeline: 0 to
    see both as they are, the window's own measured delay to see them lined
    up. Same sign convention as find_offset_fgp: a positive delay means the
    reference at time t matches the dubbed audio at t - delay.
    """
    return segment["Delay"] / 1000.0 if aligned else 0.0


def load_comparison(result: AnalysisResult, segment: dict, aligned: bool) -> Comparison:
    """Reads one window from both cached samples. Raises AudioProcessingError
    if a sample is gone (cache cleared) or cannot be read.
    """
    start, duration = segment["StartSec"], segment["EndSec"] - segment["StartSec"]
    shift = dub_shift_sec(segment, aligned)

    # The dubbed audio that lands on [start, start + duration] once shifted
    # sits at [start - shift, ...] in its own file; near the beginning that
    # can fall before 0, where there is simply nothing to show.
    dub_start = max(start - shift, 0.0)
    dub_duration = start - shift + duration - dub_start

    ref_audio = load_audio_sf(result.ref_sample, start, duration)
    if dub_duration > 0:
        dub_audio = load_audio_sf(result.dub_sample, dub_start, dub_duration)
    else:
        dub_audio = np.zeros(0, dtype="float32")

    rate = get_config().sample_rate
    return Comparison(
        ref_time=start + np.arange(len(ref_audio)) / rate,
        ref_audio=ref_audio,
        dub_time=dub_start + shift + np.arange(len(dub_audio)) / rate,
        dub_audio=dub_audio,
    )
