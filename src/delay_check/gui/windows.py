import logging
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from delay_check.api import AnalysisResult
from delay_check.config import get_config
from delay_check.utils import (
    AudioProcessingError, load_audio_sf, ms_to_timestamp, sec_to_ms
)


# Resolution of the whole-audio overview: each bin keeps the lowest and the
# highest sample of its stretch of audio, which is all a plot a few thousand
# pixels wide can show of a file millions of samples long.
ENVELOPE_BINS = 6000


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
            # Set by evaluate(): a window also counts when another window
            # landed on the same delay, even with a lower score.
            "Yes" if segment.get("Reliable", segment["Score"] >= threshold) else "No",
            "Yes" if segment.get("Retried") else "",
        ]
        for index, segment in enumerate(result.segments, start=1)
    ]


WINDOW_COLUMNS = ["#", "Start", "End", "Delay", "Score", "Correlated", "Retried"]


WHOLE_COLUMNS = ["Start", "End", "Delay", "Confidence", "Correlated windows"]


def whole_audio_row(result: AnalysisResult) -> list[str]:
    """The single row describing the whole audio. Columns match
    WHOLE_COLUMNS. The delay is only given when it holds for the whole file.
    """
    end_sec = max((segment["EndSec"] for segment in result.segments), default=0.0)
    if result.confidence_percent is None:
        confidence = "-"
    else:
        confidence = f"{result.confidence_percent}%"
    return [
        ms_to_timestamp(0),
        ms_to_timestamp(sec_to_ms(end_sec)),
        "Not constant" if result.delay_ms is None else f"{result.delay_ms} ms",
        confidence,
        f"{len(result.correlated_delays)}/{len(result.segments)}",
    ]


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


def load_envelope(sample_path, should_stop=None, bins: int = ENVELOPE_BINS):
    """Reduces a whole sample to its min/max outline: (times, peaks), two
    points per bin, ready to plot as one line. The file is read in pieces,
    never loaded whole. Returns None if should_stop() turns True midway;
    raises AudioProcessingError if the sample is gone or cannot be read.
    """
    try:
        with sf.SoundFile(sample_path) as f:
            rate = f.samplerate
            bin_frames = max(1, -(-f.frames // bins))
            # About a minute of audio per read.
            bins_per_read = max(1, (rate * 60) // bin_frames)

            lows, highs = [], []
            while True:
                if should_stop is not None and should_stop():
                    return None
                block = f.read(bin_frames * bins_per_read, dtype="float32")
                if len(block) == 0:
                    break
                if block.ndim > 1:
                    block = block.mean(axis=1)
                # Pad the last bin with its own final sample so it reshapes
                # without inventing a peak.
                missing = -len(block) % bin_frames
                if missing:
                    block = np.concatenate([block, np.full(missing, block[-1], "float32")])
                block = block.reshape(-1, bin_frames)
                lows.append(block.min(axis=1))
                highs.append(block.max(axis=1))
    except (sf.SoundFileError, OSError) as e:
        logging.error(f"Error loading envelope of {sample_path}: {e}")
        raise AudioProcessingError(f"Failed to load audio file: {e}")

    if not lows:
        return np.zeros(0), np.zeros(0, dtype="float32")

    low, high = np.concatenate(lows), np.concatenate(highs)
    bin_sec = bin_frames / rate
    starts = np.arange(len(low)) * bin_sec
    times = np.column_stack([starts, starts + bin_sec / 2]).ravel()
    peaks = np.column_stack([low, high]).ravel()
    return times, peaks
