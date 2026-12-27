"""Finds out whether the dub plays at a different speed than the reference
because of a frame-rate conversion (23.976 <-> 25, 24 <-> 25), before the
windows are measured.

A speed difference that large moves the delay by seconds within a single
60 s window, which smears the correlation peak until the windows can no
longer be measured at all. Trying each known conversion on a few probe
windows, with the dub stretched back to the reference's speed, makes the
right one stand out clearly: on real material it scores around 50 against
10-15 for the others.

Small differences (24 vs 23.976, 0.1 %) barely affect a single window, so
they are left to the linear fit over the measured windows (drift.py).
"""
import statistics
from pathlib import Path

from delay_check.commons import echo, run_in_threads
from delay_check.config import get_config
from delay_check.fgp import offset_fgp
from delay_check.utils import get_duration, load_audio_sf, ms_to_seconds
from delay_check.windowing import WIDE_SEARCH_MIN_OVERLAP, WIDE_SEARCH_SEC, _clamp_start


FILM = 24000 / 1001

# label -> how much faster the dub plays than the reference.
CANDIDATE_RATIOS = {
    "25/23.976": 25 / FILM,
    "23.976/25": FILM / 25,
    "25/24": 25 / 24,
    "24/25": 24 / 25,
}

# Positions (fraction of the file) of the probe windows.
PROBE_POSITIONS = (0.2, 0.5, 0.8)

# More places to look at when a conversion seems to win at those three. With
# minutes of scenes missing the unconverted dub is out of reach at most of
# them, and music at another speed can win by chance: it did in 4 of 52 tries
# on two such films, and in none over the twelve places.
MORE_POSITIONS = (0.05, 0.13, 0.28, 0.36, 0.43, 0.58, 0.66, 0.73, 0.9)

# A conversion is only applied when its median probe score beats the
# unconverted one by this factor. Observed: 1.7x to 4x for a real conversion.
MIN_SCORE_GAIN = 1.5

# Where the wide probes look: in the first half of the file, since every scene
# only one of them has moves the rest further away, out of their reach.
WIDE_POSITIONS = (0.13, 0.28, 0.43)

# A wide probe reads minutes of dub: fewer at a time, to keep memory down.
WIDE_PROBE_WORKERS = 2


def _probe_score(
    ref_sample: Path, dub_sample: Path, ref_duration_sec: float,
    dub_duration_sec: float, ratio: float, max_sec: float, position: float,
) -> float:
    """Score of one probe window at `position` (fraction of the file), with
    the dub stretched back by ratio."""
    span_sec = min(ref_duration_sec, dub_duration_sec * ratio)
    ref_start = max(min(position * span_sec, ref_duration_sec - max_sec), 0.0)
    dub_start = max(min(ref_start / ratio, dub_duration_sec - max_sec / ratio), 0.0)
    ref_audio = load_audio_sf(ref_sample, ref_start, max_sec)
    dub_audio = load_audio_sf(dub_sample, dub_start, max_sec / ratio)
    _, score = offset_fgp(ref_audio, dub_audio, verbose=False, dub_stretch=ratio)
    return score


def _wide_probe_score(
    ref_sample: Path, dub_sample: Path, ref_duration_sec: float,
    dub_duration_sec: float, ratio: float, max_sec: float, position: float,
) -> float:
    """_probe_score with the dub searched WIDE_SEARCH_SEC to each side."""
    span_sec = min(ref_duration_sec, dub_duration_sec * ratio)
    ref_start = _clamp_start(position * span_sec, ref_duration_sec, max_sec)
    dub_len = (max_sec + 2 * WIDE_SEARCH_SEC) / ratio
    dub_start = _clamp_start((ref_start - WIDE_SEARCH_SEC) / ratio, dub_duration_sec, dub_len)
    _, score = offset_fgp(
        load_audio_sf(ref_sample, ref_start, max_sec),
        load_audio_sf(dub_sample, dub_start, dub_len),
        verbose=False, dub_stretch=ratio, min_overlap_fraction=WIDE_SEARCH_MIN_OVERLAP,
    )
    return score


def choose_ratio(scores: dict[str, float], threshold: float) -> str | None:
    """Picks the conversion to apply from the median probe score of each
    candidate ("1" being no conversion), or None to apply none.
    """
    unconverted = scores["1"]
    label, best = max(
        ((label, score) for label, score in scores.items() if label != "1"),
        key=lambda item: item[1],
    )
    if best >= threshold and best >= unconverted * MIN_SCORE_GAIN:
        return label
    return None


async def detect_speed_ratio(
    ref_sample: Path, dub_sample: Path, max_sec: float | None = None, should_stop=None,
) -> dict:
    """Returns {"ratio", "label", "scores"}: ratio is 1.0 and label None
    when no frame-rate conversion was found.
    """
    config = get_config()
    if max_sec is None:
        max_sec = config.segment_analysis_time_sec

    ref_duration_sec = ms_to_seconds(get_duration(ref_sample))
    dub_duration_sec = ms_to_seconds(get_duration(dub_sample))

    echo("Checking for a frame-rate conversion (23.976 / 24 / 25 fps)...")
    # Every probe of every candidate is independent: they all run in threads.
    candidates = {"1": 1.0, **CANDIDATE_RATIOS}
    probe_scores = {label: [] for label in candidates}

    async def probe(labels, positions) -> dict[str, float]:
        """The median score of each of labels, over every place so far."""
        jobs = [(label, position) for label in labels for position in positions]
        for (label, _), score in zip(jobs, await run_in_threads(
            lambda job: _probe_score(
                ref_sample, dub_sample, ref_duration_sec, dub_duration_sec,
                candidates[job[0]], max_sec, job[1],
            ),
            jobs, should_stop,
        )):
            probe_scores[label].append(score)
        return {label: statistics.median(probe_scores[label]) for label in labels}

    def confirmed(label: str) -> str | None:
        """label, or None when it no longer beats the unconverted dub."""
        return choose_ratio(
            {"1": scores["1"], label: scores[label]}, config.confidence_threshold
        )

    scores = await probe(candidates, PROBE_POSITIONS)
    label = choose_ratio(scores, config.confidence_threshold)
    if label is not None:
        scores.update(await probe(("1", label), MORE_POSITIONS))
        label = confirmed(label)
    if label is not None:
        # The probes read both files at the same place. When a recap or scenes
        # only one has move the rest by most of a window, the unconverted read
        # barely overlaps, and stretching the dub can bring the content closer
        # and win without there being a conversion. So the unconverted dub
        # gets a second chance wherever its content is, and the conversion too
        # when it no longer wins clearly.
        async def wide(name: str) -> float:
            return statistics.median(await run_in_threads(
                lambda position: _wide_probe_score(
                    ref_sample, dub_sample, ref_duration_sec, dub_duration_sec,
                    candidates[name], max_sec, position,
                ),
                WIDE_POSITIONS, should_stop, workers=WIDE_PROBE_WORKERS,
            ))

        scores["1"] = max(scores["1"], await wide("1"))
        if scores[label] < scores["1"] * MIN_SCORE_GAIN:
            scores[label] = max(scores[label], await wide(label))
        label = confirmed(label)
    if label is None:
        echo("    No frame-rate conversion found")
        return {"ratio": 1.0, "label": None, "scores": scores}

    echo(f"    Dub looks converted: {label} (score {scores[label]} vs {scores['1']})")
    return {"ratio": CANDIDATE_RATIOS[label], "label": label, "scores": scores}
