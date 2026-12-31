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
import logging
import statistics
from pathlib import Path

from delay_check.commons import run_in_threads
from delay_check.config import get_config
from delay_check.fgp import offset_fgp
from delay_check.localization import PROBE_SEC, _Files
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

# When no conversion wins at the first three places but the files' lengths are
# this close (relative) to what one would give, it is looked for at all twelve.
# Three places can be mostly dialogue: a real dub with little shared sound
# scored 17 there and 27 over the twelve. 2 % leaves room for an intro or
# credits of almost a minute that only one file has, in a 45-minute episode.
LENGTH_MATCH = 0.02

# A conversion is only applied when its median probe score beats the
# unconverted one by this factor. Observed: 1.7x to 4x for a real conversion.
MIN_SCORE_GAIN = 1.5

# A conversion is real, whatever the unconverted dub scores, when this many of
# the twelve places clear the threshold and measure the same delay with it
# applied, give or take AGREE_SEC for the pauses and logos only one file has.
# With a conversion that is not there the delay goes on moving 4 % from one
# place to the next. Observed, over places moved a little each time: 7 to 12
# for a real one, on four dubs, and at most 4 of 12 in 70 tries on seven pairs
# without one.
AGREE_PLACES = 6
AGREE_SEC = 10.0

# In a short file 4 % is only a few seconds. No more than this fraction of how
# far a false conversion moves the delay over the whole file.
AGREE_FRACTION = 0.2

# Where the wide probes look: in the first half of the file, since every scene
# only one of them has moves the rest further away, out of their reach.
WIDE_POSITIONS = (0.13, 0.28, 0.43)

# A wide probe reads minutes of dub: fewer at a time, to keep memory down.
WIDE_PROBE_WORKERS = 2


# Two conversions 0.1 % apart (25/23.976 and 25/24) are told apart inside the
# stretches where the delay holds: with the wrong one it moves 1 ms per second
# there, with the right one it does not. So the delay is measured PAIR_SEC
# apart around each window. A pair with a jump between its two places, or on
# dialogue, says anything; the rest are within a few hundredths of 0 or 1, so
# one counts only this close to what either conversion predicts (ms/s).
PAIR_SEC = (60.0, 120.0, 200.0)
PAIR_TOLERANCE = 0.25

# How far from the delay of its window each place is searched.
PAIR_SEARCH_SEC = 1.5

# Pairs a conversion needs, and how many times those of the other one. On two
# real dubs with jumps, converted three ways and in both directions, the right
# one had 5 to 10 and the other 0 to 2.
MIN_PAIRS = 3
MIN_PAIRS_GAIN = 2


def _probe(
    ref_sample: Path, dub_sample: Path, ref_duration_sec: float,
    dub_duration_sec: float, ratio: float, max_sec: float, position: float,
) -> tuple[float, float]:
    """(delay in seconds, score) of one probe window at `position` (fraction
    of the file), with the dub stretched back by ratio."""
    span_sec = min(ref_duration_sec, dub_duration_sec * ratio)
    ref_start = max(min(position * span_sec, ref_duration_sec - max_sec), 0.0)
    dub_start = max(min(ref_start / ratio, dub_duration_sec - max_sec / ratio), 0.0)
    ref_audio = load_audio_sf(ref_sample, ref_start, max_sec)
    dub_audio = load_audio_sf(dub_sample, dub_start, max_sec / ratio)
    lag_ms, score = offset_fgp(ref_audio, dub_audio, verbose=False, dub_stretch=ratio)
    return ref_start - dub_start * ratio + ms_to_seconds(lag_ms), score


def _wide_probe_score(
    ref_sample: Path, dub_sample: Path, ref_duration_sec: float,
    dub_duration_sec: float, ratio: float, max_sec: float, position: float,
) -> float:
    """The score of _probe with the dub searched WIDE_SEARCH_SEC to each side."""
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


def delays_agree(
    probes: list[tuple[float, float]], ratio: float, span_sec: float, threshold: float,
) -> bool:
    """Whether enough of the (delay in seconds, score) of a conversion's
    probes are clear and on the same delay; see AGREE_PLACES."""
    clear = [delay for delay, score in probes if score >= threshold]
    within = min(AGREE_SEC, AGREE_FRACTION * abs(ratio - 1) * span_sec)
    return any(
        sum(first <= delay <= first + within for delay in clear) >= AGREE_PLACES
        for first in clear
    )


def _labels_by_length(ref_duration_sec: float, dub_duration_sec: float) -> list[str]:
    """The conversions that would explain how long each file is."""
    if dub_duration_sec <= 0:
        return []
    lengths = ref_duration_sec / dub_duration_sec
    return [
        label for label, ratio in CANDIDATE_RATIOS.items()
        if abs(lengths / ratio - 1) <= LENGTH_MATCH
    ]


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

    # Every probe of every candidate is independent: they all run in threads.
    candidates = {"1": 1.0, **CANDIDATE_RATIOS}
    probes = {label: [] for label in candidates}

    async def probe(labels, positions) -> dict[str, float]:
        """The median score of each of labels, over every place so far."""
        jobs = [(label, position) for label in labels for position in positions]
        for (label, _), found in zip(jobs, await run_in_threads(
            lambda job: _probe(
                ref_sample, dub_sample, ref_duration_sec, dub_duration_sec,
                candidates[job[0]], max_sec, job[1],
            ),
            jobs, should_stop,
        )):
            probes[label].append(found)
        return {
            label: statistics.median(score for _, score in probes[label]) for label in labels
        }

    def confirmed(label: str) -> str | None:
        """label, or None when it no longer beats the unconverted dub."""
        return choose_ratio(
            {"1": scores["1"], label: scores[label]}, config.confidence_threshold
        )

    scores = await probe(candidates, PROBE_POSITIONS)
    label = choose_ratio(scores, config.confidence_threshold)
    likely = [label]
    if label is None:
        likely = _labels_by_length(ref_duration_sec, dub_duration_sec)
        if likely and scores["1"] >= max(scores[name] for name in likely) * MIN_SCORE_GAIN:
            likely = []  # the unconverted dub already matches
    agree = False
    if likely:
        scores.update(await probe(("1", *likely), MORE_POSITIONS))
        label = max(likely, key=scores.get)
        agree = delays_agree(
            probes[label], candidates[label], ref_duration_sec, config.confidence_threshold
        )
        if not agree:
            label = confirmed(label)
    if label is not None and not agree:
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
        return {"ratio": 1.0, "label": None, "scores": scores}

    logging.info(f"Dub looks converted: {label} (score {scores[label]} vs {scores['1']})")
    return {"ratio": CANDIDATE_RATIOS[label], "label": label, "scores": scores}


def _delay_near(files: _Files, center: float, delay_sec: float) -> tuple[float, float] | None:
    """(delay in seconds, score) of PROBE_SEC around center, looked for near
    delay_sec. None when either file does not cover it."""
    start = center - PROBE_SEC / 2
    dub_start = start - delay_sec - PAIR_SEARCH_SEC
    dub_len = PROBE_SEC + 2 * PAIR_SEARCH_SEC
    if min(start, dub_start) < 0:
        return None
    if start + PROBE_SEC > files.ref_sec or dub_start + dub_len > files.dub_sec:
        return None
    lag_ms, score = offset_fgp(
        files.ref_audio(start, PROBE_SEC), files.dub_audio(dub_start, dub_len),
        verbose=False, min_overlap_fraction=0.9, dub_stretch=files.ratio,
    )
    return start - dub_start + ms_to_seconds(lag_ms), score


def choose_by_slopes(slopes: list[float], ratio: float, other: float) -> float | None:
    """ratio or other, from how the delay moves (ms per second) inside the
    stretches where it holds, measured with ratio applied. None when they do
    not tell."""
    # Whatever ratio leaves of the other speed is what the delay moves.
    expected = (1 - ratio / other) * 1000
    votes = sum(abs(slope) <= PAIR_TOLERANCE for slope in slopes)
    votes_other = sum(abs(slope - expected) <= PAIR_TOLERANCE for slope in slopes)
    for candidate, count, against in ((ratio, votes, votes_other), (other, votes_other, votes)):
        if count >= MIN_PAIRS and count >= MIN_PAIRS_GAIN * against:
            return candidate
    return None


async def settle_ratio(
    ref_sample: Path, dub_sample: Path, segments: list[dict], ratio: float, other: float,
    should_stop=None,
) -> float | None:
    """Which of two conversions 0.1 % apart the dub has (see PAIR_SEC), or
    None when it cannot be told."""
    threshold = get_config().confidence_threshold
    files = _Files(ref_sample, dub_sample, ratio)

    def slope(job: tuple[dict, float]) -> float | None:
        window, apart = job
        middle = (window["StartSec"] + window["EndSec"]) / 2
        # The window's delay is on the dub as it is: here, on the corrected one.
        delay = middle - (middle - window["Delay"] / 1000) * ratio
        found = []
        for center in (middle - apart / 2, middle + apart / 2):
            probe = _delay_near(files, center, delay)
            if probe is None or probe[1] < threshold:
                return None
            found.append(probe[0])
        return (found[1] - found[0]) * 1000 / apart

    jobs = [
        (window, apart) for window in segments if window["Score"] >= threshold
        for apart in PAIR_SEC
    ]
    slopes = await run_in_threads(slope, jobs, should_stop)
    return choose_by_slopes([s for s in slopes if s is not None], ratio, other)
