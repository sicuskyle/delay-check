import logging
import math
from pathlib import Path

from delay_check.config import get_config
from delay_check.commons import (
    print_Title, print_subt, load_spinner, echo, AnalysisCancelled
)
from delay_check.utils import (
    ms_to_timestamp, ms_to_seconds, sec_to_ms, get_duration, load_audio_sf,
    AudioProcessingError
)
from delay_check.fgp import find_offset_fgp
from delay_check.drift import linear_fit


config = get_config()


def window_count(
    duration_sec: float, max_sec: float, minimum: int, spacing_sec: float
) -> int:
    """How many windows to analyze: at least `minimum`, and enough that their
    starts are no more than spacing_sec apart. With a fixed count a two-hour
    film got one window every 17 minutes, and a change that comes and goes
    between two windows was never seen.
    """
    if spacing_sec <= 0:
        return minimum
    span = max(duration_sec - max_sec, 0)
    return max(minimum, math.ceil(span / spacing_sec) + 1)


def segments_times(max_duration_sec, max_sec, n_segments):
    span = max(max_duration_sec - max_sec, 0)
    if n_segments <= 1:
        yield 1, 0.0
        return
    for segment in range(1, n_segments + 1):
        yield segment, span * (segment - 1) / (n_segments - 1)


def _predict_delay_ms(anchors: list[tuple[float, float]], t: float) -> float:
    """Predicts the delay (ms) expected at time t (seconds) from previously
    confirmed (time_sec, delay_ms) anchors: zero-order hold with 0-1 anchors,
    linear extrapolation of the running trend with 2+.

    Used only as a sanity check against the naive (unshifted) correlation and,
    when that check fails, as the basis for a pre-shifted retry -- see
    segment_delays. Not applied unconditionally, so a window whose naive
    result already agrees with the trend is reported exactly as it would be
    without any tracking at all.
    """
    if not anchors:
        return 0.0
    if len(anchors) == 1:
        return anchors[0][1]
    xs = [a[0] for a in anchors]
    ys = [a[1] for a in anchors]
    slope, intercept, _ = linear_fit(xs, ys)
    return slope * t + intercept


def _shifted_starts(seg_st_time: float, predicted_delay_ms: float) -> tuple[float, float]:
    """Pre-compensates the dub's read start by the predicted delay, so
    find_offset_fgp only has to resolve the residual error in the prediction
    rather than the full accumulated delay. Sign convention matches the
    reported Delay: positive -> the dub's content comes earlier, so the dub
    is read that much before the reference.

    The reference stays at the planned time, so each window is measured
    where it was meant to be; only when the dub would have to start before
    its beginning is the reference moved forward instead.
    """
    dub_start = seg_st_time - predicted_delay_ms / 1000.0
    if dub_start >= 0:
        return seg_st_time, dub_start
    return seg_st_time - dub_start, 0.0


# A naive (unshifted) window whose delay differs from the tracked trend by
# more than this fraction of the window's own length is treated as having hit
# the correlation window's overlap-capacity limit (see min_overlap_fraction in
# fgp.py) rather than reflecting real per-window variance -- real edits/VFR
# jitter stays within tens to a few hundred ms, far below this. Only windows
# that cross it get retried with a pre-shifted read.
TRACKING_DEVIATION_FRACTION = 0.2

# The naive read of a window can only find a delay up to about 50 s (the
# overlap floor on a 60 s window). A recap or a whole opening present on only
# one side moves everything after it by more than that, and every window then
# looks unrelated. A window that does not correlate, or leaves the trend, is
# measured again inside this much dub audio on each side of where it should
# be (reference seconds).
WIDE_SEARCH_SEC = 240

# In that wide search only lags where nearly the whole reference window lies
# inside the dub read count; see find_offset_fgp.
WIDE_SEARCH_MIN_OVERLAP = 0.9

# The steepest a trend over the windows can be and still come from a
# difference in speed (ms of delay per ms): 25 against 23.976 fps is 0.043.
MAX_TREND_SLOPE = 0.05

# A delay that leaves less than this fraction of the window overlapping was
# measured on little sound: music that repeats seconds away can match there
# while the right place overlaps too little to be seen at all. Unless it is
# within PARTIAL_TREND_MS of the trend, the window is measured again with
# the whole of it overlapping. If nothing correlates then, what it measured
# is marked "Partial": no guide for the next windows, and no evidence unless
# another window measures the same (see confidence.mark_reliable).
PARTIAL_OVERLAP_FRACTION = 0.5
PARTIAL_TREND_MS = 1000


def _clamp_start(start: float, duration_sec: float, length_sec: float) -> float:
    """Keeps a read of length_sec inside the file. A tracked or speed-scaled
    read position can otherwise land past the end of the shorter file (it
    did, with 23.976 vs 25 fps material), and reading there fails outright.
    """
    return min(max(start, 0.0), max(duration_sec - length_sec, 0.0))


def _window_delay_ms(
    ref_start: float, dub_start: float, lag_ms: float, max_sec: float, speed_ratio: float
) -> int:
    """Delay (ms) at the middle of a window, from where each side was read
    and the residual lag the correlation found there.

    The correlation lag is on the reference's time scale (the dub is
    stretched by speed_ratio first), so a reference instant h seconds into
    the window matches the dub (h - lag) / speed_ratio seconds into its own
    read. With speed_ratio 1 this is just (ref_start - dub_start) + lag.
    """
    half = max_sec / 2
    lag_sec = lag_ms / 1000.0
    ref_time = ref_start + half
    dub_time = dub_start + (half - lag_sec) / speed_ratio
    return int(round((ref_time - dub_time) * 1000))


async def _correlate_window(
    ref_sample: Path, dub_sample: Path, ref_start: float, dub_start: float, max_sec,
    speed_ratio: float = 1.0, margin_sec: float = 0.0,
) -> tuple:
    """Correlates max_sec of reference with the dub read from dub_start: the
    same length (in reference time), plus 2*margin_sec when searching wide.
    """
    ref_audio = await load_spinner(
        load_audio_sf, ref_sample, ref_start, max_sec, message="Ref audio"
    )
    dub_audio = await load_spinner(
        load_audio_sf, dub_sample, dub_start, (max_sec + 2 * margin_sec) / speed_ratio,
        message="Dub audio",
    )
    return await find_offset_fgp(
        ref_audio, dub_audio, verbose=False, dub_stretch=speed_ratio,
        min_overlap_fraction=WIDE_SEARCH_MIN_OVERLAP if margin_sec else None,
    )


def _expected_delays_ms(
    anchors: list[tuple[float, float]], t: float, tolerance_ms: float,
) -> list[float]:
    """The delays to look around at time t (seconds), likeliest first; none
    when there is no anchor yet.

    The running trend, as long as it can be a difference in speed: no
    steeper than MAX_TREND_SLOPE, and passing within tolerance_ms of the
    last window. When one file lacks whole scenes the delay goes in steps
    instead, and a line over them points nowhere: then the last window's
    delay goes first, since that is where the next one starts from.
    """
    if not anchors:
        return []
    trend = _predict_delay_ms(anchors, t)
    last_time, last_delay = anchors[-1]
    if abs(trend - last_delay) <= tolerance_ms:
        return [trend]
    at_last = _predict_delay_ms(anchors, last_time)
    if (
        abs(at_last - last_delay) <= tolerance_ms
        and abs(trend - at_last) <= MAX_TREND_SLOPE * abs(t - last_time) * 1000
    ):
        return [trend]
    return [last_delay, trend]


async def segment_delays(
    ref_sample: Path, dub_sample: Path, max_sec=None, on_window=None, should_stop=None,
    speed_ratio: float = 1.0,
) -> list[dict]:
    """should_stop, when given, is polled before each window; returning True
    ends the analysis with AnalysisCancelled.

    speed_ratio is how much faster the dub plays than the reference (see
    speed.detect_speed_ratio). Each window then reads the dub where that
    speed puts the reference's content and stretches it back before
    correlating; every reported Delay is still the full delay at the
    middle of the window, in reference time.
    """
    if max_sec is None:
        max_sec = config.segment_analysis_time_sec

    confidence_threshold = config.confidence_threshold
    deviation_cap_ms = max_sec * 1000 * TRACKING_DEVIATION_FRACTION

    print_Title("Phase 1: Analyzing windows across the file", 55)

    try:
        echo('Identifying the audio with the shortest duration...')
        ref_duration_sec = ms_to_seconds(get_duration(ref_sample))
        dub_duration_sec = ms_to_seconds(get_duration(dub_sample))
        # The dub's length expressed in reference time.
        max_duration_sec = min(ref_duration_sec, dub_duration_sec * speed_ratio)
    except AudioProcessingError as e:
        logging.error(f"Error getting audio duration: {e}")
        echo(f"\n[ERROR] Failed to get audio duration: {e}")
        raise

    n_segments = window_count(
        max_duration_sec, max_sec, config.segments_to_analyze, config.window_spacing_sec
    )
    echo(f"Strategy:\nFingerprints + Cross-Correlation ({n_segments} windows)")
    analize_time = f"  > {ms_to_timestamp(sec_to_ms(max_sec))} ({str(max_sec)} Seconds)"
    echo(f"Time to be analyzed per window: \n {analize_time}\n")

    echo('Calculating all window times...')

    segment_results = []
    anchors: list[tuple[float, float]] = []
    pending = list(segments_times(max_duration_sec, max_sec, n_segments))
    spacing_sec = max((max_duration_sec - max_sec) / max(n_segments - 1, 1), max_sec)
    covered_sec = max_duration_sec

    try:
        while pending:
            segment, seg_st_time = pending.pop(0)
            if should_stop is not None and should_stop():
                raise AnalysisCancelled("Analysis cancelled")

            seg_start_ts = ms_to_timestamp(sec_to_ms(seg_st_time))
            print_subt(f" Analyzing Window #{segment} | Start Time: {seg_start_ts}", 50)

            async def measure(predicted_delay_ms: float) -> tuple[int, float, float, int]:
                ref_start, dub_start = _shifted_starts(seg_st_time, predicted_delay_ms)
                ref_start = _clamp_start(ref_start, ref_duration_sec, max_sec)
                dub_start = _clamp_start(dub_start, dub_duration_sec, max_sec / speed_ratio)
                lag_ms, score = await _correlate_window(
                    ref_sample, dub_sample, ref_start, dub_start, max_sec, speed_ratio
                )
                delay = _window_delay_ms(ref_start, dub_start, lag_ms, max_sec, speed_ratio)
                return delay, score, ref_start, lag_ms

            async def measure_wide(predicted_delay_ms: float) -> tuple[int, float, float]:
                # The reference stays put; the dub is read around where the
                # prediction puts it, WIDE_SEARCH_SEC to each side.
                ref_start = _clamp_start(seg_st_time, ref_duration_sec, max_sec)
                dub_len = (max_sec + 2 * WIDE_SEARCH_SEC) / speed_ratio
                expected_dub = ref_start - predicted_delay_ms / 1000.0
                dub_start = _clamp_start(
                    expected_dub - WIDE_SEARCH_SEC / speed_ratio, dub_duration_sec, dub_len
                )
                lag_ms, score = await _correlate_window(
                    ref_sample, dub_sample, ref_start, dub_start, max_sec, speed_ratio,
                    margin_sec=WIDE_SEARCH_SEC,
                )
                delay = _window_delay_ms(ref_start, dub_start, lag_ms, max_sec, speed_ratio)
                return delay, score, ref_start

            # The speed difference alone moves the delay by a known amount; the
            # tracking only has to follow what is left once that is removed.
            def speed_delay_ms(time_sec: float) -> float:
                return time_sec * (1 - 1 / speed_ratio) * 1000

            delay_ms, corr_score, ref_start, lag_ms = await measure(speed_delay_ms(seg_st_time))

            def is_partial(lag_ms: float) -> bool:
                return abs(lag_ms) > max_sec * 1000 * (1 - PARTIAL_OVERLAP_FRACTION)

            retried = False
            reason = None
            partial = is_partial(lag_ms)
            if anchors:
                middle = ref_start + max_sec / 2
                expected_ms = speed_delay_ms(middle) + _expected_delays_ms(
                    anchors, middle, deviation_cap_ms
                )[0]
                if abs(delay_ms - expected_ms) > deviation_cap_ms:
                    reason = f"diverges from tracked trend ({expected_ms:.0f} ms)"
                partial = partial and abs(delay_ms - expected_ms) > PARTIAL_TREND_MS
            if reason is None and corr_score < confidence_threshold:
                reason = "did not correlate"
            if reason is None and partial:
                reason = "was measured on little overlap"

            if reason is not None:
                retried = True
                settled = False
                # First where the other windows say it is: content that
                # repeats (the same music cue minutes later) can outscore the
                # right match in a wide search, never in this one.
                places_ms = _expected_delays_ms(anchors, seg_st_time, deviation_cap_ms)
                if places_ms:
                    echo(
                        f"    Naive delay ({delay_ms} ms) {reason}\n"
                        f"    -- retrying where the trend puts it"
                    )
                for place_ms in places_ms:
                    tracked = await measure(speed_delay_ms(seg_st_time) + place_ms)
                    expected_ms = speed_delay_ms(tracked[2] + max_sec / 2) + place_ms
                    settled = (
                        tracked[1] >= confidence_threshold
                        and abs(tracked[0] - expected_ms) <= deviation_cap_ms
                    )
                    if settled or tracked[1] > corr_score:
                        delay_ms, corr_score, ref_start = tracked[:3]
                        partial = not settled and is_partial(tracked[3])
                    if settled:
                        break
                if not settled and partial and corr_score >= confidence_threshold:
                    # Where it says it is: the whole window correlates there,
                    # or close to it, unless it was a coincidence.
                    echo(f"    -- {delay_ms} ms on little overlap: reading the whole window there")
                    whole = await measure(delay_ms)
                    if whole[1] >= confidence_threshold and not is_partial(whole[3]):
                        delay_ms, corr_score, ref_start = whole[:3]
                        settled, partial = True, False
                for place_ms in places_ms or [0.0]:
                    if settled:
                        break
                    echo(f"    -- searching {WIDE_SEARCH_SEC} s to each side")
                    wide = await measure_wide(speed_delay_ms(seg_st_time) + place_ms)
                    # Keep whichever read matched better: a real jump the
                    # naive read already caught scores the same either way.
                    # Over little overlap a high score means less, so there
                    # a wide read that correlates is enough.
                    if wide[1] > corr_score or (partial and wide[1] >= confidence_threshold):
                        delay_ms, corr_score, ref_start = wide
                        partial = False
                    settled = wide[1] >= confidence_threshold

            echo(f"    Delay: {delay_ms} ms | Correlation score: {corr_score}%")

            if corr_score >= confidence_threshold and not partial:
                # Anchors hold the delay left over after the speed difference,
                # at the window's middle, where it was measured.
                middle = ref_start + max_sec / 2
                anchors.append((middle, float(delay_ms) - speed_delay_ms(middle)))

            # Where the reference was actually read: the delay was measured
            # there, which can differ from the planned time near either end.
            segment_results.append({
                "Start": ms_to_timestamp(sec_to_ms(ref_start)),
                "End": ms_to_timestamp(sec_to_ms(ref_start + max_sec)),
                "StartSec": float(ref_start),
                "EndSec": float(ref_start + max_sec),
                "Delay": delay_ms,
                "Score": corr_score,
                "Retried": retried,
                "Partial": partial,
            })

            # The windows cover the shorter file's length. When the dub lacks
            # a recap or whole scenes, what both share ends later than that in
            # the reference: more windows, no further apart than the others,
            # reach it. Each one can move that end again.
            if not pending and anchors:
                shared_end = min(
                    ref_duration_sec, speed_ratio * (dub_duration_sec + anchors[-1][1] / 1000)
                )
                if shared_end - covered_sec > max_sec * PARTIAL_OVERLAP_FRACTION:
                    n_segments += 1
                    next_start = min(seg_st_time + spacing_sec, shared_end - max_sec)
                    covered_sec = next_start + max_sec
                    pending.append((n_segments, next_start))

            if on_window is not None:
                on_window(segment, n_segments, segment_results[-1])
    except AudioProcessingError as e:
        logging.error(f"Error during window analysis: {e}")
        echo(f"\n[ERROR] Failed to analyze windows: {e}")
        raise

    print_subt("### Window delay list ###", 58, center=True)
    echo(f"{'#':>2} |    Start   -   End        | {'Delay':>9} | {'Score':>6}\n" + "-" * 58)
    for idx, segment in enumerate(segment_results, start=1):
        echo(
            f"{idx:>2}: |{segment['Start']} - {segment['End']}| "
            f"{segment['Delay']:>7} ms | {segment['Score']:>6}%"
        )

    return segment_results
