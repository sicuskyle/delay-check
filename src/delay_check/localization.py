"""Finds where each jump of a progressive delay happens, to the frame.

The analysis windows only bracket a jump between two windows minutes apart.
This narrows it down by alignment, not by looking for silence: a jump can
sit between two scenes that run straight into each other, with no pause
at all. Before the jump the reference matches the dub moved by the delay
before it (A); after it, by the delay after it (B). That switch is what is
searched for.

1. Bisection: a short probe in the middle of the bracket says whether that
   point still matches A or already matches B, until the bracket is a few
   probes wide. A probe that matches neither (dialogue only, silence) is
   moved a little to either side.
2. Frame by frame: over what is left, the reference is compared with the
   dub moved by A and with the dub moved by B, one MFCC frame (~12 ms) at a
   time. The jump is where the reference stops matching A better and starts
   matching B better. When the jump is positive the reference has a stretch
   the dub lacks (|jump| long) right after that point, which matches
   neither and is left out of the comparison.

Sign convention (same as the analysis): delay = reference time - dub time.
A positive jump means the dub lacks what the reference has from that point
for jump ms: insert that much into the dub there. A negative jump means the
dub has |jump| ms the reference does not: cut it from the dub there.

On top of a frame-rate conversion the dub plays `ratio` times faster, and
the jumps' delays are those of the dub once its tempo is corrected (see
api._conversion_drift). The dub is then read on that corrected time scale:
corrected time u is u / ratio in the file, and its features are stretched
by ratio, as the analysis windows do. Everything else works as without a
conversion.
"""
import librosa
import numpy as np
from scipy.ndimage import minimum_filter1d

from delay_check.commons import AnalysisCancelled, run_in_threads
from delay_check.config import get_config
from delay_check.drift import DEFAULT_STEP_TOLERANCE_MS
from delay_check.fgp import compute_fingerprint, find_offset_fgp, offset_fgp, stretch_frames
from delay_check.utils import (
    get_duration, load_audio_sf, ms_to_seconds, ms_to_timestamp, sec_to_ms,
)
from delay_check.windowing import _window_delay_ms


# Length (s) of a bisection probe.
PROBE_SEC = 20.0

# Bisection stops once the bracket is this many probes wide.
FINE_SPAN_PROBES = 2

# A probe matches a delay when it measures within this much of it (ms).
PROBE_TOLERANCE_MS = 100

# Where a probe that matches neither delay is tried again, as a fraction of
# PROBE_SEC to either side.
PROBE_RETRY_OFFSETS = (0.5, -0.5, 1.0, -1.0)

# Frame similarities are averaged over this long (s) before comparing.
SMOOTH_SEC = 0.2

# Scores within this many "noise units" of the best count as just as good;
# a noise unit is the spread of the frame-by-frame difference between the
# two alignments times the smoothing length (see switch_span).
SPAN_NOISE = 1.0

# A frame where neither alignment reaches this similarity (averaged over
# INFO_SMOOTH_SEC) tells nothing about where the switch is.
INFO_MIN = 0.25
INFO_SMOOTH_SEC = 1.0

# A frame quieter than this (dBFS) counts as silence: the pause between two
# scenes that one file has and the other lacks.
SILENT_DBFS = -55.0

# Silence on one side only counts against an alignment when the other side
# is at least this much louder (dB).
SILENCE_CONTRAST_DB = 15.0

# Where the dub lacks something it is either a pause, and silence goes there,
# or a scene, whose sound only the reference has. It is a scene when what is
# missing has at least this much sound (s, above SILENT_DBFS) wherever in its
# span the jump is. Observed: 0.1 s at most in the 31 pauses of six episodes,
# 0.6 s or more in the 30 scenes of two films, the shortest 0.6 s long.
PATCH_MIN_SOUND_SEC = 0.5

# Any point of the span fits as well, but one in the middle of a word cuts it,
# in the dub or at either end of what is taken from the reference. The point
# goes to where the three are quietest (see quiet_point), at most QUIET_MOVE_SEC
# away, when that is QUIET_MIN_GAIN_DB better; each second away counts as
# QUIET_DB_PER_SEC. Levels are over the quiet of the QUIET_AROUND_SEC to each
# side, in the band where they stand out most: an "s" only shows in the high one.
# In the dub it has to be a pause and not the gap between two words. Each second
# of sound only the reference has that is left out counts as QUIET_LOST_DB.
QUIET_MOVE_SEC = 1.0
QUIET_MIN_GAIN_DB = 12.0
QUIET_DB_PER_SEC = 10.0
QUIET_AROUND_SEC = 4.0
QUIET_EDGE_SEC = 0.06
QUIET_DUB_EDGE_SEC = 0.15
QUIET_LOST_DB = 20.0
QUIET_BANDS_HZ = ((150, 4000), (4000, 11000))
# A line only the reference has can be no louder than the dub as a whole, over
# a rumble or music: what tells is that LINE_BAND_HZ rises LINE_RISE_DB over the
# least of the LINE_FLOOR_SEC to each side, and that much more than in the dub.
# Each second of it left out counts as LINE_LOST_DB, but the point only moves
# for it to where it cuts no more. In three films it moves 2 of 74 patches.
LINE_BAND_HZ = (300, 4000)
LINE_RISE_DB = 8.0
LINE_FLOOR_SEC = 1.0
LINE_LOST_DB = 40.0

# The scene the dub lacks can be longer than the jump: where the theatrical cut
# had background, the extended one has its last line, and what is inserted cuts
# it. Sound next to a patch is only in the reference when it is BESIDE_CONTRAST_DB
# louder than the dub, once both are at the same level, runs across the edge
# (or starts within BESIDE_GAP_SEC of it) and has BESIDE_MIN_SOUND_SEC. It ends
# at the quietest place of the BESIDE_TAIL_SEC after it.
BESIDE_LOOK_SEC = 8.0
BESIDE_CONTRAST_DB = 8.0
BESIDE_GAP_SEC = 0.3
BESIDE_MIN_SOUND_SEC = 0.5
BESIDE_TAIL_SEC = 0.6
BESIDE_SMOOTH_FRAMES = 5
# The dub has something of its own, a line maybe, where it is this much (dB) over
# its quiet: that is never replaced, unless the reference is BESIDE_DROWNED_DB
# louder.
BESIDE_DUB_OWN_DB = 12.0
BESIDE_DROWNED_DB = 16.0

# Added to each side of a span (s), about one AC3 frame and a half: on a
# real episode, where an editor placed a cut by its levels fell up to 24 ms
# outside the span found by alignment.
SPAN_MARGIN_SEC = 0.05

# A span wider than this (s) is checked against the background both files
# share (see background_span): its waveform still tells one delay from the
# other where it is too quiet, or too even, for the MFCCs to. Windows of
# BACKGROUND_WINDOW_SEC, every BACKGROUND_STEP_SEC, match a delay when they
# correlate at least BACKGROUND_MIN within BACKGROUND_LAG_SEC of it, and
# BACKGROUND_LEAD more than at the other delay (a steady hum matches both).
# Observed on a film: 0.4 to 0.8 where the delay is right, 0.1 where not.
# Around an edit the mix fades from one scene to the other, so either can show
# on the wrong side of the jump: up to 1.1 s on two films. The span is left
# BACKGROUND_FADE_SEC past them.
BACKGROUND_SPAN_SEC = 2.0
BACKGROUND_WINDOW_SEC = 0.5
BACKGROUND_STEP_SEC = 0.25
BACKGROUND_LAG_SEC = 0.02
BACKGROUND_MIN = 0.4
BACKGROUND_LEAD = 0.2
BACKGROUND_FADE_SEC = 1.5
BACKGROUND_DECIMATE = 5

# A jump is split in two (see split_step) when at least SPLIT_MIN_PROBES
# probes measure the same delay between its two, within SPLIT_AGREE_MS of
# each other. On a real episode, the stretch between two such jumps
# measured within 5 ms everywhere it had shared sound, while dialogue
# alone spread probes by hundreds of ms.
SPLIT_MIN_PROBES = 2
SPLIT_AGREE_MS = 25

# Two jumps closer together than that many probes still come out as one, and
# what is between them plays at the delay of one side. Between two cuts of a
# film (some jump of SCENE_JUMP_MS or more), PROBE_SEC on each side of a
# located jump is checked at its own delay, and only where it does not match
# is it looked for between the two (see _between_beside), every
# BESIDE_STEP_SEC (s) for BESIDE_PROBES probes. It has to be further than
# SWEEP_OFF_MS from both: dialogue alone puts a probe up to ~320 ms off.
BESIDE_STEP_SEC = 5.0
BESIDE_PROBES = 4
BESIDE_DEPTH = 3    # a jump is split in two at most this many times over

# The opposite: two jumps that are one, because the window they meet at
# measured off (see _without_off_window). Dialogue put a window up to about
# 320 ms off on a real pair, so one of the two is at most this big (ms).
# The window and what is around it are probed at these places from its
# middle (s), and OFF_WINDOW_MIN_PROBES of them have to tell it was off.
OFF_WINDOW_MAX_MS = 350
OFF_WINDOW_PROBES_SEC = tuple(range(-60, 61, 10))
OFF_WINDOW_MIN_PROBES = 2
# Probes in a row, with none at another delay in between, that say a stretch
# between two equal delays is real: dialogue does not hold a delay that long.
OFF_WINDOW_HELD_PROBES = 3

# A window that scores less than this and makes a jump of at most this many ms
# is checked with the same probes before the jump is believed (see
# recheck_windows). On a real dub with little shared sound, dialogue put
# windows that scored 21 to 26 up to 420 ms off, and the probes beside them
# scored up to 89 at the right delay.
DOUBTFUL_SCORE = 30
DOUBTFUL_JUMP_MS = 500
# How many places to measure the window again at, best first.
RECHECK_PLACES = 3

# A jump of at most DOUBTFUL_JUMP_MS is placed for sure when the delay before
# it shows close by on one side and the one after it on the other (see
# unsure_stretch). Real pauses and cuts in real dubs left at most 60 s between
# the two; the jumps put 20 s or more off over dialogue, 210 s or more.
UNSURE_MIN_SEC = 120
UNSURE_STEP_SEC = 10.0
UNSURE_BATCH = 4    # probes at a time, going away from the jump

# Sweep for content that differs (see sweep_content): how far (s) to
# either side of the delay each probe searches, how far (ms) from the delay
# its peak has to land to count as other content, and how many such probes
# in a row make a stretch worth pointing out.
SWEEP_SEARCH_SEC = 5.0
SWEEP_OFF_MS = 500
SWEEP_MIN_PROBES = 2

# A jump of this much (ms) is a scene, not a longer pause: the files may be
# different cuts, where changes closer together than the windows can be
# missed, so what the jumps leave in step is probed (see sweep_between_jumps).
SCENE_JUMP_MS = 10_000

# A stretch where the dub leaves the delay and comes back between two
# windows (see _shifted_stretches): how far (ms) from the delay its probes
# peak at least, and how closely they agree. SHIFT_SURE_PROBES in a row that
# agree only need the frames to be SHIFT_RUN_MIN_GAIN more alike there than
# at the delay: 83 simulated shifts on six real pairs gained 0.076 or more,
# the one run that dialogue put off on a real pair in sync lost 0.01. Up to
# SHIFT_GAP_PROBES that measured something else do not split a stretch.
SHIFT_MIN_MS = 50
SHIFT_AGREE_MS = 25
SHIFT_SURE_PROBES = 3
SHIFT_RUN_MIN_GAIN = 0.04
SHIFT_GAP_PROBES = 2

# Fewer than that need a closer look (see _shift_confirmed): how much more
# alike the frames are there than at the delay, and how many of the probes
# moved by SHIFT_NEAR_SEC (s) peak within SHIFT_NEAR_AGREE_MS of it. None of
# 110 probes that dialogue put off on six real pairs passed both; one alone
# let through up to two.
SHIFT_MIN_GAIN = 0.14
SHIFT_NEAR_SEC = (-10.0, -5.0, 5.0, 10.0)
SHIFT_NEAR_AGREE_MS = 10
SHIFT_NEAR_MIN = 3

# A stretch that plays late by less than this (ms) is still pointed out, but
# marked as hard to notice: late sound is noticed from about 125 ms, early
# sound from about 45 (ITU-R BT.1359), so an early one is never marked.
SHIFT_NOTICED_LATE_MS = 100


def hard_to_notice(off_ms: int) -> bool:
    """Whether a shifted stretch (positive: early) likely goes unnoticed."""
    return -SHIFT_NOTICED_LATE_MS < off_ms < 0


# Sound only the reference has at an edge (see uncovered_sound) is pointed
# out from this much of it (s); less is a click or the tail of a fade.
UNCOVERED_MIN_SOUND_SEC = 0.5

# How far (s) from each end of the reference its first and last sound are
# looked for (see leftover_sound): an opening silence longer than this is
# not a pause before the programme. Over the reference's silence, dub sound
# from LEFTOVER_DBFS on is audible, and LEFTOVER_MIN_SOUND_SEC of it is
# worth muting: on a real episode, the tail of an intro only the dub had
# faded from -49 to -110 dBFS, with only 0.3 s above SILENT_DBFS.
LEFTOVER_SEARCH_SEC = 300.0
LEFTOVER_DBFS = -70.0
LEFTOVER_MIN_SOUND_SEC = 0.25
# A pause in the dub (see leftover_sound) is at least this many quiet
# frames in a row (~35 ms); fewer are a dip in the sound.
LEFTOVER_PAUSE_FRAMES = 3
# The stretch stops this far (s) short of the far edge of that pause. The
# levels are averaged over ~46 ms and blur where a faint onset starts: on a
# real episode the edge landed 18 ms into the dub's content, and the mute
# is then rounded to whole frames (up to 16 ms in AC3).
LEFTOVER_PAUSE_MARGIN_SEC = 0.04
# At the end, dub sound that dies out within this long (s) of the
# reference's last sound is the tail of the ending both share, fading a
# little later, and is left alone. On two real episodes it took up to 0.3 s,
# and muting from the reference's last sound cut the fade at -48 dBFS.
LEFTOVER_FADE_SEC = 1.0

# Sound the reference has while the dub plays silence (see
# silent_dub_sound). This close (s) to each end, where a dub can lack sound
# that is not part of the programme: from this much of it (s), and with
# shorter gaps (s) than this in it counted as part of the same stretch.
SILENT_DUB_EDGE_SEC = 60.0
SILENT_DUB_MIN_SOUND_SEC = 1.0
SILENT_DUB_GAP_SEC = 0.5
# Anywhere else, from this much sound (s) under one silence of the dub. On 20
# real pairs, both ways round, no silence has more than 3.2 s under it (a
# moment one mix leaves empty). Of the silences put at random in their dubs,
# this sees 93% of those of 10 s and 99% of those of 30 s: the ones it does
# not are where the reference hardly sounds either.
SILENT_DUB_MIDDLE_SEC = 4.0
# How much of the dub (s) is read at a time to look for them.
SILENCE_BLOCK_SEC = 60.0
# From this much of it (s) at one end, or at once in the middle, the dub lacks
# something to take from the reference, such as a recap already filled with
# silence. The closing logos of four real episodes, which matter to nobody,
# take 4.5 to 5 s.
SILENT_DUB_BY_HAND_SEC = 8.0


def _read(path, start_sec: float, duration_sec: float, file_sec: float, sr: int) -> np.ndarray:
    """duration_sec of audio from start_sec, padded with silence where it
    falls before the start or after the end of the file.
    """
    n = int(round(duration_sec * sr))
    out = np.zeros(n, dtype=np.float32)
    begin = max(start_sec, 0.0)
    end = min(start_sec + duration_sec, file_sec)
    if end <= begin:
        return out
    audio = load_audio_sf(path, begin, end - begin)
    offset = int(round((begin - start_sec) * sr))
    out[offset:offset + len(audio)] = audio[: n - offset]
    return out


class _Files:
    """The two samples. The dub is addressed on its corrected time scale
    (see the module docstring): dub_sec is its length there, and
    dub_audio(start, duration) is what plays between those corrected times,
    still at the file's own speed (ratio times shorter).
    """

    def __init__(self, ref_sample, dub_sample, ratio: float = 1.0):
        config = get_config()
        self.ref, self.dub = ref_sample, dub_sample
        self.ratio = ratio
        self.sr = config.sample_rate
        self.hop = config.mfcc_settings["hop_length"]
        self.ref_sec = ms_to_seconds(get_duration(ref_sample))
        self.file_dub_sec = ms_to_seconds(get_duration(dub_sample))
        self.dub_sec = self.file_dub_sec * ratio

    def ref_audio(self, start, duration):
        return _read(self.ref, start, duration, self.ref_sec, self.sr)

    def dub_audio(self, start, duration):
        return _read(
            self.dub, start / self.ratio, duration / self.ratio, self.file_dub_sec, self.sr
        )

    def to_file_dub(self, corrected_sec: float) -> float:
        """A corrected dub time, in the dub file as it is."""
        return corrected_sec / self.ratio


async def _probe(files: _Files, center: float, delay_a: float, delay_b: float):
    """Which of the two delays the reference matches around `center`
    (seconds): "A", "B" or None. The dub is read wide enough to cover both.
    """
    ref_start = center - PROBE_SEC / 2
    low, high = sorted((delay_a, delay_b))
    margin = 1.0
    dub_start = ref_start - high / 1000 - margin
    dub_len = PROBE_SEC + (high - low) / 1000 + 2 * margin
    lag_ms, score = await find_offset_fgp(
        files.ref_audio(ref_start, PROBE_SEC), files.dub_audio(dub_start, dub_len),
        verbose=False, min_overlap_fraction=0.9, dub_stretch=files.ratio,
    )
    # The lag is on the reference's time scale, like the corrected dub's, so
    # the delay follows as if there were no conversion.
    measured = _window_delay_ms(ref_start, dub_start, lag_ms, PROBE_SEC, 1.0)
    if score < get_config().confidence_threshold:
        return None
    if abs(measured - delay_a) <= PROBE_TOLERANCE_MS:
        return "A"
    if abs(measured - delay_b) <= PROBE_TOLERANCE_MS:
        return "B"
    return None


async def _classify(files, center, delay_a, delay_b, low, high):
    """_probe at center, or near it when center matches neither. Returns
    (side, where) or (None, center).
    """
    for offset in (0.0, *PROBE_RETRY_OFFSETS):
        where = center + offset * PROBE_SEC
        if not low < where < high:
            continue
        side = await _probe(files, where, delay_a, delay_b)
        if side is not None:
            return side, where
    return None, center


async def edge_matches(files: _Files, edge: str, delay_ms: float) -> tuple[bool, tuple]:
    """Whether the outermost PROBE_SEC both files have content in, at the
    start or the end ("start"/"end"), matches delay_ms. Returns (matches,
    (start_sec, end_sec)) with the probe's place in the reference.

    The analysis windows can miss an intro or ending that differs when it
    covers only part of the window at the edge: the rest still matches.
    Silence on both sides counts as a match: there is nothing to tell.
    """
    first, last = _common_span(files, delay_ms)
    start = first if edge == "start" else last - PROBE_SEC
    span = (start, start + PROBE_SEC)
    if last - first < PROBE_SEC:
        return True, span
    if _both_silent(files, start, delay_ms):
        return True, span
    side = await _probe(files, start + PROBE_SEC / 2, delay_ms, delay_ms)
    return side is not None, span


def uncovered_sound(
    files: _Files, start_delay_ms: float, end_delay_ms: float,
) -> list[dict]:
    """Where the reference has sound the dub has nothing for once the delay
    is applied: before the dub's first moment (a positive start delay, where
    silence is added) and after its last (the dub ends earlier). A logo or
    an intro only the reference has is then silent under the dubbed audio.

    Returns [{"edge": "start"|"end", "start_sec", "end_sec"}] in the
    reference, from the first to the last frame with sound, for each edge
    with at least UNCOVERED_MIN_SOUND_SEC of it. What the dub has and the
    reference lacks is cut and not reported: the video does not show it.
    """
    regions = (
        ("start", 0.0, start_delay_ms / 1000),
        ("end", files.dub_sec + end_delay_ms / 1000, files.ref_sec),
    )
    found = []
    frame_sec = files.hop / files.sr
    for edge, first, last in regions:
        first, last = max(first, 0.0), min(last, files.ref_sec)
        if last - first < UNCOVERED_MIN_SOUND_SEC:
            continue
        loud = np.flatnonzero(
            _levels(files.ref_audio(first, last - first), files.hop) >= SILENT_DBFS
        )
        if len(loud) * frame_sec < UNCOVERED_MIN_SOUND_SEC:
            continue
        found.append({
            "edge": edge,
            "start_sec": first + loud[0] * frame_sec,
            "end_sec": min(first + (loud[-1] + 1) * frame_sec, last),
        })
    return found


def needs_patch(files: _Files, step: dict) -> bool:
    """Whether a located jump is a scene the dub lacks: the reference has
    sound in what is missing, so silence would leave it mute and it has to
    be taken from the reference. Not when it is only a pause, nor when it is
    the dub that has more (that is cut).

    Any point of the span fits equally well, so what is missing is taken
    from the one that leaves the least sound in it: around a pause, the
    others would take in the end of one scene or the start of the next.
    """
    length = step["jump_ms"] / 1000
    if length < PATCH_MIN_SOUND_SEC:
        return False
    first = min(step["span_ref_sec"][0], step["ref_sec"])
    last = max(step["span_ref_sec"][1], step["ref_sec"])
    frame_sec = files.hop / files.sr
    loud = _levels(files.ref_audio(first, last - first + length), files.hop) >= SILENT_DBFS
    frames = min(int(round(length / frame_sec)), len(loud))
    before = np.r_[0, np.cumsum(loud)]
    least = (before[frames:] - before[:len(before) - frames]).min()
    return bool(least * frame_sec >= PATCH_MIN_SOUND_SEC)


def _loud_frames(audio: np.ndarray, hop: int, floor_dbfs: float = SILENT_DBFS) -> np.ndarray:
    """Indices of the frames of audio at floor_dbfs or louder."""
    return np.flatnonzero(_levels(audio, hop) >= floor_dbfs)


def _band_levels(audio: np.ndarray, sr: int, hop: int, bands=QUIET_BANDS_HZ) -> np.ndarray:
    """Level (dB) of each frame in each of the bands (Hz), as (bands, frames)."""
    power = np.abs(librosa.stft(audio, n_fft=2 * hop, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2 * hop)
    return np.stack([
        10 * np.log10(power[(freqs >= low) & (freqs < high)].mean(axis=0) + 1e-9)
        for low, high in bands
    ])


def _over_quiet(audio: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """How far (dB) each frame is over the quiet of this audio, in the band
    where it stands out most."""
    levels = _band_levels(audio, sr, hop)
    return np.maximum((levels - np.percentile(levels, 20, axis=1, keepdims=True)).max(axis=0), 0.0)


def _only_in_ref(
    ref: np.ndarray, dub: np.ndarray, sr: int, hop: int, louder_db: float | None = None,
) -> np.ndarray:
    """Whether each frame has sound that the reference has and the dub, with
    nothing but background there, lacks (see BESIDE_CONTRAST_DB). louder_db
    is how much louder the reference is as a whole; here, when not given."""
    kernel = np.ones(BESIDE_SMOOTH_FRAMES) / BESIDE_SMOOTH_FRAMES
    ref_db, dub_db = (np.convolve(_levels(audio, hop), kernel, "same") for audio in (ref, dub))
    louder = ref_db - dub_db
    louder -= max(float(np.median(louder)), 0.0) if louder_db is None else louder_db
    own = np.convolve(_over_quiet(dub, sr, hop), kernel, "same") >= BESIDE_DUB_OWN_DB
    own &= louder < BESIDE_DROWNED_DB
    return (ref_db >= SILENT_DBFS) & (louder >= BESIDE_CONTRAST_DB) & ~own


def _line_in_ref(ref: np.ndarray, dub: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """Whether each frame has a line that the reference has and the dub does
    not, however loud what is under it (see LINE_RISE_DB)."""
    kernel = np.ones(BESIDE_SMOOTH_FRAMES) / BESIDE_SMOOTH_FRAMES
    around = 2 * int(round(LINE_FLOOR_SEC * sr / hop)) + 1

    def rise(audio):
        level = np.convolve(_band_levels(audio, sr, hop, (LINE_BAND_HZ,))[0], kernel, "same")
        return level - minimum_filter1d(level, around, mode="nearest")

    ref_rise = rise(ref)
    alone = (ref_rise >= LINE_RISE_DB) & (ref_rise - rise(dub) >= LINE_RISE_DB)
    return alone & (_levels(ref, hop) >= SILENT_DBFS)


def quiet_point(files: _Files, step: dict) -> float:
    """Where in its span (reference seconds) to put a located jump that
    inserts something, so that no edge cuts a word: the dub is cut there,
    and what is taken from the reference starts there and ends a jump later.
    For a pause only the dub counts. Of the places that cut no more, then the
    one that leaves out less of a line only the reference has. The same point
    when no other is clearly better, and on top of a frame-rate conversion."""
    point, gap_sec = step["ref_sec"], step["jump_ms"] / 1000
    first = max(step["span_ref_sec"][0], point - QUIET_MOVE_SEC)
    last = min(step["span_ref_sec"][1], point + QUIET_MOVE_SEC)
    if gap_sec <= 0 or files.ratio != 1.0 or first >= last:
        return point
    frame_sec = files.hop / files.sr
    start, length = point - QUIET_AROUND_SEC, 2 * QUIET_AROUND_SEC

    def edge(audio, sec):
        around = 2 * int(round(sec / frame_sec)) + 1
        over = np.pad(_over_quiet(audio, files.sr, files.hop), around // 2, mode="edge")
        return np.lib.stride_tricks.sliding_window_view(over, around).max(axis=1)

    # The untouched dub runs on across the point: the same audio is what is
    # before the patch at one delay and what is after it at the other.
    dub = files.dub_audio(start - step["before_delay_ms"] / 1000, length)
    cost = edge(dub, QUIET_DUB_EDGE_SEC)
    times = start + np.arange(len(cost)) * frame_sec
    allowed = (times >= first) & (times <= last)
    if not allowed.any():
        return point

    def nearest(sec):
        return int(np.argmin(np.abs(times - sec)))

    def best_from(origin, cost, places):
        """The best of these places, or origin when none is clearly better."""
        total = np.where(places, cost + QUIET_DB_PER_SEC * np.abs(times - origin), np.inf)
        best = int(np.argmin(total))
        better = total[best] <= cost[nearest(origin)] - QUIET_MIN_GAIN_DB
        return float(times[best]) if better else origin

    def left_out(before, after):
        """Seconds left out with the point at each place: of what the first
        has before it, and the second from it on."""
        close = np.abs(times - point) <= 2.0
        before, after = before & close, after & close
        return frame_sec * (
            np.cumsum(before) - before + np.sum(after) - np.cumsum(after) + after
        )

    if not step.get("patch"):
        return best_from(point, cost, allowed)
    begin, end = files.ref_audio(start, length), files.ref_audio(start + gap_sec, length)
    cost = cost + edge(begin, QUIET_EDGE_SEC) + edge(end, QUIET_EDGE_SEC)
    louder = [_only_in_ref(ref, dub, files.sr, files.hop) for ref in (begin, end)]
    point_in_pause = best_from(point, cost + QUIET_LOST_DB * left_out(*louder), allowed)

    alone = (
        loud | _line_in_ref(ref, dub, files.sr, files.hop)
        for loud, ref in zip(louder, (begin, end))
    )
    return best_from(
        point_in_pause, cost + LINE_LOST_DB * left_out(*alone),
        allowed & (cost <= cost[nearest(point_in_pause)]),
    )


def sound_beside(files: _Files, steps: list[dict], index: int) -> list[tuple[float, float]]:
    """[(start_sec, end_sec)] of the reference, right before or after the
    stretch a patch takes, where it goes on with sound the dub lacks (a line
    the patch cuts). The dub has only background there, so that part is to
    be replaced, not inserted. Up to the jumps on either side."""
    step = steps[index]
    begin, end = step["ref_sec"], step["ref_sec"] + max(step["jump_ms"], 0) / 1000
    first, last = max(begin - BESIDE_LOOK_SEC, 0.0), min(end + BESIDE_LOOK_SEC, files.ref_sec)
    if index > 0 and "ref_sec" in steps[index - 1]:
        previous = steps[index - 1]
        first = max(first, previous["ref_sec"] + max(previous["jump_ms"], 0) / 1000)
    if index + 1 < len(steps) and "ref_sec" in steps[index + 1]:
        last = min(last, steps[index + 1]["ref_sec"])

    frame_sec = files.hop / files.sr
    if files.ratio != 1.0:
        return []

    def read(start, stop, delay_ms):
        if stop - start < BESIDE_MIN_SOUND_SEC:
            return None
        length = stop - start
        return files.ref_audio(start, length), files.dub_audio(start - delay_ms / 1000, length)

    sides = (
        read(first, begin, step["before_delay_ms"]), read(end, last, step["after_delay_ms"]),
    )
    # From both sides: a line can fill what there is on one of them.
    differences = [
        _levels(ref, files.hop) - _levels(dub, files.hop) for ref, dub in filter(None, sides)
    ]
    if not differences:
        return []
    louder_db = max(float(np.median(np.concatenate(differences))), 0.0)

    def away(side, backwards):
        """How far (s) that sound goes on from the edge of the patch."""
        if side is None:
            return 0.0
        alone = _only_in_ref(*side, files.sr, files.hop, louder_db)
        ref_db = _levels(side[0], files.hop)
        if backwards:
            alone, ref_db = alone[::-1], ref_db[::-1]
        frames = np.flatnonzero(alone)
        if len(frames) == 0 or frames[0] * frame_sec > BESIDE_GAP_SEC:
            return 0.0
        breaks = np.flatnonzero(np.diff(frames) * frame_sec > BESIDE_GAP_SEC)
        run = frames[:breaks[0] + 1] if len(breaks) else frames
        if len(run) * frame_sec < BESIDE_MIN_SOUND_SEC:
            return 0.0
        reach = int(run[-1]) + 1
        tail = ref_db[reach:reach + int(BESIDE_TAIL_SEC / frame_sec)]
        return (reach + (int(np.argmin(tail)) if len(tail) else 0)) * frame_sec

    found = []
    length = away(sides[0], backwards=True)
    if length:
        found.append((max(begin - length, first), begin))
    length = away(sides[1], backwards=False)
    if length:
        found.append((end, min(end + length, last)))
    return found


def _last_run(flags: np.ndarray, begin: int, end: int) -> tuple[int, int] | None:
    """(first, last + 1) of the last run of at least LEFTOVER_PAUSE_FRAMES
    True in flags[begin:end], in flags' indices, or None. Shorter runs are
    a dip in the sound, not a pause."""
    padded = np.r_[False, flags[begin:end], False].astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    runs = [(int(a) + begin, int(b) + begin) for a, b in zip(edges[::2], edges[1::2])]
    runs = [run for run in runs if run[1] - run[0] >= LEFTOVER_PAUSE_FRAMES]
    return runs[-1] if runs else None


def leftover_sound(
    files: _Files, start_delay_ms: float, end_delay_ms: float,
) -> list[dict]:
    """Where, once the delay is applied, the dub still has sound while the
    reference is silent: before the reference's first sound or after its
    last. With a negative delay the correction cuts what the dub has before
    the reference starts, but what is left of the dub's own intro (the
    tail of a logo, ambience) still plays over the reference's opening
    silence. Muting it leaves the start clean without moving anything.

    Returns [{"edge", "start_sec", "end_sec", "dub_start_sec",
    "dub_end_sec"}]: the stretch in the reference (where it plays once
    corrected) and in the dub file as it is, for each edge where the dub
    has at least LEFTOVER_MIN_SOUND_SEC of sound (see LEFTOVER_DBFS) that is
    SILENCE_CONTRAST_DB louder than the reference there. Without that, a dub
    mixed a few dB louder crossed the floor earlier in a fade both share,
    and muting it left a hole in the fade. The stretch
    runs from the dub's first sound to the reference's first sound (at the
    end, from the reference's last sound on), so muting it
    clears everything before the content both share, faint tail included;
    but when the dub falls quiet before that, it stops in the middle of
    that pause.
    At the end, a dub that just fades out a little later than the reference
    (see LEFTOVER_FADE_SEC) has nothing left over: only sound after that
    fade counts. The stretch then runs to the end of what is kept of the
    dub, so that no faint remainder plays after it.
    Only LEFTOVER_SEARCH_SEC from each end of the reference are searched
    for its first and last sound.
    """
    frame_sec = files.hop / files.sr
    span = min(LEFTOVER_SEARCH_SEC, files.ref_sec)
    # The same floor on both sides: with a higher one for the reference, a
    # fade-in shared by both files looked like the dub sounding first.
    head = _loud_frames(files.ref_audio(0.0, span), files.hop, LEFTOVER_DBFS)
    tail = _loud_frames(files.ref_audio(files.ref_sec - span, span), files.hop, LEFTOVER_DBFS)
    if len(head) == 0:
        return []
    regions = (
        ("start", start_delay_ms, max(start_delay_ms / 1000, 0.0), head[0] * frame_sec),
        ("end", end_delay_ms, files.ref_sec - span + (tail[-1] + 1) * frame_sec,
         min(files.ref_sec, files.dub_sec + end_delay_ms / 1000)),
    )
    found = []
    for edge, delay_ms, first, last in regions:
        if last - first < LEFTOVER_MIN_SOUND_SEC:
            continue
        levels = _levels(files.dub_audio(first - delay_ms / 1000, last - first), files.hop)
        ref_levels = _levels(files.ref_audio(first, last - first), files.hop)
        count = min(len(levels), len(ref_levels))
        levels, ref_levels = levels[:count], ref_levels[:count]
        quiet = levels < LEFTOVER_DBFS
        loud = np.flatnonzero(~quiet & (levels - ref_levels >= SILENCE_CONTRAST_DB))
        if edge == "end":
            # Reversed, the last run is the first pause after the content.
            fade = _last_run(quiet[::-1], 0, len(quiet))
            if fade and (len(quiet) - fade[1]) * frame_sec <= LEFTOVER_FADE_SEC:
                loud = loud[loud >= len(quiet) - fade[0]]
        if len(loud) * frame_sec < LEFTOVER_MIN_SOUND_SEC:
            continue
        # Where the dub falls quiet between its own sound and the content
        # both share, the stretch stops inside that pause, so as not to clip
        # the dub's content when it starts a little before the reference's:
        # LEFTOVER_PAUSE_MARGIN_SEC short of its far edge, or in its middle
        # when it is shorter than that.
        margin = LEFTOVER_PAUSE_MARGIN_SEC / frame_sec
        if edge == "start":
            pause = _last_run(quiet, loud[0] + 1, len(quiet))
            start = first + loud[0] * frame_sec
            if pause:
                end = first + max((pause[0] + pause[1]) / 2, pause[1] - margin) * frame_sec
            else:
                end = last
        else:
            pause = _last_run(quiet[::-1], len(quiet) - loud[-1], len(quiet))
            if pause:
                # Reversed: the far edge (toward the shared content) is pause[1].
                kept = max((pause[0] + pause[1]) / 2, pause[1] - margin)
                start = first + (len(quiet) - kept) * frame_sec
            else:
                start = first
            end = last
        start, end = max(start, first), min(end, last)
        found.append({
            "edge": edge, "start_sec": start, "end_sec": end,
            "dub_start_sec": files.to_file_dub(start - delay_ms / 1000),
            "dub_end_sec": files.to_file_dub(end - delay_ms / 1000),
        })
    return found


def _silent_dub_edges(
    files: _Files, head: tuple[float, float, float], tail: tuple[float, float, float],
) -> list[dict]:
    """silent_dub_sound for the zones next to the ends, as (first_sec,
    last_sec, delay_ms) in the reference."""
    frame_sec = files.hop / files.sr
    found = []
    for edge, (first, last, delay_ms) in (("start", head), ("end", tail)):
        if last - first < SILENT_DUB_MIN_SOUND_SEC:
            continue
        ref_db = _levels(files.ref_audio(first, last - first), files.hop)
        dub_db = _levels(
            files.dub_audio(first - delay_ms / 1000, last - first), files.hop, files.ratio
        )
        count = min(len(ref_db), len(dub_db))
        alone = np.flatnonzero(
            (ref_db[:count] >= SILENT_DBFS) & (dub_db[:count] < LEFTOVER_DBFS)
        )
        if len(alone) == 0:
            continue
        breaks = np.flatnonzero(np.diff(alone) * frame_sec > SILENT_DUB_GAP_SEC) + 1
        for run in np.split(alone, breaks):
            if len(run) * frame_sec >= SILENT_DUB_MIN_SOUND_SEC:
                found.append({
                    "edge": edge,
                    "start_sec": first + run[0] * frame_sec,
                    "end_sec": min(first + (run[-1] + 1) * frame_sec, last),
                })
    return found


async def _dub_silences(files: _Files, minimum_sec: float, should_stop=None):
    """[(start_sec, end_sec)] of every stretch of the whole dub under
    LEFTOVER_DBFS for at least minimum_sec, on its corrected time scale.

    Reads the file in blocks, in threads; the level is that of each four
    hops, back to back, the length _levels averages over."""
    size = 4 * files.hop
    block_sec = int(SILENCE_BLOCK_SEC * files.sr / size) * size / files.sr
    starts = np.arange(0.0, files.file_dub_sec, block_sec)

    def silent_frames(start: float) -> np.ndarray:
        # Only what the file has: the padding past its end is not the dub's.
        duration = min(block_sec, files.file_dub_sec - start)
        audio = _read(files.dub, start, duration, files.file_dub_sec, files.sr)
        frames = audio[:len(audio) // size * size].reshape(-1, size)
        power = np.einsum("ij,ij->i", frames, frames) / size
        return power < 10 ** (LEFTOVER_DBFS / 10)

    blocks = await run_in_threads(silent_frames, starts, should_stop)
    silent = np.concatenate([[False], *blocks, [False]]).astype(np.int8)
    changes = np.flatnonzero(np.diff(silent)) * size / files.sr * files.ratio
    return [
        (float(start), float(end)) for start, end in zip(changes[::2], changes[1::2])
        if end - start >= minimum_sec
    ]


async def silent_dub_sound(
    files: _Files, stretches: list[tuple[float, float, float]], should_stop=None,
) -> list[dict]:
    """Where the reference has sound and the dub, once corrected, is there
    but silent. The rest still lines up, so it does not change the delay,
    and the content sweep needs most of a minute of it to notice. On four
    real episodes it was 5 s of the closing logos; split_silent_dub tells
    those from something missing. uncovered_sound is for where the dub has
    not started or is over.

    stretches is where each delay holds, in order, as (first_sec, last_sec,
    delay_ms) in the reference: without jumps, all both files have. Next to
    a jump neither delay holds, and a pause to insert is not a silent dub.

    Returns [{"edge": "start"|"middle"|"end", "start_sec", "end_sec"}] in
    the reference, in order:

    - within SILENT_DUB_EDGE_SEC of either end, each stretch with at least
      SILENT_DUB_MIN_SOUND_SEC of sound over SILENT_DBFS where the dub is
      under LEFTOVER_DBFS;
    - in between, each silence of the dub with at least
      SILENT_DUB_MIDDLE_SEC of sound under it, from its first to its last.
      One that reaches into either end belongs to it, whole.
    """
    begin, first_end, start_delay = stretches[0]
    last_start, finish, end_delay = stretches[-1]
    head_end = min(begin + SILENT_DUB_EDGE_SEC, first_end)
    tail_start = max(finish - SILENT_DUB_EDGE_SEC, head_end, last_start)
    found = _silent_dub_edges(
        files, (begin, head_end, start_delay), (tail_start, finish, end_delay)
    )

    frame_sec = files.hop / files.sr
    for silence_start, silence_end in await _dub_silences(
        files, SILENT_DUB_MIDDLE_SEC, should_stop
    ):
        for first, last, delay_ms in stretches:
            low = max(silence_start + delay_ms / 1000, first)
            high = min(silence_end + delay_ms / 1000, last)
            if high - low < SILENT_DUB_MIDDLE_SEC or high <= head_end or low >= tail_start:
                continue
            loud = _loud_frames(files.ref_audio(low, high - low), files.hop)
            if len(loud) * frame_sec < SILENT_DUB_MIDDLE_SEC:
                continue
            start = low + loud[0] * frame_sec
            end = min(low + (loud[-1] + 1) * frame_sec, high)
            if end <= head_end or start >= tail_start:
                continue    # all of it at one end, and judged there
            edge = "start" if start < head_end else "end" if end > tail_start else "middle"
            same = [s for s in found if s["start_sec"] < end and start < s["end_sec"]]
            found = [s for s in found if s not in same] + [{
                "edge": edge,
                "start_sec": min([start, *(s["start_sec"] for s in same)]),
                "end_sec": max([end, *(s["end_sec"] for s in same)]),
            }]
    return sorted(found, key=lambda stretch: stretch["start_sec"])


def split_silent_dub(stretches: list[dict]) -> tuple[list[dict], list[dict]]:
    """(lacking, minor) from what silent_dub_sound found. lacking is what
    has to be taken from the reference by hand: one stretch for each end
    with SILENT_DUB_BY_HAND_SEC or more in all, and each one in the middle
    that long by itself. minor is only for information."""
    groups = [
        [stretch for stretch in stretches if stretch["edge"] == "start"],
        *([stretch] for stretch in stretches if stretch["edge"] == "middle"),
        [stretch for stretch in stretches if stretch["edge"] == "end"],
    ]
    lacking, minor = [], []
    for found in groups:
        if sum(s["end_sec"] - s["start_sec"] for s in found) >= SILENT_DUB_BY_HAND_SEC:
            lacking.append({"edge": found[0]["edge"], "start_sec": found[0]["start_sec"],
                            "end_sec": found[-1]["end_sec"]})
        else:
            minor += found
    return lacking, minor


def _both_silent(files: _Files, ref_start: float, delay_ms: float) -> bool:
    """Whether PROBE_SEC of the reference from ref_start, and the dub where
    delay_ms puts it, are both mostly silence: there is nothing to compare.
    """
    ref_db = _levels(files.ref_audio(ref_start, PROBE_SEC), files.hop)
    dub_db = _levels(files.dub_audio(ref_start - delay_ms / 1000, PROBE_SEC), files.hop)
    return bool(np.median(ref_db) < SILENT_DBFS and np.median(dub_db) < SILENT_DBFS)


def _common_span(files: _Files, delay_ms: float) -> tuple[float, float]:
    """The stretch of the reference that, at delay_ms, both files have."""
    return max(0.0, delay_ms / 1000), min(files.ref_sec, files.dub_sec + delay_ms / 1000)


def _peak_off_ms(files: _Files, ref_start: float, delay_ms: float) -> float:
    """How far (ms) from delay_ms the correlation of PROBE_SEC of the
    reference from ref_start peaks, searching SWEEP_SEARCH_SEC to either
    side, whatever its score.
    """
    dub_start = ref_start - delay_ms / 1000 - SWEEP_SEARCH_SEC
    lag_ms, _ = offset_fgp(
        files.ref_audio(ref_start, PROBE_SEC),
        files.dub_audio(dub_start, PROBE_SEC + 2 * SWEEP_SEARCH_SEC),
        verbose=False, min_overlap_fraction=0.9,
    )
    return _window_delay_ms(ref_start, dub_start, lag_ms, PROBE_SEC, 1.0) - delay_ms


def _sweep_probe(files: _Files, ref_start: float, delay_ms: float) -> float | None:
    """How far (ms) from delay_ms the probe from ref_start peaks, or None
    when both sides are silent there. The silence check only runs for a
    probe further than SWEEP_OFF_MS: most are not, and it costs about as
    much as the correlation.
    """
    off_ms = _peak_off_ms(files, ref_start, delay_ms)
    if abs(off_ms) > SWEEP_OFF_MS and _both_silent(files, ref_start, delay_ms):
        return None
    return off_ms


def _similarity_gain(
    files: _Files, start: float, end: float, delay_ms: float, off_ms: float,
) -> float:
    """How much more alike the reference's start-end and the dub are at
    delay_ms + off_ms than at delay_ms (mean frame similarity)."""
    ref = _normalized_frames(files.ref_audio(start, end - start), files.sr)
    means = []
    for delay in (delay_ms + off_ms, delay_ms):
        dub = _normalized_frames(files.dub_audio(start - delay / 1000, end - start), files.sr)
        frames = min(ref.shape[1], dub.shape[1])
        means.append(float(np.mean(np.sum(ref[:, :frames] * dub[:, :frames], axis=0))))
    return means[0] - means[1]


def _shift_confirmed(files: _Files, start: float, off_ms: float, delay_ms: float) -> bool:
    """A closer look at one probe from start that peaked off_ms from
    delay_ms: whether the dub really is shifted there, or it was dialogue.
    The frames have to be clearly more alike at that delay, and most probes
    around it have to peak there too. The frames go first: they are the
    cheap test and discard nearly every probe on dialogue.
    """
    gain = _similarity_gain(files, start, start + PROBE_SEC, delay_ms, off_ms)
    if gain < SHIFT_MIN_GAIN:
        return False
    agree = sum(
        abs(_peak_off_ms(files, start + move, delay_ms) - off_ms) <= SHIFT_NEAR_AGREE_MS
        for move in SHIFT_NEAR_SEC
    )
    return agree >= SHIFT_NEAR_MIN


def _agreeing_runs(probes: list[tuple[float, float | None]]) -> list[list[tuple[float, float]]]:
    """Runs of SHIFT_SURE_PROBES or more probes that all peak at the same
    other delay."""
    runs, run = [], []
    for start, off_ms in [*probes, (0.0, None)]:
        off = off_ms is not None and abs(off_ms) > SHIFT_MIN_MS
        if off and all(abs(off_ms - other) <= SHIFT_AGREE_MS for _, other in run):
            run.append((start, off_ms))
            continue
        if len(run) >= SHIFT_SURE_PROBES:
            runs.append(run)
        run = [(start, off_ms)] if off else []
    return runs


def _run_confirmed(files: _Files, run: list[tuple[float, float]], delay_ms: float) -> bool:
    """Whether the frames of a run of probes that agree are more alike at
    the delay they peak at: over dialogue they can agree by chance."""
    off_ms = float(np.median([off for _, off in run]))
    gain = _similarity_gain(files, run[0][0], run[-1][0] + PROBE_SEC, delay_ms, off_ms)
    return gain >= SHIFT_RUN_MIN_GAIN


def _join_shifts(
    probes: list[tuple[float, float | None]], shifted: set[float],
) -> list[tuple[float, float, float]]:
    """The probes whose start is in shifted, as stretches (start_sec,
    end_sec, off_ms). Up to SHIFT_GAP_PROBES in between that measured
    something else do not split a stretch, unless one is back at the delay."""
    groups, gap = [], []
    for start, off_ms in probes:
        if start not in shifted:
            gap.append(off_ms)
            continue
        if (
            groups and len(gap) <= SHIFT_GAP_PROBES
            and abs(off_ms - groups[-1][-1][1]) <= SHIFT_AGREE_MS
            and not any(off is not None and abs(off) <= SHIFT_MIN_MS for off in gap)
        ):
            groups[-1].append((start, off_ms))
        else:
            groups.append([(start, off_ms)])
        gap = []
    return [
        (group[0][0], group[-1][0] + PROBE_SEC, float(np.median([off for _, off in group])))
        for group in groups
    ]


async def _shifted_stretches(
    files: _Files, probes: list[tuple[float, float | None]], delay_ms: float, should_stop=None,
) -> list[tuple[float, float, float]]:
    """Stretches where the dub leaves delay_ms and comes back, as
    (start_sec, end_sec, off_ms)."""
    runs = _agreeing_runs(probes)
    confirmed = await run_in_threads(
        lambda run: _run_confirmed(files, run, delay_ms), runs, should_stop
    )
    shifted = {start for run, yes in zip(runs, confirmed) if yes for start, _ in run}
    doubtful = [
        (start, off_ms) for start, off_ms in probes
        if off_ms is not None and abs(off_ms) > SHIFT_MIN_MS and start not in shifted
    ]
    confirmed = await run_in_threads(
        lambda probe: _shift_confirmed(files, *probe, delay_ms), doubtful, should_stop
    )
    shifted.update(start for (start, _), yes in zip(doubtful, confirmed) if yes)
    return _join_shifts(probes, shifted)


def _differing_stretches(
    probes: list[tuple[float, float | None]],
    shifted: list[tuple[float, float, float]],
) -> list[tuple[float, float]]:
    """Stretches of SWEEP_MIN_PROBES in a row peaking further than
    SWEEP_OFF_MS away, outside the shifted ones, as (start_sec, end_sec)."""
    stretches = []
    run = []
    for start, off_ms in [*probes, (0.0, None)]:
        if (
            off_ms is not None and abs(off_ms) > SWEEP_OFF_MS
            and not any(first <= start < last for first, last, _ in shifted)
        ):
            run.append(start)
            continue
        if len(run) >= SWEEP_MIN_PROBES:
            stretches.append((run[0], run[-1] + PROBE_SEC))
        run = []
    return stretches


async def sweep_content(
    files: _Files, delay_ms: float, should_stop=None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float, float]]]:
    """(differing, shifted): stretches of the reference whose content the
    dub does not have at delay_ms (a replaced scene, other credits), as
    (start_sec, end_sec), and stretches it does have but off_ms away from
    delay_ms, as (start_sec, end_sec, off_ms).

    The windows only sample the file, and one still matches when part of it
    differs. This probes all of it, PROBE_SEC at a time. A probe that does
    not reach the confidence threshold says nothing by itself: only dialogue
    (two languages) does not either. What tells them apart is where its
    correlation peaks: with only dialogue, still near the delay (the music
    and effects underneath are shared; seen within about 300 ms, like the
    syllable misalignment of an isolated window) and rarely twice at the
    same place; in a shifted stretch, always at the same place; with other
    content, anywhere. Silence on both sides breaks a stretch.

    The probes are independent and run in threads (see run_in_threads);
    should_stop is polled before each one.
    """
    first, last = _common_span(files, delay_ms)
    starts = []
    start = first
    while start + PROBE_SEC <= last + 1e-6:
        starts.append(start)
        start += PROBE_SEC

    offs = await run_in_threads(
        lambda ref_start: _sweep_probe(files, ref_start, delay_ms), starts, should_stop
    )
    probes = list(zip(starts, offs))
    shifted = await _shifted_stretches(files, probes, delay_ms, should_stop)
    return _differing_stretches(probes, shifted), shifted


def jumps_out_of_order(steps: list[dict]) -> bool:
    """Whether a located jump is, in the dub, before the end of the one it
    comes after in the reference. Applying both would play a stretch of the
    dub twice, so at least one window matched the wrong scene. Only what the
    spans cannot explain counts: two close jumps can swap within theirs.
    """
    for earlier, later in zip(steps, steps[1:]):
        cut_sec = max(-earlier["jump_ms"], 0) / 1000
        if later["span_dub_sec"][1] < earlier["span_dub_sec"][0] + cut_sec:
            return True
    return False


async def sweep_between_jumps(
    files: _Files, progressive: dict, should_stop=None,
) -> tuple[list[tuple[float, float]], float]:
    """(stretches, probed_sec): stretches of the reference that do not match
    once every jump is fixed, as (start_sec, end_sec), and how much of it
    was probed.

    Same probes as sweep_content, each stretch between two jumps at its own
    delay. There the delay found holds and other content is a replaced scene;
    here it can also be two jumps that no window came between, seen as one.
    """
    probes = []    # (stretch, ref_start, delay_ms)
    delay_ms = progressive["start_delay_ms"]
    start = _common_span(files, delay_ms)[0]
    for index, step in enumerate([*progressive["steps"], None]):
        last = _common_span(files, delay_ms)[1]
        end = last if step is None else min(step["ref_sec"], last)
        while start + PROBE_SEC <= end + 1e-6:
            probes.append((index, start, delay_ms))
            start += PROBE_SEC
        if step is not None:
            delay_ms += step["jump_ms"]
            start = step["ref_sec"] + max(step["jump_ms"], 0) / 1000

    offs = await run_in_threads(
        lambda probe: _sweep_probe(files, probe[1], probe[2]), probes, should_stop
    )
    stretches = []
    for index in range(len(progressive["steps"]) + 1):
        stretches += _differing_stretches(
            [(ref_start, off) for (i, ref_start, _), off in zip(probes, offs) if i == index], []
        )
    return stretches, len(probes) * PROBE_SEC


def _normalized_frames(audio: np.ndarray, sr: int, stretch: float = 1.0) -> np.ndarray:
    """MFCC frames, stretched along time by `stretch` (see stretch_frames),
    each coefficient z-scored over the stretch, then each frame scaled to
    unit length, so a dot product is a cosine similarity.
    """
    mfcc = stretch_frames(compute_fingerprint(audio, sr), stretch)
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-10)
    norms = np.linalg.norm(mfcc, axis=0, keepdims=True)
    return mfcc / (norms + 1e-10)


def _inside(times: np.ndarray, file_sec: float) -> np.ndarray:
    return (times >= 0) & (times <= file_sec)


def _levels(audio: np.ndarray, hop: int, stretch: float = 1.0) -> np.ndarray:
    """Level (dBFS) of each MFCC frame (same framing as compute_fingerprint,
    and the same stretch as _normalized_frames)."""
    rms = librosa.feature.rms(y=audio, hop_length=hop)
    return 20 * np.log10(stretch_frames(rms, stretch)[0] + 1e-10)


def _with_silence(sim: np.ndarray, ref_db: np.ndarray, dub_db: np.ndarray) -> np.ndarray:
    """Frame similarity with silence counted for what it is. Normalized
    MFCCs of silence, or of very quiet sound, look alike by chance, so a
    pause in one file "matched" the quiet ambience in the other and put a
    jump between scenes seconds off. Instead: silence on one side and sound
    clearly louder (SILENCE_CONTRAST_DB) on the other is a mismatch;
    silence on both says nothing. A quiet moment just under the silence
    level against one just over it is neither: it is left as measured.
    """
    out = sim.copy()
    quieter = np.minimum(ref_db, dub_db)
    mismatch = (quieter < SILENT_DBFS) & (np.abs(ref_db - dub_db) > SILENCE_CONTRAST_DB)
    both = (ref_db < SILENT_DBFS) & (dub_db < SILENT_DBFS)
    out[mismatch] = -1.0
    out[both] = 0.0
    return out


def _smooth(values: np.ndarray, frames: int) -> np.ndarray:
    if frames <= 1:
        return values
    kernel = np.ones(frames) / frames
    return np.convolve(values, kernel, mode="same")


def switch_scores(sim_a: np.ndarray, sim_b: np.ndarray, gap_frames: int) -> np.ndarray:
    """For each frame t, how well "A before t, B from t + gap_frames on"
    explains the two similarity curves: twice sum(sim_a) before t plus
    sum(sim_b) from t + gap_frames on. The gap frames (a stretch only the
    reference has) count for neither.

    Each side only counts for the delay it is meant to match. Counting also
    against the other delay (sum(sim_a - sim_b)) is the same without a gap,
    up to a constant, hence the factor of two. With one it is not: during a
    pause only the reference has, neither delay matches, and B failing there
    counted as if A matched. On a real episode that put a jump a second
    late, inside the next scene's ambience, with the pause out of its span.
    """
    before = np.concatenate(([0.0], np.cumsum(sim_a)))     # sum of sim_a[:t]
    b_until = np.concatenate(([0.0], np.cumsum(sim_b)))    # sum of sim_b[:t]
    last = len(sim_a) - gap_frames
    if last < 0:
        return np.zeros(1)
    t = np.arange(last + 1)
    return 2 * (before[t] + b_until[-1] - b_until[t + gap_frames])


def switch_span(scores: np.ndarray, noise: float) -> tuple[int, int, int]:
    """(best, first, last): the best frame, and the range of frames whose
    score is within `noise` of it. Where neither alignment matches (only
    dialogue, silence) the scores barely move and that range widens: the
    switch can be anywhere in it.
    """
    best = int(np.argmax(scores))
    near = np.flatnonzero(scores >= scores[best] - noise)
    return best, int(near.min()), int(near.max())


def uninformative_span(info: np.ndarray, best: int, minimum: float) -> tuple[int, int]:
    """The frames around `best` where `info` stays below `minimum`, as
    (first, last); just (best, best) when best itself is informative.
    """
    first = last = best
    if info[best] >= minimum:
        return first, last
    while first > 0 and info[first - 1] < minimum:
        first -= 1
    while last < len(info) - 1 and info[last + 1] < minimum:
        last += 1
    return first, last


async def _fine(files: _Files, low: float, high: float, delay_a: float, delay_b: float):
    """Frame-level search for the switch between low and high (reference
    seconds). Returns (ref_sec, (first_sec, last_sec)): the best point and
    the span it could be anywhere in."""
    jump_ms = delay_b - delay_a
    gap_sec = max(jump_ms, 0) / 1000
    start = low - PROBE_SEC / 2
    length = (high - low) + PROBE_SEC + gap_sec
    ref_audio = files.ref_audio(start, length)
    dub_a_audio = files.dub_audio(start - delay_a / 1000, length)
    dub_b_audio = files.dub_audio(start - delay_b / 1000, length)
    ratio = files.ratio
    ref = _normalized_frames(ref_audio, files.sr)
    dub_a = _normalized_frames(dub_a_audio, files.sr, ratio)
    dub_b = _normalized_frames(dub_b_audio, files.sr, ratio)
    n = min(ref.shape[1], dub_a.shape[1], dub_b.shape[1])
    ref_db = _levels(ref_audio, files.hop)[:n]
    raw_a = _with_silence(
        np.sum(ref[:, :n] * dub_a[:, :n], axis=0), ref_db,
        _levels(dub_a_audio, files.hop, ratio)[:n],
    )
    raw_b = _with_silence(
        np.sum(ref[:, :n] * dub_b[:, :n], axis=0), ref_db,
        _levels(dub_b_audio, files.hop, ratio)[:n],
    )
    # Frames that fall before the start or after the end of either file
    # were padded with silence by _read: there is nothing there to compare.
    offsets = np.arange(n) * (files.hop / files.sr)
    in_ref = _inside(start + offsets, files.ref_sec)
    raw_a[~(in_ref & _inside(start - delay_a / 1000 + offsets, files.dub_sec))] = 0.0
    raw_b[~(in_ref & _inside(start - delay_b / 1000 + offsets, files.dub_sec))] = 0.0
    smooth = max(int(SMOOTH_SEC * files.sr / files.hop), 1)
    sim_a = _smooth(raw_a, smooth)
    sim_b = _smooth(raw_b, smooth)

    frame_sec = files.hop / files.sr
    gap = int(round(gap_sec / frame_sec))
    scores = switch_scores(sim_a, sim_b, gap)
    noise = SPAN_NOISE * float(np.std(sim_a - sim_b)) * smooth
    best, first, last = switch_span(scores, noise)

    # Moving the point across frames where the reference matches neither
    # alignment (A before it, B after the gap) changes nothing measurable:
    # the point can be anywhere there.
    info_smooth = max(int(INFO_SMOOTH_SEC / frame_sec), 1)
    info_a = _smooth(sim_a, info_smooth)
    info_b = _smooth(sim_b, info_smooth)
    # One value per candidate frame t: A at t, B at t + gap (past the end of
    # the stretch there is nothing to match, so it counts as no match).
    usable = len(scores)
    padding = np.full(usable, -1.0)
    at_point = np.concatenate((info_a, padding))[:usable]
    after_gap = np.concatenate((info_b[gap:], padding))[:usable]
    info = np.maximum(at_point, after_gap)
    left, right = uninformative_span(info, best, INFO_MIN)
    first, last = min(first, left), max(last, right)
    return start + best * frame_sec, (start + first * frame_sec, start + last * frame_sec)


def _background_match(
    files: _Files, start: float, length: float, delay_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(middles_sec, correlations): how well the waveform of each short
    window of the reference, from start on, matches the dub at that delay:
    the highest normalized correlation within BACKGROUND_LAG_SEC of it."""
    rate = files.sr / BACKGROUND_DECIMATE
    size, lag = int(BACKGROUND_WINDOW_SEC * rate), int(BACKGROUND_LAG_SEC * rate)
    hop = int(BACKGROUND_STEP_SEC * rate)

    def windows(audio, width):
        audio = audio[:len(audio) // BACKGROUND_DECIMATE * BACKGROUND_DECIMATE]
        audio = audio.reshape(-1, BACKGROUND_DECIMATE).mean(axis=1)
        return np.lib.stride_tricks.sliding_window_view(audio - audio.mean(), width)[::hop]

    # A little more than length, for the last window to be whole.
    length += BACKGROUND_WINDOW_SEC
    ref = windows(files.ref_audio(start, length), size)
    dub = windows(
        files.dub_audio(start - lag / rate - delay_ms / 1000, length + 2 * lag / rate),
        size + 2 * lag,
    )
    count = min(len(ref), len(dub))
    ref, dub = ref[:count], dub[:count]
    points = 2 ** int(np.ceil(np.log2(2 * size + 2 * lag)))
    products = np.fft.irfft(
        np.fft.rfft(dub, points) * np.conj(np.fft.rfft(ref, points)), points
    )[:, :2 * lag + 1]
    power = np.cumsum(np.pad(dub.astype(np.float64) ** 2, ((0, 0), (1, 0))), axis=1)
    energy = np.maximum(power[:, size:] - power[:, :-size], 0.0)
    norms = np.sqrt(energy) * np.linalg.norm(ref, axis=1, keepdims=True)
    # Digital silence matches nothing.
    best = np.where(norms > 1e-6, products / np.maximum(norms, 1e-6), 0.0).max(axis=1)
    return start + (np.arange(count) * hop + size / 2) / rate, best


def background_span(
    files: _Files, ref_sec: float, first: float, last: float, delay_a: float, delay_b: float,
) -> tuple[float, float]:
    """The span of a jump placed at ref_sec (all reference seconds), without what the background
    both files share leaves out.

    Under a dialogue scene, or in a quiet one, the MFCCs match neither delay
    and the span covers all of it, though the jump is over: a point taken
    there would leave the scene off, and a quiet moment in it made a missing
    scene pass for a pause. Where the waveforms match the delay before the
    jump, it is still to come; where they match the one after, it is over.
    Unchanged when they say nothing, or when they leave the point itself out.
    """
    if last - first <= BACKGROUND_SPAN_SEC or files.ratio != 1.0:
        return first, last
    gap_sec = max(delay_b - delay_a, 0) / 1000

    def matching(start, delay_ms, other_ms):
        middles, scores = _background_match(files, start, last - first, delay_ms)
        _, others = _background_match(files, start, last - first, other_ms)
        return middles[
            (scores >= BACKGROUND_MIN) & (scores >= others + BACKGROUND_LEAD)
        ]

    # What only the reference has is left out: it matches neither.
    before = matching(first, delay_a, delay_b) - BACKGROUND_FADE_SEC
    after = matching(first + gap_sec, delay_b, delay_a) - gap_sec + BACKGROUND_FADE_SEC
    begins, ends = max([first, *before]), min([last, *after])
    return (begins, ends) if begins <= ref_sec <= ends else (first, last)


async def locate_step(
    ref_sample, dub_sample, step: dict, files: _Files | None = None, ratio: float = 1.0,
) -> dict:
    """Where one jump happens. `step` comes from detect_progressive_delay.

    Returns the step with, added: "ref_sec" and "dub_sec" (where the jump
    starts in each file; dub_sec in the dub file as it is, before any tempo
    correction), "action" ("insert" or "cut", on the dub, of |jump_ms| at
    dub_sec) and "span_ref_sec" / "span_dub_sec": the stretch the jump can
    be anywhere in, with SPAN_MARGIN_SEC on each side.

    Inside a pause there is nothing to align, so any point of it matches
    equally well: the span is what alignment knows, the point only one
    value within it. Where in the span to edit is a matter of the dub's
    levels (the quietest place), not of alignment.
    """
    files = files or _Files(ref_sample, dub_sample, ratio)
    delay_a, delay_b = step["before_delay_ms"], step["after_delay_ms"]
    low, high = step["before_time_sec"], step["after_time_sec"]

    while high - low > FINE_SPAN_PROBES * PROBE_SEC:
        side, where = await _classify(files, (low + high) / 2, delay_a, delay_b, low, high)
        if side == "A":
            low = where
        elif side == "B":
            high = where
        else:
            break

    ref_sec, (first, last) = await _fine(files, low, high, delay_a, delay_b)
    first, last = background_span(files, ref_sec, first, last, delay_a, delay_b)
    first, last = max(first - SPAN_MARGIN_SEC, 0.0), last + SPAN_MARGIN_SEC
    jump = step["jump_ms"]

    def in_dub(sec):
        return files.to_file_dub(sec - delay_a / 1000)

    return {
        **step,
        "ref_sec": ref_sec,
        "dub_sec": in_dub(ref_sec),
        "action": "insert" if jump > 0 else "cut",
        "span_ref_sec": (first, last),
        "span_dub_sec": (in_dub(first), in_dub(last)),
    }


def _measure(
    files: _Files, center: float, low_ms: float, high_ms: float, length_sec: float = PROBE_SEC,
) -> tuple[float, float]:
    """(delay_ms, score) of length_sec of the reference around center,
    searching every delay from low_ms to high_ms and a second beyond."""
    ref_start = center - length_sec / 2
    margin = 1.0
    dub_start = ref_start - high_ms / 1000 - margin
    dub_len = length_sec + (high_ms - low_ms) / 1000 + 2 * margin
    lag_ms, score = offset_fgp(
        files.ref_audio(ref_start, length_sec), files.dub_audio(dub_start, dub_len),
        verbose=False, min_overlap_fraction=0.9, dub_stretch=files.ratio,
    )
    return _window_delay_ms(ref_start, dub_start, lag_ms, length_sec, 1.0), score


def _measure_dub(
    files: _Files, center: float, low_ms: float, high_ms: float,
) -> tuple[float, float]:
    """_measure with the files swapped: PROBE_SEC of the dub around center
    (seconds of the corrected dub), looked for in the reference."""
    dub_start = center - PROBE_SEC / 2
    margin = 1.0
    ref_start = dub_start + low_ms / 1000 - margin
    ref_len = PROBE_SEC + (high_ms - low_ms) / 1000 + 2 * margin
    lag_ms, score = offset_fgp(
        files.ref_audio(ref_start, ref_len), files.dub_audio(dub_start, PROBE_SEC),
        verbose=False, min_overlap_fraction=0.9, dub_stretch=files.ratio,
    )
    return _window_delay_ms(ref_start, dub_start, lag_ms, PROBE_SEC, 1.0), score


async def _between_beside(files: _Files, step: dict, should_stop=None):
    """(first_sec, last_sec, delay_ms) of a stretch of the reference beside a
    located jump, or inside its span, that is at neither of its two delays
    but between them, or None: then the jump is two, one on each side of it.

    The probes are taken from the file that has nothing extra there: the dub
    when the reference has more, the reference when the dub does. In the
    other one the stretch can be anywhere in what looks like the gap.
    """
    delay_a, delay_b = step["before_delay_ms"], step["after_delay_ms"]
    small, large = sorted((delay_a, delay_b))
    if large - small <= 2 * SWEEP_OFF_MS:
        return None
    first, last = step["span_ref_sec"]
    gap_sec = max(step["jump_ms"], 0) / 1000
    half = PROBE_SEC / 2
    from_dub = gap_sec > 0
    # Both ends of the span, on the time of the file the probes come from.
    offset = delay_a / 1000 if from_dub else 0.0
    left, right = first - offset, last - offset
    moves = [half + i * BESIDE_STEP_SEC for i in range(BESIDE_PROBES)]
    # Inside the span neither delay matched: no need to check it.
    centers = list(np.arange(left + BESIDE_STEP_SEC, right - BESIDE_STEP_SEC, BESIDE_STEP_SEC))
    if await _probe(files, first - half, delay_a, delay_a) is None:
        centers += [left - move for move in moves]
    if await _probe(files, last + gap_sec + half, delay_b, delay_b) is None:
        centers += [right + move for move in moves]
    if not centers:
        return None
    centers.sort()
    measure = _measure_dub if from_dub else _measure
    measured = await run_in_threads(
        lambda center: measure(files, center, small, large), centers, should_stop
    )
    between = [
        (center, delay, score) for center, (delay, score) in zip(centers, measured)
        if small + SWEEP_OFF_MS < delay < large - SWEEP_OFF_MS
    ]
    threshold = get_config().confidence_threshold
    best = max(between, key=lambda probe: probe[2], default=None)
    if best is None or best[2] < threshold:
        return None
    group = [probe for probe in between if abs(probe[1] - best[1]) <= SPLIT_AGREE_MS]
    if len(group) < SPLIT_MIN_PROBES:
        return None
    middle = float(np.median([delay for _, delay, _ in group]))
    offset = middle / 1000 if from_dub else 0.0
    return group[0][0] + offset, group[-1][0] + offset, middle


async def _locate_all(files: _Files, step: dict, should_stop, depth: int) -> list[dict]:
    """locate_step for a jump, or for each of the ones it turns out to be
    (see _between_beside), split up to depth times."""
    if should_stop is not None and should_stop():
        raise AnalysisCancelled("Analysis cancelled")
    located = await locate_step(files.ref, files.dub, step, files)
    between = await _between_beside(files, located, should_stop) if depth else None
    if between is None:
        return [located]
    first, last, middle = between
    before = {
        **step, "after_time_sec": first, "after_delay_ms": middle,
        "jump_ms": middle - step["before_delay_ms"],
    }
    after = {
        **step, "before_time_sec": last, "before_delay_ms": middle,
        "jump_ms": step["after_delay_ms"] - middle,
    }
    return [
        *await _locate_all(files, before, should_stop, depth - 1),
        *await _locate_all(files, after, should_stop, depth - 1),
    ]


def _on_the_wrong_side(
    probes: list[tuple[float, float]], group: list[tuple[float, float]],
    before_ms: float, after_ms: float,
) -> bool:
    """Whether a group of probes that agree on a delay close to one of the
    two around a jump is that delay measured a little off, as happens over
    dialogue, and not a stretch between two jumps: the delay after a jump
    already shows before the group, or the one before it still shows after.
    probes and group are (center_sec, delay_ms), in order."""
    own = group[0][1]
    early = [c for c, d in probes if c < group[0][0] and abs(d - after_ms) <= SPLIT_AGREE_MS]
    late = [c for c, d in probes if c > group[-1][0] and abs(d - before_ms) <= SPLIT_AGREE_MS]
    return (
        abs(after_ms - own) <= OFF_WINDOW_MAX_MS and len(early) >= OFF_WINDOW_MIN_PROBES
        or abs(before_ms - own) <= OFF_WINDOW_MAX_MS and len(late) >= OFF_WINDOW_MIN_PROBES
    )


async def split_step(files: _Files, step: dict, should_stop=None) -> list[dict]:
    """The jump as one or more. Two jumps can fall between the same two
    windows, or around a window that measured nothing reliable (dialogue
    only); the windows then see one jump the size of both, and locating it
    finds neither. So the whole bracket is probed, back to back: when at
    least SPLIT_MIN_PROBES probes above the confidence threshold measure the
    same delay (within SPLIT_AGREE_MS) between the two, further than
    PROBE_TOLERANCE_MS from both, it is two jumps, and each is split again.

    A group that only measured one of the two a little off does not count
    (see _on_the_wrong_side).

    Only an intermediate delay between the two is looked for: a stretch
    that went beyond them would have shown in the windows as two jumps.
    """
    delay_a, delay_b = step["before_delay_ms"], step["after_delay_ms"]
    low, high = step["before_time_sec"], step["after_time_sec"]
    small, large = sorted((delay_a, delay_b))
    count = int((high - low) // PROBE_SEC)
    if large - small <= 2 * PROBE_TOLERANCE_MS or count < SPLIT_MIN_PROBES:
        return [step]
    centers = [low + (i + 0.5) * PROBE_SEC for i in range(count)]
    measured = await run_in_threads(
        lambda center: _measure(files, center, small, large), centers, should_stop
    )
    threshold = get_config().confidence_threshold
    probes = [
        (center, delay) for center, (delay, score) in zip(centers, measured) if score >= threshold
    ]
    between = [
        (center, delay) for center, delay in probes
        if small + PROBE_TOLERANCE_MS < delay < large - PROBE_TOLERANCE_MS
    ]
    groups = [
        [(c, d) for c, d in between if abs(d - delay) <= SPLIT_AGREE_MS] for _, delay in between
    ]
    group = max(
        (g for g in groups if not _on_the_wrong_side(probes, g, delay_a, delay_b)),
        key=len, default=[],
    )
    if len(group) < SPLIT_MIN_PROBES:
        return [step]
    middle = float(np.median([delay for _, delay in group]))
    first, last = group[0][0], group[-1][0]
    before = {
        **step, "after_time_sec": first, "after_delay_ms": middle, "jump_ms": middle - delay_a,
    }
    after = {
        **step, "before_time_sec": last, "before_delay_ms": middle, "jump_ms": delay_b - middle,
    }
    return [
        *await split_step(files, before, should_stop),
        *await split_step(files, after, should_stop),
    ]


def _longest_run(centers: list[float], others: list[float]) -> int:
    """The most of centers, in order, with none of others in between."""
    longest = run = 0
    for i, center in enumerate(centers):
        apart = i and any(centers[i - 1] < other < center for other in others)
        run = 1 if apart else run + 1
        longest = max(longest, run)
    return longest


async def _measured_beside(
    files: _Files, window: dict, low_ms: float, high_ms: float, should_stop=None,
) -> dict | None:
    """The window measured again close by, when its own delay does not hold
    there and another does; marked "Unheld" when none does, so that it is no
    evidence on its own (see confidence.mark_reliable); None when its delay
    holds.

    A delay holds when OFF_WINDOW_HELD_PROBES probes agree on it: for the
    window's own, in a row. Dialogue swings from one probe to the next
    instead. The new window is centred on the best of the probes that agree
    and has to measure what they do, so where it starts and ends is where its
    delay was seen, and a real jump next to it stays between two windows.
    """
    length = window["EndSec"] - window["StartSec"]
    middle = window["StartSec"] + length / 2
    centers = [
        middle + offset for offset in OFF_WINDOW_PROBES_SEC
        if length / 2 <= middle + offset <= files.ref_sec - length / 2
    ]
    measured = await run_in_threads(
        lambda center: _measure(files, center, low_ms, high_ms), centers, should_stop
    )
    threshold = get_config().confidence_threshold
    probes = [
        (center, delay, score) for center, (delay, score) in zip(centers, measured)
        if score >= threshold
    ]
    own = [c for c, d, _ in probes if abs(d - window["Delay"]) <= SPLIT_AGREE_MS]
    others = [c for c, d, _ in probes if abs(d - window["Delay"]) > SPLIT_AGREE_MS]
    if _longest_run(own, others) >= OFF_WINDOW_HELD_PROBES:
        return None
    agreeing = max(
        ([p for p in probes if abs(p[1] - delay) <= SPLIT_AGREE_MS] for _, delay, _ in probes),
        key=lambda group: (len(group), sum(score for *_, score in group)), default=[],
    )
    unheld = {**window, "Unheld": True}
    if len(agreeing) < OFF_WINDOW_HELD_PROBES:
        return unheld
    held_ms = float(np.median([delay for _, delay, _ in agreeing]))
    best = sorted(agreeing, key=lambda probe: -probe[2])[:RECHECK_PLACES]
    again = await run_in_threads(
        lambda probe: _measure(files, probe[0], low_ms, high_ms, length), best, should_stop
    )
    for (center, _, _), (delay, score) in zip(best, again):
        if score > window["Score"] and abs(delay - held_ms) <= PROBE_TOLERANCE_MS / 2:
            start, end = center - length / 2, center + length / 2
            return {
                **window, "StartSec": start, "EndSec": end,
                "Start": ms_to_timestamp(sec_to_ms(start)), "End": ms_to_timestamp(sec_to_ms(end)),
                "Delay": delay, "Score": score, "Retried": True, "Partial": False,
            }
    return unheld


async def recheck_windows(
    ref_sample, dub_sample, segments: list[dict], progressive: dict, should_stop=None,
) -> list[dict] | None:
    """The windows, with those that dialogue put off measured again next to
    where they were, or marked (see _measured_beside); None when none changed.

    Only the ones that make a small jump while scoring low are looked at:
    dialogue moves a window by hundreds of ms at most, so the pauses of a
    second or more of an ordinary episode take no time. When the delay of one
    does not hold, those that measured the same are looked at too, since each
    is what makes the other count.
    """
    ends = set()
    for step in progressive["steps"]:
        if abs(step["jump_ms"]) <= DOUBTFUL_JUMP_MS:
            ends |= {step["before_time_sec"], step["after_time_sec"]}
    reliable = [i for i, s in enumerate(segments) if s["Reliable"]]
    doubtful = [i for i in reliable if segments[i]["Score"] < DOUBTFUL_SCORE]
    # The same middle drift.py gives the ends of a jump.
    pending = [
        i for i in doubtful if (segments[i]["StartSec"] + segments[i]["EndSec"]) / 2 in ends
    ]
    if not pending:
        return None
    files = _Files(ref_sample, dub_sample)
    checked = list(segments)
    seen = set(pending)
    while pending:
        i = pending.pop(0)
        window, place = segments[i], reliable.index(i)
        near = [segments[j]["Delay"] for j in reliable[max(place - 1, 0):place + 2]]
        again = await _measured_beside(files, window, min(near), max(near), should_stop)
        if again is None:
            continue
        checked[i] = again
        same = [
            j for j in doubtful if j not in seen
            and abs(segments[j]["Delay"] - window["Delay"]) <= SPLIT_AGREE_MS
        ]
        pending += same
        seen.update(same)
    if checked == segments:
        return None
    return sorted(checked, key=lambda s: s["StartSec"])


async def _without_off_window(files: _Files, first: dict, second: dict, should_stop=None):
    """One jump for two that meet at a window which measured wrong, or None
    when that window's delay holds.

    Over dialogue a window can settle a little off the delay. Between two
    windows that agree it is told apart (see api._small_isolated), but next
    to a real jump nothing contradicts it, and the jump comes out as two
    whose sizes add up to it. The order tells: with two jumps, the delay
    after them only shows once the window's own is over, and the delay
    before them is gone by then. So the window was off when, of the two, the
    one it is close to shows on the wrong side of where the window's own
    delay does.

    When the delay comes back to what it was, both show on both sides and
    the order tells nothing. Then the window was off unless its delay holds
    (OFF_WINDOW_HELD_PROBES); what is left is a jump of about 0, for the
    caller to drop.
    """
    before, own, after = (
        first["before_delay_ms"], first["after_delay_ms"], second["after_delay_ms"],
    )
    if min(abs(first["jump_ms"]), abs(second["jump_ms"])) > OFF_WINDOW_MAX_MS:
        return None
    middle = first["after_time_sec"]
    centers = [middle + offset for offset in OFF_WINDOW_PROBES_SEC]
    low, high = min(before, own, after), max(before, own, after)
    measured = await run_in_threads(
        lambda center: _measure(files, center, low, high), centers, should_stop
    )
    threshold = get_config().confidence_threshold

    def at(delay_ms):
        return [
            center for center, (delay, score) in zip(centers, measured)
            if score >= threshold and abs(delay - delay_ms) <= SPLIT_AGREE_MS
        ]

    at_before, at_own, at_after = at(before), at(own) or [middle], at(after)
    early = [center for center in at_after if center < at_own[0]]
    late = [center for center in at_before if center > at_own[-1]]
    was_off = (
        abs(second["jump_ms"]) <= OFF_WINDOW_MAX_MS and len(early) >= OFF_WINDOW_MIN_PROBES
        or abs(first["jump_ms"]) <= OFF_WINDOW_MAX_MS and len(late) >= OFF_WINDOW_MIN_PROBES
    )
    if not was_off:
        return None
    if abs(after - before) <= DEFAULT_STEP_TOLERANCE_MS:
        if _longest_run(at_own, [*at_before, *at_after]) >= OFF_WINDOW_HELD_PROBES:
            return None
    joined = {
        **first, "after_time_sec": second["after_time_sec"], "after_delay_ms": after,
        "jump_ms": after - before,
    }
    # What the probes measured also narrows down where the jump is.
    if not (at_before and at_after) or at_before[-1] < at_after[0]:
        if at_before:
            joined["before_time_sec"] = at_before[-1]
        if at_after:
            joined["after_time_sec"] = at_after[0]
    return joined


async def _join_split_jumps(files: _Files, steps: list[dict], should_stop=None) -> list[dict]:
    """The steps, with each two that meet at a window that was off made one
    (see _without_off_window), or none when the delay came back to what it
    was: the next jump then starts from there."""
    joined = []
    held_ms = None    # the delay before a jump that turned out not to be one
    for step in steps:
        if held_ms is not None:
            step = {
                **step, "before_delay_ms": held_ms, "jump_ms": step["after_delay_ms"] - held_ms,
            }
            held_ms = None
        one = None
        if joined and joined[-1]["after_time_sec"] == step["before_time_sec"]:
            one = await _without_off_window(files, joined[-1], step, should_stop)
        if one is None:
            joined.append(step)
        elif abs(one["jump_ms"]) <= DEFAULT_STEP_TOLERANCE_MS:
            joined.pop()
            held_ms = one["before_delay_ms"]
        else:
            joined[-1] = one
    return joined


async def unsure_stretch(
    files: _Files, steps: list[dict], index: int, should_stop=None,
) -> tuple[float, float] | None:
    """(first_sec, last_sec) of the reference a small located jump could be
    anywhere in, or None when its place is sure enough.

    Over a long stretch of dialogue nothing tells where the delay changes,
    yet locate_step always gives a point, minutes off at times. So probes
    going away from it look for the last place that still shows the delay
    before it and the first that shows the one after: the jump is between
    the two. Up to the jumps on either side, or what both files have.
    """
    step = steps[index]
    if "ref_sec" not in step or abs(step["jump_ms"]) > DOUBTFUL_JUMP_MS:
        return None
    before, after = step["before_delay_ms"], step["after_delay_ms"]
    low, high = sorted((before, after))
    # The delay can move a little by itself; never closer to the other one.
    tolerance = min(PROBE_TOLERANCE_MS / 2, (high - low) / 3)
    threshold = get_config().confidence_threshold
    missing_sec = max(step["jump_ms"], 0) / 1000    # what the dub lacks there

    def limit(neighbour, edge):
        if 0 <= neighbour < len(steps) and "ref_sec" in steps[neighbour]:
            return steps[neighbour]["ref_sec"]
        return edge

    first = limit(index - 1, _common_span(files, before)[0])
    last = limit(index + 1, _common_span(files, after)[1])

    async def confirmed(start: float, away: int, end: float, delay_ms: float) -> float:
        count = max(int((abs(end - start) - PROBE_SEC) // UNSURE_STEP_SEC) + 1, 0)
        centers = [start + away * (PROBE_SEC / 2 + i * UNSURE_STEP_SEC) for i in range(count)]
        for i in range(0, count, UNSURE_BATCH):
            batch = centers[i:i + UNSURE_BATCH]
            measured = await run_in_threads(
                lambda center: _measure(files, center, low, high), batch, should_stop
            )
            for center, (delay, score) in zip(batch, measured):
                if score >= threshold and abs(delay - delay_ms) <= tolerance:
                    return center
        return end

    begins = await confirmed(step["ref_sec"], -1, first, before)
    ends = await confirmed(step["ref_sec"] + missing_sec, 1, last, after)
    if ends - begins - missing_sec <= UNSURE_MIN_SEC:
        return None
    # A probe can still show a delay that changes inside it.
    return max(begins - PROBE_SEC / 2, first), min(ends + PROBE_SEC / 2, last)


async def locate_steps(
    ref_sample, dub_sample, progressive: dict, should_stop=None, ratio: float = 1.0,
) -> list[dict]:
    """locate_step for every jump of a progressive delay, each first split
    in case it is several (see split_step), and two that are one joined (see
    _join_split_jumps). ratio is how much faster the dub
    plays: a frame-rate conversion the jumps are on top of. should_stop is
    polled before each one; returning True ends with AnalysisCancelled.
    """
    files = _Files(ref_sample, dub_sample, ratio)
    # Split first: the small half of a jump that a window cut in two can come
    # merged with the next jump, and only shows once they are apart.
    parts = []
    for step in progressive["steps"]:
        parts += await split_step(files, step, should_stop)
    # Only the cuts of a film change this often; the pauses of an episode are
    # minutes apart, and looking there would only take time.
    scenes = any(abs(step["jump_ms"]) >= SCENE_JUMP_MS for step in progressive["steps"])
    located = []
    for part in await _join_split_jumps(files, parts, should_stop):
        located += await _locate_all(files, part, should_stop, BESIDE_DEPTH if scenes else 0)
    return located
