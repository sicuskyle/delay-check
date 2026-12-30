from delay_check.commons import LINE_WIDTH, echo, heading, say
from delay_check.pitch import MOVED, UNKNOWN
from delay_check.utils import ms_to_timestamp


DRIFT_MIN_R2 = 0.9

# Two windows whose delays differ by no more than this are on the same
# delay; a bigger difference between neighbours is a jump. Same value as the
# widest tolerance the confidence score still accepts as in sync.
DEFAULT_STEP_TOLERANCE_MS = 100

FILM = 24000 / 1001

# label -> how much faster the dub plays than the reference.
KNOWN_CONVERSIONS = {
    "23.976 -> 25 fps": 25 / FILM,
    "25 -> 23.976 fps": FILM / 25,
    "24 -> 25 fps": 25 / 24,
    "25 -> 24 fps": 24 / 25,
    "23.976 -> 24 fps": 24 / FILM,
    "24 -> 23.976 fps": FILM / 24,
}

# How close (relative) a measured speed has to be to a known conversion to be
# named after it. The nearest two (25/23.976 and 25/24) are 0.1 % apart.
CONVERSION_MATCH = 0.0003


def linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    ss_xx = sum((x - mean_x) ** 2 for x in xs)
    if ss_xx == 0:
        return 0.0, mean_y, 0.0
    ss_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = ss_xy / ss_xx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r_squared = 1.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
    return slope, intercept, r_squared


def _sorted_points(
    segment_results: list[dict], min_points: int = 3
) -> tuple[list[float], list[float]] | None:
    if len(segment_results) < min_points:
        return None
    if not all("StartSec" in s and "EndSec" in s for s in segment_results):
        return None

    ordered = sorted(segment_results, key=lambda s: s["StartSec"])
    xs = [(s["StartSec"] + s["EndSec"]) / 2 for s in ordered]
    ys = [float(s["Delay"]) for s in ordered]
    return xs, ys


def name_conversion(ratio: float) -> str | None:
    for label, known in KNOWN_CONVERSIONS.items():
        if abs(ratio / known - 1) <= CONVERSION_MATCH:
            return label
    return None


def drift_from_fit(slope_ms_per_s: float, intercept_ms: float, r_squared: float) -> dict:
    """Describes a speed difference from the line delay(t) = slope*t + b.

    With the dub playing `ratio` times faster, reference time t is dub time
    t/ratio + c, so the delay (reference minus dub) grows as
    t*(1 - 1/ratio) - c: the slope gives the exact ratio, and the delay left
    once the dub is slowed down by atempo=1/ratio is the intercept scaled
    by ratio.
    """
    rate = slope_ms_per_s / 1000.0
    ratio = 1.0 / (1.0 - rate)
    return {
        "slope_ms_per_s": slope_ms_per_s,
        "r_squared": r_squared,
        "ratio": ratio,
        "percent": abs(ratio - 1) * 100.0,
        "ppm": abs(int(round((ratio - 1) * 1_000_000))),
        "direction": "FASTER" if ratio > 1 else "SLOWER",
        "atempo": 1.0 / ratio,
        "conversion": name_conversion(ratio),
        "delay_after_tempo_ms": int(round(intercept_ms * ratio)),
    }


def analyze_timebase_drift(
    segment_results: list[dict], tolerance_ms: float = DEFAULT_STEP_TOLERANCE_MS,
    force: bool = False,
) -> dict | None:
    """A steady speed difference: the windows' delays fall on one line, none
    of them further than tolerance_ms from it, and that line moves by more
    than tolerance_ms across the file.

    Judging the fit by its residuals in ms (rather than by a rate per
    second) keeps it independent of how far apart the windows are: evenly
    spread jumps can fit a line with a high R^2, but each window sits
    hundreds of ms off it, while real drift stays within measurement noise.

    force=True skips those checks and only describes the line; used once a
    frame-rate conversion has already been established (see speed.py).
    """
    points = _sorted_points(segment_results, min_points=2 if force else 3)
    if points is None:
        return None
    xs, ys = points

    slope, intercept, r_squared = linear_fit(xs, ys)

    if not force:
        worst_residual = max(abs(y - (intercept + slope * x)) for x, y in zip(xs, ys))
        if r_squared < DRIFT_MIN_R2 or worst_residual > tolerance_ms:
            return None
        if abs(slope) * (xs[-1] - xs[0]) <= tolerance_ms:
            return None
        # Drift moves the delay by the same amount in every interval; a
        # regular staircase (hold, jump, hold, jump) can stay close to a line
        # overall while its intervals alternate between flat and jumping.
        for i in range(len(xs) - 1):
            expected = slope * (xs[i + 1] - xs[i])
            if abs((ys[i + 1] - ys[i]) - expected) > tolerance_ms:
                return None

    return drift_from_fit(slope, intercept, r_squared)


def detect_progressive_delay(
    segment_results: list[dict], tolerance_ms: float = DEFAULT_STEP_TOLERANCE_MS,
) -> dict | None:
    """A delay that holds for a while and then jumps: neighbouring windows
    whose delays differ by more than tolerance_ms.

    Needs at least one stretch where the delay holds between neighbouring
    windows, besides the jumps.

    A single window that leaves the delay while the windows on both sides of
    it still agree is not a jump (the delay comes back right after); it is
    listed in "isolated" instead, and when that is all there is, this
    returns None -- the file is then not constant, but not stepped either.
    """
    points = _sorted_points(segment_results)
    if points is None:
        return None
    xs, ys = points

    isolated = [
        i for i in range(1, len(ys) - 1)
        if abs(ys[i - 1] - ys[i + 1]) <= tolerance_ms
        and abs(ys[i] - ys[i - 1]) > tolerance_ms
        and abs(ys[i] - ys[i + 1]) > tolerance_ms
    ]
    kept = [i for i in range(len(ys)) if i not in isolated]

    steps = [
        {
            "before_time_sec": xs[a],
            "after_time_sec": xs[b],
            "before_delay_ms": ys[a],
            "after_delay_ms": ys[b],
            "jump_ms": ys[b] - ys[a],
        }
        for a, b in zip(kept, kept[1:])
        if abs(ys[b] - ys[a]) > tolerance_ms
    ]
    # Jumps between stretches where the delay holds. When it moves between
    # every pair of windows there is no such stretch: that is a delay that
    # keeps changing (drift that is not steady enough for a line), not
    # jumps at specific points.
    if not steps or len(steps) == len(kept) - 1:
        return None

    return {
        # The delay before the first jump: applied first, like a constant one.
        "start_delay_ms": ys[kept[0]],
        "steps": steps,
        "total_jump_ms": sum(s["jump_ms"] for s in steps),
        "isolated_times_sec": [xs[i] for i in isolated],
    }


# The rate the dub is brought to before its speed and pitch are corrected
# together: asetrate sets a rate, so what it does depends on the one before.
# It only takes whole numbers; for the known conversions the rounding is 3 ms
# per hour at most.
_FIX_RATE = 48000


def _tempo_filter(drift: dict) -> str:
    """Corrects the speed and leaves the pitch alone."""
    return f"atempo={drift['atempo']:.6f}"


def _tempo_and_pitch_filter(drift: dict) -> str:
    """Corrects both at once, as playing the dub slower or faster does."""
    return (
        f"aresample={_FIX_RATE},asetrate={round(_FIX_RATE * drift['atempo'])},"
        f"aresample={_FIX_RATE}"
    )


def describe_speed_fix(drift: dict) -> tuple[str, str]:
    """(what to correct, the ffmpeg command that does it) for a dub that
    plays at another speed; see pitch.py."""
    if drift.get("pitch") == MOVED:
        what, audio_filter = "the speed and the pitch", _tempo_and_pitch_filter(drift)
    else:
        what, audio_filter = "the speed", _tempo_filter(drift)
    return what, f'ffmpeg -i dubbed -af "{audio_filter}" output'


def describe_pitch(drift: dict) -> str | None:
    """A sentence about the dub's pitch, or None when the speed difference is
    too small to hear it."""
    pitch = drift.get("pitch")
    if pitch is None:
        return None
    sounds = "higher" if drift["direction"] == "FASTER" else "lower"
    if pitch == MOVED:
        return f"It also sounds that much {sounds}: the pitch moved with the speed."
    if pitch == UNKNOWN:
        return (
            "The files share too little sound to tell whether the pitch moved too. If the "
            f"voices still sound {sounds} than they should once the speed is corrected, do it "
            f"again from the original dub with this filter: {_tempo_and_pitch_filter(drift)}"
        )
    return "Its pitch is right: only the speed changed."


def print_timebase_drift(drift: dict) -> None:
    heading("The dub plays at another speed")
    conversion = f": {drift['conversion']}" if drift.get("conversion") else ""
    say(
        f"The dub is {drift['percent']:.3f}% ({drift['ppm']} ppm) {drift['direction']} than "
        f"the reference{conversion}. The delay moves {drift['slope_ms_per_s']:+.3f} ms per "
        "second, so no single one corrects it."
    )
    pitch = describe_pitch(drift)
    if pitch is not None:
        echo()
        say(pitch)
    what, command = describe_speed_fix(drift)
    line = f" 1. Correct {what}: {command}"
    if len(line) > LINE_WIDTH:
        line = f" 1. Correct {what}:\n   {command}"
    echo(f"\n{line}")
    if "delay_after_tempo_ms" in drift:
        echo(f" 2. Then apply a delay of {drift['delay_after_tempo_ms']} ms")


def _ts(seconds: float) -> str:
    return ms_to_timestamp(int(round(seconds * 1000)))


def describe_start(progressive: dict) -> str:
    """What to do before any jump: the delay the file starts with."""
    return f"apply a delay of {progressive['start_delay_ms']:.0f} ms to the whole dub"


def describe_unsure(progressive: dict | None) -> list[str]:
    """A sentence for each jump whose place is not sure (see
    localization.unsure_stretch), numbered as they are listed."""
    if progressive is None:
        return []
    return [
        f"Jump {number} ({step['jump_ms']:+.0f} ms) could be anywhere between "
        f"{_ts(step['unsure_ref_sec'][0])} and {_ts(step['unsure_ref_sec'][1])} in the "
        "reference: the files share too little sound there to tell where. Find its place by hand."
        for number, step in enumerate(progressive["steps"], start=1)
        if "unsure_ref_sec" in step
    ]


def describe_step(step: dict) -> str:
    """One line saying what to do about a jump, once the start delay and the
    jumps before it are fixed: how much to insert into or cut from the dub,
    and where. From then on the dub runs in step with the reference up to
    the jump, so the point is given in reference time, with where it is in
    the original dub after it. Each comes with the span the jump can be
    anywhere in: the point is only the best guess within it. When what the
    dub lacks is a scene and not a pause ("patch"), the stretch of the
    reference to take is given instead of silence. Without a
    located point, the two windows the jump is between.
    """
    jump = step["jump_ms"]
    if "dub_sec" not in step:
        return (
            f"{jump:+.0f} ms somewhere between {_ts(step['before_time_sec'])} and "
            f"{_ts(step['after_time_sec'])} "
            f"({step['before_delay_ms']:.0f} -> {step['after_delay_ms']:.0f} ms)"
        )
    if step.get("patch"):
        what = (
            f"insert {abs(jump):.0f} ms of the reference "
            f"({_ts(step['ref_sec'])} - {_ts(step['ref_sec'] + jump / 1000)})"
        )
    elif step["action"] == "insert":
        what = f"insert {abs(jump):.0f} ms of silence"
    else:
        what = f"cut {abs(jump):.0f} ms"
    ref_first, ref_last = step["span_ref_sec"]
    dub_first, dub_last = step["span_dub_sec"]
    return (
        f"{what} at {_ts(step['ref_sec'])}, anywhere from {_ts(ref_first)} to {_ts(ref_last)} "
        f"(original dub: {_ts(step['dub_sec'])}, from {_ts(dub_first)} to {_ts(dub_last)})"
    )


def describe_change(step: dict) -> str:
    """One line for a jump known only from the two windows it is between, in
    two versions of a film: how much one of them lacks around there."""
    first, last = (_ts(step[key])[:-4] for key in ("before_time_sec", "after_time_sec"))
    who = "the dub lacks" if step["jump_ms"] > 0 else "the reference lacks"
    return f"{first} - {last}  {who} {abs(step['jump_ms']) / 1000:.1f} s"


def _jump_row(number: int, step: dict, ref_width: int) -> str:
    """The row of a located jump in the table of print_jumps()."""
    ref = _ts(step["ref_sec"])
    fix = "cut" if step["action"] == "cut" else "silence"
    if step.get("patch"):
        fix = "scene"
        ref += f" - {_ts(step['ref_sec'] + step['jump_ms'] / 1000)}"
    first, last = (sec - step["dub_sec"] for sec in step["span_dub_sec"])
    return (
        f"{number:>2} {fix:<7} {abs(step['jump_ms']):>7.0f} ms  {ref:<{ref_width}}  "
        f"{_ts(step['dub_sec'])}  {first:>+6.2f} {last:>+6.2f}"
    )


# What each kind of fix in the table means, in the order they are explained.
_FIXES = {
    "silence": "Silence: insert that much; the dub lacks a pause.",
    "scene": "Scene: insert that stretch of the reference, at the time it starts; silence "
             "would leave it mute. If you move the point, move the stretch as much. "
             "--patches writes the list as labels for Audacity.",
    "cut": "Cut: remove that much from the dub; the reference does not have it.",
}


def print_jumps(steps: list[dict]) -> None:
    """The jumps as a table, one row each, and what its columns mean. The
    same as describe_step() says, with the span as how far the point can
    move. A jump that could not be located has only the two windows it is
    between."""
    located = [step for step in steps if "dub_sec" in step]
    ref_width = 27 if any(step.get("patch") for step in located) else 16
    if located:
        header = (
            f"{'#':>2} {'Fix':<7} {'Amount':>10}  {'In the reference':<{ref_width}}  "
            f"{'Original dub':<12}  {'Can move (s)':>13}"
        )
        echo(f"\n{header}\n{'-' * len(header)}")
    fixes = set()
    for number, step in enumerate(steps, start=1):
        if "dub_sec" not in step:
            echo(f"{number:>2} {describe_step(step)}")
            continue
        row = _jump_row(number, step, ref_width)
        fixes.add(row.split()[1])
        echo(row)
    if not located:
        return
    echo()
    for fix, meaning in _FIXES.items():
        if fix in fixes:
            say(meaning)
    say("Original dub: its place in the file before any fix, the delay included; not the "
        "place to use once that is applied. Can move: how much earlier or later the point "
        "can go; any place in between fits.")


def print_versions(progressive: dict, versions: str) -> None:
    """Two versions as the windows alone show them (see api.two_versions)."""
    heading("Two different versions")
    say(f"{versions} No fixed delay corrects it: it usually has to be done by hand.")
    echo()
    say(f"At the first window the delay is {progressive['start_delay_ms']:.0f} ms. It changes "
        "between these times of the reference:")
    echo()
    for step in progressive["steps"]:
        echo(f"  {describe_change(step)}")
    echo()
    say("There can be more changes: only some windows of the files were compared. Add "
        "--versions for a guide to them, to check by hand: about where each one is, the "
        "scenes to take from the reference and what else does not match (on a long film it "
        "takes minutes).")


def print_progressive_delay(progressive: dict, versions: str | None = None) -> None:
    """versions: what tells two versions apart (see
    patches.describe_versions), when that is what the jumps are."""
    count = len(progressive["steps"])
    points = "one point" if count == 1 else f"{count} points"
    if versions:
        heading("Two different versions")
        say(f"{versions} The delay jumps at {points}: no fixed delay corrects it.")
    else:
        heading("The delay jumps")
        say(f"It jumps at {points}, {progressive['total_jump_ms']:+.0f} ms in all: no fixed "
            "delay nor tempo change corrects it.")
    if "start_delay_ms" in progressive:
        echo()
        say(f"First, {describe_start(progressive)}. Then fix each jump, in order, at its "
            "time in the reference:")
    print_jumps(progressive["steps"])
