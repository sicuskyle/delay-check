"""Builds a corpus of synthetic cases whose right answer is known by
construction, from one real reference/dubbed pair that is already in sync
(or off by a known constant delay). Only the dubbed side is edited, so every
case keeps the real-world difficulty of comparing two different language
tracks -- only music and effects are shared.

    python tools/make_synthetic.py --ref REF --dub DUB --out DIR
        [--base-delay-ms N] [--unrelated FILE ...] [--foreign FILE]

Writes the edited dubbed tracks to DIR as mono FLAC and a manifest
(DIR/synthetic_cases.json) in the format tools/regression.py reads. Files
that already exist are not rebuilt.

Sign convention (same as the analysis): a positive delay means the dubbed
content appears earlier than the reference. Inserting silence into the dub
makes it later, so it moves the expected delay down by that amount.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


SAMPLE_RATE = 48000

FOREIGN = "foreign"

# Where in the --foreign file inserted audio starts being taken from (past
# its own intro, so it is ordinary programme content).
FOREIGN_OFFSET_SEC = 600

# (name, verdict, edits, tempo)
# edits: (time_sec on the original dub, ms[, FOREIGN]) -- ms > 0 inserts that
# much silence there (or audio from --foreign when marked FOREIGN), ms < 0
# cuts that much audio starting there. A cut and a FOREIGN insert of the same
# length at the same time replace that stretch with other content.
# tempo: atempo factor for the whole dub (> 1 plays it faster).
CASES = [
    ("constant_plus_350", "constant", [(0, 350)], None),
    ("constant_minus_1250", "constant", [(0, -1250)], None),
    ("constant_plus_4000", "constant", [(0, 4000)], None),
    ("drift_23976_to_25", "drift", [], 25 / (24000 / 1001)),
    ("drift_24_to_25", "drift", [], 25 / 24),
    ("drift_25_to_23976", "drift", [], (24000 / 1001) / 25),
    ("drift_23976_to_24", "drift", [], 24 / (24000 / 1001)),
    # A PAL dub that also has 1 s of silence added at 25 min (dub time,
    # after the speed change): the speed and the jump at once.
    ("drift_and_jump", "drift", [(1500, 1000)], 25 / (24000 / 1001)),
    # The other way: a slowed-down dub with 1 s cut out of it.
    ("drift_slower_and_cut", "drift", [(1500, -1000)], (24000 / 1001) / 25),
]

# What the analysis should name each speed change (see drift.KNOWN_CONVERSIONS).
CONVERSIONS = {
    "drift_23976_to_25": "23.976 -> 25 fps",
    "drift_24_to_25": "24 -> 25 fps",
    "drift_25_to_23976": "25 -> 23.976 fps",
    "drift_23976_to_24": "23.976 -> 24 fps",
    "drift_and_jump": "23.976 -> 25 fps",
    "drift_slower_and_cut": "25 -> 23.976 fps",
}

CASES += [
    ("progressive_one_200", "progressive", [(1200, 200)], None),
    ("progressive_one_1000", "progressive", [(1500, 1000)], None),
    ("progressive_three_mixed", "progressive",
     [(600, 500), (1500, -300), (2400, 1000)], None),
    ("progressive_offset_and_two", "progressive",
     [(0, 250), (900, 400), (2100, 700)], None),
]

# Intros and endings that differ between the two tracks.
CASES += [
    # A distributor logo only on the dub: everything after it is later.
    ("intro_logo_5s", "constant", [(0, 5000, FOREIGN)], None),
    # A "previously on" recap only on the dub, longer than a window can see.
    ("intro_recap_75s", "constant", [(0, 75000, FOREIGN)], None),
    # Same length, different content (a dubbed opening song).
    ("intro_replaced_90s", "constant", [(0, -90000), (0, 90000, FOREIGN)], None),
    # The opening is shorter on the dub.
    ("intro_cut_20s", "progressive", [(40, -20000)], None),
    # Cold open, then the whole opening removed from the dub.
    ("intro_removed_90s", "progressive", [(60, -90000)], None),
    # Different end credits, same length, followed by 35 s both files share
    # (on a pair about 51:25 long, like the one the corpus is built from).
    ("outro_replaced_60s", "constant", [(2990, -60000), (2990, 60000, FOREIGN)], None),
    # Different end credits up to the end of the file, shorter than a
    # window: the last window still matches on what comes before them.
    ("outro_replaced_40s", "constant", [(3045, -40000), (3045, 40000, FOREIGN)], None),
]

# The dub silent for a while in the middle, everything else in place.
CASES += [
    ("silent_middle_15s", "constant", [(1800, -15000), (1800, 15000)], None),
]

# Where the dub should be reported as silent under sound of the reference.
# Only checked for the cases listed.
SILENT_DUB = {
    "silent_middle_15s": ["middle"],
}

# Which edges the analysis should report as not matching. Only checked for
# the cases listed. outro_replaced_60s is left out: with the same content
# right after the credits, its ending matches, and 60 s that do not match in
# the middle look just like a stretch with only dialogue.
UNMATCHED_EDGES = {
    "intro_logo_5s": [],
    "intro_recap_75s": [],
    "intro_replaced_90s": ["start"],
    "outro_replaced_40s": ["end"],
}

# How many stretches in the middle a constant case should point out as
# differing in content; 0 for every other constant case. A replaced intro or
# ending is already covered by its edge note.
DIFFERING = {
    "outro_replaced_60s": 1,
}


def build_filter(edits: list[tuple], tempo: float | None) -> str:
    """One filter graph: the dub is cut into pieces at each edit point and
    put back together with silence or foreign audio inserted, or audio
    skipped, there. Foreign audio comes from input 1, taken in order.
    """
    head = f"[0:a]aformat=sample_rates={SAMPLE_RATE}:channel_layouts=mono"
    if tempo is not None:
        head += f",atempo={tempo:.10f}"
    if not edits:
        return head + "[out]"

    pieces = []
    pos = 0.0
    # At the same time, cuts go before inserts so a replacement inserts
    # once the replaced stretch has been skipped.
    for t, ms, *kind in sorted(edits, key=lambda e: (e[0], e[1] > 0)):
        if t > pos:
            pieces.append(("dub", pos, t))
        if ms > 0:
            pieces.append((kind[0] if kind else "silence", ms / 1000))
            pos = max(pos, t)
        else:
            pos = max(pos, t) + (-ms) / 1000
    pieces.append(("dub", pos, None))

    dub_pieces = [p for p in pieces if p[0] == "dub"]
    foreign_pieces = [p for p in pieces if p[0] == FOREIGN]
    parts = [
        head + f",asplit={len(dub_pieces)}"
        + "".join(f"[s{i}]" for i in range(len(dub_pieces)))
    ]
    if foreign_pieces:
        parts.append(
            f"[1:a]aformat=sample_rates={SAMPLE_RATE}:channel_layouts=mono,"
            f"asplit={len(foreign_pieces)}"
            + "".join(f"[f{i}]" for i in range(len(foreign_pieces)))
        )
    labels = []
    dub_index = foreign_index = 0
    foreign_pos = FOREIGN_OFFSET_SEC
    for i, piece in enumerate(pieces):
        if piece[0] == "silence":
            parts.append(
                f"anullsrc=r={SAMPLE_RATE}:cl=mono,atrim=duration={piece[1]:.4f}[p{i}]"
            )
        elif piece[0] == FOREIGN:
            end = foreign_pos + piece[1]
            parts.append(
                f"[f{foreign_index}]atrim=start={foreign_pos:.4f}:end={end:.4f},"
                f"asetpts=PTS-STARTPTS[p{i}]"
            )
            foreign_pos = end
            foreign_index += 1
        else:
            _, start, end = piece
            bounds = f"start={start:.4f}" + (f":end={end:.4f}" if end is not None else "")
            parts.append(f"[s{dub_index}]atrim={bounds},asetpts=PTS-STARTPTS[p{i}]")
            dub_index += 1
        labels.append(f"[p{i}]")
    parts.append("".join(labels) + f"concat=n={len(labels)}:v=0:a=1[out]")
    return ";".join(parts)


def expected_for(verdict: str, edits, base_delay_ms: int) -> dict:
    """What the analysis should answer for a case. Steps are listed in dub
    time; the analysis measures them in reference time, so only their
    count and sizes are checked, not their exact position. Edits at the same
    time add up to one step (a replacement adds up to none).
    """
    expected: dict = {"verdict": verdict}
    by_time: dict[float, int] = {}
    for t, ms, *_ in edits:
        by_time[t] = by_time.get(t, 0) + ms
    if verdict == "constant":
        expected["delay_ms"] = base_delay_ms - sum(by_time.values())
        expected["tolerance_ms"] = 25
    elif verdict == "progressive" or (verdict == "drift" and by_time):
        # A drift with edits also has jumps, measured on top of the speed.
        expected["steps_ms"] = [-ms for t, ms in sorted(by_time.items()) if t > 0 and ms]
        expected["start_delay_ms"] = base_delay_ms - by_time.get(0, 0)
        # Where each jump is in the edited dub: its time in the original dub,
        # moved by every edit before it.
        expected["step_positions_dub_sec"] = [
            round(t + sum(other for when, other in by_time.items() if when < t) / 1000, 3)
            for t, ms in sorted(by_time.items()) if t > 0 and ms
        ]
    return expected


def render(dub: Path, out_file: Path, edits, tempo, foreign: Path | None) -> None:
    inputs = ["-i", str(dub)]
    if any(len(e) > 2 and e[2] == FOREIGN for e in edits):
        if foreign is None:
            raise SystemExit(f"{out_file.name} needs --foreign")
        inputs += ["-i", str(foreign)]
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        *inputs, "-filter_complex", build_filter(edits, tempo),
        "-map", "[out]", "-c:a", "flac", "-sample_fmt", "s16", str(out_file),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--dub", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-delay-ms", type=int, default=0,
                        help="known constant delay between --ref and --dub")
    parser.add_argument("--unrelated", type=Path, nargs="*", default=[],
                        help="audio from other titles, checked against --ref")
    parser.add_argument("--foreign", type=Path,
                        help="audio from another title, used for intros and endings "
                             "that differ (logos, recaps, other songs)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cases = [{
        "name": "synthetic: untouched pair",
        "reference": args.ref.as_posix(),
        "dubbed": args.dub.as_posix(),
        "verdict": "constant",
        "delay_ms": args.base_delay_ms,
        "tolerance_ms": 25,
        "differing": 0,
        "both_ways": True,
    }]

    for name, verdict, edits, tempo in CASES:
        out_file = args.out / f"{name}.flac"
        if out_file.is_file():
            print(f"[skip ] {out_file.name} already exists")
        else:
            print(f"[build] {out_file.name}", flush=True)
            render(args.dub, out_file, edits, tempo, args.foreign)
        case = {
            "name": f"synthetic: {name}",
            "reference": args.ref.as_posix(),
            "dubbed": out_file.as_posix(),
            # Swapping reference and dubbed must give the mirrored answer.
            "both_ways": True,
        }
        case.update(expected_for(verdict, edits, args.base_delay_ms))
        if name in UNMATCHED_EDGES:
            case["unmatched_edges"] = UNMATCHED_EDGES[name]
        if name in SILENT_DUB:
            case["silent_dub"] = SILENT_DUB[name]
        if verdict == "constant":
            case["differing"] = DIFFERING.get(name, 0)
        if tempo is not None:
            case["drift_percent"] = abs(tempo - 1) * 100
            case["conversion"] = CONVERSIONS[name]
            if "steps_ms" in case:
                # Jumps on top of a speed change are reported for the dub once
                # its tempo is corrected, which stretches them by the same
                # ratio. Their positions stay in the dub file as it is (the
                # edits were made after the speed change).
                case["steps_ms"] = [round(step * tempo) for step in case["steps_ms"]]
                at_start = sum(ms for t, ms, *_ in edits if t == 0)
                case["start_delay_ms"] = round(args.base_delay_ms - at_start * tempo)
        cases.append(case)

    for other in args.unrelated:
        cases.append({
            "name": f"synthetic: unrelated {other.name}",
            "reference": args.ref.as_posix(),
            "dubbed": other.as_posix(),
            "verdict": "unrelated",
            "both_ways": True,
        })

    manifest = args.out / "synthetic_cases.json"
    manifest.write_text(json.dumps({"cases": cases}, indent=2), encoding="utf-8")
    print(f"\n{len(cases)} cases written to {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
