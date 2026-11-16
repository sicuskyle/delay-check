"""Builds a corpus of synthetic cases whose right answer is known by
construction, from one real reference/dubbed pair that is already in sync
(or off by a known constant delay). Only the dubbed side is edited, so every
case keeps the real-world difficulty of comparing two different language
tracks -- only music and effects are shared.

    python tools/make_synthetic.py --ref REF --dub DUB --out DIR
        [--base-delay-ms N] [--unrelated FILE ...]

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

# (name, verdict, edits, tempo)
# edits: (time_sec on the original dub, ms) -- ms > 0 inserts that much
# silence there, ms < 0 cuts that much audio starting there.
# tempo: atempo factor for the whole dub (> 1 plays it faster).
CASES = [
    ("constant_plus_350", "constant", [(0, 350)], None),
    ("constant_minus_1250", "constant", [(0, -1250)], None),
    ("constant_plus_4000", "constant", [(0, 4000)], None),
    ("drift_23976_to_25", "drift", [], 25 / (24000 / 1001)),
    ("drift_24_to_25", "drift", [], 25 / 24),
    ("drift_25_to_23976", "drift", [], (24000 / 1001) / 25),
    ("drift_23976_to_24", "drift", [], 24 / (24000 / 1001)),
]

# What the analysis should name each speed change (see drift.KNOWN_CONVERSIONS).
CONVERSIONS = {
    "drift_23976_to_25": "23.976 -> 25 fps",
    "drift_24_to_25": "24 -> 25 fps",
    "drift_25_to_23976": "25 -> 23.976 fps",
    "drift_23976_to_24": "23.976 -> 24 fps",
}

CASES += [
    ("progressive_one_200", "progressive", [(1200, 200)], None),
    ("progressive_one_1000", "progressive", [(1500, 1000)], None),
    ("progressive_three_mixed", "progressive",
     [(600, 500), (1500, -300), (2400, 1000)], None),
    ("progressive_offset_and_two", "progressive",
     [(0, 250), (900, 400), (2100, 700)], None),
]


def build_filter(edits: list[tuple[float, int]], tempo: float | None) -> str:
    """One filter graph: the dub is cut into pieces at each edit point and
    put back together with silence inserted or audio skipped there.
    """
    head = f"[0:a]aformat=sample_rates={SAMPLE_RATE}:channel_layouts=mono"
    if tempo is not None:
        head += f",atempo={tempo:.10f}"
    if not edits:
        return head + "[out]"

    pieces, silences = [], []
    pos = 0.0
    for t, ms in sorted(edits):
        if t > pos:
            pieces.append((pos, t))
        if ms > 0:
            pieces.append(("silence", ms / 1000))
            pos = max(pos, t)
        else:
            pos = max(pos, t) + (-ms) / 1000
    pieces.append((pos, None))

    trims = [p for p in pieces if p[0] != "silence"]
    parts = [head + f",asplit={len(trims)}" + "".join(f"[s{i}]" for i in range(len(trims)))]
    labels = []
    trim_index = 0
    for i, piece in enumerate(pieces):
        if piece[0] == "silence":
            parts.append(
                f"anullsrc=r={SAMPLE_RATE}:cl=mono,atrim=duration={piece[1]:.4f}[p{i}]"
            )
        else:
            start, end = piece
            bounds = f"start={start:.4f}" + (f":end={end:.4f}" if end is not None else "")
            parts.append(f"[s{trim_index}]atrim={bounds},asetpts=PTS-STARTPTS[p{i}]")
            trim_index += 1
        labels.append(f"[p{i}]")
    parts.append("".join(labels) + f"concat=n={len(labels)}:v=0:a=1[out]")
    return ";".join(parts)


def expected_for(verdict: str, edits, base_delay_ms: int) -> dict:
    """What the analysis should answer for a case. Steps are listed in dub
    time; the analysis measures them in reference time, so only their
    count and sizes are checked, not their exact position.
    """
    expected: dict = {"verdict": verdict}
    if verdict == "constant":
        expected["delay_ms"] = base_delay_ms - sum(ms for _, ms in edits)
        expected["tolerance_ms"] = 25
    elif verdict == "progressive":
        start = base_delay_ms - sum(ms for t, ms in edits if t == 0)
        expected["steps_ms"] = [-ms for t, ms in sorted(edits) if t > 0]
        expected["start_delay_ms"] = start
    return expected


def render(dub: Path, out_file: Path, edits, tempo) -> None:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(dub), "-filter_complex", build_filter(edits, tempo),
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
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cases = [{
        "name": "synthetic: untouched pair",
        "reference": args.ref.as_posix(),
        "dubbed": args.dub.as_posix(),
        "verdict": "constant",
        "delay_ms": args.base_delay_ms,
        "tolerance_ms": 25,
    }]

    for name, verdict, edits, tempo in CASES:
        out_file = args.out / f"{name}.flac"
        if out_file.is_file():
            print(f"[skip ] {out_file.name} already exists")
        else:
            print(f"[build] {out_file.name}", flush=True)
            render(args.dub, out_file, edits, tempo)
        case = {
            "name": f"synthetic: {name}",
            "reference": args.ref.as_posix(),
            "dubbed": out_file.as_posix(),
        }
        case.update(expected_for(verdict, edits, args.base_delay_ms))
        if tempo is not None:
            case["drift_percent"] = abs(tempo - 1) * 100
            case["conversion"] = CONVERSIONS[name]
        cases.append(case)

    for other in args.unrelated:
        cases.append({
            "name": f"synthetic: unrelated {other.name}",
            "reference": args.ref.as_posix(),
            "dubbed": other.as_posix(),
            "verdict": "unrelated",
        })

    manifest = args.out / "synthetic_cases.json"
    manifest.write_text(json.dumps({"cases": cases}, indent=2), encoding="utf-8")
    print(f"\n{len(cases)} cases written to {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
