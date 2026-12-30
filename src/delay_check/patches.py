"""The scenes only the reference has, as label files for an audio editor.

At a jump where the dub lacks something, silence is right only when what is
missing is a pause. When the reference has sound there (see
localization.needs_patch) that stretch has to be taken from the reference,
which is done by hand: these files say what to take and where to put it.

The other jumps are in the files too (the pauses to fill with silence, and
what the dub has and the reference does not): without them everything after
would be off by as much.

Two files, one per track, in the format Audacity imports as labels (start,
end and text, separated by tabs, in seconds), so each one is opened with its
own audio:

- NAME_patches_reference.txt: the stretch to take for each patch. With the start
  delay applied and the jumps fixed in order, it goes at the same time in the dub.
- NAME_patches_dub.txt: where each one goes, in the dub file as it is, before
  any edit; and, as a second label, the span that point can be anywhere in.
  Moving the point inside it moves the stretch to take by as much.

A patch the reference goes on past with sound the dub lacks (see
localization.sound_beside) has one more label for each side: that part is
copied over the dub's, which only has background there, and moves nothing.
"""
from pathlib import Path

from delay_check.api import AnalysisResult, Verdict
from delay_check.fileinfo import FileInfo
from delay_check.localization import SCENE_JUMP_MS
from delay_check.utils import ms_to_timestamp, sec_to_ms


def _ts(seconds: float) -> str:
    return ms_to_timestamp(sec_to_ms(seconds))


def list_patches(result: AnalysisResult) -> list[dict]:
    """[{"jump", "from_sec", "to_sec", "at_sec", "span_sec"}] in order: the
    number of the jump, the stretch of the reference to take, and where in
    the dub as it is it goes."""
    if result.progressive is None:
        return []
    return [
        {
            "jump": number,
            "from_sec": step["ref_sec"],
            "to_sec": step["ref_sec"] + step["jump_ms"] / 1000,
            "at_sec": step["dub_sec"],
            "span_sec": step["span_dub_sec"],
        }
        for number, step in enumerate(result.progressive["steps"], start=1)
        if step.get("patch")
    ]


def describe_patches(result: AnalysisResult) -> str | None:
    """One sentence on how many jumps are scenes only the reference has, or
    None when there is none."""
    patches = list_patches(result)
    if not patches:
        return None
    total = len(result.progressive["steps"])
    seconds = sum(patch["to_sec"] - patch["from_sec"] for patch in patches)
    if len(patches) == total:
        which = "the jump is a scene" if total == 1 else f"all {total} jumps are scenes"
    else:
        numbers = ", ".join(f"#{patch['jump']}" for patch in patches)
        are = "is a scene" if len(patches) == 1 else "are scenes"
        which = f"{len(patches)} of the {total} jumps ({numbers}) {are}"
    return f"{which} the dub lacks and the reference has with sound, {_ts(seconds)} in all"


def describe_versions(result: AnalysisResult) -> str | None:
    """What makes the two files different versions of the same thing (an
    extended cut against a theatrical one), or None when all that moves the
    delay is pauses: the scenes the dub lacks, or what it has and the
    reference does not, when some of it is as long as a scene. When only the
    windows were looked at, how much each one lacks between them."""
    if result.verdict is not Verdict.PROGRESSIVE:
        return None
    if result.at_a_glance:
        jumps = [step["jump_ms"] / 1000 for step in result.progressive["steps"]]
        sides = [
            f"{who} at least {_ts(seconds)} {other}" for who, seconds, other in (
                ("lacks", sum(j for j in jumps if j > 0), "the reference has"),
                ("has", -sum(j for j in jumps if j < 0), "the reference lacks"),
            ) if seconds > 0
        ]
        return f"The dub {' and '.join(sides)}."
    parts = []
    patches = list_patches(result)
    if patches:
        seconds = sum(patch["to_sec"] - patch["from_sec"] for patch in patches)
        scenes = "a scene" if len(patches) == 1 else f"{len(patches)} scenes"
        parts.append(f"lacks {scenes} the reference has ({_ts(seconds)} in all)")
    cuts = [-step["jump_ms"] for step in result.progressive["steps"] if step["jump_ms"] < 0]
    if cuts and max(cuts) >= SCENE_JUMP_MS:
        parts.append(f"has {_ts(sum(cuts) / 1000)} the reference lacks")
    return f"The dub {' and '.join(parts)}." if parts else None


def label_files(result: AnalysisResult) -> tuple[str, str]:
    """The text of the two files: for the reference and for the dub."""
    reference, dub = [], []
    # On top of a frame-rate conversion the jumps' sizes are for the corrected
    # dub; its labels are on the file as it is.
    ratio = result.drift["ratio"] if result.verdict is Verdict.DRIFT else 1.0
    steps = result.progressive["steps"] if result.progressive is not None else []
    for number, step in enumerate(steps, start=1):
        if "dub_sec" not in step:
            continue
        begin, at = step["ref_sec"], step["dub_sec"]
        length = abs(step["jump_ms"]) / 1000
        first, last = step["span_dub_sec"]
        if step["jump_ms"] < 0:
            name = f"Cut {number}"
            reference.append((
                begin, begin, f"{name}: cut {length:.3f} s here, {_ts(at)} of the original dub",
            ))
            dub.append((max(first, 0.0), last, f"{name}: may start anywhere here"))
            dub.append((at, at + length / ratio, f"{name}: cut {length:.3f} s"))
            continue
        end = begin + length
        name = f"{'Patch' if step.get('patch') else 'Silence'} {number}"
        reference.append((
            begin, end, f"{name}: {length:.3f} s, goes at {_ts(at)} of the original dub",
        ))
        dub.append((max(first, 0.0), last, f"{name}: anywhere here"))
        source = f", from {_ts(begin)} of the reference" if step.get("patch") else ""
        dub.append((at, at, f"{name}: {length:.3f} s{source}"))
        for start, stop in step.get("beside", []):
            # The dub goes on at the same point once the patch is over.
            moved = begin if start < begin else end
            reference.append((
                start, stop, f"{name}: also copy this over the dub (replace, do not insert)",
            ))
            dub.append((
                max(at + (start - moved) / ratio, 0.0), at + (stop - moved) / ratio,
                f"{name}: also replace with the reference from {_ts(start)}",
            ))
    return tuple(
        "".join(f"{start:.6f}\t{end:.6f}\t{text}\n" for start, end, text in labels)
        for labels in (reference, dub)
    )


def patch_paths(dub_file: FileInfo, folder: Path | None = None) -> tuple[Path, Path]:
    """Where the two files go: folder, or next to the dub, with its name."""
    folder = Path(folder) if folder else dub_file.path.parent
    return tuple(
        folder / f"{dub_file.path.stem}_patches_{track}.txt" for track in ("reference", "dub")
    )


def write_patches(result: AnalysisResult, paths: tuple[Path, Path]) -> None:
    for path, text in zip(paths, label_files(result)):
        path.write_text(text, encoding="utf-8")
