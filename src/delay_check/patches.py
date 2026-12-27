"""The scenes only the reference has, as label files for an audio editor.

At a jump where the dub lacks something, silence is right only when what is
missing is a pause. When the reference has sound there (see
localization.needs_patch) that stretch has to be taken from the reference,
which is done by hand: these files say what to take and where to put it.

Two files, one per track, in the format Audacity imports as labels (start,
end and text, separated by tabs, in seconds), so each one is opened with its
own audio:

- NAME_patches_reference.txt: the stretch to take for each patch.
- NAME_patches_dub.txt: where each one goes, in the dub file as it is, before
  any edit; and, as a second label, the span that point can be anywhere in.
  Moving the point inside it moves the stretch to take by as much.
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
    reference does not, when some of it is as long as a scene."""
    if result.verdict is not Verdict.PROGRESSIVE:
        return None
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
    for patch in list_patches(result):
        name = f"Patch {patch['jump']}"
        length = patch["to_sec"] - patch["from_sec"]
        reference.append((
            patch["from_sec"], patch["to_sec"],
            f"{name}: {length:.3f} s, goes at {_ts(patch['at_sec'])} of the dub",
        ))
        first, last = patch["span_sec"]
        dub.append((max(first, 0.0), last, f"{name}: anywhere here"))
        dub.append((
            patch["at_sec"], patch["at_sec"],
            f"{name}: {length:.3f} s, from {_ts(patch['from_sec'])} of the reference",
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
