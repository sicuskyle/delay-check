import argparse
import asyncio
import logging
import sys
from pathlib import Path

from delay_check import __version__
from delay_check.config import get_config, ConfigError
from delay_check.commons import heading, say
from delay_check.utils import (
    initialize, extension_lists, ms_to_seconds, ms_to_timestamp, sec_to_ms,
    check_file, get_sample_pair, discard_samples, clear_cache, format_size,
    FileValidationError, AudioProcessingError
)
from delay_check.api import run, Verdict
from delay_check.drift import (
    describe_unsure, print_jumps, print_progressive_delay, print_timebase_drift,
    print_versions,
)
from delay_check.fileinfo import FileInfo
from delay_check.localization import hard_to_notice, split_silent_dub
from delay_check.patches import (
    describe_patches, describe_versions, patch_paths, write_patches,
)
from delay_check.plan import PlanError, build_plan, default_plan_path, left_by_hand, write_plan
from delay_check.progress import Progress, clock


try:
    config = get_config()
except ConfigError as e:
    print(f"[ERROR] Configuration error: {e}")
    input('<press enter to exit>')
    sys.exit(1)


def get_file_data(ref_file: Path, dub_file: Path) -> tuple[FileInfo, FileInfo]:
    try:
        ref_file_info = check_file(ref_file, filetype="reference")
        dub_file_info = check_file(dub_file, filetype="dubbed")
        return ref_file_info, dub_file_info
    except (FileValidationError, AudioProcessingError) as e:
        logging.error(f"Error getting file data: {e}")
        raise


async def audio_samples(ref_file: FileInfo, dub_file: FileInfo):
    try:
        return await asyncio.to_thread(get_sample_pair, ref_file, dub_file)
    except AudioProcessingError as e:
        logging.error(f"Error generating audio samples: {e}")
        raise


def _span(stretch: dict, start: str = "start_sec", end: str = "end_sec") -> str:
    return (
        f"{ms_to_timestamp(sec_to_ms(stretch[start]))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch[end]))}"
    )


def _note(text: str, label: str = "Note") -> None:
    print()
    say(f"{label}: {text}")


def _report_drift(result) -> None:
    drift = result.drift
    print_timebase_drift(drift)
    if result.progressive is not None:
        # Edits on top of the speed difference.
        say("3. Then fix each jump, in order, at its time in the reference (sizes are for "
            "the corrected dub):")
        print_jumps(result.progressive["steps"])
    logging.info(
        "Timebase drift: %.3f%% (%s ppm) dub %s, slope %.3f ms/s",
        drift["percent"], drift["ppm"],
        drift["direction"].lower(), drift["slope_ms_per_s"],
    )


def _report_progressive(result) -> None:
    progressive = result.progressive
    if result.at_a_glance:
        print_versions(progressive, describe_versions(result))
    else:
        print_progressive_delay(progressive, describe_versions(result))
    logging.info(
        "Progressive delay: %d step(s), total %.0f ms",
        len(progressive["steps"]), progressive["total_jump_ms"],
    )


def _report_measured(result) -> None:
    """The three figures of a delay that is, or is close to, constant."""
    delay_ms = result.median_delay_ms
    print(f" Delay       {delay_ms} ms ({ms_to_seconds(delay_ms)} s)")
    print(f" Confidence  {result.confidence_percent} %")
    print(f" Windows     {len(result.correlated_delays)} of {len(result.segments)} correlated")


def _report_windows(segments: list[dict], delay_ms: int | None = None) -> None:
    """Every window given, and with delay_ms, how far each one is from it."""
    off = "" if delay_ms is None else f"  {'Off by':>10}"
    header = f" {'Window':<27}  {'Delay':>10}{off}  {'Score':>7}"
    print(f"\n{header}\n {'-' * (len(header) - 1)}")
    for segment in segments:
        off = "" if delay_ms is None else f"  {segment['Delay'] - delay_ms:>+7} ms"
        reliable = segment.get("Reliable", True)
        print(
            f" {_span(segment, 'StartSec', 'EndSec')}  {segment['Delay']:>7} ms{off}"
            f"  {segment['Score']:>6}%{'' if reliable else '  not correlated'}"
        )


def _report_result(result, dub_file_info: FileInfo):
    """Prints the verdict; returns the delay when it is constant."""
    verdict = result.verdict

    if verdict is Verdict.DRIFT:
        _report_drift(result)
        return None

    if verdict is Verdict.PROGRESSIVE:
        _report_progressive(result)
        return None

    if verdict is Verdict.UNRELATED:
        heading("No reliable delay found")
        say(
            f"Only {len(result.correlated_delays)} of {len(result.segments)} windows "
            "correlated. Either the files are not the same content, or they are very "
            "different versions (Director's Cut, extended, theatrical), with scenes added, "
            "removed or moved, or other music."
        )
        return None

    if verdict is Verdict.CONSTANT:
        heading("Constant delay")
        _report_measured(result)
        logging.info(f"Delay {result.median_delay_ms} file: {dub_file_info.path}")
        return result.median_delay_ms

    heading("The delay is not constant")
    _report_measured(result)
    limit = config.drift_tolerance["poor"]
    off = [
        s for s in result.segments
        if not s.get("Reliable", True) or abs(s["Delay"] - result.median_delay_ms) > limit
    ]
    if off:
        print(f"\n Windows more than {limit} ms off, or that did not correlate:")
        _report_windows(off, result.median_delay_ms)
    print()
    say(
        "Review those parts by hand. A steady drift and a delay in steps are already ruled "
        "out: part of the file differs (a replaced scene, other music), or too few windows "
        "correlated to confirm a single delay."
    )
    return None


def _report_isolated_windows(result) -> None:
    for window in result.isolated_windows:
        _note(
            f"the window {_span(window)} measured {window['delay_ms']} ms "
            f"({window['off_by_ms']:+d} ms off) while the windows on both sides agree. "
            "Usually a stretch with little shared sound (dialogue only, silence); check that "
            "part by hand."
        )


def _report_unmatched_edges(result) -> None:
    for edge in result.unmatched_edges:
        part = "intro" if edge["edge"] == "start" else "ending"
        _note(
            f"the {part} ({_span(edge)}) does not match: it likely differs between the files. "
            f"The result above does not cover it; check the {part} by hand."
        )


def _report_jumps_doubt(result) -> None:
    if result.jumps_doubt is not None:
        _note(
            f"do not apply these jumps as they are: {result.jumps_doubt}. "
            "The files may be different cuts (a Director's Cut, an extended version)."
        )


def _report_unsure(result) -> None:
    for text in describe_unsure(result.progressive):
        _note(f"{text[0].lower()}{text[1:]}")


def _report_differing(result) -> None:
    if result.differing and result.verdict is Verdict.PROGRESSIVE:
        _note("with the jumps above fixed, the reference still does not match at:")
        for stretch in result.differing:
            print(f"    {_span(stretch)}")
        say(
            "The content differs there (a replaced scene, other music) or a jump is missing; "
            "check those parts by hand."
        )
        return
    for stretch in result.differing:
        _note(
            f"{_span(stretch)} does not match at this delay: the content likely differs there "
            "(a replaced scene, other credits). The delay above does not cover it; check that "
            "part by hand."
        )


def _report_shifted(result) -> None:
    for stretch in result.shifted:
        side = "early" if stretch["off_ms"] > 0 else "late"
        advice = (
            "sound this little late is probably not noticeable."
            if hard_to_notice(stretch["off_ms"]) else "check it by hand."
        )
        _note(
            f"around {_span(stretch)} the dub plays {abs(stretch['off_ms'])} ms {side}, then "
            f"goes back to the delay above, which does not fix that part; {advice}"
        )


def _report_uncovered(result) -> None:
    for stretch in result.uncovered:
        before = "before the dub starts" if stretch["edge"] == "start" else "after the dub ends"
        _note(
            f"the reference has sound at {_span(stretch)}, {before}: once corrected, the dub is "
            "silent there. If it is a logo or an intro, add it to the dub by hand."
        )


def _report_leftover(result) -> None:
    for stretch in result.leftover:
        where = "before its first sound" if stretch["edge"] == "start" else "after its last sound"
        _note(
            f"the dub has sound at {_span(stretch, 'dub_start_sec', 'dub_end_sec')} "
            f"({_span(stretch)} once corrected) while the reference is still silent, {where}. "
            "Mute that part of the dub for a clean "
            f"{'start' if stretch['edge'] == 'start' else 'ending'}."
        )


def _report_silent_dub(result) -> None:
    lacking, minor = split_silent_dub(result.silent_dub)
    for stretch in lacking:
        _note(
            f"the reference has sound at {_span(stretch)} while the dub is silent. "
            + ("The dub lacks that part: add it by hand." if stretch["edge"] == "middle"
               else "If it is a recap, a logo or credits, add it to the dub by hand.")
        )
    for stretch in minor:
        _note(
            f"the reference has sound at {_span(stretch)} while the dub is silent. It does not "
            "affect the result; listen to that part if it matters.", label="Info",
        )


def _export_plan(result, ref_file_info: FileInfo, dub_file_info: FileInfo, plan_path: str) -> None:
    """Writes the plan for delay-sync (see plan.py), to plan_path or, when
    it is empty, next to the dub with its name."""
    print()
    try:
        plan = build_plan(result, ref_file_info, dub_file_info)
    except PlanError as e:
        say(str(e))
        return
    path = write_plan(plan, Path(plan_path) if plan_path else default_plan_path(dub_file_info))
    print(f" Plan written: {path}")
    print(f' Apply it with: delay-sync DUB --plan "{path}"')
    count = left_by_hand(plan)
    if count:
        say(f"{count} thing{'' if count == 1 else 's'} to do by hand: delay-sync lists "
            f"{'it' if count == 1 else 'them'} and writes nothing unless --template is added.")


def _export_patches(result, dub_file_info: FileInfo, folder: str) -> None:
    """Writes the scenes to take from the reference (see patches.py), to
    folder or, when it is empty, next to the dub."""
    print()
    if describe_patches(result) is None:
        print(" No patches: no jump is a scene only the reference has.")
        return
    paths = patch_paths(dub_file_info, Path(folder) if folder else None)
    write_patches(result, paths)
    print(f" What to take from the reference: {paths[0]}")
    print(f" Where it goes in the dub:        {paths[1]}")
    say("In Audacity: File > Import > Labels, one with each audio. With the start delay "
        "applied, use only those of the reference, in order: each one goes at the same time "
        "in the dub. Those of the dub are for the file as it is: work from the last one to "
        "the first.")
    beside = sum(1 for step in result.progressive["steps"] if step.get("beside"))
    if beside:
        say(f"{beside} patch{' cuts' if beside == 1 else 'es cut'} sound the dub lacks: the "
            "labels with \"also\" say what else to copy over it.")


async def delay_check():
    try:
        args = initargs()
    except (FileValidationError, AudioProcessingError) as e:
        print(f"\n[ERROR] {e}")
        return None
    except SystemExit:
        raise

    print(f"\n{config.app_name} {__version__}\n")

    try:
        ref_file_info, dub_file_info = get_file_data(args.reference, args.dubbed)

        print()
        with Progress() as progress:
            progress.stage("Extracting the audio...")
            ref_sample_path, dub_sample_path = await audio_samples(ref_file_info, dub_file_info)
            try:
                result = await run(
                    ref_sample_path, dub_sample_path,
                    on_window=progress.window, on_stage=progress.stage,
                    # Both are written from where each jump is.
                    versions_detail=(
                        args.versions or args.plan is not None or args.patches is not None
                    ),
                )
            finally:
                if not config.keep_cache:
                    discard_samples(ref_sample_path, dub_sample_path)
        print(f" Analyzed in {clock(progress.elapsed)}, {len(result.segments)} windows")

        if args.details:
            _report_windows(result.segments)
        delay = _report_result(result, dub_file_info)
        _report_isolated_windows(result)
        _report_jumps_doubt(result)
        _report_unsure(result)
        _report_unmatched_edges(result)
        _report_differing(result)
        _report_shifted(result)
        _report_uncovered(result)
        _report_leftover(result)
        _report_silent_dub(result)
        if args.plan is not None:
            _export_plan(result, ref_file_info, dub_file_info, args.plan)
        if args.patches is not None:
            _export_patches(result, dub_file_info, args.patches)
        print()
        return delay

    except (FileValidationError, AudioProcessingError) as e:
        print(f"\n[ERROR] Process failed: {e}")
        logging.error(f"Delay check failed: {e}")
        return None
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        logging.exception("Unexpected error during delay check")
        return None


def main():
    initialize()

    try:
        asyncio.run(delay_check())
    except KeyboardInterrupt:
        if sys.stderr:
            print("\nProcess aborted by user!")
        sys.exit(130)
    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")
        logging.exception("Fatal error")
        sys.exit(1)


def initargs() -> argparse.Namespace:
    """reference, dubbed, details, versions, plan and patches: plan is None without
    --plan, "" for --plan alone (next to the dub) and the path given
    otherwise; patches likewise, with a folder."""
    parser = argparse.ArgumentParser(
        prog="delay-check",
        usage=(
            "delay-check [reference] [dubbed] [--details]\n"
            "       delay-check [reference] [dubbed] --versions\n"
            "       delay-check [reference] [dubbed] --plan [FILE]\n"
            "       delay-check [reference] [dubbed] --patches [FOLDER]\n"
            "       delay-check --clear-cache   delete cached audio samples\n"
            "       delay-check -h              show full help"
        ),
        add_help=False,
        description=(
            f"{config.app_name}\n\n"
            "Tool to calculate audio delay between a reference track and a dubbed track.\n\n"
            "You can either:\n"
            "  • Process two audio files (reference + dubbed)\n"
            "  • Process two video files (reference + dubbed) "
            "(You will be asked if there is more than one audio track)\n\n"
            f"The analysis samples {config.segments_to_analyze} windows of "
            f"{config.segment_analysis_time_sec} seconds each, spread across the files."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  delay-check reference_audio.wav dubbed_audio.wav\n\n"
            "  delay-check reference_video.mkv dubbed_video.mkv\n\n"
            "  delay-check ref.dts dub.eac3 --plan\n"
            "    also writes dub.json, for: delay-sync dub.eac3 --plan dub.json\n\n"
            f"Supported formats: {', '.join(config.supported_extensions)}"
        )
    )

    parser.add_argument(
        "-v", "--version",
        action="version",
        version=f"%(prog)s {__version__}"
    )

    parser.add_argument(
        "-h", "--help",
        action="help",
        help="show full help"
    )

    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="delete the cached audio samples and exit"
    )

    parser.add_argument(
        "--details", action="store_true",
        help="also list every window: where it is, its delay and its score"
    )

    parser.add_argument(
        "--versions", action="store_true",
        help=(
            "when the files are two different versions (extended, theatrical), also\n"
            "look for each change: about where it is, the scenes to take from the\n"
            "reference and what else does not match. A guide to check by hand, as the\n"
            "two can also be mixed differently. Takes minutes on a long film; --plan\n"
            "and --patches do it too"
        )
    )

    parser.add_argument(
        "--plan", nargs="?", const="", metavar="FILE",
        help=(
            "after the files: also write a plan for delay-sync (the delay, each\n"
            "jump, what to mute and the reference's length) to FILE, or next to\n"
            "the dub with its name (dub.eac3 -> dub.json). Only for a constant\n"
            "or progressive delay"
        )
    )

    parser.add_argument(
        "--patches", nargs="?", const="", metavar="FOLDER",
        help=(
            "after the files: also write the scenes only the reference has, as two\n"
            "label files for Audacity (what to take from the reference and where\n"
            "it goes in the dub), to FOLDER or next to the dub"
        )
    )

    parser.add_argument(
        "reference", nargs="?", help="Reference audio or video file"
    )

    parser.add_argument(
        "dubbed", nargs="?", help="Dubbed audio or video file"
    )

    args = parser.parse_args()

    if args.clear_cache:
        removed, freed = clear_cache()
        print(f"Cache cleared: {removed} file(s), {format_size(freed)} freed.")
        sys.exit(0)

    REFERENCE = args.reference
    DUBBED = args.dubbed

    if not REFERENCE:
        parser.error("reference file not specified")

    if not DUBBED:
        parser.error("dubbed file not specified")

    for path, label in [(REFERENCE, "Reference"), (DUBBED, "Dubbed")]:
        org_path = Path(path)

        if not org_path.exists():
            parser.error(
                f'\n{label.upper()} file: "{org_path}" does not exist or is not valid!'
            )

        if org_path.suffix.lower() not in extension_lists("supported"):
            parser.error(
                f"{label}'s extension -> ({org_path.suffix}) is not supported!\n"
                f"Supported files: {', '.join(extension_lists('supported'))}"
            )

        if not org_path.is_file():
            parser.error(f'"{org_path}" is not a valid file')

    if args.patches and not Path(args.patches).is_dir():
        parser.error(f'the folder for --patches does not exist: "{args.patches}"')

    return args


if __name__ == "__main__":
    main()
