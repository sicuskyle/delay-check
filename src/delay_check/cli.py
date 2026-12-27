import argparse
import asyncio
import logging
import sys
from pathlib import Path

from delay_check import __version__
from delay_check.config import get_config, ConfigError
from delay_check.commons import print_Title, print_subt, load_spinner
from delay_check.utils import (
    initialize, extension_lists, ms_to_seconds, ms_to_timestamp, sec_to_ms,
    check_file, get_sample_pair, discard_samples, clear_cache, format_size,
    FileValidationError, AudioProcessingError
)
from delay_check.api import run, Verdict
from delay_check.confidence import print_confidence_strategy
from delay_check.drift import describe_step, print_timebase_drift, print_progressive_delay
from delay_check.fileinfo import FileInfo
from delay_check.localization import hard_to_notice
from delay_check.patches import describe_patches, patch_paths, write_patches
from delay_check.plan import PlanError, build_plan, default_plan_path, write_plan


try:
    config = get_config()
except ConfigError as e:
    print(f"[ERROR] Configuration error: {e}")
    input('<press enter to exit>')
    sys.exit(1)


def get_file_data(ref_file: Path, dub_file: Path) -> tuple[FileInfo, FileInfo]:
    print_Title("Getting file information")
    try:
        ref_file_info = check_file(ref_file, filetype="reference")
        dub_file_info = check_file(dub_file, filetype="dubbed")
        return ref_file_info, dub_file_info
    except (FileValidationError, AudioProcessingError) as e:
        logging.error(f"Error getting file data: {e}")
        raise


async def audio_samples(ref_file: FileInfo, dub_file: FileInfo):
    print_Title("Generating samples", 55)

    print("""Description:
    A monophonic sample in .wav format will be
    generated from both audio files using ffmpeg
    (both extractions run in parallel):
    acodec {} and ar {}""".format(config.audio_codec, config.sample_rate))

    print_subt(" # FFmpeg > Generating Samples...", 55)
    try:
        return await load_spinner(
            get_sample_pair, ref_file, dub_file, message="Ref + Dub audio"
        )
    except AudioProcessingError as e:
        logging.error(f"Error generating audio samples: {e}")
        raise


def _report_drift(drift: dict) -> None:
    print_timebase_drift(drift)
    logging.info(
        "Timebase drift: %.3f%% (%s ppm) dub %s, slope %.3f ms/s",
        drift["percent"], drift["ppm"],
        drift["direction"].lower(), drift["slope_ms_per_s"],
    )


def _report_progressive(progressive: dict) -> None:
    print_progressive_delay(progressive)
    logging.info(
        "Progressive delay: %d step(s), total %.0f ms",
        len(progressive["steps"]), progressive["total_jump_ms"],
    )


def _report_result(result, dub_file_info: FileInfo):
    """Prints the verdict; returns the delay when it is constant."""
    verdict = result.verdict
    median_delay_ms = result.median_delay_ms
    reliable = f"{len(result.correlated_delays)}/{len(result.segments)}"

    if verdict is Verdict.DRIFT:
        _report_drift(result.drift)
        if result.progressive is not None:
            # Edits on top of the speed difference.
            print(" ### After the tempo correction and that delay, the delay still jumps")
            print(" ### (sizes are for the corrected dub; times in the reference):")
            for i, step in enumerate(result.progressive["steps"], start=1):
                print(f"    #{i}: {describe_step(step)}")
        print("\n No constant delay: the dub plays at a different speed.")
        return None

    if verdict is Verdict.PROGRESSIVE:
        _report_progressive(result.progressive)
        print(
            "\n No constant delay: the delay jumps at specific points rather "
            "than staying constant or drifting smoothly."
        )
        return None

    if verdict is Verdict.UNRELATED:
        print_subt("Warning: No confidence found in the correlation", 55, center=True)
        print(
            f"\n Windows that correlated: {reliable}\n"
            "\n Case: No reliable delay found between these audio files.\n"
            " Possible causes:\n"
            "  1. The audio files are not related content\n"
            "  2. Different cuts/versions (Director's Cut, Extended, Theatrical,\n"
            "    Unrated, etc.) with added/removed/reordered scenes or different music"
        )
        return None

    print_subt("### Delay Results ###", 55, center=True)
    print(f" ### Correlated windows: {reliable}")
    print(
        f" ### Estimated Delay: ({median_delay_ms} ms) "
        f"| ({ms_to_seconds(median_delay_ms)} Seconds)"
    )

    print_confidence_strategy()

    print_subt("### Confidence level ###", 55, center=True)
    if verdict is Verdict.CONSTANT:
        print(f" ### Delay: ({median_delay_ms} ms) (constant)")
        print(f" ### Confidence percentage: ({result.confidence_percent})")
        print("-" * 55)
        logging.info(f"Delay {median_delay_ms} file: {dub_file_info.path}")
        return median_delay_ms

    print(f" ### Delay: {median_delay_ms} ms (not constant)")
    print(f" ### Confidence percentage: ({result.confidence_percent})")
    print("-" * 55)
    if result.out_of_sync:
        print(f"\nDifferences > {config.drift_tolerance['poor']} ms found:\n")
        print("Segment # | Delay     | Drift")
        print("-" * 55)
        for segment in result.out_of_sync:
            idx = segment.get('segment_index')
            delay = segment.get('delay_found')
            drift_amount = segment.get('drift_amount')
            print(f"    #{idx:<5} | {delay:>6}ms | {drift_amount:>6} ms")
    print("\nRecommendation: Visually review the audio files")
    print(
        "\nPossible causes (steady drift and stepped delay already ruled out):\n"
        "  1. Part of the file differs in content (a replaced or re-edited\n"
        "     scene, different music)\n"
        "  2. Too few windows correlated to confirm a single delay"
    )
    return None


def _report_isolated_windows(result) -> None:
    for window in result.isolated_windows:
        span = (
            f"{ms_to_timestamp(sec_to_ms(window['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(window['end_sec']))}"
        )
        print(
            f"\n Note: the window {span} measured {window['delay_ms']} ms "
            f"({window['off_by_ms']:+d} ms off) while the windows on both sides agree.\n"
            " Usually a stretch with little shared sound (dialogue only, silence);\n"
            " check that part by hand."
        )


def _report_unmatched_edges(result) -> None:
    for edge in result.unmatched_edges:
        part = "intro" if edge["edge"] == "start" else "ending"
        span = (
            f"{ms_to_timestamp(sec_to_ms(edge['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(edge['end_sec']))}"
        )
        print(
            f"\n Note: the {part} ({span}) does not match: it likely differs "
            f"between the files.\n"
            f" The result above does not cover it; check the {part} by hand."
        )


def _report_jumps_doubt(result) -> None:
    if result.jumps_doubt is not None:
        print(
            f"\n Note: do not apply these jumps as they are: {result.jumps_doubt}.\n"
            " The files may be different cuts (a Director's Cut, an extended version)."
        )


def _report_patches(result) -> None:
    patches = describe_patches(result)
    if patches is not None:
        print(
            f"\n Note: {patches}.\n"
            " Silence would leave them mute: take each one from the reference, at the times\n"
            " given with the jump. --patches writes them as labels for Audacity."
        )


def _report_differing(result) -> None:
    if result.differing and result.verdict is Verdict.PROGRESSIVE:
        print("\n Note: with the jumps above fixed, the reference still does not match at:")
        for stretch in result.differing:
            print(
                f"    {ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
                f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}"
            )
        print(
            " The content differs there (a replaced scene, other music) or a jump is\n"
            " missing; check those parts by hand."
        )
        return
    for stretch in result.differing:
        span = (
            f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}"
        )
        print(
            f"\n Note: {span} does not match at this delay: the content likely differs\n"
            " there (a replaced scene, other credits). The delay above does not cover it;\n"
            " check that part by hand."
        )


def _report_shifted(result) -> None:
    for stretch in result.shifted:
        span = (
            f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}"
        )
        side = "early" if stretch["off_ms"] > 0 else "late"
        advice = (
            "\n sound this little late is probably not noticeable."
            if hard_to_notice(stretch["off_ms"]) else "\n check it by hand."
        )
        print(
            f"\n Note: around {span} the dub plays {abs(stretch['off_ms'])} ms {side},\n"
            f" then goes back to the delay above, which does not fix that part;{advice}"
        )


def _report_uncovered(result) -> None:
    for stretch in result.uncovered:
        before = "before the dub starts" if stretch["edge"] == "start" else "after the dub ends"
        span = (
            f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}"
        )
        print(
            f"\n Note: the reference has sound at {span}, {before}: once corrected,\n"
            " the dub is silent there. If it is a logo or an intro, add it to the dub\n"
            " by hand."
        )


def _report_leftover(result) -> None:
    for stretch in result.leftover:
        where = "before its first sound" if stretch["edge"] == "start" else "after its last sound"
        dub = (
            f"{ms_to_timestamp(sec_to_ms(stretch['dub_start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(stretch['dub_end_sec']))}"
        )
        corrected = (
            f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}"
        )
        print(
            f"\n Note: the dub has sound at {dub} ({corrected} once corrected) while the\n"
            f" reference is still silent, {where}. Mute that part of the dub for a clean\n"
            f" {'start' if stretch['edge'] == 'start' else 'ending'}."
        )


def _report_silent_dub(result) -> None:
    for stretch in result.silent_dub:
        span = (
            f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}"
        )
        print(
            f"\n Info: the reference has sound at {span} while the dub is\n"
            " silent. It does not affect the result; listen to that part if it matters."
        )


def _export_plan(result, ref_file_info: FileInfo, dub_file_info: FileInfo, plan_path: str) -> None:
    """Writes the plan for delay-sync (see plan.py), to plan_path or, when
    it is empty, next to the dub with its name."""
    print_subt("### Plan for delay-sync ###", 55, center=True)
    try:
        plan = build_plan(result, ref_file_info, dub_file_info)
    except PlanError as e:
        print(f" {e}")
        return
    path = write_plan(plan, Path(plan_path) if plan_path else default_plan_path(dub_file_info))
    print(f" Plan written: {path}")
    print(f' Apply it with: delay-sync DUB --plan "{path}"')


def _export_patches(result, dub_file_info: FileInfo, folder: str) -> None:
    """Writes the scenes to take from the reference (see patches.py), to
    folder or, when it is empty, next to the dub."""
    print_subt("### Patches from the reference ###", 55, center=True)
    if describe_patches(result) is None:
        print(" No patches: no jump is a scene only the reference has.")
        return
    paths = patch_paths(dub_file_info, Path(folder) if folder else None)
    write_patches(result, paths)
    print(f" What to take from the reference: {paths[0]}")
    print(f" Where it goes in the dub:        {paths[1]}")
    print(" In Audacity: File > Import > Labels, one with each audio. Those of the dub are\n"
          " for the file as it is: work from the last one to the first.")


async def delay_check():
    try:
        ref_file, dub_file, plan_path, patches_folder = initargs()
    except (FileValidationError, AudioProcessingError) as e:
        print(f"\n[ERROR] {e}")
        return None
    except SystemExit:
        raise

    print(f"\nStarting {config.app_name} {__version__}")

    try:
        ref_file_info, dub_file_info = get_file_data(ref_file, dub_file)

        ref_sample_path, dub_sample_path = await audio_samples(ref_file_info, dub_file_info)

        try:
            result = await run(ref_sample_path, dub_sample_path)
        finally:
            if not config.keep_cache:
                discard_samples(ref_sample_path, dub_sample_path)

        delay = _report_result(result, dub_file_info)
        _report_isolated_windows(result)
        _report_jumps_doubt(result)
        _report_patches(result)
        _report_unmatched_edges(result)
        _report_differing(result)
        _report_shifted(result)
        _report_uncovered(result)
        _report_leftover(result)
        _report_silent_dub(result)
        if plan_path is not None:
            _export_plan(result, ref_file_info, dub_file_info, plan_path)
        if patches_folder is not None:
            _export_patches(result, dub_file_info, patches_folder)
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
        result = asyncio.run(delay_check())
        if result is not None:
            print_subt("Process completed successfully.", 55, center=True)
        else:
            print_subt("Process completed with warnings.", 55, center=True)
    except KeyboardInterrupt:
        if sys.stderr:
            print("\nProcess aborted by user!")
        sys.exit(130)
    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")
        logging.exception("Fatal error")
        sys.exit(1)


def initargs() -> tuple[str, str, str | None, str | None]:
    """(reference, dubbed, plan, patches): plan is None without --plan, ""
    for --plan alone (next to the dub) and the path given otherwise; patches
    likewise, with a folder."""
    parser = argparse.ArgumentParser(
        prog="delay-check",
        usage=(
            "delay-check [reference] [dubbed]\n"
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

    return REFERENCE, DUBBED, args.plan, args.patches


if __name__ == "__main__":
    main()
