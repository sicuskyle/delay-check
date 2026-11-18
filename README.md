# Delay Check

Tool to calculate the time offset (delay) between two audio files, ideal for synchronization.

## Features

- **Precise delay detection**: Uses audio fingerprints (MFCC) and multi-channel cross-correlation with overlap normalization and sub-frame interpolation
- **One verdict, with what to do**: constant delay, timebase drift, progressive (stepped) delay, not constant, or unrelated content
- **Frame-rate conversion detection**: Recognizes 23.976/24/25 fps conversions, names them and gives the exact `atempo` plus the delay left after it
- **Multi-window validation**: Analyzes delay consistency over time across evenly spaced windows (at least 8, and at most 5 minutes apart), ignoring windows that measured nothing
- **Trend tracking and wide search**: Follows the delay from window to window and searches up to 4 minutes around windows that do not fit, so recaps or removed intros are still found
- **Jump localization**: For a stepped delay, gives the start delay and, for each jump, how much to insert or cut and where, located by alignment rather than by looking for silence
- **Intro and ending check**: Points out when the intro or the ending does not match (a dubbed opening song, other credits), even when it covers only part of the window at the edge
- **Content check**: With a constant delay, points out stretches in the middle whose content differs (a replaced scene, other credits)
- **Odd windows pointed out**: A single window slightly off (a stretch with only dialogue) is reported for review instead of breaking a constant delay
- **Symmetric**: Swapping reference and dubbed gives the mirrored answer
- **Multi-format support**: Works with audio and video files
- **Track selection**: Interactive handling of multiple audio tracks
- **Flexible configuration**: All parameters adjustable via JSON
- **Logging**: Detailed logging of all operations
- **Robust error handling**: Specific exceptions and clear messages

## Installation

### Requirements

- Python 3.10 or higher
- **FFmpeg**: Required for audio extraction and conversion


### From the repository

```bash
git clone <repository-url>
cd delay-check

# Editable installation (recommended for development)
pip install -e .

# Or direct installation
pip install .
```

### Verify installation

```bash
delay-check --help
# or
python -m delay_check --help
```

### System dependencies

**Windows:**
- Download FFmpeg from [ffmpeg.org](https://ffmpeg.org/download.html)
- Add it to your system PATH

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

## Usage

### Basic syntax

```bash
delay-check <reference_file> <dubbed_file>
```

Or as a Python module:

```bash
python -m delay_check <reference_file> <dubbed_file>
```

### Examples

```bash
# Compare two audio files
delay-check original.wav dubbed.wav

# Compare two videos
delay-check original.mkv dubbed.mkv

# The program will ask to select the audio track if there are multiple
```

### Graphical interface

The GUI is optional and runs the same analysis as the CLI. It needs the `gui` extra (PySide6 and pyqtgraph):

```bash
pip install -e ".[gui]"

delay-check-gui
# or
python -m delay_check.gui
```

Pick or drag in the reference and dubbed files, choose the audio track if a file has several, and press **Analyze**. While it runs, the bar follows the windows, and the status line names each stage without windows (the frame-rate check before them; locating the jumps and checking the content after them) with a busy bar. The same button cancels it; closing the window cancels it too. The result is a checklist of the three diagnoses (constant delay, timebase drift, progressive delay), each tagged as detected or not, with the details below: the frame-rate conversion and `atempo` for a drift, the start delay and each located jump for a progressive delay, and a note for a window slightly off or an intro or ending that does not match.

After an analysis, **Details...** opens a separate window. At the top, the **Whole audio** section has its own one-row list (span, constant delay, confidence and correlated windows) and compares the two complete files; below it is the list of analyzed windows (start, end, delay, score, whether it counts as correlated and whether it was retried), and selecting one compares just that window. Either way the waveforms appear in the same place at the bottom, reference above dubbed. **Compare as is** shows them as they are in the files and **Compare with measured delay** shifts the dubbed audio by the delay: the window's own for a window, the constant delay for the whole audio (not offered when no constant delay was found). Scroll to zoom and drag to move; both waveforms move together.

The **Settings** section at the bottom has the cache options: whether to keep the extracted audio between runs, and a button to clear it.

### Audio cache

Before analyzing, each file's audio track is extracted to a WAV sample in the system temp directory (`delay_check` folder). By default those samples are kept, so analyzing the same file again skips the extraction.

```bash
# Delete every cached sample
delay-check --clear-cache
```

Set `application.keep_cache` to `false` to delete the samples as soon as each analysis ends instead.

### Supported formats

**Video containers:** `.mkv`, `.mp4`, `.mka`, `.m4a`

**Audio files:** `.wav`, `.eac3`, `.e-ac3`, `.ac3`, `.ec3`, `.aac`, `.dts`, `.dtshd`, `.flac`, `.thd`, `.mp3`

## Configuration

The `config.json` file inside the package allows you to customize all program parameters.

### Main parameters

- **`application.keep_cache`**: Keep extracted audio samples in the temp directory between runs (`true` by default)
- **`application.segment_analysis_time_sec`**: Duration of each analysis window in seconds (60 by default)
- **`application.confidence_threshold`**: Minimum correlation score for a window to count as individually correlated (20 by default)
- **`application.drift_tolerance_ms`**: Delay tolerances in ms. `excellent` (25) is how close two windows must be to agree; `poor` (100) is the most a window can differ and still count as in sync, and above it neighbouring windows count as a jump. All four tiers set the confidence penalties
- **`audio_processing.sample_rate`**: Sampling frequency for processing (44100 Hz by default)
- **`audio_processing.mfcc.n_mfcc`**: Number of MFCC coefficients for audio fingerprinting (13 by default)
- **`confidence_scoring.base_confidence`**: Initial confidence score before comparing windows (20 by default)
- **`confidence_scoring.segments_to_analyze`**: The fewest windows sampled across the file, however short it is (8 by default)
- **`confidence_scoring.window_spacing_sec`**: Longer files get more windows, at most this far apart (300 s by default; 0 keeps exactly `segments_to_analyze`)
- **`confidence_scoring.constant_confidence_percent`**: Confidence at or above which the delay is reported as constant (95 by default)
- **`confidence_scoring.penalty_factors`**: Score multipliers for each drift-tolerance range
- **`correlation.min_overlap_frames`**: Minimum overlapping frames required for a lag to be considered (10 by default)
- **`correlation.min_overlap_fraction`**: Minimum overlap as a fraction of the shorter window (0.15 by default)
- **`correlation.row_std_floor_ratio`**: Relative floor used to discard silent/degenerate MFCC rows (0.01 by default)

## Regression corpus

`tools/regression.py` runs the analysis over your own real file pairs and checks each result against the verdict you recorded for it (`constant`, `drift`, `progressive`, `not_constant` or `unrelated`). A case can also give the expected delay (`delay_ms`, `tolerance_ms`), the size of each jump (`steps_ms`) and where it is in the dub (`step_positions_dub_sec`, which must fall inside the reported span), the drift (`drift_percent`, `conversion`) and which edges should not match (`unmatched_edges`) and how many stretches should differ in content (`differing`). Run it before and after changing thresholds or the correlation:

```bash
cp tools/regression_cases.example.json tools/regression_cases.json   # then edit it
python tools/regression.py
```

It needs the real media, so it is not part of the test suite or CI, and `tools/regression_cases.json` is not versioned.

### Synthetic cases

`tools/make_synthetic.py` builds cases whose answer is known by construction from one real reference/dubbed pair that is already in sync. Only the dubbed side is edited with FFmpeg, so each case keeps the real difficulty of comparing two different languages:

- constant offsets (+350, -1250, +4000 ms)
- frame-rate conversions (23.976 -> 25, 24 -> 25, 25 -> 23.976, 23.976 -> 24), and one with 1 s of silence added on top
- jumps (one of 200 ms, one of 1000 ms, several mixed)
- intros and endings: a 5 s logo, a 75 s recap, a replaced opening, an opening cut by 20 s, a 90 s opening removed, replaced end credits (to the end of the file, and followed by content both share)
- unrelated audio

```bash
python tools/make_synthetic.py --ref ref.eac3 --dub dub.eac3 --out synthetic/ \
    --base-delay-ms -10 --unrelated other.eac3 --foreign other.eac3
python tools/regression.py synthetic/synthetic_cases.json
```

Every synthetic case is also run with reference and dubbed swapped (`both_ways`), so negative and positive delays, jumps both ways, and faster and slower dubs are all covered from one pair.

`--base-delay-ms` is the delay the untouched pair already has, `--unrelated` adds files from other titles as unrelated cases, and `--foreign` is the audio used for logos, recaps and replaced openings.

## How it works

### Phase 0: Frame-rate conversion check
A dub converted between 23.976, 24 and 25 fps plays about 4% faster or slower, which moves the delay by seconds inside a single 60 s window and blurs the correlation until nothing can be measured. Before the windows, the tool tries each conversion (25/23.976, 23.976/25, 25/24, 24/25) on three probe windows, with the dub stretched back to the reference's speed. The right one stands out clearly: on real material it scores around 50, against 10-15 for the rest. It is applied when it scores at least 1.5 times the unconverted read and clears `confidence_threshold`. Smaller differences (24 vs 23.976, 0.1%) barely affect one window and are measured in Phase 2. The 15 probes (five speeds, three windows each) are independent and run four at a time in threads.

### Phase 1: Window analysis
1. Places evenly spaced windows of 60 seconds across the shared duration: at least 8 (`segments_to_analyze`), and enough that they are at most 5 minutes apart (`window_spacing_sec`), so a 2-hour film gets 24. The first window starts at 0 and the last ends at the end of the file.
2. Reads the dub where the speed found in Phase 0 puts the reference's content, and stretches it back before correlating.
3. Computes MFCC fingerprints and correlates them (per-coefficient z-score, overlap normalization, parabolic sub-frame peak refinement). Every delay is reported at the middle of its window, in reference time.
4. Follows the delay trend from the windows that cleared `confidence_threshold`. A window that does not correlate, or leaves the trend by more than 20% of the window's length, is measured again:
   - first **where the trend puts it**; if that matches, it is kept;
   - otherwise (or when there is no trend yet) with a **wide search**: up to 240 s of dub on each side of where it should be, counting only positions where the whole reference window lies inside the dub. The better read is kept. This is what finds recaps or removed openings, which move everything after them by more than the ~50 s a single window can see.

   The trend comes first because content that repeats (the same music cue minutes later) can outscore the right match in a wide search.
5. Keeps every read inside the files.

### Phase 2: Verdict
1. **Reliable windows**: a window counts when its score clears `confidence_threshold`, or when another window landed on the same delay (within 25 ms). Unrelated audio puts each window's peak somewhere random, so windows that are neither are left out of everything below.
2. **Drift** if a frame-rate conversion was found in Phase 0. The conversion is taken out of every window (between 25/23.976 and 25/24, only 0.1% apart, the one that leaves the flattest rest). If the rest is flat, the delays are fitted to a line for the exact speed, `atempo` and the delay left after it. If it still jumps, the dub was also edited: the jumps are reported on top of the conversion, sized for the dub once its tempo is corrected.
3. **Unrelated** if fewer than 3 windows are reliable.
4. **Constant** if all reliable windows are within 100 ms of their median, they are at least half of the windows, and the confidence score reaches `constant_confidence_percent`. A single window up to 250 ms off, with the windows on both sides agreeing, does not prevent it; it is reported for review instead (a stretch with only dialogue and no shared music or effects can line up the two languages' syllables 100-200 ms off).
5. **Drift** (small, no conversion) if the reliable windows lie on a line, each one within 100 ms of it, the line moves by more than 100 ms across the file, and every interval moves by what the slope predicts.
6. **Progressive** if neighbouring reliable windows jump by more than 100 ms and there is at least one stretch where the delay holds. A single window that leaves the delay while the windows on both sides agree is not a jump.
7. **Not constant** otherwise: a delay exists, but part of the file leaves it without following a pattern.

Thresholds are in milliseconds, not milliseconds per second, so the verdict does not depend on how long the file is or how far apart the windows are.

### Phase 3: Locating the jumps
For a progressive delay, each jump is first known only to lie between two windows minutes apart. It is then located by **alignment, not by looking for silence**: a jump can sit between two scenes that run straight into each other, with no pause at all. Before the jump the reference matches the dub moved by the delay before it (A); after it, by the delay after it (B).

1. **Bisection**: a 20 s probe in the middle of the bracket says whether that point still matches A or already matches B, until the bracket is 40 s wide. A probe that matches neither (only dialogue, silence) is moved a little to either side.
2. **Frame by frame**: over what is left, the reference is compared with the dub moved by A and with the dub moved by B, one MFCC frame (~12 ms) at a time, and the jump is placed where the reference stops matching A better and starts matching B better. When the dub lacks part of the reference (a positive jump), that missing stretch matches neither and is left out of the comparison. Silence is counted for what it is: silence on one side against clearly louder sound on the other is a mismatch, and silence on both says nothing. Otherwise the pause between two scenes that only one file has "matches" the quiet ambience in the other and puts the jump seconds off.
3. **Span**: where the reference around the point matches neither alignment, the point could be anywhere there. The tool then reports the whole stretch and marks the point as approximate.

On top of a frame-rate conversion the same search runs on the dub with its tempo corrected: it is read at the converted speed and its MFCC frames are stretched back, as the analysis windows do.

On the synthetic corpus, both ways, every real jump point falls inside the reported span, and most are within 0.05 s of it. On a real episode with five pauses added to the reference, the points land within 0.5 s of where they should be (checked on the spectrograms), three of them right on it.

## Interpreting results

### Verdicts

| Verdict | What it means | What to do |
|---|---|---|
| `constant` | One delay holds for the whole file | Apply that delay |
| `drift` | The dub plays at a different speed | Apply the suggested `atempo`, then the delay left after it |
| `progressive` | The delay jumps at specific points | At each point given, insert into the dub (positive jump) or cut from it (negative jump) |
| `not_constant` | A delay exists, but part of the file leaves it | Review the listed windows by hand |
| `unrelated` | No delay could be established | The files are not the same content, or are very different cuts |

### Correlation score
- **Above `confidence_threshold`** (20 by default): good correlation for that window.
- **Below it**: the window still counts if another window found the same delay. Real dubbed content (different dialogue, shared music and effects) often scores well below 100% per window even when the match is correct.

### Confidence level
- Computed over the reliable windows only, against their median delay.
- Starts at 20 points; the other 80 are shared among the windows, each multiplied by `1.0`, `0.95`, `0.85`, `0.70` or `0.0` depending on how far it is from the median (25 / 50 / 75 / 100 ms / more).
- **>= 95%** is needed for a constant delay.

### Timebase drift
When the dub plays at a different speed, the tool reports it instead of a delay:

```
### Timebase drift Detected ###
 ### Dubbed is 4.271% (42709 ppm) FASTER than reference
 ### Matches a frame-rate conversion: 23.976 -> 25 fps
 ### Delay slope: +40.960 ms per second
 ### Recommendation: apply tempo correction, not a fixed offset
 ### Suggested: ffmpeg -i dubbed -af "atempo=0.959040" output
 ### Then apply a delay of -19 ms
```

- **Sign convention**: a growing positive delay means the dubbed content comes earlier over time, so the dubbed is **faster**; a falling one means it is **slower**.
- **Units**: `%` of speed difference and `ppm` (parts per million; 1% = 10,000 ppm).
- **Conversion**: named when the speed is within 0.03% of 23.976 -> 25, 25 -> 23.976, 24 -> 25, 25 -> 24, 23.976 -> 24 or 24 -> 23.976 fps.
- **Fix**: a single delay cannot correct this. Slow down or speed up the dub with the suggested `atempo`, then apply the delay given after it.
- **Edits on top of the conversion**: when the dub was also edited, the jumps follow, sized for the corrected dub and located like those of a progressive delay (Phase 3), on the dub with its tempo corrected. Where each one is in the untouched dub follows in brackets:

```
 ### Then apply a delay of -17 ms
 ### After the tempo correction and that delay, the delay still jumps
 ### (sizes are for the corrected dub; times in the reference):
    #1: cut 1041 ms at 00:26:04.020 (original dub: 00:24:59.977), approximate: anywhere between 00:26:03.219 and 00:26:04.508
```

### Intros and endings
Intros and endings are where the two tracks most often differ. How each case comes out:

| Case | Verdict |
|---|---|
| Same intro on both | `constant` |
| Extra content at the start of one (logo, recap), any length up to ~4 min | `constant`, with that delay |
| Intro of the same length but different content (dubbed opening song) | `constant`, plus a note that the intro does not match |
| Intro shorter, longer or removed on one side | `progressive`, with the jump between the first and second windows |
| The same at the end (other credits, a preview of the next episode) | As above, for the last window |

When the first or last window measures nothing while the one next to it does, the tool adds:

```
 Note: the intro (00:00:00.000 - 00:01:00.000) does not match: it likely differs between the files.
 The result above does not cover it; check the intro by hand.
```

A window over different credits shorter than itself can still match on the rest. So when the edge window does measure, the outermost 20 s both files have content in are also probed at that window's delay; if they do not match (and are not silent on both sides), the same note is given for those 20 s. This is not done on top of a frame-rate conversion.

### Content that differs in the middle
With a constant delay, the whole file is also swept with 20 s probes at that delay, so a replaced scene or other credits followed by content both files share are pointed out too:

```
 Note: 00:50:00.000 - 00:50:40.000 does not match at this delay: the content likely differs
 there (a replaced scene, other credits). The delay above does not cover it;
 check that part by hand.
```

A probe's score alone cannot tell other content from a stretch with only dialogue, which in two languages does not match either (on real pairs, for up to two minutes). Where its correlation peaks can: with only dialogue, the music and effects underneath are shared and the peak stays within about 300 ms of the delay; with other content, it lands seconds away. Two probes in a row (40 s) peaking more than 500 ms away make a stretch; silence on both sides breaks it. The stretch given is where the probes are sure; the content that differs can reach up to 20 s further on either side. Its probes are independent and run four at a time in threads; on a 108 min film the sweep adds about 10 s.

A shortened or removed intro is located like any other jump (see Phase 3).

### Progressive delay
The result gives the delay the file starts with and where to fix each jump, in order:

```
    Start: apply a delay of 1685 ms to the whole dub first
    #1: insert 2005 ms of silence at 00:08:35.574 (original dub: 00:08:33.889), approximate: anywhere between 00:08:34.761 and 00:08:36.050
    #2: insert 2000 ms of silence at 00:17:47.759 (original dub: 00:17:44.069)
```

- **Start** is applied first, like a constant delay.
- Each jump is given in **reference time**: once the start delay and the jumps before it are fixed, the dub runs in step with the reference up to that point, so that is where it lands. Where it is in the untouched dub follows in brackets.
- A positive jump means the dub lacks something the reference has (insert silence there); a negative one means the dub has extra content (cut it there).
- "Approximate" means there was little shared sound around the point: it lies somewhere in the span given.

### Windows slightly off
With a constant delay, a window that measured up to 250 ms off while the windows on both sides agree is pointed out rather than breaking the verdict:

```
 Note: the window 01:16:54.080 - 01:17:54.080 measured -102 ms (-113 ms off) while the windows on both sides agree.
 Usually a stretch with little shared sound (dialogue only, silence);
 check that part by hand.
```

### Swapping reference and dubbed
The analysis is symmetric: swapping the two files gives every delay and jump with the opposite sign and the frame-rate conversion the other way round (`23.976 -> 24 fps` becomes `24 -> 23.976 fps`). The regression corpus checks this for every case marked `"both_ways": true`.

## Troubleshooting

### Error: "ffmpeg not in path"
Install FFmpeg and add it to your system PATH.

### Low correlation score (below `confidence_threshold`)
**Possible causes:**
- The audio files are fundamentally different
- One of the audio files has additional effects or music
- Significant differences in equalization or volume
- The files are not related

### Unrelated, but the files are the same title
**Possible causes:**
- Different cuts/versions (Director's Cut, Extended, Theatrical, Unrated, etc.) with scenes added, removed or reordered by more than ~4 minutes
- Different music across the whole file
- Too few windows correlate: dialogue-only content shares little sound between languages

### Not constant
**Possible causes:**
- A scene replaced or re-edited in one file
- Music that differs in part of the file
- A delay seen in less than half of the windows
- **VFR (Variable Frame Rate)**: the speed difference is not steady

## Development

### Project structure

```
delay-check/
├── src/
│   └── delay_check/
│       ├── __init__.py      # Version and metadata
│       ├── __main__.py      # Entry point as a module
│       ├── api.py           # Runs the pipeline and decides the verdict
│       ├── cli.py           # CLI, arguments and output
│       ├── config.py        # Configuration management
│       ├── commons.py       # General utilities
│       ├── confidence.py    # Reliable windows and confidence score
│       ├── drift.py         # Drift, frame-rate conversions and jumps
│       ├── fgp.py           # Fingerprinting and correlation
│       ├── fileinfo.py      # Multimedia file information
│       ├── speed.py         # Frame-rate conversion check (Phase 0)
│       ├── utils.py         # Audio-specific utilities
│       ├── localization.py  # Where each jump of a progressive delay happens
│       ├── windowing.py     # Window analysis, tracking and wide search
│       ├── gui/             # Optional PySide6 interface
│       └── config.json      # Default configuration
├── tests/                   # pytest suite
├── tools/
│   ├── make_synthetic.py    # Builds cases with a known answer
│   └── regression.py        # Checks real or synthetic cases
├── pyproject.toml
├── LICENSE
└── README.md
```

### Running tests

```bash
pip install pytest
pytest tests/
```

### Contributing

Contributions are welcome.

1. Fork the repository
2. Create a branch for your feature (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Authors

- **Sicuskyle**

## Acknowledgments

- [librosa](https://librosa.org/) library for audio analysis
- [FFmpeg](https://ffmpeg.org/) for media processing

