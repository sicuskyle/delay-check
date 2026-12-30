# Delay Check

Tool to calculate the time offset (delay) between two audio files, ideal for synchronization.

Give it a reference track and a dubbed track (audio files, or videos with several audio tracks), and it tells you whether one delay fixes the whole file, and if not, what does.

- **How the analysis works**, with its thresholds and why: [docs/how-it-works.md](docs/how-it-works.md)
- **Working on the code**, tests and regression corpus: [docs/development.md](docs/development.md)

## Features

- **One verdict, with what to do**: constant delay, timebase drift, progressive (stepped) delay, not constant, or unrelated content
- **Frame-rate conversions**: recognizes 23.976/24/25 fps conversions, names them, tells whether the pitch changed too, and gives the exact FFmpeg filter plus the delay left after it
- **Whole-file check**: measures the delay across the file (at least 8 windows, at most 5 minutes apart), so a delay that changes partway is not missed
- **Large offsets**: finds recaps, logos or removed intros that move everything after them by up to ~4 minutes
- **Jump points**: for a stepped delay, gives the start delay and, for each jump, how much to insert or cut and where, to the frame when there is shared sound around it
- **Scenes to patch**: tells a pause from a scene only the reference has, and lists what to take from the reference and where it goes, as labels for Audacity
- **Intros, endings and replaced content**: points out an intro, an ending or (with a constant delay) a stretch in the middle whose content differs between the files
- **Odd windows pointed out**: a single window slightly off (a stretch with only dialogue) is reported for review instead of breaking a constant delay
- **Symmetric**: swapping reference and dubbed gives the mirrored answer
- **Audio and video files**, with interactive track selection
- **Command line and optional graphical interface**

## Installation

### Requirements

- Python 3.10 or higher
- **FFmpeg**, for audio extraction and conversion

### Install

```bash
git clone <repository-url>
cd delay-check
pip install .
```

Check it works:

```bash
delay-check --help
# or
python -m delay_check --help
```

### FFmpeg

**Windows:** download FFmpeg from [ffmpeg.org](https://ffmpeg.org/download.html) and add it to your system PATH.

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

### Command line

```bash
delay-check <reference_file> <dubbed_file>
# or
python -m delay_check <reference_file> <dubbed_file>
```

```bash
# Compare two audio files
delay-check original.wav dubbed.wav

# Compare two videos (you are asked to pick the audio track if there are several)
delay-check original.mkv dubbed.mkv

# Also list every window analyzed
delay-check original.mkv dubbed.mkv --details

# Two versions of a film (extended, theatrical): also find each change
delay-check extended.dts theatrical.dub.ac3 --versions

# Also write a plan for delay-sync: dubbed.json, next to the dub
delay-check original.dts dubbed.eac3 --plan
delay-check original.dts dubbed.eac3 --plan plans/episode.json

# Also write the scenes to take from the reference, next to the dub or in a folder
delay-check extended.dts theatrical.dub.ac3 --patches
delay-check extended.dts theatrical.dub.ac3 --patches labels/
```

While it works, one line shows the step it is on, and goes when the result is ready. `--details` also lists every window, with its delay and its score.

See [Plan for delay-sync](#plan-for-delay-sync) and [Scenes only the reference has](#scenes-only-the-reference-has) for what they hold.

### Graphical interface

The GUI is optional and runs the same analysis as the command line. It needs the `gui` extra (PySide6 and pyqtgraph):

```bash
pip install ".[gui]"

delay-check-gui
# or
python -m delay_check.gui
```

Pick or drag in the reference and dubbed files, choose the audio track if a file has several, and press **Analyze**. While it runs, the bar follows the windows, and the status line names each step that has no windows (the frame-rate check before them; locating the jumps and checking the content after them). The same button cancels it; closing the window cancels it too.

The result is a checklist of the three diagnoses (constant delay, timebase drift, progressive delay), each tagged as detected or not, with the details below: the frame-rate conversion and the filter that corrects it for a drift, the start delay and each jump for a progressive delay, and any note (a window slightly off, an intro or ending that does not match, a stretch whose content differs, sound the dub lacks or has left over at the start or the end).

For [two versions of a film](#two-different-versions) the analysis stops at the verdict, and **Analyze versions** gives a guide to each change.

After a constant or progressive delay, **Export plan...** writes the [plan for delay-sync](#plan-for-delay-sync), next to the dub with its name unless you pick another place. For any other verdict it stays disabled, and its tooltip says why. **Export patches...** writes the [scenes to take from the reference](#scenes-only-the-reference-has), when there are any.

After an analysis, **Details...** opens a separate window. At the top, the **Whole audio** section has its own one-row list (span, constant delay, confidence and correlated windows) and compares the two complete files; below it is the list of analyzed windows (start, end, delay, score, whether it counts as correlated and whether it was retried), and selecting one compares just that window. Either way the waveforms appear at the bottom, reference above dubbed. **Compare as is** shows them as they are in the files and **Compare with measured delay** shifts the dubbed audio by the delay: the window's own for a window, the constant delay for the whole audio (not offered when no constant delay was found). Scroll to zoom and drag to move; both waveforms move together.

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

## Interpreting results

Delays are **reference time minus dub time**: a positive delay means the dub has to be delayed (moved later) by that much.

### Verdicts

| Verdict | What it means | What to do |
|---|---|---|
| `constant` | One delay holds for the whole file | Apply that delay |
| `drift` | The dub plays at a different speed | Apply the suggested FFmpeg filter, then the delay left after it, then any jumps listed |
| `progressive` | The delay jumps at specific points | Apply the start delay, then at each point given insert into the dub (positive jump) or cut from it (negative jump) |
| `not_constant` | A delay exists, but part of the file leaves it | Review the listed windows by hand |
| `unrelated` | No delay could be established | The files are not the same content, or are very different cuts |

With a constant delay the result also gives a **confidence** percentage: how closely the windows agree with the delay (95% or more is needed for `constant`).

### Timebase drift

When the dub plays at a different speed, the tool reports it instead of a delay:

```
THE DUB PLAYS AT ANOTHER SPEED
------------------------------
 The dub is 4.271% (42709 ppm) FASTER than the reference: 23.976 -> 25 fps. The
 delay moves +40.960 ms per second, so no single one corrects it.

 It also sounds that much higher: the pitch moved with the speed.

 1. Correct the speed and the pitch:
   ffmpeg -i dubbed -af "aresample=48000,asetrate=46034,aresample=48000" output
 2. Then apply a delay of -19 ms
```

- **Faster or slower**: a delay that grows over time means the dubbed content comes earlier and earlier, so the dub is **faster**; one that falls means it is **slower**.
- **Units**: `%` of speed difference and `ppm` (parts per million; 1% = 10,000 ppm).
- **Conversion**: named when the speed is within 0.03% of 23.976 -> 25, 25 -> 23.976, 24 -> 25, 25 -> 24, 23.976 -> 24 or 24 -> 23.976 fps.
- **Fix**: a single delay cannot correct this. Slow down or speed up the dub with the suggested filter, then apply the delay given after it.
- **Pitch**: a file that was just played faster also sounds higher, and slowing it down with `atempo` would leave it that way. So the notes of the music and effects both files share are compared: when the pitch moved with the speed, the filter is `asetrate`, which brings both back; when it did not, `atempo`, which leaves the pitch alone. If the files share too little sound to tell, it says so and gives both. Not checked at 0.1% (23.976 <-> 24), where nobody hears it.
- **Edits on top of the conversion**: when the dub was also edited, a third step lists the jumps, in the same table as for a [progressive delay](#progressive-delay). Their sizes are for the corrected dub; where each one is in the dub is in the untouched file.

### Progressive delay

The result gives the delay the file starts with and where to fix each jump, in order:

```
THE DELAY JUMPS
---------------
 It jumps at 2 points, +4006 ms in all: no fixed delay nor tempo change corrects
 it.

 First, apply a delay of 1685 ms to the whole dub. Then fix each jump, in
 order, at its time in the reference:

 # Fix         Amount  In the reference  Original dub   Can move (s)
--------------------------------------------------------------------
 1 silence    2006 ms  00:08:35.154      00:08:33.470   -0.20  +0.91
 2 silence    2000 ms  00:17:46.335      00:17:42.645   -0.26  +0.20
```

- The delay of the whole dub is applied first, like a constant one.
- **Fix**: `silence` where the dub lacks a pause, [`scene`](#scenes-only-the-reference-has) where it lacks a scene, `cut` where the dub has extra content.
- **In the reference**: once the start delay and the jumps before it are fixed, the dub runs in step with the reference up to that point, so that is where it lands, and the time to use when you fix them in order.
- **Original dub**: where it is in the untouched dub, before the start delay too. Once that delay is applied this is no longer the place. To edit the untouched file instead, work from the last jump to the first and apply the start delay at the end.
- **Can move**: how much earlier or later the point can be. Inside a pause there is nothing to align, so any place in that span fits equally well: the point is only the best guess, and the span is what to rely on. Where in it to edit is best decided by the dub's levels: the quietest place.

When what moves the delay is scenes and not only pauses, the title says **Two different versions** (an extended cut against a theatrical one) and how much each one lacks.

### Two different versions

Two versions of a film usually have to be matched by hand, and finding every change is what takes most of the time (over 4 of the 5 minutes on a film of three hours). So when the delay changes by 10 s or more at least 3 times from one window to the next, the analysis stops there and says what the windows show:

```
TWO DIFFERENT VERSIONS
----------------------
 The dub lacks at least 00:05:08.116 the reference has. No fixed delay corrects
 it: it usually has to be done by hand.

 At the first window the delay is -1023 ms. It changes between these times of
 the reference:

  00:09:29 - 00:13:48  the dub lacks 37.2 s
  00:13:48 - 00:18:07  the dub lacks 24.0 s
```

These are the changes between windows, so there can be more than are listed, and none has its exact point. Add `--versions` for all of it, as in the sections below: each jump, the scenes to take from the reference and what else does not match. `--plan` and `--patches` need that too, so they do it without being asked. In the GUI, **Analyze versions** appears next to **Analyze** and goes on from there.

That detail is a guide, not a list to apply without looking: check each point by ear or on a spectrogram. Two versions are often mixed again, so near a change:

- the music can go on while the effects move with the picture, and no single delay is right for both;
- the sound of a scene the dub lacks can fade out over the next one, and in the dub it is cut short;
- the dub can have a voice the reference does not (someone reading a text on the screen): copying the reference over it erases it.

With fewer changes than that (an opening song or a scene that is missing), or when every scene is under 10 s, the full analysis runs as for any other pair: it is quick, and gives each point.

### What does not match between the jumps

When a jump is as long as a scene, the parts between jumps are checked too. What still does not match is listed:

```
 Note: with the jumps above fixed, the reference still does not match at:
    00:27:00.000 - 00:28:00.000
 The content differs there (a replaced scene, other music) or a jump is
 missing; check those parts by hand.
```

Two cuts of a film can have more changes than the tool can tell apart. When the jumps contradict each other, or too much of the reference still does not match, they are only a guide and no [plan](#plan-for-delay-sync) is written:

```
 Note: do not apply these jumps as they are: two of the jumps contradict each other, so at least one is wrong.
 The files may be different cuts (a Director's Cut, an extended version).
```

### Scenes only the reference has

Where the dub lacks a pause, silence is what goes there. Where it lacks a scene, silence would leave it mute: that part has to be taken from the reference. It counts as a scene when the reference has at least 0.5 s of sound (above -55 dBFS) in what is missing. The jump then gives that stretch instead of silence. Insert it in the dub at the time it starts in the reference; if you move the point, move the stretch by as much:

```
TWO DIFFERENT VERSIONS
----------------------
 The dub lacks 17 scenes the reference has (00:05:08.118 in all). The delay
 jumps at 17 points: no fixed delay corrects it.

 First, apply a delay of -1023 ms to the whole dub. Then fix each jump, in
 order, at its time in the reference:

 # Fix         Amount  In the reference             Original dub   Can move (s)
-------------------------------------------------------------------------------
 1 scene     37202 ms  00:09:30.773 - 00:10:07.975  00:09:31.796   -0.33  +0.73
 2 scene     23981 ms  00:11:01.216 - 00:11:25.197  00:10:25.037   -0.44  +0.15
```

`--patches` writes two label files (File > Import > Labels in Audacity), one for each audio:

- `dubbed_patches_reference.txt`: the stretch to take from the reference for each patch. With the start delay applied, this is the only one you need: working in order, each stretch goes at the same time in the dub;
- `dubbed_patches_dub.txt`: where each one goes in the untouched dub, and the span that point can be anywhere in. Moving the point inside it moves the stretch to take by as much.

The labels carry the number of their jump. The jumps that are not scenes are there too, as `Silence` (insert that much) and `Cut` (remove it from the dub): without them everything after would be off.

Each point is put in a pause when there is one within 1 s, so that it does not cut a word of the dub or of the stretch to take.

A scene can be longer than its jump, when the dub has only background under its first or last line. The patch then cuts that line, and one more label (`also copy this over the dub`) gives the rest: copy that stretch over the same one in the dub, **replacing** it, not inserting. It is found by level, so listen to it.

The times of `dubbed_patches_dub.txt` are in the file as it is: to work with those instead, go from the last one to the first and apply the start delay at the end. Two theatrical cuts patched like that, with 17 and 13 scenes, came out as a constant delay of 1 and 0 ms with nothing that differs.

The [plan](#plan-for-delay-sync) of such a dub can only put silence there, so delay-sync does not apply it: it lists the scenes and writes nothing. Its `--template` writes the file with that silence, to put the scenes in after: everything is then in the reference's time, so each one goes at the same time it has in the reference. What only the dub has is cut, and what it lacks before its first moment or after its last gets [its own note](#intros-and-endings).

### Intros and endings

Intros and endings are where the two tracks most often differ. How each case comes out:

| Case | Verdict |
|---|---|
| Same intro on both | `constant` |
| Extra content at the start of one (logo, recap), up to ~4 min | `constant`, with that delay |
| Intro of the same length but different content (dubbed opening song) | `constant`, plus a note that the intro does not match |
| Intro shorter, longer or removed on one side | `progressive`, with the jump located |
| The same at the end (other credits, a preview of the next episode) | As above, for the ending |

When the intro or the ending does not match, the tool adds:

```
 Note: the intro (00:00:00.000 - 00:01:00.000) does not match: it likely differs between the files.
 The result above does not cover it; check the intro by hand.
```

When the reference has extra content at the start (a logo, an intro the dub lacks), the delay is still right, but once it is applied the dub is silent there: watching the video with the dubbed audio, that logo is not heard. The same goes for an ending the dub stops before. If the reference has sound there, the tool adds:

```
 Note: the reference has sound at 00:00:00.120 - 00:00:05.010, before the dub starts: once corrected,
 the dub is silent there. If it is a logo or an intro, add it to the dub by hand.
```

A recap ("previously on...") only the reference has gets this note alone, not the one about an intro that does not match.

What only the dub has is cut by the correction. But when the reference opens with a moment of silence, the end of what only the dub has can still play over it: the sync is right, the start is not clean. The tool points that out, in the dub as it is and where it lands once corrected:

```
 Note: the dub has sound at 00:00:05.030 - 00:00:06.000 (00:00:00.000 - 00:00:00.970 once corrected) while the
 reference is still silent, before its first sound. Mute that part of the dub for a clean
 start.
```

`delay-sync --mute` does that without moving anything. The same goes for the ending.

Near the start or the end, the dub may be silent while the reference has sound. The rest is still in sync, so when it is short (less than 8 s at that end), such as a closing logo, this is only for information and is not part of the plan:

```
 Info: the reference has sound at 00:45:03.200 - 00:45:07.800 while the dub is
 silent. It does not affect the result; listen to that part if it matters.
```

When it is longer, such as a recap already filled with silence, the dub lacks something: it is a note to add it by hand, and it goes in the plan.

The same goes for a dub that falls silent in the middle, from 4 s of sound under the silence: for information under 8 s, a note to add it by hand from there on.

```
 Note: the reference has sound at 00:30:00.000 - 00:30:15.000 while the dub is
 silent. The dub lacks that part: add it by hand.
```

### Content that differs in the middle

With a constant delay, a stretch whose content differs (a replaced scene, other credits followed by content both files share) is pointed out too:

```
 Note: 00:50:00.000 - 00:50:40.000 does not match at this delay: the content likely differs
 there (a replaced scene, other credits). The delay above does not cover it;
 check that part by hand.
```

The content that differs can reach up to 20 s further on either side of the stretch given.

### A stretch out of place

With a constant delay, a stretch where the dub moves away from that delay and then comes back is pointed out as well:

```
 Note: around 00:16:00.000 - 00:17:00.000 the dub plays 297 ms late,
 then goes back to the delay above, which does not fix that part;
 check it by hand.
```

The times are accurate to about 20 s. Late is easier to forgive than early: people start to notice sound about 45 ms early or 125 ms late (ITU-R BT.1359). A stretch less than 100 ms late is still pointed out, but the note says it is probably not noticeable instead of asking to check it.

### Windows slightly off

With a constant delay, a window that measured up to 250 ms off while the windows on both sides agree is pointed out rather than breaking the verdict. It is usually a stretch with only dialogue, where the two languages' syllables line up slightly off while the delay still holds; check it by hand to be sure.

```
 Note: the window 01:16:54.080 - 01:17:54.080 measured -102 ms (-113 ms off) while the windows on both sides agree.
 Usually a stretch with little shared sound (dialogue only, silence);
 check that part by hand.
```

### Plan for delay-sync

delay-sync, a separate tool, applies what this tool finds without re-encoding the dub. With `--plan` (or **Export plan...** in the GUI) the result is also written as a plan it applies in one go, `delay-sync dubbed.eac3 --plan dubbed.json`:

- the **delay** to apply first;
- each **jump**, in order: insert or cut, how much, the best point and the **span** it can be anywhere in, for delay-sync to find the quietest place inside it. When it is a [scene](#scenes-only-the-reference-has), also what the reference has there (`patch_ref_sec`), which has to be put in by hand;
- what to **mute**: the sound the dub has left over where the reference is still silent (see above);
- how long the **reference's audio track** lasts, so the dub ends there once everything else is done. It is the length of the extracted sample, which is the whole track decoded: the header of a raw AAC stream only estimates it from the bitrate, and raw DTS and FLAC streams have none;
- **notes**: what the analysis pointed out that the plan does not fix, each marked as something to do by hand (a scene, a recap or a logo the dub lacks, content that differs, a stretch out of place) or only for information (a window slightly off, a stretch barely late).

With anything to do by hand, delay-sync lists it and writes nothing, since the file would look finished without being so. Its `--template` writes it anyway, to finish it by hand. The tool says so when it writes such a plan:

```
 Note: 1 thing to do by hand: delay-sync lists it and writes nothing unless --template is added.
```

Every time in it is in the dub as it is, before any edit. Only a constant or progressive delay makes a plan: a timebase drift needs a tempo change, which delay-sync does not do, and a delay that is not constant or audio that is not related has nothing to apply. Jumps marked as not to be applied make no plan either.

### Swapping reference and dubbed

Swapping the two files gives every delay and jump with the opposite sign and the frame-rate conversion the other way round (`23.976 -> 24 fps` becomes `24 -> 23.976 fps`).

## Known limitations

- **Different cuts** (theatrical against Extended or Director's Cut): scenes that are missing are found, each up to ~4 minutes long, but not all of them when there are dozens. The result then says the jumps should not be applied and gives no plan. A cut in the middle of a stretch with only dialogue can be placed several seconds off, with no warning.
- **Small jumps over dialogue**: with minutes of nothing but dialogue around, a jump of 500 ms or less can be placed minutes off, or missed. When its place is not sure the result says between which two points it is, and the plan leaves it to do by hand.
- **Replaced content in the middle** is only pointed out with a constant delay, or a progressive one with a jump of 10 s or more, and only when it covers two whole 20 s probes (40-60 s or more, depending on where it falls). With a drift, or with shorter jumps, it is not checked.
- **A stretch out of place** has the same limits: only with a constant delay. One shorter than about a minute, or over dialogue alone, can be missed. Shifts of 50 ms or less are not pointed out.
- **The point given for a jump is a best guess within its span**: inside a pause it can be a few hundred ms from the best place to edit, which is the quietest one in the span.
- **Variable frame rate (VFR)** sources do not drift steadily and usually come out as `not_constant`.
- The thresholds were calibrated on a limited set of real pairs (mostly constant delays); see [how-it-works.md](docs/how-it-works.md).

## Troubleshooting

### Error: "ffmpeg not in path"
Install FFmpeg and add it to your system PATH.

### Low correlation score
**Possible causes:**
- The audio files are fundamentally different
- One of the audio files has additional effects or music
- Significant differences in equalization or volume
- The files are not related

### Unrelated, but the files are the same title
**Possible causes:**
- Different cuts/versions (Director's Cut, Extended, Theatrical, Unrated, etc.) with single scenes of more than ~4 minutes added or removed, or scenes reordered
- Different music across the whole file
- Too few windows correlate: dialogue-only content shares little sound between languages

### Not constant
**Possible causes:**
- A scene replaced or re-edited in one file
- Music that differs in part of the file
- A delay seen in less than half of the windows
- **VFR (Variable Frame Rate)**: the speed difference is not steady

## Configuration

The `config.json` file inside the package holds every parameter. The defaults are tuned for dubbed films and series; change them only if you know why (see [how-it-works.md](docs/how-it-works.md) for what each threshold does).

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

## Contributing

Reports of a wrong result are welcome, and so is code: see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Authors

- **Sicuskyle**

## Acknowledgments

- [librosa](https://librosa.org/) library for audio analysis
- [FFmpeg](https://ffmpeg.org/) for media processing
