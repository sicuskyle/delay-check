# How Delay Check works

This page explains how the tool reaches its verdict, the thresholds it uses and why. For installing and using the tool, see the [README](../README.md); for working on the code, see [development.md](development.md).

The analysis has five steps:

0. [Frame-rate conversion check](#phase-0-frame-rate-conversion-check)
1. [Window analysis](#phase-1-window-analysis)
2. [Verdict](#phase-2-verdict)
3. [Locating the jumps](#phase-3-locating-the-jumps) (progressive delay, or jumps on top of a conversion)
4. [Intro, ending and content checks](#phase-4-intro-ending-and-content-checks)

Sign convention throughout: **delay = reference time - dub time**.

## Phase 0: Frame-rate conversion check

A dub converted between 23.976, 24 and 25 fps plays about 4% faster or slower. That moves the delay by seconds inside a single 60 s window and blurs the correlation until nothing can be measured.

Before the windows, the tool tries each conversion (25/23.976, 23.976/25, 25/24, 24/25) on three probe windows, with the dub stretched back to the reference's speed. The right one stands out clearly: on real material it scores around 50, against 10-15 for the rest. It is applied when it scores at least 1.5 times the unconverted read and clears `confidence_threshold`.

These probes read both files at the same place, so a recap of most of a minute that only one has leaves the unconverted read with almost nothing in common, and stretching the dub can bring the content closer and win without any conversion. So do minutes of missing scenes, and there music at another speed can win by chance. So when a conversion seems to win, nine more places are read. It is applied at once when at least 6 of the twelve are clear and measure the same delay, within 10 s to leave room for pauses and logos: with a conversion that is not there, the delay goes on moving 4% from one place to the next. Over places moved a little each time, 7 to 12 agreed on four real dubs converted, and at most 4 on seven pairs without a conversion (70 tries). In a file under 20 minutes the 10 s are fewer, as 4% of it is only seconds.

Without that, for example when whole scenes are missing too, it has to win twice more:

- over the twelve places, against the unconverted read (the median);
- against the unconverted dub searched up to 240 s to each side, at three places in the first half of the file, since every missing scene moves the rest further out of reach. The conversion is searched the same way if it no longer wins clearly.

Moving the three places a little, two films with 13 and about 55 changes and no conversion showed one in 4 of 52 tries before the nine places were added, and in none since; real conversions still win by 1.7 times or more. Pairs with no sign of a conversion skip all this.

With little shared sound the three places can miss a real one: a dub scored 17 there and 27 over the twelve. So the twelve are also read when no conversion wins but the length of the files is within 2% of what one would give, unless the unconverted read already wins clearly.

Smaller differences (24 vs 23.976, 0.1%) barely affect one window and are measured in Phase 2.

## Phase 1: Window analysis

1. Places evenly spaced windows of 60 seconds across the shared duration: at least 8 (`segments_to_analyze`), and enough that they are at most 5 minutes apart (`window_spacing_sec`), so a 2-hour film gets 24. The first window starts at 0 and the last ends at the end of the file.
2. Reads the dub where the speed found in Phase 0 puts the reference's content, and stretches it back before correlating.
3. Computes MFCC fingerprints and correlates them (per-coefficient z-score, overlap normalization, parabolic sub-frame peak refinement). Every delay is reported at the middle of its window, in reference time.
4. Follows the delay trend from the windows that cleared `confidence_threshold`. A window that does not correlate, or leaves the trend by more than 20% of the window's length, is measured again:
   - first **where the trend puts it**; if that matches, it is kept. When one file lacks whole scenes the delay goes in steps, and a line over them points nowhere. So a trend steeper than a difference in speed can be (5%), or that misses the last window by more than those 20%, is only tried second, after the delay of the last window;
   - otherwise (or when there is no trend yet) with a **wide search**: up to 240 s of dub on each side of where it should be (of both places, when there are two), counting only positions where the whole reference window lies inside the dub. The better read is kept. This is what finds recaps or removed openings, which move everything after them by more than the ~50 s a single window can see.

   A delay that leaves less than half of the window overlapping, and is more than 1 s from the trend, is measured again even if it correlated: music that repeats a few seconds away can match over so little sound, and so can nothing at all. First where the trend puts it, then where the delay found says it is, and last with a wide search, which there only has to clear `confidence_threshold`. If the whole window correlates nowhere, what it measured does not guide the next windows, and only counts when another window, not measured over so little too, has the same delay: chance matches gather where the overlap is smallest. On a real dub already in sync but silent under a 52 s recap, the first window matched 47 s away by chance, scoring 20.46 over 13 s.

   The trend comes first because content that repeats (the same music cue minutes later) can outscore the right match in a wide search.
5. When the dub lacks a recap or whole scenes, what both files share ends later in the reference than the shorter file's length. While that is more than half a window later than the last window, one more is added, no further from it than the others are from each other. Each one can move that end again. Between two cuts of a film, 3:00 and 2:32 long, a single window at the end left 23 minutes unmeasured, with a jump of 192 s in them.
6. The first windows can also fall before the dub starts, when it lacks a recap or an intro. As soon as a window finds the delay, the ones before it with less than half of their length in the dub are replaced by one that starts where the dub does, if that is more than half a window before it. On a real dub that starts 90 s into the reference, the next window was 3 minutes into the dub, past a jump of 5.8 s that then went unseen.
7. Keeps every read inside the files.

### Correlation score

Each window gets a score from 0 to 100. Real dubbed content (different dialogue, shared music and effects) often scores well below 100 even when the match is correct, so a window below `confidence_threshold` (20 by default) still counts when another window landed on the same delay.

## Phase 2: Verdict

1. **Reliable windows**: a window counts when its score clears `confidence_threshold`, or when another window landed on the same delay (within 25 ms). Unrelated audio puts each window's peak somewhere random, so windows that are neither are left out of everything below.
2. **Drift** if a frame-rate conversion was found in Phase 0. The conversion is taken out of every window (between 25/23.976 and 25/24, only 0.1% apart, the one whose rest holds best between jumps: each jump weighs the same at any speed, so the stretches in between decide). When neither holds at least twice as well as the other, they are told apart inside those stretches: with the wrong one the delay moves 1 ms per second there, so it is measured 60, 120 and 200 s apart around each window. Six regular pauses of 375 ms, on a real dub, add up to almost that 0.1% and made the windows alone pick the wrong one. If the rest is flat, the delays are fitted to a line for the exact speed, `atempo` and the delay left after it. If it still jumps, the dub was also edited: the jumps are reported on top of the conversion, sized for the dub once its tempo is corrected.

   Then the **pitch** is compared, as it decides which filter corrects the speed. In the 5 windows that correlated best, already aligned, the spectrum of both files is read once per second between 200 and 5000 Hz on a logarithmic scale, each frequency against the level around it. The dub's is matched as it is and moved back by the speed difference; over the music and effects both share, only one of them can match. The pitch moved, or did not, when the median of the windows favours one by at least 0.05. Over 26 stretches of six real dubs in another language the right one won by 0.02 to 0.95, by 0.09 or more in the median of each dub; in unrelated audio they stay within 0.02 of each other. Differences under 1% are not checked.
3. **Unrelated** if fewer than 3 windows are reliable.
4. **Constant** if all reliable windows are within 100 ms of their median, they are at least half of the windows, and the confidence score reaches `constant_confidence_percent`. A single window up to 250 ms off, with the windows on both sides agreeing, does not prevent it; it is reported for review instead.
5. **Drift** (small, no conversion) if the reliable windows lie on a line, each one within 100 ms of it, the line moves by more than 100 ms across the file, and every interval moves by what the slope predicts.
6. **Drift with jumps** (0.1%, 24 <-> 23.976) if, once that speed is taken out, at least 3 intervals between windows hold their delay within 25 ms, and more than do as measured. The conversion is too small for Phase 0 to see, and the jumps keep the windows off a line. The jumps are reported on top, as in 2.
7. **Progressive** if neighbouring reliable windows jump by more than 100 ms and there is at least one stretch where the delay holds. A single window that leaves the delay while the windows on both sides agree is not a jump.
8. **Not constant** otherwise: a delay exists, but part of the file leaves it without following a pattern.

A progressive delay that changes by 10 s or more at least 3 times between neighbouring reliable windows, whichever single window is left out (one that measured wrong looks like one or two of those changes), is two versions of a film. Unless the detail was asked for (`--versions`, `--plan`, `--patches`, or **Analyze versions** in the GUI), the analysis ends here and none of the phases below run. Three pairs of films had 8 to 18 such changes; no episode had more than one, and the ones that did lacked the opening.

Thresholds are in milliseconds, not milliseconds per second, so the verdict does not depend on how long the file is or how far apart the windows are.

### Confidence level

- Computed over the reliable windows only, against their median delay.
- Starts at 20 points; the other 80 are shared among the windows, each multiplied by `1.0`, `0.95`, `0.85`, `0.70` or `0.0` depending on how far it is from the median (25 / 50 / 75 / 100 ms / more).
- **>= 95%** is needed for a constant delay.

### Why a single window can be slightly off

A stretch with only dialogue shares little sound between two languages. The correlation then lines up one language's syllables with the other's, 100-300 ms off, while the music and effects underneath, when there are any, still sit at the right delay. Checked on real pairs with short probes and spectrograms: the measured delay swings back and forth every few seconds instead of holding a new value, which is what a real cut would do. That is why such a window is pointed out for review rather than treated as a jump.

On a dub that shares little sound, one window after another can be off, by up to 420 ms on a real one, and each reads as a small jump. So before a jump of 500 ms or less is believed, the windows on both sides that score below 30 are checked with 20 s probes every 10 s, from 60 s before their middle to 60 s after. A real delay holds: three probes in a row agree on it (within 25 ms). When the window's own does not and another one does, the window is measured again where that one was seen best, and takes its place if it scores higher there. When no delay holds, it only counts if a window right beside it measured the same and is not in doubt too. The windows that agree with one in doubt and also score low are checked as well: a dubbed voice tends to come in late, so two of them can be off by the same. Longer pauses, and windows that score well, are not checked and take no time.

## Phase 3: Locating the jumps

For a progressive delay, each jump is first known only to lie between two windows minutes apart. It is then located by **alignment, not by looking for silence**: a jump can sit between two scenes that run straight into each other, with no pause at all. Before the jump the reference matches the dub moved by the delay before it (A); after it, by the delay after it (B).

0. **Two jumps seen as one**: two jumps can fall between the same two windows, or around a window that measured nothing reliable (a stretch of dialogue only); the windows then see a single jump the size of both, and locating it finds neither. So the whole bracket is first probed with 20 s probes back to back. When at least two of them, above the score threshold, measure the same delay (within 25 ms) between the two, more than 100 ms from both, the jump is split in two at that delay, and each half is checked again. On a real episode the stretch between two such jumps measured within 5 ms wherever it had shared sound, while dialogue alone spread the probes by hundreds of ms. Dialogue can also make two probes agree a little off one of the two delays (157 ms on a real dub). So when that delay is within 350 ms of A or B, the order has to fit too: with two probes already at B before them, or still at A after them, it is not a jump.

   Two jumps less than about 40 s apart leave no room for two of those probes in between. That happens between two cuts of a film, so when some jump is 10 s or more, what is beside each located jump is checked too: the 20 s before it at A and the 20 s after it at B. Where they do not match, and inside a long span, 20 s probes every 5 s look for a delay between the two. If at least two of them agree within 25 ms, more than 500 ms from both, the jump is split there and each half is located again. The probes come from the file with nothing extra in it, so that all 20 s have something to match. On two real pairs this told apart stretches 16 to 31 s long that would have played 2 to 113 s out of place.

   The opposite happens too: a window over dialogue next to a jump measures a little off (see [above](#why-a-single-window-can-be-slightly-off)), and one jump comes out as two whose sizes add up to it. So when two jumps meet at a single window and one of them is of 350 ms or less, 20 s probes are taken every 10 s from 60 s before the middle of that window to 60 s after. With two real jumps, the delay after them only shows once the window's own is over. If at least two probes find it earlier than that (or the delay before them later), the window was off and the two are joined. Tried on a real pair with two jumps put in 60 and 120 s apart, at 72 combinations of place and size (120 to 1400 ms), none were joined. When the delay after both is the one before them (within 100 ms), the order says nothing: unless three probes in a row hold the window's own delay, there is no jump there at all.
1. **Bisection**: a 20 s probe in the middle of the bracket says whether that point still matches A or already matches B, until the bracket is 40 s wide. A probe that matches neither (only dialogue, silence) is moved a little to either side.
2. **Frame by frame**: over what is left, the reference is compared with the dub moved by A and with the dub moved by B, one MFCC frame (~12 ms) at a time, and the jump is placed where the reference stops matching A better and starts matching B better. When the dub lacks part of the reference (a positive jump), that missing stretch matches neither and is left out of the comparison. Silence is counted for what it is: silence on one side against clearly louder sound on the other is a mismatch, and silence on both says nothing. Otherwise the pause between two scenes that only one file has "matches" the quiet ambience in the other and puts the jump seconds off.
3. **Span**: where the reference around the point matches neither alignment, the point could be anywhere there. The tool reports that whole stretch with every jump, widened by 50 ms on each side.
4. **Shared background**: a quiet scene, or one with only dialogue, can match neither alignment long after the jump is over. So over a span of more than 2 s the waveforms are compared too, 0.5 s at a time: the background both files share still correlates (0.4 to 0.8 on a film, 0.1 where the delay is wrong) where it is almost too quiet to hear. Where it matches A the jump is still to come, and where it matches B it is over, so the span ends 1.5 s past there: around an edit the mix fades from one scene to the other, and either background can show up to 1.1 s on the wrong side. If it says nothing, matches both (a steady hum) or leaves out the point itself, the span stays as it was, and the point never moves. It is not done on top of a frame-rate conversion.

Inside a pause there is nothing to align (silence, or the tail of a fade), so any point of it fits equally well: the span is what alignment knows, and the point is only one value within it. On a real episode, checked by eye against the levels, the best place to edit was 64 to 544 ms from the point, and inside the span in 9 of 10 cases (the tenth 24 ms outside it, hence the margin). Where in the span to edit is a matter of the dub's levels (the quietest place, at the bottom of the valley between two scenes), not of alignment.

What the dub lacks at a jump is then told apart: a pause, where silence goes, or a scene, which has to be taken from the reference. The reference's levels say it. At the point of the span that leaves the least sound in what is missing, at least 0.5 s of it above -55 dBFS make it a scene. That point and not the best guess, because around a pause the others take in the end of one scene or the start of the next. In the 31 pauses of six real episodes there was 0.1 s at most; in the 30 scenes of two films, 0.6 s or more, and the shortest one was 0.6 s long. This needs a span that ends where the jump does: on a film, one that went on for 27 s took in a quiet moment after the missing scene, and two lines of dialogue passed for a pause.

When there are scenes to take, each point then moves to where it cuts no word: the quietest place, up to 1 s away and inside its span, for the dub (0.15 s to each side, so a pause and not the gap between two words), and for both ends of the stretch of the reference. Levels are over the quiet around, in two bands, because an "s" only shows above 4 kHz. Leaving out sound only the reference has counts against a place, and the point stays unless the new one is at least 12 dB better. On a film with 46 jumps 26 moved, checked on spectrograms; on three pairs with known positions they stayed inside their spans.

A word can be left out without the level saying so, over a rumble or music as loud as it is. So a second look compares how much 300-4000 Hz rises in each file: where it rises 8 dB more in the reference, there is a line the dub lacks. The point then moves to take that line in, but only to where it cuts no more than before. In three films with 74 patches this moves two.

A scene can also be longer than its jump: the shorter cut keeps its background under the first or last line of what was added, so no place takes all of it. Next to each patch, up to 8 s and never past the next jump, sound at least 8 dB louder in the reference than in the dub (once both are at the same level) that runs across the edge and has 0.5 s or more is given too, to be copied over the dub. Not where the dub has sound of its own (12 dB over its quiet), which can be a line, unless the reference is 16 dB louder. None of this is done on top of a frame-rate conversion. It takes about 0.1 s per jump.

The search always gives a point, even over minutes of dialogue where nothing tells where the delay changes. So for a jump of 500 ms or less, 20 s probes going away from it, every 10 s, look for the last place that still shows the delay before it and the first that shows the one after. More than 120 s between the two and the jump is pointed out as one that could be anywhere in that stretch, to be placed by hand. On real dubs with shared sound the two were at most 60 s apart (32 jumps, real ones and cuts or pauses put in); of 20 put in a stretch with little but dialogue, all those placed 20 s off or more left 210 s or more. It takes about 0.1 s per jump when its place is clear.

On top of a frame-rate conversion the same search runs on the dub with its tempo corrected: it is read at the converted speed and its MFCC frames are stretched back, as the analysis windows do.

How well it does: on the synthetic corpus, both ways, every real jump point falls inside the reported span, and most are within 0.05 s of the point. On a real episode with five pauses added to the reference, the points land within 0.5 s of where they should be (checked on the spectrograms), three of them right on it.

## Phase 4: Intro, ending and content checks

The windows only sample the file, and a window still matches when part of it differs. These checks look closer at the edges and, for a constant delay or one that jumps by whole scenes, at the whole file. They add notes; they never change the verdict.

### Jumps that do not explain the file

Different cuts of a film (theatrical against Director's Cut) can have more changes than there are windows. Two changes with no window between them come out as one jump, and what is between them ends up out of place. Two checks look for that in a progressive delay:

- **Order**: a jump that is, in the dub, before the end of the one it follows would play part of the dub twice. At least one window matched the wrong scene. Only what the spans of both cannot explain counts. It takes no time.
- **Sweep**: when a jump is 10 s or more (a scene, not a longer pause), each stretch between jumps is probed every 20 s at the delay the jumps give it, as with a constant delay. Stretches that do not match are listed. Episodes whose jumps are only longer pauses skip this.

With jumps in the wrong order, or more than 3% of what was probed not matching, the jumps are still listed but marked as not to be applied, and there is no plan for delay-sync. The limit is not the number of scenes: with 2 to 12 scenes of 8 to 120 s taken out of real dubs in sync, the jumps left at most 3% of the dub out of place, usually a few seconds. Two real films with 13 and 17 changes leave at most 0.6% not matching. In the pair at the start of this section, 42 of about 55 changes are found: some 5% of the dub would be out of place, and 5% of what is probed does not match.

### Edge windows that measured nothing

When the first or last window measures nothing while the one next to it does, the intro or the ending likely differs between the files (a dubbed opening song, other credits).

### Edge probes

A window over different credits shorter than itself can still match on the rest. So when the edge window does measure, the outermost 20 s both files have content in are also probed at that window's delay; if they do not match, and are not silent on both sides, the intro or ending is reported as not matching. Not done on top of a frame-rate conversion.

### Sound the dub lacks at the edges

Once every correction is applied (the constant delay; the start delay and every jump; the conversion and the delay left after it), the reference can run before the dub's first moment or after its last. The dub is silent there, so a logo or an intro only the reference has is not heard with the dubbed audio. When the reference has at least 0.5 s of sound (above -55 dBFS, the silence level the jump locator uses) in that stretch, it is reported from its first to its last frame with sound. What only the dub has is cut by the correction and not reported. Not done for `not_constant` or `unrelated`, which have no correction to apply.

A recap of most of a minute also leaves the first window with nothing to measure, but there the dub does not have a different intro: it has none. So when the sound the dub lacks is at an edge reported as not matching, the 20 s next to it are probed at the corrected delay; if they match and reach the end of that window, only the sound the dub lacks is reported. When they do not match, or a short logo leaves more of the window unexplained, both notes stay.

### Sound left over in the dub at the edges

The opposite case: once corrected, the dub still has sound where the reference is silent, before the reference's first sound or after its last. With a negative delay the correction cuts what the dub has before the reference starts, but when the reference opens with a moment of silence, the tail of the dub's own intro still plays over it. The first and last sound of the reference are looked for within 5 minutes of each end; the dub's sound in between is reported when it has at least 0.25 s above -70 dBFS (over the reference's silence even faint sound is heard; on a real episode the tail of an intro only the dub had faded from -49 to -110 dBFS). The stretch runs from the dub's first sound to the reference's first sound, faint tail included, but when the dub has a pause before that, it stops inside it, 40 ms short of its far edge (or in its middle, if shorter), so as not to clip the dub's content when it starts a little earlier: levels are averaged over ~46 ms, which blurs a faint onset, and `delay-sync` rounds the mute to whole frames. Only sound at least 15 dB louder than the reference at that moment counts: a dub mixed a few dB louder is over that level for longer in a fade both share, and muting it would leave a hole in the fade. At the end, a dub that only fades out a little later than the reference (dying out within 1 s of its last sound) is left alone: muting it would cut the fade. Sound after that fade is reported from the pause between them to the end of the file, so that no faint remainder plays on. It is given both in the dub file as it is and where it lands once corrected, for `delay-sync --mute`.

### Sound the dub is silent under

The dub can also be there but silent while the reference has sound: on four real episodes, 5 s of the closing logos. The rest still lines up, so neither the verdict nor the delay changes, and the content sweep below needs most of a minute of it to notice. Under 8 s in all at one end, or at once in the middle, it is only pointed out, for information; from there on it is something the dub lacks (a recap already filled with silence, a stretch lost in the mix), to add by hand, and the plan says so.

The dub is silent below -70 dBFS and the reference has sound above -55 dBFS. In the first and last 60 s, a stretch needs at least 1 s of it; gaps of up to 0.5 s do not split it. In between, the whole dub is read for silences, and the reference only under them: one with at least 4 s of sound under it counts, from the first sound to the last. On 20 real pairs, both ways round, no silence in the middle has more than 3.2 s under it. Of silences put at random in those dubs, 93% of those of 10 s and 99% of those of 30 s are seen; the rest fall where the reference hardly sounds. Next to a jump, neither delay holds and a pause to insert is not a silent dub, so its span is left out.

A silence long enough for the content sweep to see is only reported here.

### Content sweep (constant delay only)

The whole file is probed, 20 s at a time, at the constant delay, so a replaced scene, or other credits followed by content both files share, is also found.

A probe's score alone cannot tell other content from a stretch with only dialogue, which in two languages does not match either: on real pairs, such stretches last up to two minutes. Where its correlation peaks can:

- with only dialogue, the music and effects underneath are shared and the peak stays within about 300 ms of the delay;
- with other content, it lands seconds away.

Each probe searches 5 s to either side. Two probes in a row (40 s) peaking more than 500 ms away make a stretch; silence on both sides breaks it. The stretch given is where the probes are sure; the content that differs can reach up to 20 s further on either side. A stretch an edge note already covers is not repeated.

The 500 ms threshold was set on one real film, where dialogue moved the peak up to ~320 ms and only 2 of 325 probes went further, never two in a row.

The same probes also find a stretch where the dub leaves the delay and comes back to it between two windows, which would otherwise read as constant at 100%. There the probes all peak at the same other place, more than 50 ms from the delay and within 25 ms of each other; over dialogue they scatter. Three in a row are enough as long as the frames are more alike there than at the delay (a mean similarity at least 0.04 higher): over dialogue three can agree by chance, and then they are not. One or two get a closer look: the frames have to be clearly more alike there (at least 0.14 higher), and three of four more probes, 5 and 10 s to either side, have to peak at the same place. The frames are compared first, as that is quick and discards nearly all of them; on real pairs it added up to about 2.5 s. Real dubs with a shift placed at random: a stretch of 30-40 s is found about two times in three, and one of 90 s nearly always; the rest fall where the files share little but dialogue. The stretch given is accurate to about 20 s on either side.

Voices are not what this goes by: a dubbed voice often starts 80-100 ms after the original one, and that is not a sync error. Music and effects are what both files share.

## Symmetry

Swapping the two files gives every delay and jump with the opposite sign and the frame-rate conversion the other way round (`23.976 -> 24 fps` becomes `24 -> 23.976 fps`). The regression corpus checks this for every case (see [development.md](development.md#regression-corpus)).

## Cost

How many correlations an analysis runs, measured on real pairs:

| Verdict | Length | Correlations |
|---|---|---|
| constant | 51 min | 174 (27 decide the verdict; the rest are the content sweep and edge probes) |
| constant | 109 min | 317 |
| progressive, 5 jumps | 45 min | 46 |
| drift | 46 min | 25 |
| unrelated | 65 min | 35 (every window fails, so most are retried) |

The frame-rate check is 15 (five speeds, three windows each), and 21 to 24 more when a conversion seems to win, about 1 s. The content sweep is about 85% of a constant analysis. The probes of the frame-rate check and of the content sweep are independent and run four at a time in threads (processes were slower: starting each one costs more than it saves).
