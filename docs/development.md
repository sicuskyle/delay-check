# Developing Delay Check

How the code is organized, how to test it, and how to check that a change does not alter the verdicts. For using the tool, see the [README](../README.md); for how the analysis works, see [how-it-works.md](how-it-works.md).

## Setup

```bash
git clone <repository-url>
cd delay-check
pip install -e ".[dev,gui]"   # editable, with pytest, ruff and the optional GUI
```

FFmpeg has to be on the PATH (see the README).

## Project structure

```
delay-check/
├── src/
│   └── delay_check/
│       ├── __init__.py      # Version and metadata
│       ├── __main__.py      # Entry point as a module
│       ├── api.py           # Runs the pipeline and decides the verdict
│       ├── cli.py           # CLI, arguments and output
│       ├── config.py        # Configuration management
│       ├── commons.py       # General utilities, running probes in threads
│       ├── confidence.py    # Reliable windows and confidence score
│       ├── drift.py         # Drift, frame-rate conversions and jumps
│       ├── fgp.py           # Fingerprinting and correlation
│       ├── fileinfo.py      # Multimedia file information
│       ├── speed.py         # Frame-rate conversion check (Phase 0)
│       ├── utils.py         # Audio-specific utilities
│       ├── localization.py  # Locating jumps, edge probes, content sweep
│       ├── patches.py       # Scenes to take from the reference, as Audacity labels
│       ├── pitch.py         # Whether the pitch moved with the speed
│       ├── plan.py          # The plan file delay-sync applies
│       ├── progress.py      # The CLI's progress line
│       ├── windowing.py     # Window analysis, tracking and wide search
│       ├── gui/             # Optional PySide6 interface
│       └── config.json      # Default configuration
├── tests/                   # pytest suite
├── tools/
│   ├── make_synthetic.py    # Builds cases with a known answer
│   └── regression.py        # Checks real or synthetic cases
├── docs/
│   ├── how-it-works.md
│   └── development.md
├── pyproject.toml
├── LICENSE
└── README.md
```

`api.py` is the one place that decides the diagnosis; the CLI and the GUI only render it.

## Running tests

```bash
pytest tests/
```

The suite needs no real media: audio is generated in the tests, and the pipeline's steps are faked where a test only checks a decision.

## Regression corpus

The unit tests cannot tell whether a change to a threshold or to the correlation alters the verdict on real material. `tools/regression.py` does: it runs the analysis over real file pairs and checks each result against the one recorded for it. Run it before and after changing thresholds or the correlation.

```bash
cp tools/regression_cases.example.json tools/regression_cases.json   # then edit it
python tools/regression.py
```

It needs the real media, so it is not part of the test suite or CI, and `tools/regression_cases.json` (paths on your machine) is not versioned.

Each case gives the expected verdict (`constant`, `drift`, `progressive`, `not_constant` or `unrelated`) and, optionally:

| Field | Checks |
|---|---|
| `versions` | Whether the windows alone tell two versions of a film (`true`; without it, they must not) |
| `delay_ms`, `tolerance_ms` | The constant delay |
| `steps_ms`, `step_tolerance_ms` | The size of each jump |
| `step_positions_dub_sec` | Where each jump is in the dub; must fall inside the reported span |
| `drift_percent`, `conversion` | The speed difference and the frame-rate conversion named |
| `pitch` | Whether the pitch moved with the speed (`moved`, `kept` or `unknown`) |
| `unmatched_edges` | Which edges are reported as not matching (`["start"]`, `["end"]`, ...) |
| `differing` | How many stretches the content sweep reports |
| `patches` | How many jumps are scenes only the reference has |
| `doubtful_jumps` | Whether the jumps found should not be applied as they are (`true`/`false`) |
| `shifted_ms` | How far each stretch out of place is from the delay (`[-300]`; `[]` for none) |
| `uncovered` | Which edges have sound the dub lacks once corrected (`["start"]`, `["end"]`, ...) |
| `leftover` | Which edges have dub sound where the reference is still silent (`["start"]`, ...) |
| `silent_dub` | Where the dub is silent under sound of the reference (`["start"]`, `["middle"]`, `["end"]`, ...) |
| `both_ways` | Also run with reference and dubbed swapped, expecting the mirrored answer |

The output always shows the edge notes, the stretches found and the sound the dub lacks or has left over, even when a case does not check them, so a warning nobody expected stands out.

## Synthetic cases

`tools/make_synthetic.py` builds cases whose answer is known by construction from one real reference/dubbed pair that is already in sync. Only the dubbed side is edited with FFmpeg, so each case keeps the real difficulty of comparing two different languages:

- constant offsets (+350, -1250, +4000 ms)
- frame-rate conversions (23.976 -> 25, 24 -> 25, 25 -> 23.976, 23.976 -> 24), one with 1 s of silence added on top and one with 1 s cut
- jumps (one of 200 ms, one of 1000 ms, several mixed)
- intros and endings: a 5 s logo, a 75 s recap, a replaced opening, an opening cut by 20 s, a 90 s opening removed, replaced end credits (to the end of the file, and followed by content both share)
- the dub silent for 15 s in the middle
- unrelated audio

```bash
python tools/make_synthetic.py --ref ref.eac3 --dub dub.eac3 --out synthetic/ \
    --base-delay-ms -10 --unrelated other.eac3 --foreign other.eac3
python tools/regression.py synthetic/synthetic_cases.json
```

`--base-delay-ms` is the delay the untouched pair already has, `--unrelated` adds files from other titles as unrelated cases, and `--foreign` is the audio used for logos, recaps and replaced openings. The edit times of the replaced endings are absolute, chosen for a pair about 51 minutes long.

Every synthetic case is also run with reference and dubbed swapped, so negative and positive delays, jumps both ways, and faster and slower dubs are all covered from one pair.

## Contributing

Contributions are welcome.

1. Fork the repository
2. Create a branch for your feature (`git checkout -b feature/amazing-feature`)
3. Run the tests, and the regression corpus if the change can affect a verdict
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request
