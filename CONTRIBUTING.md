# Contributing to Delay Check

Reports of a wrong result are as useful as code: most fixes here started with a pair of files that gave the wrong answer.

## Reporting a wrong result

Open an issue with the **Wrong result** form. What helps most:

- the whole output of `delay-check reference dubbed --details`;
- what the right answer is, and how you know (by ear, on a spectrogram, the delay you ended up applying);
- the times where it goes wrong.

Do not attach or link the audio or video of films and series. The output and the times are enough to start.

Before reporting, see [Known limitations](README.md#known-limitations) and [Troubleshooting](README.md#troubleshooting). For two versions of a film, the detail is [a guide to check by hand](README.md#two-different-versions), so a point a little off there is expected.

## Changing the code

How to set it up, how the code is organized and how to test it are in [docs/development.md](docs/development.md); how the analysis works is in [docs/how-it-works.md](docs/how-it-works.md).

1. For anything larger than a small fix, open an issue first, to agree on what to do.
2. Work on a branch from `main`.
3. Before the pull request, run what the CI runs:

   ```bash
   ruff check .
   pytest
   ```

4. Add a test that fails without your change.
5. If the change touches a threshold, the correlation or how the verdict is decided, run `tools/regression.py` on pairs it can affect, and say which ones and what came out. The unit tests cannot tell whether real files still get the right verdict. Without files of your own, `tools/make_synthetic.py` builds cases with a known answer from a pair that is in sync.
6. Update the README or `docs/` when what the user sees, or how the analysis works, changes.

Two things to keep in mind:

- **Speed counts as much as accuracy.** Time the analysis before and after a new check.
- **No media in the repository**: no audio or video, no titles, no paths of your machine. `tools/regression_cases.json` is ignored for that reason.

### Commit messages

One line that says what changes for the user, with a prefix (`feat:`, `fix:`, `docs:`, `perf:`), and below it why, when it is not obvious:

```
fix: measure a dub that lacks a long recap
```

By contributing you agree that your work is under the project's [MIT License](LICENSE).
