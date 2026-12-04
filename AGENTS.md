# Repository Guidelines

## Model Scope

Nemo's speech recognition is built around **NVIDIA Nemotron 3.5 Transcribe 30B-A4B**. Keep inference changes and performance experiments on this model. Optimize how Nemo runs it, including work performed during recording. Switching to a different speech recognition model, including Nemotron Speech Streaming, is outside the project's scope. [Model manifest](models/manifest.json)

## Project Inspiration

Nemo is heavily inspired by [Handy](https://github.com/cjpais/Handy). Use [research-handy](.agents/skills/research-handy/SKILL.md) to find features in its docs and trace their implementation when building additional features.

## Product Goal: Instant Dictation

Dictation should feel instant. For a typical 5–15 second recording, aim to dispatch the transcript paste within **50 ms of Stop**, at the median and in the slow tail (p95 and p99), with no loss of transcript quality. Judge every change to the recording, inference and delivery path against this target.

**Nemo Fast is the preferred engine.** Start with the [rolling Python and MLX helper](docs/nemo-fast.md). Keep the model loaded during quick experiments. Measure unfinished work at Stop and qualify changes with paced replay, word errors, energy and live dispatch where available. Keep the deprecated engines working for upgrades, rollback and comparisons. The following native campaign guidance applies to Rust/Metal work only.

Resume M5 Max performance work from the [December 2 campaign checkpoint and installed Rust continuation profile](docs/rust-metal-dec02-checkpoint.md). Use opt-in retained microphone recordings alongside the public suite. Keep stock MLX as the exact-text oracle and the qualified one-pass Rust profile as the frozen-24 promotion comparator.

- **Headline metric:** `stop_to_dispatch_ms`, from Stop to paste dispatch. `request_ms` is the inference share of it. Both come from the dictation log; see [read-nemo-telemetry](.agents/skills/read-nemo-telemetry/SKILL.md). The metric ends when the paste keystroke is sent. Visible insertion is not measured yet.
- **Report the tail with the median.** Give p50, p95 and p99 with the sample size, for recordings whose `audio_seconds` is 5–15. A change that helps the median and hurts p95 or p99 is a regression. Trace slow outliers to a cause; do not average them away.
- **Quality is a constraint.** Compare exact transcripts on the frozen corpus. A change that alters any transcript needs the maintainer's decision, however much time it saves.
- **Budget the whole path.** Audio finalization, the wait for the inference worker, the request and delivery all count. Prefer moving work before Stop, while the person is still speaking, to shaving work after it.
- **The agent drives.** The maintainer does not run the benchmarks, reports or `frontier.py` themselves. Asked to push performance, an agent runs the whole session and hands back results and the few decisions that are the maintainer's: [drive-nemo-frontier](.agents/skills/drive-nemo-frontier/SKILL.md). It may benchmark, edit, open pull requests and merge them once the checks pass. Installing the app, keeping a changed transcript and anything that costs the person memory, power or a changed default wait for the maintainer.
- **Budget routine performance checks.** Give a built candidate one 60-second wall-clock budget for setup, the affected case and guard, comparison, and cleanup. Include retries and all visits in that same budget. Run the complete check through `uv run --no-project scripts/frontier_budget.py screen -- COMMAND [ARGS...]`. Record advance, drop, or inconclusive from its evidence. A timeout is inconclusive. Reserve longer checks for paced qualification, diagnosis of a specific regression, or promotion. Use `checkpoint --reason qualification|regression|promotion --seconds N -- COMMAND [ARGS...]` with a finite budget for the whole checkpoint.
- **Use the calibrated Rust screen budget.** Use a 15-second evidence cutoff for comparable warm two-recording first-score screens. Keep the 60-second hard ceiling including cleanup. When the workload or protocol changes, recalibrate on 20 consecutive real candidates, scoring 15, 20, 30, and 60 seconds from each run. Choose the shortest cutoff that preserves at least 19 of 20 full-screen decisions, drops no candidate the full screen advances, and saves time including follow-ups. Stack provisional winners and qualify the combined revision at the end of the workstream. [Calibration protocol](.agents/skills/drive-mlx-rust-port/SKILL.md#calibrate-the-rust-screen-budget)
- **Time the development loop.** Use [measure-experiment-cycle](.agents/skills/measure-experiment-cycle/SKILL.md) when selecting a hill-climbing hypothesis. Start its clock before design or coding, retain its ID across retries, and stop after cleanup and an evidence-backed decision. Use the [native replay harness](.agents/skills/measure-experiment-cycle/references/native-replay.md) for built NVR3 candidates. Report active ECT p50/p95, elapsed ECT, queue depth and wait, and decisive experiments per elapsed campaign hour.
- **Choose a measurable change.** Use the [outer loop](.agents/skills/push-nemo-frontier/SKILL.md) to rank ideas by the time they could save after Stop. Start with the latest measured Rust bottleneck. Record the prediction, the easiest test that could disprove it, and the keep or drop decision.
- **Qualify Rust changes on the native path.** Verify the worker, flags and route, then compare exact target IDs, acceptance boundaries and affected tensors. Replay the same public speech-ending recordings and independent holdouts through the controller against stock MLX in both visit orders. Require exact raw and formatted text, a paired median saving greater than 0.50 ms in each order on each workload, and no p95 or p99 regression. Before promotion, compare against the qualified Rust control on the frozen 24 clips and regression guards. Report sample sizes, native completions and MLX fallbacks. Follow the [Rust/Metal benchmark workflow](.agents/skills/drive-mlx-rust-port/SKILL.md).
- **Screen MLX helper changes with the Stop benchmark.** For a change to the MLX helper itself, use the [fast benchmark](.agents/skills/fast-benchmark-nemo/SKILL.md) and its `frontier.py` receipts. The [benchmark guide](docs/benchmarking.md#hill-climb-the-request-after-stop) covers the warm screen, paired confirmation and real-time run.
- **Baseline (2026-11-29, M5 Max, 11 field dictations of 5–15 s):** Stop to paste took 180 ms at the median and 253 ms at p95. Finalization and delivery took about 21 ms of that. Closing the microphone was 18 ms of it and now happens after the recording is sent, which leaves about 3 ms outside inference and about 47 ms of the target for the request. By the end of that day the real-time benchmark's request took 120 ms at the median and 180 ms at p95. [Performance history](docs/performance.md) has the experiments behind these numbers.

New performance commands belong in `scripts/benchmark-*.py`. Call `supervise_script()` before entering `main()`. The required check discovers these commands and exercises them with a fake workload. Use the same outer supervisor for ad hoc commands or multi-command screens.

## Project Structure & Module Organization

Nemo is a local dictation app for Apple Silicon Macs running macOS 26+. The Rust 2024 binary is `nemo` (`nemo-dictate` package).

- `src/`: CLI and menu event loop (`main.rs`), audio, inference backend, model management, configuration, settings, shortcuts, and paste integration.
- `tests/cli.rs`: CLI integration tests; unit tests live beside Rust implementations.
- `xtask/`: Rust development commands; `.cargo/config.toml` exposes `cargo xtask`.
- `crates/nemo-build/`: shared native build, packaging, and installation code.
- `scripts/`: optional Python diagnostics and acoustic verification helpers.
- `assets/sounds/`: bundled audio and licenses. `models/manifest.json` pins model downloads; `vendor/NeMo-Speech.cpp/` holds native runtime sources.
- `docs/`: development, installation, performance, and verification details.

## Build, Test, and Development Commands

Run commands from the repository root. Use Rust, Homebrew, and Xcode Command Line Tools. The required checks use uv and Python 3.11+ for benchmark deadline tests.

Run all Python scripting through **uv**: use `uv run --no-project` for standard-library scripts and `uv run --no-project python -m unittest` for Python tests. Use `uv run --locked` for scripts with inline dependencies and adjacent lockfiles. Do not install global Python packages or introduce a root Python project for these optional helpers.

For local Rust work, use [use-mbx](.agents/skills/use-mbx/SKILL.md) when Mr. Boxington is available. Replace the leading `cargo` with `mbx` for builds, tests and Clippy. For `cargo xtask …`, use `.agents/skills/use-mbx/scripts/xtask …` so nested Cargo commands share the cache too. Keep a separate target per worktree. Fall back to the standard commands below when the tools are unavailable. Hosted CI uses plain Cargo.

- `cargo build --release --locked`: build `target/release/nemo`.
- `cargo run --locked -- run`: start the development daemon directly.
- `cargo xtask check`: run formatting, Clippy with warnings denied, workspace tests, and benchmark deadline contract tests. No model or microphone permissions required.
- `cargo xtask package`: build `dist/Nemo.app`.
- `cargo xtask install`: build, sign, safely install, and confirm the running app.
- `cargo xtask release-check`: inspect release inputs without publishing. Live dictation verification remains a separate authorized check.

See `docs/development.md` for setup and installation commands.

## Coding Style & Naming Conventions

Use `cargo fmt` and keep `cargo clippy --workspace --all-targets --locked -- -D warnings` clean. Follow existing four-space indentation, Rust `snake_case` functions/modules and `PascalCase` types, and Python standard-library conventions. Keep modules focused and changes small. The main event loop owns recording state and menu updates; keep microphone opening and inference work off the UI thread.

## Testing Guidelines

To read the dictation log for failures, slow steps and regressions, use [read-nemo-telemetry](.agents/skills/read-nemo-telemetry/SKILL.md).

For a continuous or overnight Rust/Metal campaign, use [continuous-hill-climbing](.agents/skills/continuous-hill-climbing/SKILL.md). The launching chat coordinates parallel researchers and executors, records every experiment, and lands qualified wins on main.

To run a performance session end to end without the maintainer operating anything, use [drive-nemo-frontier](.agents/skills/drive-nemo-frontier/SKILL.md).

For Rust/Metal worker and controller verification, use [drive-mlx-rust-port](.agents/skills/drive-mlx-rust-port/SKILL.md) and the [port specification](RUST-MLX-SPEC.mc).

Start the next native experiment from the [Rust/Metal results and priorities](docs/performance.md#rustmetal-performance-frontier). Use [push-nemo-frontier](.agents/skills/push-nemo-frontier/SKILL.md) to predict the saving and choose a test.

For an MLX helper change, read its [experiment ledger](.agents/skills/push-nemo-frontier/references/ledger.md) or run `uv run scripts/frontier.py status`, then screen with [fast-benchmark-nemo](.agents/skills/fast-benchmark-nemo/SKILL.md).

For MacBook inference tuning, use [optimize-nemo-inference](.agents/skills/optimize-nemo-inference/SKILL.md). Replay frozen audio silently and compare exact transcripts on the reference M5 Max.

Use Rust `#[test]` and Python `unittest`; name tests after observable behavior (`fresh_configuration_works_outside_the_checkout`, `test_*`). Add regression coverage for changed behavior. No numeric coverage threshold is configured. Run `cargo xtask check` before review. For dictation changes, follow `.agents/skills/verify-nemo/SKILL.md` to verify real recording, transcription, paste, and unloading.

## Commit & Pull Request Guidelines

Recent commits use `feat: ...` and `feat(install): ...`; prefer concise, imperative conventional subjects. PRs should explain the problem, resulting behavior, and exact validation commands/results. Link relevant issues and include screenshots for visible UI changes.

### Frontier PR benchmarks

Put a `## Benchmarks` section after the summary in every frontier performance PR. Use one row per metric and workload.

| Workload and sample size | Metric | Before | After | Delta |
| --- | --- | ---: | ---: | ---: |
| 5–15 s paced controller replay, n = … per arm | Stop to formatted text p50 | … ms | … ms | … ms |
| 5–15 s paced controller replay, n = … per arm | Stop to formatted text p95 | … ms | … ms | … ms |
| 5–15 s paced controller replay, n = … per arm | Stop to formatted text p99 | … ms | … ms | … ms |

Use the measured workload and name the timed interval. Calculate delta as after minus before. Report all three percentiles for suite comparisons and give both the clip count and requests per arm when clips repeat. Label warm screens, paced replays, and field Stop-to-dispatch observations in the workload column. For a focused clip, report its measured statistic and repeat count.

Below the table, identify the baseline and candidate, the replay method, and the exact raw and formatted transcript match counts. Include uncertainty, run-to-run noise, and timing caveats when they affect the decision. Mark provisional results and link to the detailed evidence or reproduction commands.

## Configuration & Agent Guidance

Skills live in `.agents/skills/`. `.claude/skills` is a symlink to that directory, so Claude Code and other agents read the same files: add or edit a skill under `.agents/skills/` only.

For isolated installation tests, set both `NEMO_DATA_DIR` and `NEMO_APP_PATH` to temporary absolute paths. Preserve pinned revisions and bundled licenses. Use `$wcygan-mode` for substantive engineering work when available; follow repository conventions and verify actual behavior.
