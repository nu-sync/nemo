# Repository Guidelines

## Model Scope

Nemo's speech recognition is built around **NVIDIA Nemotron 3.5 Transcribe 30B-A4B**. Keep inference changes and performance experiments on this model. Optimize how Nemo runs it, including work performed during recording. Switching to a different speech recognition model, including Nemotron Speech Streaming, is outside the project's scope. [Model manifest](models/manifest.json)

## Project Inspiration

Nemo is heavily inspired by [Handy](https://github.com/cjpais/Handy). Use [research-handy](.agents/skills/research-handy/SKILL.md) to find features in its docs and trace their implementation when building additional features.

## Product Goal: Instant Dictation

Dictation should feel instant. For the typical 5–15 second recording, the transcript is pasted within **50 ms of Stop**, at the median and in the slow tail (p95 and p99), with no loss of transcript quality. Judge every change to the recording, inference and delivery path against this target.

The target was 100 ms until November 29, 2026. Progress came faster than planned: in one day the benchmark's Stop to paste fell from about 178 ms to about 123 ms at the median, and recordings under two seconds reached 100 ms. So the target is now 50 ms, and the work continues toward the best performance this hardware can give. 100 ms is the first milestone on the way, and typical recordings have not passed it yet.

- **Headline metric:** `stop_to_dispatch_ms`, from Stop to paste dispatch. `request_ms` is the inference share of it. Both come from the dictation log; see [read-nemo-telemetry](.agents/skills/read-nemo-telemetry/SKILL.md). The metric ends when the paste keystroke is sent. Visible insertion is not measured yet.
- **Report the tail with the median.** Give p50, p95 and p99 with the sample size, for recordings whose `audio_seconds` is 5–15. A change that helps the median and hurts p95 or p99 is a regression. Trace slow outliers to a cause; do not average them away.
- **Quality is a constraint.** Compare exact transcripts on the frozen corpus. A change that alters any transcript needs the maintainer's decision, however much time it saves.
- **Budget the whole path.** Audio finalization, the wait for the inference worker, the request and delivery all count. Prefer moving work before Stop, while the person is still speaking, to shaving work after it.
- **The agent drives.** The maintainer does not run the benchmarks, reports or `frontier.py` themselves. Asked to push performance, an agent runs the whole session and hands back results and the few decisions that are the maintainer's: [drive-nemo-frontier](.agents/skills/drive-nemo-frontier/SKILL.md). It may benchmark, edit, open pull requests and merge them once the checks pass. Installing the app, keeping a changed transcript and anything that costs the person memory, power or a changed default wait for the maintainer.
- **Work in two loops.** The outer loop chooses an idea, predicts what it saves and decides its fate: [push-nemo-frontier](.agents/skills/push-nemo-frontier/SKILL.md). The inner loop is one benchmark run that answers "is this change faster, with the text intact" in seconds: [fast-benchmark-nemo](.agents/skills/fast-benchmark-nemo/SKILL.md). An idea passes through the inner loop as a screen, a bracketed confirmation and a real-time run. `scripts/frontier.py` is the contract between the loops: `propose` records an idea with its prediction, `attach` adds each run and says what comes next, and `close` keeps or drops it. It refuses to keep an idea without a faster real-time run, or with a changed transcript the maintainer has not accepted, and it renders [the ledger](.agents/skills/push-nemo-frontier/references/ledger.md) of what shipped, what was dropped and what is open.
- **Hill-climb with the Stop benchmark.** It replays 24 dictation-sized clips through the MLX helper, silently. Screen each change in about 15 seconds: `uv run scripts/benchmark-stop.py --candidate installed --save-reference` once, then `uv run scripts/benchmark-stop.py --reference` after each edit. Confirm a difference with `--baseline installed` (about 50 seconds), and with `--baseline installed --real-time` (about 5 minutes) before keeping it. Only real-time runs count against the goal. See [the benchmark guide](docs/benchmarking.md#hill-climb-the-request-after-stop).
- **Baseline (2026-11-29, M5 Max, 11 field dictations of 5–15 s):** Stop to paste took 180 ms at the median and 253 ms at p95. Finalization and delivery took about 21 ms of that. Closing the microphone was 18 ms of it and now happens after the recording is sent, which leaves about 3 ms outside inference and about 47 ms of the target for the request. By the end of that day the real-time benchmark's request took 120 ms at the median and 180 ms at p95. [Performance history](docs/performance.md) has the experiments behind these numbers.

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

Run commands from the repository root. Use Rust, Homebrew, and Xcode Command Line Tools. Python 3.11+ is only needed for optional diagnostic scripts.

Run all Python scripting through **uv**: use `uv run --no-project` for standard-library scripts and `uv run --no-project python -m unittest` for Python tests. Use `uv run --locked` for scripts with inline dependencies and adjacent lockfiles. Do not install global Python packages or introduce a root Python project for these optional helpers.

- `cargo build --release --locked`: build `target/release/nemo`.
- `cargo run --locked -- run`: start the development daemon directly.
- `cargo xtask check`: run formatting, Clippy with warnings denied, and workspace tests. No model or microphone permissions required.
- `cargo xtask package`: build `dist/Nemo.app`.
- `cargo xtask install`: build, sign, safely install, and confirm the running app.
- `cargo xtask release-check`: inspect release inputs without publishing. Live dictation verification remains a separate authorized check.

See `docs/development.md` for setup and installation commands.

## Coding Style & Naming Conventions

Use `cargo fmt` and keep `cargo clippy --workspace --all-targets --locked -- -D warnings` clean. Follow existing four-space indentation, Rust `snake_case` functions/modules and `PascalCase` types, and Python standard-library conventions. Keep modules focused and changes small. The main event loop owns recording state and menu updates; keep microphone opening and inference work off the UI thread.

## Testing Guidelines

To read the dictation log for failures, slow steps and regressions, use [read-nemo-telemetry](.agents/skills/read-nemo-telemetry/SKILL.md).

To run a performance session end to end without the maintainer operating anything, use [drive-nemo-frontier](.agents/skills/drive-nemo-frontier/SKILL.md).

For the experimental Rust/Metal port, use [drive-mlx-rust-port](.agents/skills/drive-mlx-rust-port/SKILL.md) and the [port specification](RUST-MLX-SPEC.mc).

To push toward the 50 ms goal, use [push-nemo-frontier](.agents/skills/push-nemo-frontier/SKILL.md), the outer loop: say where the time goes, pick the idea with the most to give, predict its saving, test it in minutes, and keep or drop it. Read the ledger, or run `uv run scripts/frontier.py status`, before trying an idea.

To check in seconds whether a helper change is faster, use [fast-benchmark-nemo](.agents/skills/fast-benchmark-nemo/SKILL.md), the inner loop.

For MacBook inference tuning, use [optimize-nemo-inference](.agents/skills/optimize-nemo-inference/SKILL.md). Replay frozen audio silently and compare exact transcripts on the reference M5 Max.

Use Rust `#[test]` and Python `unittest`; name tests after observable behavior (`fresh_configuration_works_outside_the_checkout`, `test_*`). Add regression coverage for changed behavior. No numeric coverage threshold is configured. Run `cargo xtask check` before review. For dictation changes, follow `.agents/skills/verify-nemo/SKILL.md` to verify real recording, transcription, paste, and unloading.

## Commit & Pull Request Guidelines

Recent commits use `feat: ...` and `feat(install): ...`; prefer concise, imperative conventional subjects. PRs should explain the problem, resulting behavior, and exact validation commands/results. Link relevant issues and include screenshots for visible UI changes.

### Frontier PR benchmarks

Put a `## Benchmarks` section after the summary in every frontier performance PR. Use one row per metric and workload.

| Workload and sample size | Metric | Before | After | Delta |
| --- | --- | ---: | ---: | ---: |
| 5–15 s paced replay, n = … per arm | Inference request p50 | … ms | … ms | … ms |
| 5–15 s paced replay, n = … per arm | Inference request p95 | … ms | … ms | … ms |
| 5–15 s paced replay, n = … per arm | Inference request p99 | … ms | … ms | … ms |

Use the measured workload and name the timed interval. Calculate delta as after minus before. Report all three percentiles for suite comparisons and give both the clip count and requests per arm when clips repeat. Label warm screens, paced replays, and field Stop-to-dispatch observations in the workload column. For a focused clip, report its measured statistic and repeat count.

Below the table, identify the baseline and candidate, the replay method, and the exact raw and formatted transcript match counts. Include uncertainty, run-to-run noise, and timing caveats when they affect the decision. Mark provisional results and link to the detailed evidence or reproduction commands.

## Configuration & Agent Guidance

Skills live in `.agents/skills/`. `.claude/skills` is a symlink to that directory, so Claude Code and other agents read the same files: add or edit a skill under `.agents/skills/` only.

For isolated installation tests, set both `NEMO_DATA_DIR` and `NEMO_APP_PATH` to temporary absolute paths. Preserve pinned revisions and bundled licenses. Use `$wcygan-mode` for substantive engineering work when available; follow repository conventions and verify actual behavior.
