# Repository guidelines

## Product goal: Instant dictation

People should be able to press Start, speak naturally, press Stop on their last word and keep writing.

- Read the [dictation spec](docs/dictation-spec.md) for intended behavior and acceptance checks. The [performance mapping](docs/performance-mapping.md) connects that experience to code and measurements.
- **Cohere Transcribe 2 (2B)** ([`CohereLabs/cohere-transcribe-2.0`](models/manifest.json), Apache 2.0) running on Nemo's streaming MLX engine (`engine/`) is the sole speech engine, with **Clean transcript** enabled by default (`clean_transcript = true`). See [engine architecture & benchmarks](docs/cohere-transcribe-2-prototype.md) for how it works. Encoder windowing was [tried and rejected](docs/next-optimization-encoder-windowing.md). Do not retry it without new evidence.
- For 5–15 second recordings, aim for **50 ms or less from Stop to paste dispatch at p50, p95 and p99**, with no loss of quality. Report sample sizes. Keep improving the slow tail, reliability and resource use once the target holds.
- For feature inspiration, use [research-handy](.agents/skills/research-handy/SKILL.md) to trace Handy's behavior and implementation.

## Autonomous improvements

Invoke [$continuous-hill-climbing](.agents/skills/continuous-hill-climbing/SKILL.md) to start or resume a session. The agent chooses experiments, implements changes, runs comparisons and leaves evidence for the next session. Use [live telemetry](.agents/skills/read-nemo-telemetry/SKILL.md) to find what matters now. See [performance history](docs/performance.md) and [benchmarking](docs/benchmarking.md) as needed.

Keep the daily app available. Use isolated builds, silent replay and only opted-in private recordings. During GPU benchmarks, pause `~/Applications/Nemo.app` safely with `while_idle.py --preempt-live`. The agent owns the codebase, skill, and performance outcomes: commit, PR, squash-merge verified wins, and install via `.agents/skills/use-mbx/scripts/xtask install --verify-or-rollback` autonomously without waiting for approval (still report any transcript diffs, changed defaults, RAM deltas, and Joules in PR bodies and `experiments.md`). Spending more energy (higher Joules) is acceptable for faster performance (still report Joules), and benchmarking/qualification on battery power (`--allow-battery`) is allowed.

## Working in the repository

Nemo is a local macOS 26+ dictation app. The single root Rust 2024 workspace (`crates/nemo-daemon`, `crates/nemo-packager`, `crates/nemo-replay`, `crates/nemo-audio`, `crates/nemo-protocol`, `crates/nemo-build`, `xtask/`) and streaming MLX engine (`engine/`) build and package `Nemo.app` via `cargo xtask build`, `cargo xtask package`, `cargo xtask install`, and `cargo xtask verify`. Keep microphone opening and inference off the UI thread. Preserve pinned revisions, offline operation (`sandbox/local-only.sb`, `sandbox/engine-local-only.sb`), and bundled licenses.

- Run commands from the repository root. See [development](docs/development.md) for setup, packaging and installation. For isolated app tests set both `NEMO_DATA_DIR` and `NEMO_APP_PATH` to temporary absolute paths.
- Use [mbx](.agents/skills/use-mbx/SKILL.md) when available locally, including `.agents/skills/use-mbx/scripts/xtask` for nested Cargo commands. Keep separate targets per worktree. Otherwise use Cargo directly, as hosted CI does.
- Run Python through uv. Use `uv run --no-project` for standard-library scripts and tests, and `uv sync --offline --locked --script engine/nemo-engine.py` for the locked MLX engine environment. Avoid global installs and a root Python project.
- Put new benchmark commands in `scripts/benchmark-*.py` and call `supervise_script()` before `main()`. Use the [benchmark deadlines](scripts/frontier_budget.py) for ad hoc comparisons too.
- Add regression tests for changed behavior. Use Rust unit tests across `crates/` and Python `unittest` suites under `engine/tests/` and `scripts/tests/`. Run `cargo xtask check` before review. It does not run the formal models. After changing a file listed in [offline](verification/offline/source-map.json) or [capture](verification/capture/source-map.json) `source-map.json`, review the mapping, refresh the hash, then run `scripts/verify-offline-model.py` or `scripts/verify-capture-model.py`. For authorized live dictation checks follow [verify-nemo](.agents/skills/verify-nemo/SKILL.md).
- Edit project skills in `.agents/skills/`. The Claude skills directory links there. Use `$wcygan-mode` for substantive engineering work when available.
- When authorized, use concise conventional commits. Explain the change and reproduction steps in PRs. Link relevant issues, include screenshots for UI changes and follow the [performance PR format](.agents/skills/continuous-hill-climbing/references/benchmarks.md) for experiments.
- Pull requests run two [hosted jobs](docs/development.md#hosted-checks): `check` and `offline model`. The second fails after any edit to a file listed in [`source-map.json`](verification/offline/source-map.json), such as `main.rs`, until you review the edit against the mapping and [refresh its hash](verification/offline/README.md#negative-controls-and-maintenance). Never refresh a hash only to make the job pass.
