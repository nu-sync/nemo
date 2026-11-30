---
name: drive-mlx-rust-port
description: Run an agent-driven development and performance session for Nemo's Nemotron Rust/Metal port on M5 Max. Use when asked to advance the native verifier or recovery, close the gap with upstream MLX, or speed up the port's iteration loop.
---

# Drive the Nemo MLX-to-Rust port

Own the session from choosing the next change through measuring and integrating
confirmed gains on the experimental branch. Run the tools yourself and report
evidence and decisions. Start from the repository root.

## Match MLX before exploring new optimizations

While Rust is materially slower, treat the gap as a porting problem. Trace the
pinned MLX-Audio model, Nemo's MLX helper, and the MLX/Metal operations they
actually dispatch. Compare Rust and MLX on the same inputs and at the same
boundary. Find where their behavior or amount of work first diverges. Check
tensor shapes, dtypes and rounding, routes and reduction order, cache state and
rollback, passes per request, kernel selection, command submission, copies,
and allocations. Attribute each important difference to a source path and a
replay or timing that can test it.

Port the largest measured upstream advantage into the Rust path using the
same algorithm, precision, and state transitions where they matter. For
example, match MLX's cached recovery before tuning the cost of full-prefix
replays, and match its submission behavior before inventing a new scheduler.
Use MLX's observable behavior as the contract and preserve exact token and
transcript checks. Track fallback separately so MLX doing the recovery cannot
stand in for native recovery parity.

Move to novel algorithms or kernels once matched, repeated Rust-versus-MLX
runs show exact output and practical latency parity for the path being changed.
For product-wide exploration, check the median and tail on paced controller
replay. Judge closeness against measured run-to-run spread or a meaningful
tolerance recorded before the comparison. Record any remaining gap with its
cause and return to upstream matching if a material gap reappears.

## Run both feedback loops

1. **Establish the controls.** Read the [port spec](../../../RUST-MLX-SPEC.mc)
   and the [prototype guide](../../../docs/rust-metal-verifier.md). Check the
   current branch and preserve in-progress work. Use a dedicated worktree for
   the port once the prototype has a branch checkpoint. Identify the actual
   native and MLX binaries, checkpoint, prepared bank, and previous evidence.
   Save rebuilt binaries at distinct paths so the two benchmark arms cannot
   accidentally launch the same file.
2. **Pick the next divergence to close.** Follow the spec's outer loop. Start
   from matched stage timings and the clip setting the relevant tail. Record one hypothesis
   with predicted milliseconds, the workload, parity check, and the cheapest
   probe. Inspect the pinned MLX implementation and prior Nemo experiments
   when they can answer the mechanism. Treat capture/replay setup and
   turnaround time as things to measure and improve in their own right.
3. **Run the smallest meaningful inner loop.** Prefer a release worker replay
   with real captured tensors, a terminal draft, and a rejection case. Compare
   native to native for speed and use MLX as the correctness oracle. If the
   needed capture driver or fixtures are absent, produce the minimum reusable
   tooling or use a focused existing replay while building it. Escalate to
   [fast-benchmark-nemo](../fast-benchmark-nemo/SKILL.md) for warm screens and
   paired confirmation. Use paced replay immediately for changes that depend
   on recording or GPU idle timing. Keep one timed GPU run active and use the
   provisioned weights.
4. **Decide and integrate.** Keep a confirmed gain at the scope measured,
   with exact parity at the affected boundary. Run a combined check when
   adopting it as the next native control. Use paced controller replay and
   exact raw and formatted text for product conclusions. Account for native
   completions, MLX recovery, and requests without a draft. Record drops,
   counterexamples, and blocked ideas with their evidence. Attach qualifying
   product experiments to `frontier.py` according to
   [push-nemo-frontier](../push-nemo-frontier/SKILL.md).
5. **Reprofile and repeat.** Use the updated control to choose the next idea
   within the entrusted scope. Keep screen and confirmation times short enough
   to iterate in the same session. Continue until the requested milestone or
   budget is reached, or until remaining work depends on a concrete blocker
   or decision. If the GPU is busy, continue with independent code or capture
   review and retry when it is free.

## Integration and handback

Use `cargo xtask check` for Rust changes and the relevant Python tests for
helper or harness changes. Follow the current session's authority for commits,
PRs, merges, installation, and live checks. Keep the port opt-in. Bring changes
to transcript text, the installed default, or user-visible memory and power
costs to the maintainer for a decision. Clean up only the test processes you
started.

Report the latest native versus MLX gap, its largest explained cause, the exact
measurement boundary, and whether the evidence supports exploring novel ideas.
List what was integrated, dropped, or parked, with evidence links. Give paired
p50, p95, and p99 with sample sizes when reporting typical replay, and state
whether each result came from tensors, the warm helper, paced controller
replay, or actual Stop-to-paste dispatch. Name any pending decisions and the
next bottleneck supported by the measurements.
