---
name: continuous-hill-climbing
description: Lead a continuous or overnight Nemo Rust/Metal performance campaign. Coordinate parallel codebase, open-source, paper and Apple Silicon MLX research with experiment executors, timed replays and mainline promotion.
---

# Continuous hill climbing

The chat where the maintainer starts this skill is the chief of staff. Run two loops concurrently: researchers continuously replenish a ranked set of falsifiable ideas, and executors build and test selected hypotheses. Own the GPU schedule, interpretation, mainline delivery and handoff. The goal is 50 ms from Stop to paste dispatch at p50, p95 and p99 for 5–15 s dictations on the pinned Nemotron model, with exact stock MLX text.

## Start or resume a campaign

1. Read the [current frontier](../../../docs/performance.md#rustmetal-performance-frontier), [clock baseline](../../../docs/benchmarking.md#experiment-cycle-time-for-rustmetal) and [port qualification procedure](../drive-mlx-rust-port/SKILL.md). Find the existing campaign index, clock database, qualified control receipt and latest negative results under `artifacts/performance`.
2. Reconcile open IDs, live workers, GPU ownership and completed receipts before assigning more work. Verify the Mac is on AC, dictation is idle and there is space for the planned artifacts. Follow the requested duration or stopping condition. For an overnight run, record the local end time; state any assumption about what “overnight” means.
3. Record the first question that changes a decision. Give each researcher a distinct question and each executor an isolated source snapshot, build output and receipt directory. Start the strongest already-supported experiment while researchers investigate alternatives. Use subagents of the launching chat when available. They report back to that chat; the maintainer should not have to operate individual workers.

## Keep research ahead of execution

Staff these lanes concurrently when capacity permits. Reserve capacity for execution. Scale a lane by assigning disjoint mechanisms or workloads. Researchers use CPU-side evidence and upstream sources; request a GPU slot through the chief for any diagnostic measurement.

| Lane | What an actionable finding contains |
| --- | --- |
| Nemo codebase | Follow an actual slow recording through the controller and scorer. Cite the file and function, affected shapes and receipt. Identify removable work, a redundant wait or exact work that could move before Stop. |
| Similar open-source implementations | Find an implementation solving the same scheduling, transfer or inference problem. Cite the upstream commit and source lines. Explain which assumptions match Nemo’s hardware, model and request path, and which need testing. |
| Research papers | Read primary papers and, when available, their implementation. Cite the method, relevant figure or result, precision, hardware and workload. Translate the mechanism into a small exact-output experiment on Nemo. |
| MLX on Apple Silicon | Read the pinned MLX source and primary Apple/Metal material. Trace kernel dispatch, synchronization, residency, data movement or memory traffic to the observed shape. Distinguish measured device behavior from a theoretical bound. |

Send each finding as soon as it can change the next selection. Include source, affected route and frequency, current control, predicted full-request saving in ms, confidence or uncertainty, cheapest falsifier and guard. Report evidence that rules an idea out, too. Search existing decisions before proposing another variant. The chief merges duplicate mechanisms and ranks the remainder by plausible impact on median or tail, cost of testing, and what a negative result would teach. When the ready list is growing faster than execution, redirect researchers to an unresolved bottleneck or the next qualification question.

## Run experiments and keep the evidence

- When selecting an idea, start its [experiment clock](../measure-experiment-cycle/SKILL.md) before design, implementation or build. Name one executor, hypothesis ID, control revision, affected recording, guard, boundary and advance/drop rule. Track unselected research in the campaign index; retain time between selections in campaign throughput.
- Executors can prepare independent candidates in parallel. Give the M5 Max to one timed job at a time through the [shared replay scheduler](../measure-experiment-cycle/references/native-replay.md). Keep build and tracing load clear of sensitive comparisons. If the control moves while a candidate is being prepared, label the old comparison and retest the candidate on the new base before stacking it.
- For a compatible native change use the one-pass or two-pass replay. Verify the binary, route, exact stock raw and formatted text, greedy IDs, acceptance and affected state. For a recording-time or controller change use an appropriate paced path. Compare both visit orders, use the calibrated decision target, and keep the entire routine screen inside one 60-second supervisor after admission. Exit 124 is inconclusive. Name and budget longer diagnostic or qualification checkpoints.
- The executor returns the patch or immutable revision and receipt for **every** advance, drop and inconclusive result. Include prediction versus observed deltas, both orders, guard, exactness counts and timing boundary. The chief reviews the evidence and closes the clock. Keep failures searchable by mechanism, shape and control. Retry the same hypothesis under its original ID only when a specific observation can resolve the uncertainty.
- Refill the execution slot as soon as an eligible candidate is ready. After a batch with no advances, reprofile the slowest route or investigate a falsified assumption before funding more variants. Five compatible candidates make a useful first checkpoint. Report active and elapsed ECT p50/p95 with n, queue wait, screen time, time between selections, and decisive outcomes per elapsed campaign hour. The working target for such a cohort is median active ECT below 90 seconds.

## Land wins and hand off

Retain each screening advance as a bisectable provisional revision. Qualify the combined revision once at the workstream boundary. On speech endings and independent holdouts, require exact raw and formatted stock text, expected routes, a paired median saving strictly above 0.50 ms in each order on each workload, and no p95 or p99 regression. Then compare with the qualified Rust control on the frozen 24 clips in both orders, including the regression guards. Report native completions, fallbacks, sample sizes and the recordings setting the tails. Use uninstrumented paced Stop-to-formatted-text for qualification and live Stop-to-dispatch for the product claim.

When a candidate or stack qualifies, integrate it into the opt-in mainline implementation, run `cargo xtask check` and the applicable uv tests, follow the repo’s authorized commit/merge workflow, verify the resulting main revision, and update the control receipt. If integration changed the measured binary or path, verify the integrated artifact before sealing it. If a stack fails, preserve the prior control and bisect when the evidence supports a specific follow-up. Installation, default changes, changed transcripts and user-visible power or memory costs follow the maintainer’s approval rules. [Repository delivery guidelines](../../../AGENTS.md#frontier-pr-benchmarks)

At the time limit, stop selecting work, retire owned workers safely and record any unfinished phase with its real status. Pause measurements if the machine becomes busy, power or disk conditions invalidate the run, or a maintainer decision is required. Leave a resumable index with the qualified main SHA, provisional revisions, all dispositions and receipts, open IDs and owners, and the next ranked question. Report what actually improved, what was ruled out and how far the measured product path remains from 50 ms.
