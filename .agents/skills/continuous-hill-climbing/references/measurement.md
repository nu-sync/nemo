# Choose a measurement that covers the change

| Question | Starting point |
| --- | --- |
| Where does a live delay occur? | Match the installed identity to [telemetry](../../read-nemo-telemetry/SKILL.md). Trace one slow dictation and a nearby normal one from capture to delivery. |
| Does a Nemo Fast change help? | Use [packaged paced replay](../../../../docs/nemo-fast.md#measure-the-right-interval). Compare two verified Fast builds. The small example also exercises a legacy engine and is only a smoke test. |
| What about quality, longer speech and cost? | Adapt the [larger paired comparison](../../../../docs/nemo-fast.md#reproduce-the-projection-comparison) and [long recordings](../../../../docs/nemo-fast.md#paced-long-recordings). Match energy windows, power conditions, model state and workload. |
| Did capture, cancellation or delivery improve? | Exercise the app state transitions and controlled failures. With explicit live authorization use [installed verification](../../verify-nemo/SKILL.md) and the [scratch editor](../../operate-nemo/SKILL.md#verify-stop-to-paste-in-a-scratch-editor). Keep pending checks visible. |

The examples compare modes within a bundle. For a source change, run each
packaged build separately on identical inputs and settings, with distinct
output directories. Confirm both arms actually used Nemo Fast.

Replay ends at formatted text. It cannot establish paste latency or visible
insertion. For example, if the worker finishes early but dispatch is late,
measure the handoff through the event loop and delivery thread. A faster
decoder cannot explain that gap. If the request itself dominates, separate
preview wait from final scoring before tuning either.

Use original recorder inputs once through capture conversion. Verify the
actual executable, bundled helper, model, route and settings in both arms.
Check fallback counts. Compare uninstrumented timings after profiling.
Keep cold and warm results identifiable in the overall distribution. Break out
shorter and longer recordings. Report distinct clips and requests, sparse tails
and repeat variation. An unchanged aggregate word error rate can hide a changed
name, number or ending.

## Specialized tools

- [Inference profiling](../../optimize-nemo-inference/SKILL.md) covers Apple
  Silicon costs. Check that a profiler exercises the selected engine.
- [MLX Audio Stop benchmark](../../fast-benchmark-nemo/SKILL.md) and its
  [ledger](../../fast-benchmark-nemo/references/ledger.md) apply to the older
  helper. Its request timings cannot qualify Nemo Fast.
- For explicit Rust/Metal port work, resume the [native checkpoint](../../../../docs/rust-metal-dec02-checkpoint.md).
  Follow the [native qualification protocol](../../drive-mlx-rust-port/SKILL.md),
  including calibrated screens, fixed controls, exactness and holdouts. Use the
  [experiment clock](../../measure-experiment-cycle/SKILL.md) for native campaigns
  or when comparing development throughput. Its GPU queue coordinates cooperating
  benchmarks. The daily app can start recording independently.
- See [benchmarking](../../../../docs/benchmarking.md) for corpus and harness
  details. Preserve existing protocol-specific deadlines inside the session.
