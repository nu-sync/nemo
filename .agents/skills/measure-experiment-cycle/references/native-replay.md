# Compare a built NVR3 worker on a recording and a guard

Prepare a fixture suite once from provisioned local research assets. Supply the pinned MLX stock visit and capture oracle, qualified formatter binary, and staged continuation profile. The preparer takes stock text, golden frame and metadata digests from the oracle. For a retained-state repair, also pass `--repair-frames /absolute/pinned-repeat/request-dir --repair-clip STOCK_CLIP_ID`. These select the two consecutive full captures from the trusted MLX reference. The harness validates their common embedding prefix and committed tokens and sends only the new rows on the second request. Both modes use a one-pass guard.

```sh
uv run --no-project scripts/native_replay_campaign.py prepare-suite \
  --oracle "$oracle_json" --profile "$registered_profile" \
  --formatter "$formatter" --out "$suite_json"
```

At hypothesis selection, use the campaign clock's `start`. Build the changed worker once. Use a short JSON recipe with these fields:

| Field | Value |
| --- | --- |
| `id` | Open hypothesis ID from the campaign clock |
| `prediction` | Falsifiable gain and rationale on the affected case |
| `suite` | Object with absolute `path` and `sha256` for the prepared suite |
| `arms_manifest` | Absolute path to the build receipt with `control` and `candidate`; each provides an absolute `worker`, its `sha256`, and optional setting overrides in `env` |
| `python` | Absolute path to the provisioned research interpreter with the pinned tokenizer runtime |
| `build` | Optional command as an argument array; it builds the candidate and emits the arms manifest before admission |

```sh
uv run --no-project scripts/native_replay_campaign.py screen \
  --db "$campaign_db" --recipe "$recipe_json" --out "$new_run_dir"
uv run --no-project scripts/experiment_clock.py --db "$campaign_db" report
```

The campaign command verifies inputs, obtains the shared per-user GPU lock and invokes the benchmark with its automatic 60-second supervisor. Other cooperating worktrees use the same lock. For other GPU benchmarks use `experiment_clock.py --db DB gpu ID -- SUPERVISED_COMMAND`. Check for unrelated GPU work before admission. The report shows live GPU queue depth and oldest wait across cooperating campaigns for this user, plus completed wait percentiles for the selected campaign. If an owning clock process is forcibly killed, reconcile its last event after checking the supervisor has retired, then mark review or close inconclusive.

The benchmark compares both orders, logs target IDs, acceptances, per-pass normalized-state hashes and exact raw and formatted stock text, and requires the prepared-route marker. Timing covers the resident native score and reply. The harness targets 20 seconds and saves the supervisor outcome, observations, and a reviewed receipt with the projected disposition. The included terminal and two-pass captures end in EOS. Use a separately validated suite before drawing conclusions about other recording routes.

Read `reviewed.json`, then issue `clock stop ID advance|drop|inconclusive /absolute/run/reviewed.json`. A failed command, timeout, or missing cleanup evidence is inconclusive. The GPU is already released during review. Keep both workload orders and the stock and qualified Rust promotion gates for a combined winner. To recompute a saved screen's decision without acquiring the GPU, use `native_replay_campaign.py review RUN_DIRECTORY` through uv.
