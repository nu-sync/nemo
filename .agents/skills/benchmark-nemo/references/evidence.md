# Evidence, readiness, side effects, and cleanup

## What counts as a real run

The benchmark owns one native `nemo-speech serve` child at a time. It chooses a
loopback port and random API key, polls `GET /health` until HTTP 200, then sends
actual WAV multipart requests to `/v1/audio/transcriptions`. Startup has a
120-second readiness deadline; requests have a 300-second timeout. A healthy
server alone is insufficient: require actual fixture words and full recorded
first/warm requests. Warm excludes the first request, not arbitrary slow samples.

The runner's `results.json` contains:

- `state`, corpus manifest identity/selection, runtime/model/encoder identities,
  candidate options, script/scorer identities, environment, rounds/repeats/seed.
- `visits`: candidate, round, native PID, redacted command, log path,
  load-to-health milliseconds, and final status.
- `records`: fixture, candidate, round/repeat, first/warm stage, request time,
  actual text, word edits/WER, and status. `accuracy_failed` is not success.
- `summary`: per-candidate/per-fixture timing percentiles and error counts.
- `comparisons`: warm pairs and median paired percentage change per fixture.

The key is redacted in saved commands. Keep report/logs in ignored `artifacts/`;
records contain synthetic words, while generic logs and build notes can expose
local paths. Do not copy private daemon-log content into tracked skill references.
A fresh clone may not have ignored historical evidence; rerun, do not manufacture
missing files or substitute stored hypotheses for new inference.

## Audit every new runtime report

```sh
uv run .agents/skills/benchmark-nemo/scripts/audit-run.py \
  "$RUN/aa/results.json" --check-cleanup --output "$RUN/aa-audit.json"
```

Use the actual child output (`aa`, `screen`, `confirm`, or `stress`). The helper
requires complete alternating visits, successful recorded health/readiness,
response text and consistent WER status, all warm sample keys, identical paired
schedules, and no failed declared HTTP budget. Its output is bound to the report
SHA-256. It does not judge speed gains, independently listen/transcribe audio,
verify native-library build provenance, or establish an end-to-end SLO.

For a known quality failure, `--expect-accuracy-failures` requires at least one
actual failed WER check and labels the audit `complete_accuracy_failure_reproduced`.
Its exit 0 is reproduction success, not model acceptance. Never use this switch
to promote inaccurate output or mask a transport/readiness failure.

`--check-cleanup` probes only recorded positive PIDs with signal zero: it never
terminates a process. Run immediately after the benchmark. A PID that exists or
cannot be inspected makes cleanup inconclusive; it may have been reused. Omit
this flag for offline historical audits, and label their missing live-cleanup
coverage. A structural audit without the flag is not cleanup proof.

## Check side effects after success or failure

```sh
"$DAEMON" status > "$RUN/daemon-after.txt"
ps -A -o pid=,ppid=,comm= > "$RUN/processes-after.txt"
```

Compare the owned visit PIDs to those snapshots, and verify that the original
installed daemon remains available. The live app may naturally unload its own
idle model or receive outside activity; do not require its entire process list
to stay identical or stop it to manufacture that assertion.

The benchmark should create only its new report/log directory and temporary WAV
files, read existing corpus/runtime/models/configuration, use GPU/memory, and
launch/reap its own servers. Decoded WAVs live in a temporary directory that is
removed on normal completion, handled errors, or Ctrl-C. It makes no microphone,
speaker, clipboard, permission, installed-bundle, configuration, or power-setting
changes. Optional TTS/reference checks have separate documented cache downloads
and writes; they are not dry-runs and stay outside timing windows.

If installed/configuration immutability is a criterion, capture SHA-256 of the
actual installed executable and existing config **before and after**, retaining
only hashes/existence in the run evidence, not private config contents. Declare
outside user changes separately. Do not infer immutability from HTTP success.

## Interrupt and recover safely

Prefer foreground runs and Ctrl-C. For a background run, retain the runner's own
`$!` PID and send TERM only to that process. The runner handles Ctrl-C/TERM,
preserves partial results, and terminates/reaps its owned server. Preserve the
nonzero exit and partial report; do not resume by appending to that directory.
The helper rejects incomplete reports as intended.

After an unhandled crash or kill -9, inspect `results.json`, its visit PID,
redacted command/runtime path, start time, and OS process/parent identity before
any cleanup. Confirm it is still the test-owned process, then terminate only
that process if authorized. A stale PID can identify another application.
Never `pkill nemo-speech`, stop the installed daemon, or delete all temporary
files to clean a benchmark. If ownership cannot be established, report cleanup
inconclusive rather than guessing.

Retain `results.json`, console output/exit code, native logs, corpus check,
process snapshots, audit JSON, build identity notes, and the decision record.
Verify those files survive cleanup. End with the installed path unchanged unless
an explicitly authorized later step intentionally promoted the candidate.

## How the pause confirmation baseline was found

The November 29 hill climb started from local baseline `13285f8`. Field
telemetry grouped by build established which installed build could have
Stop-to-dispatch data. The candidate had no field delivery sample. The silent
replay measured inference requests and supplied the clip IDs for diagnosis.
The fresh baseline's p95 was 139.8 ms and p99 was 157.2 ms on 24 typical clips.

### From slow requests to testable changes

The investigation ranked individual replay requests, then used MLX stage
traces to compare offered and accepted hints, the first target token, and
extra decode rounds. For suspected scheduling failures it inspected the
level of successive 10 ms audio blocks around preview slots and Stop. The
external searches ran in parallel with that local work.

| Observation | Probe and finding |
| --- | --- |
| Incident handoff had a finished pause hint, but the stability check rejected a small word-ending change. The older hint accepted 3 of 15 tokens and recovery cost about 42 ms. | Allow the short correction only for a completed pause hint surrounded by matching words. Full-audio verification still checks the draft. The focused request fell from about 139 to 92 ms. |
| River restoration reached its pause just outside the 150 ms lead requirement. The scheduled preview had little time to finish before Stop. | Accept advances with 120 ms of lead. In the endpoint screen the request fell from about 137 to 100 ms. |
| The library preview at the onset of quiet offered punctuation that differed from the full-audio result. | Sweep the cutoff and silence padding on the saved prefix. A 160 ms preview-only extension gave the verifier a fully matching hint on this clip. The request fell from about 154 to 103 ms in the endpoint screen. The final verifier still receives the original complete capture. |
| The longest verification passes remained expensive even with accepted hints. | Overlap ASR and speaker work for one window and combine expert outputs in their original FP32 accumulation order. Compare stock and candidate encoder features and target hidden states by bit pattern. The four compared model inputs matched. A focused screen also exposed about 85 ms of first-use Metal compilation, which led to warming the kernels during model load. |

One research branch checked bounded lookahead in streaming ASR as a reason to
test waiting for acoustic context around a pause. Another investigated recycling
draft suffixes after a mismatch and proposed a separate experiment for Nemo.
The runtime branch located the pinned MLX reduction and checked which operation
order a fused kernel would need to reproduce. The timings and parity decisions
came from Nemo's own replays. [Selective Lookahead](https://arxiv.org/abs/2609.37611) ·
[SpecASR](https://arxiv.org/html/2507.18181v1#S4.SS2) ·
[MLX v0.32.4 reduction kernel](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/reduction/reduce_col.h#L4-L93)

### The counterexample that changed the fix

Discarding every pause more than 450 ms before its next slot saved 7.5 ms at p95
but raised p99 by 11.1 ms. One recipe resumed speaking after 70 ms of quiet.
Another stayed quiet through Stop and lost a usable preview under the blanket
cutoff. Waiting for 100 ms of quiet distinguished them, but sending all 100 ms
to the model changed the draft. Keeping the original 70 ms audio cutoff after
confirming the pause brought the two remaining slow requests from 120.9 and
138.6 ms to 91.1 and 93.1 ms with exact text in the two-clip screen.

### What qualified for the baseline

The final candidate ran once at recording speed on AC against the earlier
same-session `13285f8` arm. Across 24 typical clips it saved 10.5 ms at p50,
23.0 ms at p95 and 40.0 ms at p99. The 14 short and long guards replayed with
idle gaps capped at 350 ms for transcript parity. All 38 raw and formatted
transcripts matched. The two replays took 224 and 66 seconds respectively.
The maintainer accepted the result and promoted `6446c11` to local main.
Reverse-order replay and installed Stop-to-paste timing were pending at
promotion. The [subsequent verifier experiment](../../../../docs/performance.md#the-first-verifier-pass-on-a-correct-preview)
records the installed-first replay and field samples.
After installation the live MLX daemon loaded successfully and an isolated
replay of the recipe reproduced the benchmark text exactly.

The local evidence is under `artifacts/performance/`. These files are ignored
by Git and may be absent from a fresh checkout.

| Evidence | Local files |
| --- | --- |
| Per-request stage trace | `punctuation-p95-5nZP11/profile/stages/inference.log` |
| Hint, scheduling and cutoff probes | `tail-25ms-ZpOr7u/control-screen/results.json`, `endpoint-screen/results.json`, `seeds-actual.json` and `onset-screen/results.json` within that run |
| Exact model-output comparisons and cold penalty | `tail-25ms-ZpOr7u/encoder.json`, `model-outputs.json` and `encoder-screen/results.json` within that run |
| Rejected rule and final qualification | `tail-25ms-ZpOr7u/fast-typical/results.json`, `onset-typical/results.json`, `onset-guards/results.json` and `onset-comparison.json` within that run |
| Installed MLX parity smoke | `installed-6446c11-retry-YF6pH1/telemetry.jsonl` and `transcripts.json` |
