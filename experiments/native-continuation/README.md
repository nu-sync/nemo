# Cached Rust target continuation

This opt-in research arm uses Nemo's ordinary file and paced recording replay paths. It retains the qualified fixed-prefix check for the first pass. It needs a completed draft and a qualified BF16 audio/prompt prefix and row count. Each request starts fresh Rust target state, then rolls back the uncommitted suffix before scoring each new draft. The bound is 512 context rows, eight target passes including the first pass, and a three-second native I/O deadline. Failed or bounded requests restart on MLX before returning text. The same helper can run the qualified terminal-only worker through its original launcher.

| Variant | Target decisions | Hidden states for the MLX draft head |
| --- | --- | --- |
| NVR3 cached hidden | Rust | Rust scorer returns BF16 normalized hidden rows |
| NVR2 pinned draft | Rust | Pinned MLX replays the target backbone only on a nonterminal round |

Both variants run the MLX MTP draft and detokenization. The pinned producer omits the MLX vocabulary projection. Its extra backbone reconstruction, rollback, and draft-state preparation are recorded as `target_hidden_recompute_ms`. `native_score_ipc_ms` covers native target scoring, its input, and its reply. The first candidate score initializes ordinary full cached prefill instead of the terminal worker's immutable-prefix fast path. Report terminal speed separately from recovery coverage.

The native worker source here is the archived first-expert-precise revision. Its NVR3 mode previously matched final transcripts but diverged from pinned MLX at intermediate proposal boundaries. The archived inputs and performance results remain benchmark evidence. Requalification requires exact greedy IDs and accepted lengths at each scoring round, exact raw and formatted text, and both orders of paced replay.

## Build and stage a replay

```sh
CARGO_TARGET_DIR="$PWD/target/cached-continuation" \
  cargo build --release --locked --manifest-path experiments/native-continuation/Cargo.toml
shasum -a 256 target/cached-continuation/release/nemo-metal-verifier
```

The locked standalone worker rebuilt as SHA-256 `cc888d0f976b316b5ea8f0e57cadffa34e7e6bbac8a8dfa8fed675ca6ed7c3ca` on the reference Mac. The retained archival source can be compared directly to the prior experiment.

```sh
uv run --no-project python experiments/native-continuation/stage_profile.py \
  "$candidate_runtime_dir" \
  --profile-receipt "$qualified_receipt_directory" \
  --control-launcher "$qualified_outer_launcher" \
  --controller "$nemo_release_binary" \
  --worker "$PWD/target/cached-continuation/release/nemo-metal-verifier" \
  --pinned-draft
```

Use a fresh absolute `NEMO_DATA_DIR` and `NEMO_APP_PATH`. Configure the data directory with `backend = "mlx-audio"`, `paste = false`, `rust_metal = true`, and `rust_metal_runtime` set to the candidate's `run-helper.sh`. Use `terminal-control.sh` in the separate terminal arm. Both share the pinned checkpoint and qualified bank payloads. Pass frozen public WAVs to `nemo transcribe --replay-recording --json`. Omitting `--pinned-draft` stages NVR3. `--trace-dir` enables sensitive per-pass debug captures, so reserve it for dedicated public fixtures.

## Pinned attention arithmetic

`patches/pinned-sdpa.patch` is an independent experimental change to the archived worker. It reproduces pinned MLX attention with the same held inputs on large and short cached target rounds. The small windows include one-, two-, and three-row repairs. Whole-request continuation also depends on other stages, including cached recurrent state.

```sh
worker_source="$(mktemp -d)"
cp -R experiments/native-continuation/{Cargo.toml,Cargo.lock,src} "$worker_source/"
git -C "$worker_source" init -q
git -C "$worker_source" apply "$PWD/experiments/native-continuation/patches/pinned-sdpa.patch"
CARGO_TARGET_DIR="$PWD/target/cached-continuation-sdpa" \
  cargo build --release --locked --manifest-path "$worker_source/Cargo.toml"
```

For this arm, set `--worker` to the patched binary and pass its `--worker-sha256`, the pinned MLX C library via `--pinned-sdpa-mlxc`, and its `--pinned-sdpa-mlxc-sha256` when staging. On the reference system the patch rebuilt as `6f00f476c9c67c790b37dc4a950face4240289c2fb2d76d70724e8345e4a6c47`. The pinned MLX C library used for the short-path measurements had SHA-256 `972d6885834590bd941a19d81d84c626ef8fd16d8da8dc8b00d62ebd5958dad6`.

## Combined native arithmetic

The combined worker builds on the pinned attention variant with a pinned expert projection and cached SSD bridge. Its frozen verifier matched pinned greedy IDs on 20 saved passes in both repeats. A live scheduled draft still diverged on its second repair while yielding the same final IDs. These results keep the worker in research.

```sh
uv run --no-project python experiments/native-continuation/build_worker.py \
  "$native_build_dir" --variant combined --mlx-root "$pinned_mlx_package" \
  --expect-worker-sha256 db3c32f94a284946d21fa6fa4856eee84599d4ef7d728b4b75115971de92728f
uv run --no-project python experiments/native-continuation/stage_profile.py \
  "$candidate_runtime_dir" \
  --profile-receipt "$qualified_receipt_directory" \
  --control-launcher "$qualified_outer_launcher" \
  --controller "$nemo_release_binary" \
  --build-receipt "$native_build_dir/worker.json" \
  --pinned-sdpa-mlxc "$pinned_mlx_c_library" \
  --pinned-sdpa-mlxc-sha256 972d6885834590bd941a19d81d84c626ef8fd16d8da8dc8b00d62ebd5958dad6
```

The first command applies the two retained patches and records every compiled source fingerprint, the linked MLX library, and the rebuilt worker SHA in `worker.json`. The second consumes that receipt and stages the combined settings. To test a boundary fix against this same integration, pass `--boundary-patch` and that candidate's expected worker SHA to the build step. Point replay at the new staging directory's `run-helper.sh`.

## Dense projection and exact cached recurrent state

The `exact-dense` variant adds `patches/pinned-dense-ssm.patch` to the combined worker. It borrows the worker's existing Metal weight buffers for pinned MLX dense projection and convolution. This preserves the cached recurrent path's numerical results without copying another set of weights. Captured initial passes and the first two repairs of two field-shaped cases matched all 52 blocks and cached state. Later replay qualifies the candidate's controller behavior and performance.

Use the combined commands with `--variant exact-dense` and expected worker SHA-256 `b6458fdccdfb9bfc7f115f27e3f88e65250fa9891d176424c213bfc0d2dcdc7a`. Its build receipt automatically selects dense SSM and checks the pinned MLX and Jaccl dylibs. Pass `--no-stage-timing` to stage both candidate and terminal control for paced measurement with stage timing disabled. The candidate still records the actual route, per-pass offer and acceptance counts, native EOS, and elapsed native scoring time.

Add `--repair-only-ssm` when staging a separate repair-only arm. It uses the same exact-dense worker with `NEMO_RUST_VERIFIER_MLX_SSM=repair`. The initial target pass uses the native recurrent path and subsequent cached passes use the pinned SSD bridge. Compare it with an all-pass bridge launcher staged from the same build receipt. The launcher receipt records which mode ran.

For the short-repair native Mamba experiment, build `exact-dense` with `--boundary-patch experiments/native-continuation/patches/native-short-mamba.patch` and expected worker SHA-256 `953f75fb64f809b1be6868463c24b0ced8f5f2aa6c204623c937dbe32ac06a8f`. Stage that receipt with both `--repair-only-ssm` and `--native-mamba-dense`. This selects the direct Metal dense projections for short cached Mamba passes while keeping the pinned SSD state update. The FFI repair-only comparator uses the unpatched exact-dense worker and `--repair-only-ssm` alone.

The asynchronous short-repair experiment applies `patches/async-core.patch` after `patches/native-short-mamba.patch` and expects worker SHA-256 `a80759845a69412af96524cd6ac3ae4647d94b010296328d845790872aa7429b`. Stage with the same two short-repair settings and `--async-ssm`. The worker uses GPU-visible events to order the pinned SSD graph and the surrounding native projections. Pinned MLX supplies the Metal C++ headers from the same build root.

Prepared prefill is separately selectable. Repeat `--boundary-patch` with `experiments/native-continuation/patches/prepared-prefill.patch` after the native Mamba patch and expect worker SHA-256 `ea6ad91a4edeef8eaceaac0bd5c0db599972357c1dfc96a2598c82ff03aeb603`. Stage with the two preceding projection flags, `--prepared-prefill-prefix "$fixed_prefix_bf16"`, and `--prepared-prefill-prefix-sha256 fb9e0e82ae23057e20f9510fbf632fae66b9abf0d541491b3f7f0d26bcbd397b`. The six admitted shapes are 160, 197, 199, 229, 231, and 289 rows. They share three banks retaining 149,483,520 bytes (142.56 MiB) with the common prefix input. This count excludes object overhead and transient startup allocations.

For the geometry-signature experiment, apply `patches/prepared-geometry.patch` after `patches/async-core.patch` and expect worker SHA-256 `fb076878746d3c5733e23695da7bf1a09dd4ced6991f836500d4fa03c704ace5`. Stage the asynchronous configuration with the pinned prefix file and digest above plus `--prepared-geometry`. This selects a prepared bank by target dispatch signature while retaining the original prefix and full-audio verification guards. The direct gate matched all 20 captured passes and all 16 final outputs. Six signatures deduplicated to four banks in the combined worker. The four banks and common input retain 199,211,008 bytes (189.98 MiB), excluding object overhead and transient allocations.

The standalone vector prefill experiment adds `patches/vector-prefill.patch` after the geometry patch. Its worker SHA-256 is `70878bf56efcaa35eaa7db3f6970531e9564181d7b43a39f462568cb5b19da8c`. Add `--vector-prefill-scan` when staging the geometry arm. This affects admitted initial target passes. The bank construction, misses, cache rewind and repair execution use their existing scans. Frozen testing matched 20 BF16 replies and 648 retained tensors, with 2.684 and 3.092 ms paired median savings across the two resident visit orders.

In-stream SSM storage applies `patches/geometry-in-stream-store.patch` after the geometry patch and expects worker SHA-256 `faf091df8cf002c0f91494005fbab9efe8a6d2ead13ef0faa1e86d0e2c1c9484`. Add `--in-stream-ssm-store` to the asynchronous geometry launcher. The pinned MLX graph writes the destinations in-stream, removing separate device blit passes. The patch also preserves release failure handling and the builder removes the fault-injection compile setting. The archived repair study measured 5.63 and 5.32 ms median savings across the two orders and a 42.9 MB increase in warm process physical footprint versus its hardening-only arm. Those figures describe the isolated repair study.

To stage the combined arm, apply `patches/vector-prefill.patch` after `patches/geometry-in-stream-store.patch` and expect worker SHA-256 `79c97e2b0d82c76b3a8d256438a7f9685eabae0a3f06a4ab3ea2fda0291135ae`. Pass both `--in-stream-ssm-store` and `--vector-prefill-scan`. Keep the existing timing, capture and prepared-geometry settings for matched comparisons.

For the initial expert wave arm, append `patches/expert-waves-initial-only.patch` after the vector prefill patch and expect worker SHA-256 `80ed6657b7ffcdb23553eaf4c853c56ecd90d5b1ecc59bf5731696e5ef03c25c`. Add `--prepared-expert-waves` when staging this arm. The worker groups expert launches on prepared initial passes. Cache repair and ordinary initial misses use the existing path. The held check matched 22 BF16 outputs, raw expert projection tensors, and 729 retained tensors. The resident initial-score study saved 1.787 and 1.809 ms at the paired median across both visit orders, with 40 scores per arm and order.

## Reuse an interrupted scheduled preview

The measured stock and Rust arms share one controller with the ordinary helper embedded for bootstrap. Build that configuration in a separate controller checkout, then stage the experimental helper from this branch.

```sh
git worktree add --detach "$replay_controller_source" HEAD
git -C "$replay_controller_source" restore --source=6f056e3 --worktree -- \
  scripts/mlx-serve.py scripts/nemo_mtp.py
cargo build --release --locked --manifest-path "$replay_controller_source/Cargo.toml"
```

Pass the resulting controller to the stager and use it in both replay arms. Stage the continuation helper with `--scheduled-partial` to let an interrupted scheduled preview extend the final native offer. The controller names the preview only for the Rust/Metal profile. The helper can extend its offer with tokens already verified against that recording's preview audio. The Rust target verifies the entire offer against the final audio. Both offer sizes must fit the existing admission geometry, and a declined native attempt falls back using the original published hint.

The release rebuild matched all 17 Mach-O sections of the controller used in the replay. The complete file hash varies with link metadata, so each run's receipt records the hash of the controller it actually used.

Omit `--scheduled-partial` to isolate the handoff while retaining the same controller, helper and native worker. To compare with ordinary MLX, configure `rust_metal = false` and use the pinned stock runtime on that same controller. Keep stage timing disabled for both paced measurements. The helper's `scheduled partial` marker reports an aligned snapshot. Use the actual native offer, target scores and EOS to determine whether it was used.

## Register the Mamba time-step library at startup

Append `patches/mamba-dt-registration.patch` to the full expert-wave worker build and expect worker SHA-256 `faf0ae6c533d6484759b44a49ff1ebf8a99bfb7f938c6f66f854c5507a688bc9`. Stage the existing in-stream configuration with `--mamba-dt-source "$pinned_mamba_dt_source"`. Staging and the worker both validate the exact source digest `fd53ebccfa44061a153166731bc02394c48c428dca89b6735ed75515204a4837`.

This option prepares the named library with the pinned MLX compilation settings while the native worker starts. The usual first repair uses that library. The worker performs the inference graph on demand. Its `[mamba-dt-library] mode=source ready_ms=...` marker measures registration separately from Stop latency.

The pinned source and its original MLX license are in [assets/mamba-dt](assets/mamba-dt). The local asset is research-only and remains outside the packaged app.

The paced comparison matched transcripts in both orders. The disjoint holdout missed the forward performance gate, with pooled 5–15 s request medians of 102.31 ms on stock MLX and 106.84 ms on the registered profile across 16 requests per arm. This profile remains a separately selectable research arm.

## Mapped FC1 input on prepared expert passes

This experiment starts from the registered worker above. On a prepared
initial score, the expert kernel reads each BF16 row directly using a map
of source offsets. It keeps the stable routing order and avoids packing a
copy of each 2,688-value row for every expert that received it. The map
uses one 32-bit offset per routed row. Cached repairs and initial scores
outside the prepared expert-wave path use the control's dispatch.

Build the registered worker in a new directory with one additional
`--boundary-patch experiments/native-continuation/patches/prepared-mapped-fc1.patch`
after `mamba-dt-registration.patch`. Set `--expect-worker-sha256` to
`daf558c025132085514dd02a1cc36b52b98fdb325927c73dd2ab2e4ea2d4f7df`.
Pass the generated `worker.json` to the stager with the registered
profile's settings, including `--prepared-expert-waves` and
`--mamba-dt-source`. The candidate retains the control's original
expert bucket kernel.

On seven held initial-score captures repeated 14 times per order, the
candidate saved a paired median of 1.640 ms with the control first and
2.732 ms with the candidate first. It won 96 of 98 pairs in each
order and improved p95 and p99 in both. Target IDs and final hidden
bytes matched the registered worker on every capture.

Against stock MLX on paced replay, the seven speech-ending clips saved
a paired median of 4.890 and 4.783 ms in the two visit orders. In the
first order the slowest request rose from 136.03 to 172.55 ms, which
also raised p95 and p99 at this sample size. The disjoint eight-clip
holdout passed both orders with paired savings of 6.412 and 2.531 ms.
The primary tail regression leaves this worker a research candidate.

## Resident short-attention diagnostic

Use `patches/short-sdpa-resident-event.patch` alone as the boundary patch on `exact-dense`. The recorded worker SHA-256 is `fec427e891a4777015eeeb48c3ed74774b9e6fbe7702a72f2a86d232e29ebf17`. The held-input diagnostic selects `NEMO_RUST_VERIFIER_MLX_SSM=repair` and `NEMO_RUST_VERIFIER_SDPA_RESIDENT=event`. On the two frozen three-row repair inputs, score and hidden bytes matched and the paired median savings were 0.750 and 1.962 ms across the two visit orders.

The event patch remains a separate diagnostic. The six-row field repair and composition with asynchronous Mamba still need measurement. Its raw Metal shared event is outside the pinned MLX error handler. If a producer fails before signaling, the outer worker timeout can retire it. An internal signal escape needs a tracked completion signal or an injected-failure check.

For the follow-up lifecycle experiment, apply `patches/short-sdpa-event-lifecycle.patch` after the resident-event patch and expect worker SHA-256 `285860a9e6f94499167ffcb09f73fbe86739344ea713560c41a5b4ba8d63bc46`. This version tracks MLX completion, checks failure at the end of the target pass, and watches Rust producer completion. The field and injected-failure checks for this revision remain separate from the earlier timing.

The stager snapshots the helper scripts and model manifest in the candidate directory. Both launchers start with the account home and the controller's fixed executable search path, then apply the staged settings. Diagnostic tracing and pinned-draft mode require explicit staging options.

The native worker and its dylibs remain at the absolute paths recorded in the receipt. The entry point reports a missing or unreadable required asset and exits before starting the helper. The receipt records byte digests for verification before replay.

## Bisect the resident full-decode screen

Each revision adds one optional patch to the last worker that advanced.
The screen compared complete resident decodes through EOS on an 11.390 s
speech-ending recording and a 9.310 s guard. An advance is provisional
until paced replay on independent recordings confirms it.

| Candidate | Change | Worker SHA-256 |
| ---: | --- | --- |
| 0 | Registered native control | `faf0ae6c533d6484759b44a49ff1ebf8a99bfb7f938c6f66f854c5507a688bc9` |
| 1 | [Mapped input to routed FC1](patches/prepared-mapped-fc1.patch) | `daf558c025132085514dd02a1cc36b52b98fdb325927c73dd2ab2e4ea2d4f7df` |
| 2 | [Stable SIMD expert bucket](patches/screen-02-stable-simd-expert-bucket.patch) | `6aa945fb22958cff416f0a24c76d1db87f1f5caa6334e4eefd879eb80ce537f3` |

From the repository root, set `native_build_dir` to a new output path and
`pinned_mlx_package` to the MLX package containing the reference
`lib/libmlx.dylib`. This builds the last worker in the table and checks
its complete binary digest. To reproduce an earlier worker, check out
its research commit first.

```sh
p=experiments/native-continuation/patches
set -- --variant exact-dense --mlx-root "$pinned_mlx_package"
set -- "$@" --boundary-patch "$p/native-short-mamba.patch"
set -- "$@" --boundary-patch "$p/async-core.patch"
set -- "$@" --boundary-patch "$p/prepared-geometry.patch"
set -- "$@" --boundary-patch "$p/geometry-in-stream-store.patch"
set -- "$@" --boundary-patch "$p/vector-prefill.patch"
set -- "$@" --boundary-patch "$p/expert-waves-initial-only.patch"
set -- "$@" --boundary-patch "$p/mamba-dt-registration.patch"
set -- "$@" --boundary-patch "$p/prepared-mapped-fc1.patch"
set -- "$@" --boundary-patch "$p/screen-02-stable-simd-expert-bucket.patch"
uv run --no-project python experiments/native-continuation/build_worker.py \
  "$native_build_dir" "$@" \
  --expect-worker-sha256 6aa945fb22958cff416f0a24c76d1db87f1f5caa6334e4eefd879eb80ce537f3
```

Use the registered profile and its pinned Mamba source with
`stage_profile.py`, substituting the generated `worker.json` and
retaining `--prepared-expert-waves` and `--mamba-dt-source`.
