# Performance history

## Start or resume a session

Open a chat in this checkout and invoke
[$continuous-hill-climbing](../.agents/skills/continuous-hill-climbing/SKILL.md).
You can give it a duration or a focus.

```text
$continuous-hill-climbing for 30 minutes
$continuous-hill-climbing overnight, focusing on delays after inference
```

Keep using Nemo. The agent tests locally and leaves candidates for review.
The next session reads `artifacts/performance/hill-climbing/current.md` in the
primary checkout. The handoff and experiment history stay on this Mac.

## Where to start

[Cohere Transcribe 2](cohere-transcribe-2-prototype.md) is the current engine. See the [December evaluation](instant-dictation-results.md) for field and isolated replay evidence.
Start with recent [live measurements](benchmarking.md#observe-real-usage-separately)
from the installed build. The [dictation spec](dictation-spec.md) defines success
and the [performance mapping](performance-mapping.md) connects each delay to code.

For 5–15 second recordings, aim for **50 ms or less from Stop to paste dispatch**
at p50, p95 and p99. Once all three hold, track how often people still wait
longer, how long they wait and why. Protect accuracy, reliability and the gains
already measured. Look for improvements in readiness, longer recordings, energy
and memory as well.

## What earlier engines taught us

Until December 7, 2026 Nemo ran other speech engines: NeMo-Speech.cpp, MLX Audio,
Nemo Fast and a native Rust/Metal port, all on Nemotron 3.5 Transcribe. Commit
`3ba110c` replaced them. Their experiments, commands and raw tables are in git:

```sh
git show a2476ed:docs/performance.md
```

The lessons below are about this Mac and the dictation path, so they still apply.
**The numbers come from the removed engines on an M5 Max.** Measure again before
you quote one for Cohere Transcribe 2.

### The GPU forgets the model after about two idle seconds

macOS drops the GPU residency of MLX's memory about 2 s after the last GPU work
([mlx#4609](https://github.com/ml-explore/mlx/issues/4609)). The next request pays
to bring it back. Encoding took 10–11 ms back to back and 231–243 ms after 8 s idle.
A background refresh every 1,000 ms fixed this, and Nemo still sets it through
`MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`. A 250 ms interval was worse: the refresh
thread held a lock that requests need.

### The GPU clock also drops when idle

The GPU powers down within 50 ms of going idle and climbs back during the next
request. One second of idle made 24 requests 12% slower in total. Short pulses every
100–200 ms did not help, and neither did work at half duty. Only continuous small
work held the top clock, for about 4 W on the GPU and 5 W on one processor core. Held from
the first audio to Stop, it cut total request time by 9.4% (95% interval 7.1 to 11.8%)
and p95 by 11.0% over 24 clips in real time, and by 16.3% on 8 clips under two seconds.
No transcript changed. The current engine has no such hold, and nobody has measured one
on it. An unconditional wake at Stop was 10% slower, because it queued ahead of the request.
Read the clock states with `scripts/gpu_state.py`.

### Long benchmark runs slow the Mac down

After about 14 s of back-to-back work at 57–60 W, macOS capped the GPU clock.
Identical code then ran 3–24% slower for minutes. macOS reported no thermal pressure
for the first 48 s, so that reading cannot clear a run. Prefer short runs with pauses,
and add rounds instead of making a run longer. Two request streams at once made each
request about six times slower.

Other work on the machine only ever makes a request slower. A reference saved while
the Mac was slow made identical code look 8% faster, so measure both arms together and
alternate their order.

### Send the audio before closing the microphone

Closing the audio stream first added about 18 ms to every Stop. The transcript does
not need the stream to be closed.

### Some words are a coin flip

Two candidate words can score within one or two BF16 steps of each other. Of 679
decisions in 24 clips, three were that close. A change in pass size can flip those
without being wrong anywhere else. Review every changed transcript, and treat a change
on a known near-tie as rounding and any other change as a real difference.

### A gap in the draft schedule can look like a slow model

All four recordings over 50 ms in one 24-clip run ended inside a two-second gap
between drafts. Filling the gap moved p95 from 109.6 to 30.2 ms with the same model.

### Drafting less during silence saves work and costs a little latency

Pausing drafts while the speaker was quiet cut preview work in pauses by 72% and
energy in pauses by 79%. Median Stop to text rose from 27.6 to 32.7 ms.

### A better p95 can hide a worse p99

Rejecting early pause drafts improved p95 by 7.5 ms and worsened p99 by 11.1 ms over
24 clips. Look at the new slowest clip before accepting a tail improvement.

### MLX 0.32.5 broke a long recording

On November 25, 2026 we tried MLX 0.32.5 with a newer mlx-audio. It gained 0.5–1.5% on
5–30 second clips. On the 300-second clip at 16 kHz, word errors rose from 0.40% to
215.53%, and again with the order reversed. We stayed on 0.32.4, which the engine still
pins. That was the previous model, so it may not apply to Cohere. Check the 200 and 300
second clips before changing the pin.

### Silence detection

[Trimming silence](vad-experiment.md) saved 1–3% where 5% was required. [Speech scores
and lower thresholds](preview-detection.md) could not separate a whisper from noise.

### Measured hardware ceilings

With a model loaded, this Mac read memory at 531 GB/s (a sum over 1 GiB) and ran BF16
matrix multiplies at 57–61 TFLOPS (4096 and 8192 square).
