# Expert precision

Nemo Fast ships Nemotron 3.5 Transcribe with 4-bit routed experts, up from
3-bit. This page records what that change measured, what was ruled out, and
which precision experiments remain open. See [Nemo Fast](nemo-fast.md) for the
engine and [the conversion script](../scripts/convert-nemo-fast-4bit.py) for
how the checkpoint is built.

## Constraints

- **English dictation only.** Judge changes on English clips of 5–15 seconds
  first. Multilingual results do not count.
- **Fit a 48 GB Mac.** The recommended GPU working set there is about 38 GB,
  and macOS and other apps need room too. Keep the engine well below that,
  even for a one-off reference run.
- **Keep the latency goal.** Stop to paste should take 50 ms or less at p50,
  p95 and p99. Higher precision must not cost the slow tail.

## Current state

All results are streamed through Nemo Fast on an Apple M5 Max and scored
without case or punctuation.

| Experts | 150 clips, 5–15 s (3,539 words), runs 1 / 2 | 20 clips, 22–36 s (1,582 words) | Engine peak |
|---|---:|---:|---:|
| 3-bit (previous) | 95 / 96 errors | 34 errors | 26 GB with the packed copy |
| **4-bit (shipped)** | **90 / 90 errors** | **25 errors** | **19 GB** |
| Exact NVFP4 from NVIDIA | 90 / 89 errors | 25 errors (whole file) | 24.4 GB (reference model) |

- **4-bit vs 3-bit:** 5.5 fewer errors, with a paired bootstrap 95% interval
  of 0.5 to 11.5.
- **Exact NVFP4 vs 4-bit:** 0.5 fewer errors, with an interval of −7.5 to 9.0.
  That is no measurable gain.
- **Speed:** Stop to text was 27.4 ms vs 28.9 ms at p50 and 91.6 ms vs 85.6 ms
  at p95 (n = 36 per arm). Those differences are within run-to-run noise.

The 150 clips are LibriSpeech dev-clean and dev-other utterances of 5–15
seconds. For each split, eligible utterances are sorted by ID and 75 are drawn
with `random.Random("nemo-<split>")`. Utterances used in
[the long-case manifest](nemo-fast-long-cases.json) are excluded.

## Ruled out

- **NVFP4 expert kernels.** Running NVIDIA's NVFP4 experts unchanged gave no
  gain over the affine 4-bit conversion. It would also need new fused
  single-token and multi-token MoE kernels, because the current ones handle
  affine 3- and 4-bit only.
- **A tiled 4-bit packed copy.** The kernel itself was fast, but end to end it
  measured 31.8 ms at p50 and 106 ms at p95, at a 33 GB peak. Nemo reads the
  4-bit rows in place instead.
- **8-bit experts and BF16.** They would take about 34 GB and 63 GB, which a
  48 GB Mac cannot hold.

## Open investigations

Work through these in order. Each stops as soon as it shows no headroom.

1. **Higher-precision non-expert layers.** The shipped package keeps
   attention, Mamba, shared-expert and output layers at affine 4-bit.
   NVIDIA's NVFP4 release keeps them at higher precision, with FP8 Mamba
   projections. Compare that reference with Nemo Fast 4-bit, whole file, on
   the 150 clips. If the reference is clearly better, build 4-bit experts with
   8-bit non-expert layers. That costs about 3 GB more (an engine peak around
   22 GB) and needs no new expert kernel.
2. **5-bit experts.** These would peak at about 23 GB. Pursue them only if
   investigation 1 shows headroom that the non-expert layers do not capture.
   They need:
   - a 5-bit row reader, because 5-bit codes do not align to halfwords;
   - fused decode kernels in the Divergent runtime for that width.

   Measure decode speed as well, because each token reads 25% more expert
   bytes.
3. **6-bit experts.** These would peak at about 27 GB, which is borderline on
   48 GB. Consider them only if 5-bit helps and memory headroom on a real
   48 GB Mac is confirmed.
4. **Mixed precision by layer.** If the experts do have headroom, raise only
   the layers that matter. Rank layers by how much their quantization error
   changes the 150-clip transcripts, and spend memory there first.

## Related work not about precision

- **The slow tail.** Two private recordings of 9.5 s and 13.5 s took 54–94 ms
  from Stop to text with every checkpoint tested. This tail is the main
  obstacle to the 50 ms goal, and precision does not affect it.
- **A real 48 GB Mac.** Peak memory has so far been measured only on the
  128 GB development laptop. Confirm it on a 48 GB machine with typical apps
  open.
