# Verification

Start with the silent checks. They use no microphone, speakers or clipboard.

| Question | Run |
| --- | --- |
| Does the code build and pass its tests? | `cargo xtask check`. No model weights or permissions needed. |
| Does the real model transcribe speech offline? | `cargo xtask verify`. It generates a WAV and uses the GPU. |
| Is the installed app ready to dictate? | `~/Applications/Nemo.app/Contents/MacOS/nemo readiness` |
| Can any process reach the network? | [verify-offline](../.agents/skills/verify-offline/SKILL.md). See the [local-only audit](local-only-audit.md) for what is enforced. |
| Can a download, recording or cancellation overlap unsafely? | The [offline](../verification/offline/README.md), [capture](../verification/capture/README.md) and [reliability](../verification/reliability/README.md) models |
| Does a spoken recording reach the clipboard or the editor? | [verify-nemo](../.agents/skills/verify-nemo/SKILL.md). It plays sound and opens the microphone, so get permission first. |

The offline and capture models first check that the source they describe has not
changed. At commit `a2476ed` both stop at that check with `Modeled source changed` or
`Modeled capture source changed`. [Review the mapping](../verification/offline/README.md#negative-controls-and-maintenance)
before you refresh a hash.

Passing one row says nothing about the others. A clipboard match does not show
that text appeared in an editor. Terminal permissions do not show what the app
opened from Finder can do.

For speed and word errors see [benchmarking](benchmarking.md). For real use see
[live telemetry](../.agents/skills/read-nemo-telemetry/SKILL.md).
