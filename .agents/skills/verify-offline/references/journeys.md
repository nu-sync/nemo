# Local-only verification journeys

| Journey | Prerequisites and entry point | Actions and required result |
| --- | --- | --- |
| Real offline file inference | Locked engine environment and model; `scripts/verify-offline.py` | Launch actual CLI under external-network denial; prove loopback works, IPv4/IPv6 and descendant curl are denied, exact synthetic words transcribe, private log permissions, isolated data cleanup. |
| Offline menu daemon | Graphical macOS session; verifier with `--daemon` | Launch isolated daemon with cached model references; identity PID matches, the engine launcher is the only idle child, warm starts one engine under it, the kernel denies all of them external networking and denies the launcher and engine the microphone, quit reaps owned processes. No microphone or clipboard operation. |
| Constrained model acquisition | Rust tests, no network | Run the policy, host allowlist, resumable-transfer and helper protocol tests. Explicit cached `nemo model download` verifies existing weights without replacing them. |
| Dependencies and packaged notices | Cached crate sources, cargo-deny, candidate bundle | Check advisories, licenses and sources, run release checks; inspect the bundle dependencies. |
| Acoustic dictation to clipboard | Installed candidate with existing macOS grants, and permission for sound | Follow [verify-nemo](../../verify-nemo/references/journeys.md#acoustic-round-trip). Visible paste is a separate check. |

## Downloader checks

```sh
cargo test --locked -p nemo-daemon --lib downloader::tests
cargo test --locked -p nemo-daemon --lib model_store::tests
cargo test --locked -p nemo-daemon --lib sandbox::tests
```

The sandbox test runs in a child so the irreversible policy cannot affect other
tests. Private reads outside the model folder must fail while model reads succeed.
Transfer, resume and digest tests use a **local server**, not Hugging Face.

Redirects are allowed only to `huggingface.co`, `us.aws.cdn.hf.co`,
`cas-bridge.xethub.hf.co`, `cdn-lfs.huggingface.co` and `cdn-lfs-us-1.hf.co`. No test
contacts these hosts. A new host needs review. Do not permit all hosts or skip TLS
verification. Downloading the 4.3 GB model again is a separate check for when
hosted transfer must be proven. First launch without model files cannot
transcribe offline.

## Dependency and package checks

```sh
cargo deny --workspace --locked check advisories licenses sources --show-stats
cargo xtask release-check
```

Cargo-deny may refresh its public advisory database; it does not upload recordings
or source. Record its version, database revision, target, output and date. No
advisory finding is not a complete source-level audit of every dependency.

License metadata checks do not establish complete notice obligations for a
redistributed binary. That release work is separate from the offline lifecycle check.
`cargo xtask package` verifies the bundle signature. Check shipped binaries for
Homebrew or source-tree loader paths with `otool -L`.
