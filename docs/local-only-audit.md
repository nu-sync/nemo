# Local-only operation and audit

Nemo performs inference on this Mac. macOS denies the app and its speech engine
external networking. Loopback TCP and local Unix sockets remain available. If a
sandbox cannot be applied, the operation stops. There is no cloud fallback.
Release builds have no opt-out. Debug builds accept `--no-sandbox`.

## Network authority

| Process | Profile | Network | Microphone |
| --- | --- | --- | --- |
| App and CLI | [`local-only.sb`](../sandbox/local-only.sb) | Local only | Only while recording |
| Speech engine | [`engine-local-only.sb`](../sandbox/engine-local-only.sb) | Local only | Denied |
| Model download helper | Built in [`sandbox.rs`](../crates/nemo-daemon/src/sandbox.rs) | TCP port 443 | Denied |

The app starts an `engine-launcher` that confines itself before the app does, so
every engine it starts inherits the stricter profile. The app and engine talk
over a Unix socket in a private temporary directory with mode 0700. The engine
opens no port. Its environment is cleared, then given `PATH`, `HOME`,
`UV_CACHE_DIR` and `NEMO_PYTHON` when set, plus fixed offline and MLX settings.

With a usable model, the app starts no network-capable helper. With a missing or
damaged model, it starts one helper before confining itself. The user starts the
transfer with **Prepare Model** or `nemo model download`. The private pipe to the
helper carries no URL, file contents, audio or transcript. The helper cannot read
ordinary user files, can write only the model folder, and cannot start other
programs. Killing it ends the download. It exits after success or when Nemo quits.

The helper builds URLs from the pinned manifest. It checks every redirect
against an HTTPS host list in [`model_store.rs`](../crates/nemo-daemon/src/model_store.rs)
before following it. The body request does not follow redirects. Proxies are
off and requests carry no credentials. Size and SHA-256 must match before a file
becomes usable. The sandbox limits the port and the application limits the host.
The sandbox does not authenticate DNS names. TLS does that.

If model files disappear after startup, the confined app cannot grant itself
network access. Run `nemo model download`, or reopen Nemo and choose **Prepare Model**.

The [lifecycle model](../verification/offline/README.md) checks that a transfer
cannot outlive its helper, and that a finished helper is retired before
recording resumes, under its documented OS assumptions.

Building from source is separate. Cargo, Homebrew, GitHub and signing timestamps
may contact their servers.

The optional [voice cleanup preparation](development.md#voice-cleanup) fetches
a pinned model, libraries and licenses at build time. The running app loads
these from its own bundle. It never fetches cleanup assets during capture.

## Local data

The streaming Rust daemon buffers PCM in memory and sends chunks to its
local MLX process over a Unix socket. The legacy `keep_recent_recordings`
preference has no active writer. Replay operates on separately supplied files.
The latest ordinary transcript stays in memory for Copy Last Dictation.
Setup has an independent, temporary test field. CLI transcription prints its
output. The clipboard, clipboard synchronization and receiving applications
have their own retention policies.

Ordinary recording also keeps a session-local mono PCM16 buffer at the input
rate, before speech resampling. At 48 kHz this uses 96 KB of samples per second.
The existing two-minute recording limit applies. Text Stop, silence and
cancellation discard the buffer without exporting a recording.

With **Voice cleanup** enabled, a local CPU model processes samples on the
capture worker. Nemo holds one clip and a short window for aligning the
correction. It discards the per-take model state at Stop or Cancel.
The explicit developer command `preview-voice-cleanup` reads a supplied WAV
under the microphone-denied profile and writes three comparison files to a
new private directory. Those files stay there until their owner removes them.

**Right Command + Right Option** requests a file. Nemo encodes AAC directly
into a unique M4A in `~/Library/Caches/Nemo/AudioClips`. An explicit data
directory uses its own `AudioClips` subdirectory. The directory has mode
0700 and the file has mode 0600.
The clipboard receives its file URL. Receivers can read it asynchronously and
may upload it on paste, even before you send a message. Quitting or updating
Nemo leaves published files available to those readers. Each clip expires
one hour after encoding. If Nemo is closed at expiry, the file can remain
on disk until the next launch. On launch Nemo removes expired clips and
resumes the remaining time for newer ones. macOS can purge caches, so save
a separate copy for long-term use. The shortcut leaves the last text result
unchanged.

Automatic paste checks the frontmost process and available window and field
identities. It never presses Return. Telemetry excludes file URLs, audio,
text, target identity and clipboard contents.

The app writes `daemon.log`. `nemo transcribe` writes `inference.log`. Both have
mode 0600. Timing events omit audio and transcripts. A failed step records the
same error text the app shows, which can name a microphone or a model path.
This is not a secure-erasure guarantee for RAM, swap, OS diagnostics or clipboard.

## Licenses and dependencies

Nemo is MIT. The Cohere Transcribe 2 weights and the code adapted from Hugging
Face Transformers and mlx-audio are Apache-2.0. The Handy-derived sounds are MIT.
The optional voice cleanup files carry their own notices. The app bundles these
under `Contents/Resources/licenses`. There is no Nemo account, subscription or
inference API requirement.

The macOS Rust graph is checked against a permissive-license policy and approved
registry sources using `deny.toml`. This check does not generate or collect
license texts.

## Verification and limits

[`verify-offline`](../.agents/skills/verify-offline/SKILL.md) runs real file
transcription under external-network denial and checks that IPv4, IPv6 and child
processes are refused while loopback works. With `--daemon` it also asks the kernel
what the running app, launcher and engine are denied. Transfer, resume and digest tests use
a local server. They do not contact the model hosts.

This is not an exhaustive audit of MLX, audio parsers, macOS, GPU drivers or every
dependency. Malicious code in the same account and a compromised OS are outside
this boundary.
