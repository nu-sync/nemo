# Live dictation preview

Nemo Fast shows its current prediction alongside the controls in one recording panel. The draft can
change anywhere as more speech arrives. Only the final text goes to the
clipboard and paste target. Anyone who can see your screen can see the draft.

The recording bar stays the same width. The red dot means the microphone is
recording. The timer shows elapsed seconds to two decimal places, using the
existing animation clock. The waveform follows microphone level.

- **Listening** means the microphone is recording and the draft worker is between updates.
- **Updating** appears when the worker starts a draft. The blue spinner keeps
  turning across short gaps. After 600 ms with no pending work, the bar returns
  to **Listening**. In layouts without a Draft label, **Live draft** identifies provisional text. Stop and Cancel skip the delay.

In **Settings… → Themes**, choose one of 20 presets or combine individual parts.
**Bar size** scales the panel, including the timer, meter, buttons and draft. Large is the original size. Medium, the default, uses 87.5% of each dimension and Small uses 75%. **Draft text size** lets you adjust the words independently.

<img src="images/recording-sizes.png" alt="The same Midnight draft at Small (348 points wide), Medium (406) and Large (464)" width="520">

**Position** keeps the controls at the bottom by default, with the draft above them. Choose **Top** to put the controls below the menu bar and the draft beneath them. **Opacity** adjusts the whole panel from 25% to 100% (default). Size, position and opacity also apply while transcribing.

Midnight uses the Cloud meter. Every meter shows the same measured history with the newest level on the right.
**Play sample** uses example text and levels. Changing a theme during recording keeps the draft and timer.

By default, changed text starts partially visible and fades in over 220 ms. Short line wraps animate over 160 ms. Unchanged beginnings and endings retain their opacity during corrections. Turning off **Fade in new words** or enabling macOS **Reduce Motion** makes these updates immediate. Neither animation delays transcript delivery.

The helper reports activity and text together with each authenticated audio
acknowledgement. Very short updates can finish between acknowledgements.
No extra polling connection or transcription pass is needed to display a draft.
The panel grows away from the controls and scrolls if the draft fills the display. Stop and
cancel clear it. A display error leaves the final transcript path available.

## Try it locally

The normal installed app shows drafts automatically with bundled Nemo Fast.
To keep words off screen, set `hide_live_draft = true` in the configuration
and restart. The following steps are for a separate development build.

For a fresh checkout, follow the [Nemo build prerequisites](development.md) and prepare the
Fast weights on this Mac. Build a separate developer app from the repository root.

```sh
cargo xtask runtime
mkdir -p dist/preview
cargo xtask package --preview-tools --output "$PWD/dist/preview/Nemo.app"
```

Quit any other copy of Nemo before using Right Option. Start the prototype
with the following command and leave the terminal open.

```sh
./scripts/try-live-preview.sh
```

Focus a text field. Tap **Right Option** once to start and again to finish and
paste. Repeat as needed. macOS may request Microphone or Accessibility access.
Quit from the menu or press Ctrl-C while idle. Reopen the installed Nemo when
finished. The launcher uses its own preferences under `artifacts/timed` and
links to existing model weights. It does not install an app or change login items.

The following developer modes can run alongside installed Nemo. Use the
on-screen controls in the microphone demo. Its final text prints in Terminal.

```sh
./scripts/try-live-preview.sh --sample
./scripts/try-live-preview.sh --once
```

## Record a demonstration

Install uv and FFmpeg, including ffprobe. The first invocation provisions the
locked Python video dependencies. The standard example uses a public ten-second
clip, checks its transcript and both activity states, and writes an MP4 under
`artifacts`. The report counts visible switches between Listening and Updating
while recording. Choose a fresh output name for each run.

```sh
uv run --locked scripts/record-preview.py
uv run --locked scripts/record-preview.py example.wav -o artifacts/example.mp4
uv run --locked scripts/record-preview.py example.flac --reference expected.txt -o artifacts/checked.mp4
```

The script converts input to 48 kHz mono PCM16, replays it at speaking speed
through Nemo Fast and records the native panel offscreen. It combines the
timestamped frames with the input audio on a light background. The final
two-second card shows the returned transcript. It does not simulate typing.
There is no desktop capture, speaker playback, microphone use or clipboard write.

The MP4 **contains the input audio and readable text**. Use public fixtures
for sharing. Intermediate frames live in a temporary directory. Passing
`--frames DIRECTORY` directly to the developer CLI retains those images.

This checks inference, UI state and movie output. It cannot verify a physical
microphone or visible paste. Frame export adds work, so use ordinary dictation
telemetry for Stop-to-dispatch latency. Normal builds omit the developer
command and the video script stays in the repository.

## Recording limits

The developer launcher requests a 1,000-second ceiling. The timer, auto-stop
deadline and microphone sample cap stop at **999.99 seconds**. A shorter
configured limit still applies. To opt into the full limit, set
`max_recording_seconds = 1000` and reopen Nemo. Normal installs keep their existing limit
(120 seconds for a fresh install). Legacy engines remain capped at five minutes.
The separate WAV demo accepts up to five minutes.

Nemo Fast bounds model context on extended recordings. When the active audio
reaches 100 seconds it chooses a quiet boundary between 75 and 90 seconds,
transcribes that opening section and continues with the remaining audio.
Completed text stays in the draft. Stop verifies the streamed audio against
the final WAV before reusing any completed sections. A mismatch triggers a
fresh pass over the authoritative audio. If a decode exhausts its token budget,
the helper retries smaller sections.

This can add latency when Stop coincides with a section change. A quiet
boundary can still split speech. The helper preserves the audio samples
across each cut, but punctuation and word choices can change.

## Verification

- Run `cargo xtask check` and `cargo clippy --locked --features preview-tools --all-targets -- -D warnings`.
- The packaged `preview-indicator --output DIRECTORY` exercises focus, fixed
  controls at both screen edges in all three sizes, opacity, timer width, activity changes without text changes, overflow and cleanup.
- The ten-second public video produced 26 different drafts, switched from
  Listening to Updating once and matched the final reference. A 40-second replay retained the opening.
- An accelerated 100-second public recording split at 83.25 seconds and matched
  all 246 reference words. A synthetic 999.99-second input with a fake decoder
  verified complete sample coverage. Full-length speech accuracy remains untested.

[Handy's overlay](https://github.com/cjpais/Handy/blob/8de12e54141f24efced16be581b648b0c9f9d0e0/src/overlay/RecordingOverlay.tsx#L356-L412)
distinguishes committed and tentative words. Nemo treats the whole text as a draft
because its final pass can revise any part of the recording.
