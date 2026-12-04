---
name: demo-nemo-pr
description: Show a real Nemo app test in a pull request. Use for recording a dictation demo, making a contact sheet, or adding a playable video with sound to a new or existing GitHub PR.
---

# Show Nemo working in a pull request

Open with one sentence describing what the user can do. Put the playable video
immediately below it, then a contact sheet for readers who skim. Follow with
the observed result, limitations and exact reproduction commands.
[PR #57](https://github.com/nu-sync/nemo/pull/57) shows the inline player.

## Capture the behavior once

Choose the shortest public fixture that exercises the change. For dictation,
build the candidate from the checkout under review. Use the
[developer prerequisites](../../../docs/live-preview.md#try-it-locally)
on Apple silicon with Fast weights, uv and FFmpeg. Prepare the pinned native
runtime with `cargo xtask runtime` if missing. From the repository root, run

```sh
mkdir -p artifacts dist/preview
out=$(mktemp -d "$PWD/artifacts/pr-demo.XXXXXX")
cargo xtask package --preview-tools --output "$PWD/dist/preview/Nemo.app"
uv run --locked scripts/record-preview.py --contact-sheet -o "$out/demo.mp4"
```

The default public garden clip checks the final text against a reference.
For another case, pass a WAV or FLAC and `--reference expected.txt`. Use a fresh
output name. Read the reported draft count, activity changes and match result.
Inspect the movie and PNG for readable text, transitions and unintended content.

The recorder replays audio at speaking speed and captures real AppKit panels
offscreen. It adds a background, the input audio and a final transcript card.
The sheet selects panels from that same movie. Neither proves microphone
capture, clipboard delivery, visible paste or production latency. For other UI,
capture the actual relevant flow with [verify-nemo](../verify-nemo/SKILL.md)
or [operate-nemo](../operate-nemo/SKILL.md) and apply the publishing steps below.
Never substitute an unrelated dictation clip or a mockup.

Use public or explicitly cleared audio and text. Check every visible surface,
including the final card. Keep PR-only files under ignored `artifacts/`.
Leave the installed app, clipboard and microphone alone for offscreen replay.

## Attach the files where they belong

Check `gh pr create --help` and `gh pr edit --help` for `--attach` (GitHub CLI
2.99 or newer). Use the CLI when the connector cannot upload media. Write
`$out/body.md` beside the files. Replace the prose and alt text in this example.

```md
Nemo shows a live draft as you speak and returns the final transcript when you stop.

![](./demo.mp4)

Unmute the player to hear the sample.

![Recording, two live drafts and the final transcript from one replay](./demo.png)

## Changes

Explain the behavior and anything reviewers should watch for.

## Reproduction / validation

Give the commands, fixture, observed result and what the test leaves unverified.
```

With authorization to publish, push the reviewed branch and use one of the
following commands from the directory containing the body. The matching local
references control placement. GitHub converts the video to a standalone
attachment URL and renders playback controls. Video attachments take no alt text.

```sh
# New PR. Set title to the conventional PR subject.
(cd "$out" && gh pr create --base main --head "$(git branch --show-current)" \
  --title "$title" --body-file body.md --attach ./demo.mp4 --attach ./demo.png)

# Existing PR. First fetch the current body, then edit only the media section.
gh pr view "$number" --json body --jq .body > "$out/existing.md"
# Insert the two local references and preserve all unrelated text before running this.
(cd "$out" && gh pr edit "$number" --body-file existing.md \
  --attach ./demo.mp4 --attach ./demo.png)
```

If an upload fails, inspect the remote body first. GitHub can apply part of the
edit. Preserve successful URLs and attach only missing files. A GIF or raw
repository link loses inline audio playback. Keep the PR open unless asked to merge.

## Verify what a reviewer sees

Set `number` to the PR number. Check the rendered description and the uploaded
bytes with the read-only verifier from the repository root.

```sh
uv run --no-project .agents/skills/demo-nemo-pr/verify.py "$number" "$out/demo.mp4" "$out/demo.png"
```

The verifier targets public Nemo PRs. It checks the player and sheet order,
the attachment bytes and the presence of audio and video streams. Also check
that the audio is meaningful, the opening sentence reads naturally and the
test claims match the recording. Share the PR link.
