---
name: use-mbx
description: Reuse Rust builds across local Nemo worktrees with Mr. Boxington (mbx). Use for Cargo builds, xtask checks, cache misses, or disk pressure. Hosted CI stays on plain Cargo.
---

# Share local Rust builds

Run from the checkout root with the repository's pinned Rust toolchain.
Use explicit commands so a desktop agent and an interactive shell behave alike.
If `command -v mbx` fails, check `~/.local/bin/mbx` or use ordinary Cargo.
To install on another Mac, see the [upstream instructions](https://mr-boxington.jdx.dev/installation).
A global Cargo shim is optional.

```sh
mbx build --workspace --locked
mbx test --workspace --locked
mbx clippy --workspace --all-targets --locked -- -D warnings
```

For Nemo's `xtask`, use the [local launcher](scripts/xtask) with `jq` on
PATH. It builds the pinned workspace's xtask, reads its executable path from
Cargo and routes its child Cargo commands through mbx. With v2.0.0 here,
`mbx xtask check` alone ran nested Clippy and tests through plain Cargo.
Use `cargo xtask` if the launcher dependencies are missing.

```sh
.agents/skills/use-mbx/scripts/xtask check
.agents/skills/use-mbx/scripts/xtask package
```

Give each worktree its own default target. The first build can move an existing
`target/` into the managed cache and leave a symlink. Wait for active builds
in that checkout to finish before adoption. Leave explicit target overrides
in place when an experiment needs isolation. Keep benchmark inputs and
qualified binaries outside disposable build directories.

## Check reuse and disk pressure

- Use `mbx doctor` to check the toolchain, local store and clone support. A
  missing shim warning is expected with explicit commands.
- Read the build summary and use `mbx explain --last` in that checkout for
  misses. Keep profiles, features and flags comparable across worktrees.
  A first build fills the store. An unchanged rebuild in one tree mostly
  measures Cargo's freshness checks.
- Inspect `mbx stats`, `mbx settings get gc.max_total_size` and
  `mbx gc --dry-run`. The local setup uses a 24 GiB shared collection budget.
  This user setting applies across projects using mbx. Collection can evict
  rebuildable outputs. Preview its scope before requesting cleanup.
- On APFS, summing target sizes can double-count shared blocks and miss the
  store. Compare free-space deltas on an isolated volume including the store
  and all targets. Time identical locked builds in fresh worktrees, reporting
  the first fill separately from subsequent restores.

## Local measurement on December 4, 2026

At `867352c` with Rust 1.95.0 and mbx 2.0.0, six fresh worktrees ran
`build --workspace --locked` on one isolated APFS volume. Each row shows
one build per tool. Disk growth includes the shared store. The two restores
each recorded 228 hits and one miss.

| Worktree | Cargo wall time | mbx wall time | Cargo growth (KiB) | mbx growth (KiB) |
| --- | ---: | ---: | ---: | ---: |
| First, empty store | 20.92 s | 19.53 s | 972,948 | 905,964 |
| Second | 17.60 s | 4.06 s | 972,336 | 25,152 |
| Third | 17.20 s | 5.14 s | 972,224 | 25,104 |
| Total | 55.72 s | 28.73 s | 2,917,508 | 956,220 |

For reproduction, create all six detached worktrees before measuring.
Put an empty `MBX_CACHE_DIR` on that volume, allow enough free space for
collection to stay idle, and use the same prepopulated Cargo registry.
Run serially in order Cargo, mbx, mbx, Cargo, Cargo, mbx. Record
`/usr/bin/time -p` real time and the change in `df -k` used blocks after
syncing each build. Other machine activity can affect timings. Branch
changes, release builds and edits within a single tree can have different
reuse rates. Moving existing targets alone does not reclaim these bytes.
