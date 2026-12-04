"""Regenerate the charts from the published paired replay timings."""

import csv
import json
import math
from bisect import bisect_right
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 50
INK, MUTED = "#101828", "#566274"
BEFORE, AFTER = "#68788e", "#175ccf"
ECDF_MAX_MS = 140


def x(ms):
    return 110 + ms * 4.8


def y(fraction):
    return 379 - 214 * fraction


def steps(times):
    # Each observation contributes 1/n at its measured time. Keep ties vertical.
    path = [f"M{x(0)} {y(0)}"]
    for rank, ms in enumerate(sorted(times), 1):
        path.append(f"H{x(ms):.3f}V{y(rank / len(times)):.3f}")
    return " ".join(path) + f" H{x(ECDF_MAX_MS)}"


def chart(rows, group, title, subtitle):
    sample = [row for row in rows if row["workload"] == group]
    before, after = (
        sorted(float(row[key]) for row in sample) for key in ("before_ms", "after_ms")
    )
    size = len(sample)
    assert size and all(0 < ms <= ECDF_MAX_MS for ms in before + after)
    before_count, after_count = (bisect_right(times, LIMIT) for times in (before, after))

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="480" '
        'viewBox="0 0 840 480" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{subtitle}. Each step shows the share of replays finished by the given time '
        'after Stop. The dashed gray curve is before and the solid blue curve is after. '
        'Blue shading marks times by which more replays had finished after the change. '
        f'By {LIMIT} ms, {before_count} of {size} finished before and {after_count} of {size} after.</desc>',
        '<rect width="840" height="480" fill="white"/>',
        '<g font-family="Avenir Next, Arial, sans-serif">',
    ]

    def label(px, py, text, size=18, color=MUTED, anchor="start", weight=500):
        svg.append(f'<text x="{px}" y="{py}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    label(55, 59, title, 34, INK, weight=600)
    label(55, 91, subtitle, 20)
    svg.append(f'<text x="48" y="270" fill="{MUTED}" font-size="18" text-anchor="middle" '
               'transform="rotate(-90 48 270)">Replays finished</text>')
    for pct in (0, 25, 50, 75, 100):
        py = y(pct / 100)
        svg.append(f'<path d="M{x(0)} {py:.2f}H{x(ECDF_MAX_MS)}" stroke="#e6ebf2"/>')
        label(x(0) - 11, py + 5, f"{pct}%", 16, anchor="end")

    svg.append(f'<path d="M{x(0)} {y(1)}V{y(0)}H{x(ECDF_MAX_MS)}" fill="none" stroke="#aab6c8"/>')
    for ms in (0, 25, 50, 75, 100, 125):
        if ms == LIMIT:
            continue
        label(x(ms), 409, ms, 16, anchor="middle")
    label(x(LIMIT), 409, LIMIT, 16, INK, "middle", 700)
    label(x(ECDF_MAX_MS), 445, "Stop to formatted text (ms)", anchor="end")

    # Shade only intervals where the new curve has completed more replays.
    boundaries = sorted(set(before + after))
    for left, right in zip(boundaries, boundaries[1:]):
        low = bisect_right(before, left) / size
        high = bisect_right(after, left) / size
        if high > low:
            svg.append(f'<path d="M{x(left):.3f} {y(high):.3f}H{x(right):.3f}'
                       f'V{y(low):.3f}H{x(left):.3f}Z" fill="#e7f0ff"/>')

    threshold = x(LIMIT)
    svg.append(f'<path d="M{threshold} {y(1) - 8}V{y(0)}" fill="none" stroke="#8d9cb1" '
               'stroke-width="1.4" stroke-dasharray="2 4"/>')

    for name, times, color, left, dash in (
        ("Before", before, BEFORE, 591, ' stroke-dasharray="7 4"'),
        ("After", after, AFTER, 697, ""),
    ):
        width = 2.7 if dash else 3.15
        style = f'fill="none" stroke="{color}" stroke-width="{width}"{dash}'
        svg.append(f'<path d="M{left} 120h28" {style}/>')
        label(left + 36, 126, name, 17)
        svg.append(f'<path d="{steps(times)}" {style}/>')

    if before_count == after_count:
        py = y(after_count / size)
        svg.append(f'<circle cx="{threshold}" cy="{py:.3f}" r="4.5" fill="white" stroke="{INK}" />')
        label(threshold + 13, py + 25, f"{after_count} of {size} on both", 17, INK)
    else:
        for count, color, fill in (
            (before_count, BEFORE, "white"),
            (after_count, AFTER, AFTER),
        ):
            py = y(count / size)
            svg.append(f'<circle cx="{threshold}" cy="{py:.3f}" r="4.8" fill="{fill}" '
                       f'stroke="{color}" stroke-width="1.7"/>')
            label(threshold + 13, py - 10 if count in (0, size) else py + 23,
                  f"{count} of {size}", 17, color, weight=700)

    svg.extend(["</g>", "</svg>"])
    (HERE / f"{group}.svg").write_text("\n".join(svg) + "\n")


def latency_by_recording_time(rows):
    manifest_path = HERE.parents[1] / "benchmarks/speech/stop-workload.json"
    manifest = json.loads(manifest_path.read_text())
    durations = {clip["id"]: clip["seconds"] for clip in manifest["clips"]}
    pairs = sorted(
        (durations[row["clip"]], float(row["before_ms"]), float(row["after_ms"]))
        for row in rows if row["workload"] == "typical"
    )
    seconds, before, after = zip(*pairs, strict=True)
    p95_rank = math.ceil(.95 * len(pairs)) - 1
    p95_before, p95_after = sorted(before)[p95_rank], sorted(after)[p95_rank]

    ink, muted, blue, original = "#101828", "#566274", "#175ccf", "#68788e"

    def x_position(duration):
        return 122 + (duration - 5) * 66

    def y_position(ms):
        return 419 - ms * (211 / 130)

    def points(durations, timings):
        return " ".join(
            f"{x_position(duration):.2f},{y_position(ms):.2f}"
            for duration, ms in zip(durations, timings, strict=True)
        )

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="512" viewBox="0 0 840 512" role="img" aria-labelledby="title desc">',
        f'<title id="title">Replay p95 fell from {p95_before:.0f} to {p95_after:.0f} ms</title>',
        '<desc id="desc">Stop-to-formatted-text latency across 24 paired replays, plotted by recording duration. '
        'Hollow markers and a dashed line show the original schedule. Solid blue shows staggered previews. '
        'Shading shows the gap where original latencies rise above 50 ms and the new schedule is faster.</desc>',
        '<rect width="840" height="512" fill="white"/>',
        '<g font-family="Avenir Next, Arial, sans-serif">',
    ]

    def label(px, py, text, size=15, color=muted, anchor="start", weight=500):
        svg.append(f'<text x="{px}" y="{py}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    label(55, 66, "Replay p95 fell from", 42, ink, weight=600)
    label(55, 123, f"{p95_before:.0f} to {p95_after:.0f} ms", 48, blue, weight=700)
    svg.append(f'<text x="51" y="314" fill="{muted}" font-size="16" text-anchor="middle" '
               'transform="rotate(-90 51 314)">Stop latency (ms)</text>')
    for ms in (0, 50, 100):
        py = y_position(ms)
        svg.append(f'<path d="M122 {py:.2f}H782" stroke="#e6ebf2"/>')
        label(111, py + 5, ms, anchor="end")
    svg.append('<path d="M122 205V419H782" fill="none" stroke="#aab6c8"/>')
    svg.append('<path d="M122 201l-3 6h6z" fill="#aab6c8"/>')
    for duration in (5, 10, 15):
        label(x_position(duration), 447, duration, anchor="middle")
    label(782, 480, "Recording time (s)", 16, anchor="end")

    slow = [(duration, start, end) for duration, start, end in pairs if start > LIMIT and end < start]
    if slow:
        slow_seconds, slow_before, slow_after = zip(*slow, strict=True)
        shaded = points(slow_seconds, slow_before) + " " + points(slow_seconds[::-1], slow_after[::-1])
        svg.append(f'<polygon points="{shaded}" fill="#cadfff"/>')

    for name, timings, color, left, style, marker in (
        ("Before", before, original, 610, ' stroke-dasharray="6 4"', "white"),
        ("After", after, blue, 705, "", blue),
    ):
        width = 2.8 if name == "Before" else 3.3
        svg.append(f'<path d="M{left} 184h29" stroke="{color}" stroke-width="{width}"{style}/>')
        label(left + 36, 189, name)
        svg.append(f'<polyline points="{points(seconds, timings)}" fill="none" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linejoin="round"{style}/>')
        for duration, ms in zip(seconds, timings, strict=True):
            svg.append(f'<circle cx="{x_position(duration):.2f}" cy="{y_position(ms):.2f}" '
                       f'r="2.9" fill="{marker}" stroke="{color}" stroke-width="1.1"/>')

    if slow:
        gains = [start - end for _, start, end in slow]
        center = x_position((slow_seconds[0] + slow_seconds[-1]) / 2)
        label(center, 316, f"{min(gains):.0f}–{max(gains):.0f} ms", 16, "#123e88", "middle", 700)
        label(center, 340, "faster", 16, "#123e88", "middle", 700)

    svg.extend(["</g>", "</svg>"])
    (HERE / "latency-by-recording-time.svg").write_text("\n".join(svg) + "\n")


def durations(rows):
    """Show the paired change in Stop latency for the two clips near each length."""
    targets = (15, 20, 30, 45)
    rows = sorted(rows, key=lambda row: float(row["seconds"]))
    pairs = {target: [] for target in targets}
    for row in rows:
        seconds = float(row["seconds"])
        target = min(targets, key=lambda value: abs(value - seconds))
        delta = float(row["after_ms"]) - float(row["before_ms"])
        assert abs(delta) < 10
        pairs[target].append(delta)
    assert all(len(pair) == 2 for pair in pairs.values())

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="418" '
        'viewBox="0 0 840 418" role="img" aria-labelledby="title desc">',
        '<title id="title">Every wait changed by less than 10 ms</title>',
        '<desc id="desc">Eight paired replays, shown in four groups of two near 15, 20, 30 and 45 seconds. '
        'Each bar is the new Stop-to-formatted-text time minus the original time. '
        'Blue bars below zero are faster and gray bars above zero are slower. '
        'The same three clips took over 50 milliseconds on both schedules.</desc>',
        '<rect width="840" height="418" fill="white"/>',
        '<g font-family="Avenir Next, Arial, sans-serif">',
    ]

    def label(px, py, value, size=16, color=MUTED, weight=500, anchor="start"):
        svg.append(f'<text x="{px:.2f}" y="{py:.2f}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def position(delta):
        return 243 - delta * 9.7

    def signed(value, precision):
        return f"{value:+.{precision}f}".replace("-", "−")

    label(48, 55, "Every wait changed by less than 10 ms", 34, INK, 600)
    label(48, 86, "Eight paired replays · Stop to formatted text", 20)
    label(48, 121, "Change (ms)")
    for tick in (-10, -5, 0, 5, 10):
        py = position(tick)
        color, width = ("#aab6c8", 1.35) if tick == 0 else ("#e6ebf2", 1)
        svg.append(f'<path d="M100 {py:.2f}H781" stroke="{color}" stroke-width="{width}"/>')
        label(85, py + 5, signed(tick, 0) if tick else "0", 15, anchor="end")
    label(107, position(10) - 8, "Slower", 14)
    label(107, position(-10) + 18, "Faster", 14, AFTER)

    for index, (target, pair) in enumerate(pairs.items()):
        midpoint = 185 + index * 169
        if index:
            divider = midpoint - 84.5
            svg.append(f'<path d="M{divider:.2f} {position(10):.2f}V{position(-10):.2f}" stroke="#e6ebf2"/>')
        label(midpoint, 392, f"≈{target} s", 18, INK, 600, "middle")
        for px, delta in zip((midpoint - 26, midpoint + 26), pair, strict=True):
            py = position(delta)
            faster = delta <= -.05
            if abs(delta) < .05:
                svg.append(f'<circle cx="{px:.2f}" cy="{position(0):.2f}" r="3.5" '
                           f'fill="white" stroke="{BEFORE}" stroke-width="1.65"/>')
                value = "≈0"
            else:
                top = min(position(0), py)
                height = abs(py - position(0))
                color = AFTER if faster else "#75859a"
                svg.append(f'<rect x="{px - 8:.2f}" y="{top:.2f}" width="16" height="{height:.2f}" '
                           f'rx="1" fill="{color}"/>')
                value = signed(delta, 1)
            label(px, py + (20 if faster else -10), value, 15, AFTER if faster else MUTED, 650, "middle")

    svg.extend(["</g>", "</svg>"])
    (HERE / "durations.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    with (HERE / "timings.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    latency_by_recording_time(rows)
    chart(rows, "typical", "All 24 finished by 50 ms after the change",
          "Typical recordings · 5–15 s · 24 paired replays")
    chart(rows, "repeat", "The four slow clips improved on repeat",
          "Four clips · two paired repeats each")
    chart(rows, "short", "All short replays finished by 50 ms",
          "Recordings under 5 s · 8 paired replays")
    chart(rows, "long", "One long replay missed 50 ms in both runs",
          "Recordings over 15 s · 6 paired replays")
    with (HERE / "durations.csv").open(newline="") as source:
        durations(list(csv.DictReader(source)))
