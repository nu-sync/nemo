"""Regenerate the empirical CDFs from the published paired replay timings."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 50
INK, MUTED = "#172b3e", "#485d6c"
BEFORE, AFTER = "#b44716", "#006e83"


def x(ms):
    return 78 + ms * 5.8


def y(fraction):
    return 390 - 240 * fraction


def steps(times):
    # Each observation contributes 1/n at its measured time. Keep ties vertical.
    path = [f"M{x(0)} {y(0)}"]
    for rank, ms in enumerate(sorted(times), 1):
        path.append(f"H{x(ms):.3f}V{y(rank / len(times)):.3f}")
    return " ".join(path) + f" H{x(140)}"


def chart(rows, group, title, subtitle):
    sample = [row for row in rows if row["workload"] == group]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="466" viewBox="0 0 920 466" role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title>',
           f'<desc id="desc">{subtitle}. Each step shows the fraction finished by that time. Dashed orange shows the original schedule. Solid teal shows staggered previews. Higher is faster.</desc>',
           '<rect width="920" height="466" fill="white"/>',
           '<g font-family="Arial, Helvetica, sans-serif">']

    def label(px, py, text, size=17, color=MUTED, anchor="start", weight=400):
        svg.append(f'<text x="{px}" y="{py}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    label(24, 35, title, 26, INK, weight=700)
    label(24, 62, subtitle, 18)
    for pct in range(0, 101, 25):
        py = y(pct / 100)
        svg.append(f'<path d="M78 {py}H890" stroke="#ced8df"/>')
        label(66, py + 6, f"{pct}%", anchor="end")
    for ms in range(0, 141, 20):
        label(x(ms), 416, ms, anchor="middle")
    label(484, 449, "Time from Stop to formatted text (ms)", 19, INK, "middle")
    label(78, 132, "Finished", 16)
    svg.append(f'<path d="M{x(LIMIT)} 140V390" stroke="{MUTED}" stroke-width="1.8" stroke-dasharray="5 5"/>')
    label(x(LIMIT), 132, "50 ms", 17, INK, "middle", 700)

    for name, color, left, dash in [("After", AFTER, 405, ""), ("Before", BEFORE, 78, "10 5")]:
        times = [float(row[name.lower() + "_ms"]) for row in sample]
        assert all(0 < ms <= 140 for ms in times)
        finished = sum(ms <= LIMIT for ms in times)
        style = f'fill="none" stroke="{color}" stroke-width="3.5"'
        if dash:
            style += f' stroke-dasharray="{dash}"'
        svg.append(f'<path d="M{left} 91h42" {style}/>')
        label(left + 53, 97, f"{name}   {finished}/{len(times)} by 50 ms", 19, color, weight=700)
        svg.append(f'<path d="{steps(times)}" {style}/>')
        svg.append(f'<circle cx="{x(max(times)):.3f}" cy="{y(1)}" r="5" fill="{color}"/>')

    svg.extend(["</g>", "</svg>"])
    (HERE / f"{group}.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    with (HERE / "timings.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    chart(rows, "typical", "With staggered previews, all 24 clips finished within 32 ms",
          "5–15 seconds per recording  ·  One replay per clip and schedule")
    chart(rows, "repeat", "The four slow recordings improved in both run orders",
          "Four clips replayed twice per schedule  ·  Eight measurements per curve")
    chart(rows, "short", "Short recordings finished within 50 ms on both schedules",
          "Eight recordings under 5 seconds  ·  One replay per clip and schedule")
    chart(rows, "long", "One long recording exceeded 50 ms on both schedules",
          "Six recordings over 15 seconds  ·  One replay per clip and schedule")
