"""Check the public attachments and rendered media in a Nemo PR description."""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess


class Media(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if (tag == "video" and "controls" in attrs) or (tag == "img" and attrs.get("alt")):
            self.items.append((tag, attrs.get("src", ""), attrs.get("data-canonical-src", "")))


def verify(body, html, movie, sheet):
    media = Media()
    media.feed(html)
    # GitHub can sign the rendered sources. Compare IDs without printing signed URLs.
    ids = re.findall(r"https://github\.com/user-attachments/assets/([0-9a-f-]{36})", body)
    start = 0
    for tag, path in (("video", movie), ("img", sheet)):
        for index, (kind, src, canonical) in enumerate(media.items[start:], start):
            if kind != tag:
                continue
            asset = next((key for key in ids if key in src or key in canonical), None)
            if not asset:
                continue
            url = "https://github.com/user-attachments/assets/" + asset
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "60", url])
            if data == path.read_bytes():
                start = index + 1
                break
        else:
            raise SystemExit(f"Missing, out of order or different from the local {path.name}")
    streams = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", movie
    ])
    if not {"audio", "video"} <= {s["codec_type"] for s in json.loads(streams)["streams"]}:
        raise SystemExit("The uploaded movie needs both video and audio streams")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("movie", type=Path)
    parser.add_argument("sheet", type=Path)
    args = parser.parse_args()
    pr = json.loads(subprocess.check_output([
        "gh", "api", "-H", "Accept: application/vnd.github.full+json",
        f"repos/{{owner}}/{{repo}}/pulls/{args.number}",
    ]))
    verify(pr["body"], pr["body_html"], args.movie, args.sheet)
    print(f'{pr["html_url"]} shows a player with controls followed by the contact sheet.')
    print("Both public files match locally. The movie contains audio and video.")


if __name__ == "__main__":
    main()
