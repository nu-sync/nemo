"""Every repository path that the docs and skills name must exist.

The test reads tracked Markdown and checks:

- links, relative to the file, including `#heading` anchors
- paths in `backticks` and in code blocks, relative to the repository root or the file

It skips URLs, placeholders such as `<output>` and `$dir`, output folders that git
ignores, and `git` commands, which can name branches and deleted files. To name a file that
git no longer has, give a commit: `3ba110c^:scripts/old.py`.

It does not see reference-style links (`[a][b]`), HTML `src` and `href`, or paths in plain
prose. It also ignores a path in backticks whose first folder is not one at the repository
root, such as a skill's own references folder. Use a link for those.

A section about removed code may start with a paragraph beginning `**Historical`. Its
commands are not checked, so readers can see what was run. Its links still are.
"""

import re
import subprocess
import unittest
from functools import cache
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]

# Created by builds and benchmark runs, so a fresh checkout does not have them.
GENERATED = {"artifacts", "target", "dist", "vendor"}
# Top-level folders that code used to live in.
REMOVED = {"src", "twin", "helper"}
# The changelog names removed files. The Handy guide names files in Handy's repository.
ONLY_LINKS = ("CHANGELOG.md", ".agents/skills/research-handy/")
PLACEHOLDER = re.compile(r"[<>${}…]|\.\.\.")
LINK = re.compile(r"\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?[^)]*\)")
# A code span may wrap onto the next line but not past a blank one.
CODE = re.compile(r"(?<!`)(`+)(?!`)((?:(?!\n[ \t]*\n).)+?)(?<!`)\1(?!`)", re.S)
GIT_COMMAND = re.compile(r"(?:^|(?<=[;&|(]))\s*(?:\$ )?git\s[^;&|]*")
PATH = re.compile(r"(?<![\w./~$*:@%+{}>-])((?:\.{1,2}/)*[\w.@-]+(?:/[\w.@*?\[\]+<>${}…-]+)+/?)")
HEADING = re.compile(r"(#{1,6})\s+(.*)")


@cache
def tracked():
    """Files that git tracks or would add, so a new file counts before its commit."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return frozenset(name for name in listing.split("\0") if name and (ROOT / name).exists())


@cache
def folders():
    return frozenset(str(parent) for name in tracked() for parent in Path(name).parents)


def slug(heading):
    """The anchor GitHub gives a heading."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading.strip().rstrip("#").strip())
    return re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")


def blocks(text):
    """Yield (line number, line, in a code block, in a Historical section)."""
    fence, level, historical_level, starting = None, 0, None, False
    for number, line in enumerate(text.splitlines(), 1):
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark and (fence is None or line.strip() == fence):
            fence = mark[1] if fence is None else None
            continue
        if fence is None and (heading := HEADING.match(line)):
            level, starting = len(heading[1]), True
            if historical_level is not None and level <= historical_level:
                historical_level = None
        elif starting and line.strip():
            starting = False
            if line.startswith("**Historical") and historical_level is None:
                historical_level = level
        yield number, line, fence is not None, historical_level is not None


@cache
def anchors(text):
    found, seen = set(), {}
    for _, line, fenced, _ in blocks(text):
        if not fenced and (heading := HEADING.match(line)):
            base = slug(heading[2])
            repeat = seen[base] = seen.get(base, -1) + 1
            found.add(f"{base}-{repeat}" if repeat else base)
        found.update(re.findall(r'<a (?:id|name)="([^"]+)"', line))
    return found


def join(base, path):
    """Normalize `base/path`. None if it leaves the repository."""
    parts = [] if base == "." else base.split("/")
    for part in path.split("/"):
        if part == "..":
            if not parts:
                return None
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return "/".join(parts) or "."


def exists(path):
    if path is None:
        return False
    path = re.sub(r"^\.claude/skills\b", ".agents/skills", path)  # a symbolic link
    parts = path.split("/")
    return parts[0] in GENERATED or ".venv" in parts or path in tracked() or path in folders()


def broken_link(doc, text, target):
    """Why a Markdown link fails, or None."""
    if re.match(r"[a-z][a-z+.-]*:", target, re.I) or PLACEHOLDER.search(target):
        return None
    path, _, anchor = unquote(target).partition("#")
    path = path.partition("?")[0]
    if path.startswith("/"):
        return "use a path relative to this file"
    if path:
        doc = join(str(Path(doc).parent), path)
        if not exists(doc):
            return "no such file"
        text = (ROOT / doc).read_text() if doc.endswith(".md") and doc in tracked() else None
    line = re.fullmatch(r"L\d+(-L\d+)?", anchor)
    if anchor and not line and text is not None and anchor not in anchors(text):
        return f"{doc} has no such heading"
    return None


def named_paths(code):
    """Repository paths named in a piece of code or in backticks."""
    code = re.sub(r"\$(?:PWD|\{PWD\})/", "", GIT_COMMAND.sub("", code))
    roots = REMOVED | {name.split("/")[0] for name in folders()}
    for match in PATH.finditer(code):
        path = match[1].rstrip("./")
        first = re.sub(r"^(\.{1,2}/)+", "", path).split("/")[0]
        if first in roots and not PLACEHOLDER.search(path):
            yield path


def missing_path(doc, path):
    """Whether neither the repository root nor the document's folder has this path."""
    bases = (".", str(Path(doc).parent))
    if any(mark in path for mark in "*?["):
        return not any(any(ROOT.joinpath(base).glob(path)) for base in bases)
    return not any(exists(join(base, path)) for base in bases)


def problems(doc, text):
    prose, historical_lines, found = [], set(), []

    def check_code(number, code):
        if number not in historical_lines and not doc.startswith(ONLY_LINKS):
            found.extend((number, f"{path}: no such file")
                         for path in named_paths(code) if missing_path(doc, path))

    for number, line, fenced, historical in blocks(text):
        # Fences become blank lines, so an offset in the prose still gives its line number.
        prose += [""] * (number - 1 - len(prose)) + ["" if fenced else line]
        if historical:
            historical_lines.add(number)
        if fenced:
            check_code(number, line)
    prose = "\n".join(prose)
    for span in CODE.finditer(prose):
        check_code(prose.count("\n", 0, span.start()) + 1, span[2])
    prose = CODE.sub(lambda span: "code" + "\n" * span[0].count("\n"), prose)
    for link in LINK.finditer(prose):
        if reason := broken_link(doc, text, link[1]):
            found.append((prose.count("\n", 0, link.start(1)) + 1, f"link to {link[1]}: {reason}"))
    return [f"{doc}:{number}: {problem}" for number, problem in sorted(found)]


class MarkdownPathTests(unittest.TestCase):
    def setUp(self):
        if not (ROOT / ".git").exists():
            self.skipTest("needs a git checkout to know which files are tracked")

    def test_docs_and_skills_name_only_existing_paths(self):
        found = [problem for doc in sorted(tracked()) if doc.endswith(".md")
                 for problem in problems(doc, (ROOT / doc).read_text())]
        if found:
            self.fail(f"{len(found)} dead path(s) in Markdown. Fix the path, delete the text, or name "
                      "the commit that had it (3ba110c^:scripts/old.py). Paths in git commands are not "
                      "checked:\n  " + "\n  ".join(found))

    def check(self, text, *expected, doc="docs/example.md"):
        self.assertEqual([problem.split(": ", 1)[1] for problem in problems(doc, text)], list(expected))

    def test_finds_dead_links_paths_and_anchors(self):
        self.check("[a](gone.md)", "link to gone.md: no such file")
        self.check("[a](../README.md#not-a-heading)",
                   "link to ../README.md#not-a-heading: README.md has no such heading")
        self.check("Run `scripts/gone.py --fast`.", "scripts/gone.py: no such file")
        self.check("See `src/gone.rs`.", "src/gone.rs: no such file")
        self.check("```sh\nuv run scripts/gone.py\n```", "scripts/gone.py: no such file")
        self.check("See `scripts/gone-*.py`.", "scripts/gone-*.py: no such file")
        self.check('```sh\nuv run "$PWD/scripts/gone.py"\n```', "scripts/gone.py: no such file")
        self.check("`git fetch && uv run scripts/gone.py`", "scripts/gone.py: no such file")

    def test_finds_dead_paths_in_text_that_wraps(self):
        text = "# Title\n\n```sh\ntrue\n```\n\nSee [two\nwords](gone.md) and `uv run\nscripts/gone.py`.\n"
        self.assertEqual(list(problems("docs/example.md", text)), [
            "docs/example.md:8: link to gone.md: no such file",
            "docs/example.md:8: scripts/gone.py: no such file"])

    def test_accepts_living_paths_however_they_are_written(self):
        self.check("[a](../README.md) `README.md` `scripts/tests/` `scripts/benchmark-*.py`")
        self.check("`./scripts/speech_corpus.py` `scripts/speech_corpus.py:12` `../README.md`")
        self.check("# Two words\n\n[here](#two-words)")
        self.check("[a](../README.md#L10) [b](../README.md?plain=1#L10-L12) [c](../%52EADME.md)")
        self.check('```sh\n"$PWD/engine/run-engine.sh"\n```')

    def test_skips_what_a_checkout_cannot_contain(self):
        self.check("[a](https://example.com/docs/x.md) `artifacts/run/x.json` `target/debug/nemo`")
        self.check("`scripts/<name>.py` `docs/$name.md` `~/scripts/x.py` `/tmp/scripts/x.py`")
        self.check("`3ba110c^:scripts/benchmark-stop.py` `https://example.com/scripts/x.py`")
        self.check("```sh\ngit switch -c docs/new-guide\n```\n`git log -- docs/gone.md`")
        self.check("`engine/.venv/bin/python`")

    def test_a_historical_section_keeps_its_commands_but_not_dead_links(self):
        text = "## Old\n\n**Historical.** Gone.\n\n`scripts/gone.py`\n\n### Part\n\n`scripts/gone.py`\n"
        self.check(text)
        self.check(text + "\n[a](gone.md)", "link to gone.md: no such file")
        self.check(text + "\n## New\n\n`scripts/gone.py`", "scripts/gone.py: no such file")


if __name__ == "__main__":
    unittest.main()
