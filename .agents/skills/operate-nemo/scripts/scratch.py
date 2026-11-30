"""Own a native paste target for one acoustic run."""
from contextlib import contextmanager
import json
from pathlib import Path
import plistlib
import subprocess


def has_focus(pid):
    front = subprocess.check_output(["lsappinfo", "front"], text=True, timeout=3).strip()
    info = subprocess.check_output(["lsappinfo", "info", "-only", "pid", front],
                                   text=True, timeout=3)
    return info.strip() == f'"pid"={pid}'


@contextmanager
def editor(directory, phrase, wait):
    bundle = directory / "Nemo Delivery Check.app" / "Contents"
    binary = bundle / "MacOS/target"
    binary.parent.mkdir(parents=True)
    (bundle / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleExecutable": "target", "CFBundleIdentifier": "computer.nemo.delivery-check",
        "CFBundleName": "Nemo Delivery Check", "CFBundlePackageType": "APPL",
    }))
    source = Path(__file__).resolve().parents[4] / "scripts/verification/PasteTarget.swift"
    subprocess.run(["swiftc", source, "-o", binary], check=True)
    receipt = directory / "paste.jsonl"
    target = subprocess.Popen([binary, receipt, phrase])
    try:
        wait(lambda: receipt.exists() and has_focus(target.pid), timeout=6)
        yield target.pid, receipt
    finally:
        if target.poll() is None:
            target.terminate()
            target.wait(timeout=5)


def require_focus(pid):
    if not has_focus(pid):
        raise RuntimeError("Scratch editor lost foreground focus")


def insertion(receipt):
    raw = receipt.read_bytes()
    if not raw.endswith(b"\n"):
        return None
    lines = raw.splitlines()
    if len(lines) != 1:
        raise RuntimeError("Expected exactly one scratch paste")
    event = json.loads(lines[0])
    if not event["fixture_matches"] or not event["focused"] or not event["clipboard_matches"]:
        raise RuntimeError("Scratch insertion did not match the focused editor and clipboard")
    return event
