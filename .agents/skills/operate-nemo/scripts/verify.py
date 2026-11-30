"""Exercise the signed app with a fresh daemon and controlled clipboard-only fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import tomllib

PHRASE = "The quick brown fox jumps over the lazy dog."


def wait(check, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(.08)
    raise TimeoutError("Timed out waiting for " + check.__name__)


def run(app, output):
    binary = app.resolve() / "Contents/MacOS/nemo"
    source = Path.home() / "Library/Application Support/Nemo"
    config = (source / "config.toml").read_text()
    config = re.sub(r"(?m)^paste\s*=\s*true\b", "paste = false", config)
    if tomllib.loads(config).get("paste") is not False:
        raise RuntimeError("Could not establish clipboard-only delivery")
    output.mkdir(parents=True, exist_ok=False)
    evidence = []

    def note(command, result):
        evidence.append([command, result])
        (output / "steps.json").write_text(json.dumps(evidence, indent=2) + "\n")

    with tempfile.TemporaryDirectory(prefix="nemo-ops-", dir="/tmp") as tmp:
        data = Path(tmp)
        (data / "config.toml").write_text(config)
        (data / "models").symlink_to(source / "models")
        (data / "setup-seen").touch()
        env = dict(os.environ, NEMO_DATA_DIR=str(data), NEMO_APP_PATH=str(app.resolve()))
        guard = data / "clipboard"
        subprocess.run(["swiftc", Path(__file__).with_name("Clipboard.swift"), "-o", guard], check=True)

        def cli(*args, check=True):
            return subprocess.run([binary, *args], env=env, check=check, capture_output=True,
                                  text=True, timeout=5)

        def status():
            return json.loads(cli("status", "--json").stdout)

        def action(*args, expected, ok=True):
            result = cli(*args, check=False)
            observed = (result.stdout if ok else result.stderr).strip()
            assert (result.returncode == 0) == ok and observed == expected, (args, observed)
            note("nemo " + " ".join(args), observed)

        with (output / "daemon.log").open("w") as log:
            daemon = subprocess.Popen([binary, "run"], env=env, stdout=log, stderr=log)
            board = None
            try:
                wait(lambda: cli("identity", check=False).returncode == 0)
                identity = json.loads(cli("identity").stdout)
                assert identity["pid"] == daemon.pid
                assert identity["sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
                note("nemo identity", identity)
                initial = status()
                assert initial == dict(activity="idle", active_dictation_id=None,
                                       last_completed=None, can_copy_last=False)
                note("nemo status --json", initial)
                action("copy-last", expected="copy-last: empty", ok=False)
                action("stop", expected="already-stopped")
                board = subprocess.Popen([guard, PHRASE], text=True, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE)
                assert board.stdout.readline().strip() == "ready"

                def clipboard(command, expected):
                    board.stdin.write(command + "\n")
                    board.stdin.flush()
                    observed = board.stdout.readline().strip()
                    assert observed == expected, observed
                    note("clipboard " + command, observed)

                action("start", expected="starting")
                wait(lambda: status()["activity"] == "recording")
                active = status()
                assert active["active_dictation_id"] is not None
                note("nemo status --json", active)
                action("start", expected="recording")
                assert status()["active_dictation_id"] == active["active_dictation_id"]
                time.sleep(.6)
                subprocess.run(["/usr/bin/say", PHRASE], check=True, timeout=15)
                time.sleep(.4)
                action("stop", expected="stopping")
                action("stop", expected="already-stopped")
                final = wait(lambda: (s if (s := status())["last_completed"] else None), 60)
                assert final == dict(activity="idle", active_dictation_id=None, can_copy_last=True,
                                     last_completed=dict(id=active["active_dictation_id"], outcome="delivered"))
                note("nemo status --json", final)
                clipboard("claim", "fixture matched")
                clipboard("replace", "sentinel written")
                action("copy-last", expected="copied")
                clipboard("compare", "exact recall matched")
            finally:
                # Only the child launched in this private data directory belongs to this run.
                if daemon.poll() is None:
                    cli("quit", check=False)
                    try:
                        daemon.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        daemon.terminate()
                        daemon.wait(timeout=5)
                if board is not None:
                    board.stdin.close()
                    assert board.wait(timeout=5) == 0, "Clipboard changed or restoration failed"
                    note("clipboard cleanup", "restored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=Path.home() / "Applications/Nemo.app")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.app, args.output)
