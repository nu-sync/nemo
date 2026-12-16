"""Start a replay the way people's engines start: from a background app, not from a shell.

macOS runs an engine that a background app started at about half the clock of one started from
a shell (docs/benchmarking.md#how-the-engine-is-started). `AppLauncher` wraps the small
`nemo-replay-host` program in an app bundle without a window, menu or Dock item, and starts it
with `open`. The host runs the whole replay client, so the client and the engine belong to the app.

`open` puts the host outside our process group, where no supervisor can reach it. The host
therefore holds a connection to this process and kills the replay and its engine as soon as
that connection closes, whatever ended this process.
"""

import hashlib
import json
import os
from pathlib import Path
import plistlib
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import time

from frontier_budget import signal_group

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_NAME = "nemo-replay-host"
BUILD = "mbx build --release --locked -p nemo-replay"
START_SECONDS = 20
# sockaddr_un.sun_path on macOS, with its final zero.
SOCKET_PATH_BYTES = 104


class HostError(RuntimeError):
    """The background app could not be used. Never fall back to a shell start: that measures something else."""


def find_host(near=()):
    """The built host: beside the replay binary under test, else in this checkout."""
    folders = [Path(path).resolve().parent for path in near]
    folders += [REPO_ROOT / "target/release", REPO_ROOT / "target/debug"]
    for folder in folders:
        if (folder / HOST_NAME).is_file():
            return folder / HOST_NAME
    raise HostError(f"{HOST_NAME} is not built. Run `{BUILD}`, or pass --launch shell to start the engine from a shell.")


def make_bundle(host):
    """An app that macOS never shows: LSBackgroundOnly allows no window, menu or Dock item.

    It stays beside the host, named by its contents. macOS remembers every app it starts, so a
    new path for each run would fill that list.
    """
    digest = hashlib.sha256(host.read_bytes()).hexdigest()[:12]
    home = host.parent / f"replay-host-{digest}"
    app = home / "NemoReplayHost.app"
    if app.is_dir():
        return app
    partial = Path(tempfile.mkdtemp(prefix=".replay-host-", dir=host.parent))
    programs = partial / app.name / "Contents/MacOS"
    programs.mkdir(parents=True)
    shutil.copy2(host, programs / HOST_NAME)
    with (programs.parent / "Info.plist").open("wb") as out:
        plistlib.dump({
            "CFBundleIdentifier": "local.nemo.replay-host",
            "CFBundleName": "NemoReplayHost",
            "CFBundleExecutable": HOST_NAME,
            "CFBundlePackageType": "APPL",
            "CFBundleVersion": "1",
            "LSBackgroundOnly": True,
        }, out)
    try:
        partial.rename(home)
    except OSError:
        shutil.rmtree(partial)  # another run made the same app first
    return app


def group_alive(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


class HostedReplay:
    """The parts of `subprocess.Popen` the benchmark uses, for a replay that the app runs."""

    def __init__(self, command, control, stdout):
        self.args, self._control, self.stdout = command, control, stdout
        self.returncode = None
        self.pid = self._field("pid", START_SECONDS)
        if self.pid is None:
            control.close()
            stdout.close()
            raise HostError("the background app could not start the replay")

    def _field(self, name, timeout):
        """One value from the host, or None if it has nothing to say within `timeout` seconds."""
        if not select.select([self._control], [], [], max(0, timeout))[0]:
            return None
        line = self._control.readline()
        return json.loads(line).get(name) if line else None

    def poll(self):
        return self._wait(0)

    def _wait(self, timeout):
        if self.returncode is None and select.select([self._control], [], [], max(0, timeout))[0]:
            code = self._field("exit", 0)
            # The host went away without a word: treat its replay as killed.
            self.returncode = -signal.SIGKILL if code is None else code
        return self.returncode

    def wait(self, timeout=None):
        if self._wait(timeout if timeout is not None else 1e6) is None:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode

    def close(self):
        """Hang up, which makes the host kill what is left, and confirm that it did."""
        self._control.close()
        self.stdout.close()
        deadline = time.monotonic() + 2
        while group_alive(self.pid) and time.monotonic() < deadline:
            time.sleep(0.01)
        # Only finds something if the host itself died first.
        signal_group(self.pid, signal.SIGKILL)


class AppLauncher:
    def __init__(self, host):
        self.app = make_bundle(host)

    def start(self, command, *, env, stderr_path, deadline):
        # A Unix socket address has little room, and some temporary folders have long names.
        short = len(tempfile.gettempdir()) < SOCKET_PATH_BYTES - 30
        with tempfile.TemporaryDirectory(prefix="nrh-", dir=None if short else "/tmp") as private, \
                socket.socket(socket.AF_UNIX) as listener:
            address = str(Path(private) / "s")
            listener.bind(address)
            listener.listen(2)
            try:
                # -n: a new copy, -g: never in front, -j: hidden.
                subprocess.run(["/usr/bin/open", "-n", "-g", "-j", str(self.app), "--args", address],
                               check=True, capture_output=True, text=True, timeout=START_SECONDS)
            except (OSError, subprocess.SubprocessError) as exc:
                detail = (getattr(exc, "stderr", None) or str(exc)).strip()
                raise HostError(f"macOS did not start the background app ({detail}). "
                                "It needs a logged-in desktop session. --launch shell works without one.") from exc
            connections = []
            try:
                for _ in range(2):
                    listener.settimeout(max(0.1, min(START_SECONDS, deadline - time.monotonic())))
                    connections.append(listener.accept()[0])
            except OSError as exc:
                for connection in connections:
                    connection.close()
                raise HostError("the background app did not connect") from exc
        for connection in connections:
            connection.setblocking(True)
        control = connections[0].makefile("rwb", buffering=0)
        stdout = connections[1].makefile("r", encoding="utf-8", buffering=1)
        for connection in connections:
            connection.close()  # the files keep the connections open
        control.write(json.dumps({"argv": [str(part) for part in command], "env": env,
                                  "stderr": str(stderr_path)}).encode() + b"\n")
        return HostedReplay(command, control, stdout)
