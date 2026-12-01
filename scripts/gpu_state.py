"""What the GPU was doing while a benchmark ran, read on macOS without root.

Three readings, each `None` or empty where the machine does not offer it:

- `Meter().read()`: since the last read, the share of the GPU's working time spent in its
  fastest frequency state, each state's share of the whole interval, and the GPU's energy.
  The fastest state is the fastest one this process has seen the GPU settle in, so a
  machine that is already capped when the first reading is taken looks uncapped.
- `clients()`: GPU time used so far by each process.
- `thermal_level()`: macOS's thermal pressure, 0 when nominal.

A GPU that leaves its fastest state did the same work slower. Sustained load makes macOS
cap the frequency within about 15 seconds, while its thermal pressure level still reads 0,
and an idle GPU climbs back through the states when work arrives. Both look like a slower
helper unless the states are read.
"""

import ctypes
from ctypes import POINTER, byref, c_bool, c_char_p, c_int32, c_int64, c_long, c_uint32, c_uint64, c_void_p
import re
import subprocess

UTF8 = 0x08000100
# A state counts as one the GPU settles in once it holds this share of the working time.
SETTLED = .2


def _libraries():
    core = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    report = ctypes.CDLL("/usr/lib/libIOReport.dylib")
    for name, result, arguments in (
            ("CFStringCreateWithCString", c_void_p, [c_void_p, c_char_p, c_uint32]),
            ("CFStringGetCString", c_bool, [c_void_p, c_char_p, c_long, c_uint32]),
            ("CFDictionaryGetValue", c_void_p, [c_void_p, c_void_p]),
            ("CFDictionaryGetCount", c_long, [c_void_p]),
            ("CFDictionaryCreateMutableCopy", c_void_p, [c_void_p, c_long, c_void_p]),
            ("CFArrayGetCount", c_long, [c_void_p]),
            ("CFArrayGetValueAtIndex", c_void_p, [c_void_p, c_long]),
            ("CFRelease", None, [c_void_p])):
        getattr(core, name).restype, getattr(core, name).argtypes = result, arguments
    for name, result, arguments in (
            ("IOReportCopyChannelsInGroup", c_void_p, [c_void_p, c_void_p, c_uint64, c_uint64, c_uint64]),
            ("IOReportMergeChannels", None, [c_void_p, c_void_p, c_void_p]),
            ("IOReportCreateSubscription", c_void_p, [c_void_p, c_void_p, POINTER(c_void_p), c_uint64, c_void_p]),
            ("IOReportCreateSamples", c_void_p, [c_void_p, c_void_p, c_void_p]),
            ("IOReportCreateSamplesDelta", c_void_p, [c_void_p, c_void_p, c_void_p]),
            ("IOReportChannelGetGroup", c_void_p, [c_void_p]),
            ("IOReportChannelGetSubGroup", c_void_p, [c_void_p]),
            ("IOReportChannelGetChannelName", c_void_p, [c_void_p]),
            ("IOReportChannelGetUnitLabel", c_void_p, [c_void_p]),
            ("IOReportStateGetCount", c_int32, [c_void_p]),
            ("IOReportStateGetNameForIndex", c_void_p, [c_void_p, c_int32]),
            ("IOReportStateGetResidency", c_int64, [c_void_p, c_int32]),
            ("IOReportSimpleGetIntegerValue", c_int64, [c_void_p, c_int32])):
        getattr(report, name).restype, getattr(report, name).argtypes = result, arguments
    return core, report


def summarize(residency, joules=None, top=None):
    """A reading from each state's residency, in the order the driver lists the states.

    The driver lists slower states first, and may list states the GPU never enters. `top`
    is the position of the fastest state the GPU has been seen to settle in, if any.
    `fastest` is that position after this reading, and `top_share` is that state's share
    of the time the GPU was working: None when the GPU did not work.
    """
    whole = sum(time for _name, time in residency)
    working = sum(time for name, time in residency if name != "OFF")
    settled = [index for index, (name, time) in enumerate(residency)
               if name != "OFF" and working and time >= SETTLED * working]
    fastest = max([*settled, *([] if top is None else [top])], default=None)
    return {"top_share": residency[fastest][1] / working if working and fastest is not None else None,
            "fastest": fastest,
            "states": {name: time / whole for name, time in residency if time} if whole else {},
            "joules": joules}


class Meter:
    """The GPU's frequency states and energy between one `read` and the next."""

    # The fastest state any meter in this process has seen the GPU settle in.
    top = None

    def __init__(self):
        self.core, self.report = _libraries()
        channels = self.report.IOReportCopyChannelsInGroup(self._text("GPU Stats"), None, 0, 0, 0)
        energy = self.report.IOReportCopyChannelsInGroup(self._text("Energy Model"), None, 0, 0, 0)
        if not channels:
            raise OSError("this machine reports no GPU states")
        if energy:
            self.report.IOReportMergeChannels(channels, energy, None)
        self.channels = self.core.CFDictionaryCreateMutableCopy(None, self.core.CFDictionaryGetCount(channels), channels)
        subscribed = c_void_p()
        self.subscription = self.report.IOReportCreateSubscription(None, self.channels, byref(subscribed), 0, None)
        if not self.subscription:
            raise OSError("the GPU's states cannot be read")
        self.key = self._text("IOReportChannels")
        self.last = self._sample()

    def _text(self, text):
        return self.core.CFStringCreateWithCString(None, text.encode(), UTF8)

    def _string(self, reference):
        buffer = ctypes.create_string_buffer(256)
        return buffer.value.decode() if reference and self.core.CFStringGetCString(reference, buffer, 256, UTF8) else ""

    def _sample(self):
        return self.report.IOReportCreateSamples(self.subscription, self.channels, None)

    def read(self):
        """Since the last read: see `summarize`. Takes about 6 ms."""
        now = self._sample()
        change = self.report.IOReportCreateSamplesDelta(self.last, now, None)
        self.core.CFRelease(self.last)
        self.last = now
        rows = self.core.CFDictionaryGetValue(change, self.key)
        residency, joules = [], None
        for index in range(self.core.CFArrayGetCount(rows) if rows else 0):
            row = self.core.CFArrayGetValueAtIndex(rows, index)
            group = self._string(self.report.IOReportChannelGetGroup(row))
            name = self._string(self.report.IOReportChannelGetChannelName(row))
            if (group == "GPU Stats" and name == "GPUPH"
                    and self._string(self.report.IOReportChannelGetSubGroup(row)) == "GPU Performance States"):
                residency = [(self._string(self.report.IOReportStateGetNameForIndex(row, state)),
                              self.report.IOReportStateGetResidency(row, state))
                             for state in range(self.report.IOReportStateGetCount(row))]
            elif group == "Energy Model" and name == "GPU Energy":
                unit = self._string(self.report.IOReportChannelGetUnitLabel(row)).strip()
                joules = self.report.IOReportSimpleGetIntegerValue(row, 0) * {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}.get(unit, 1)
        self.core.CFRelease(change)
        reading = summarize(residency, joules, Meter.top)
        Meter.top = reading["fastest"]
        return reading


def meter():
    """A `Meter`, or None where the GPU's states cannot be read."""
    try:
        return Meter()
    except (OSError, AttributeError):
        return None


def parse_clients(listing):
    """GPU nanoseconds by "name[pid]" from an `ioreg` listing of the GPU's clients."""
    totals, used = {}, 0
    for line in listing.splitlines():
        if '"AppUsage"' in line:
            used = sum(int(value) for value in re.findall(r'"accumulatedGPUTime"=(\d+)', line))
        elif '"IOUserClientCreator"' in line:
            creator = re.search(r'"pid (\d+), ([^"]*)"', line)
            if creator:
                key = f"{creator.group(2)}[{creator.group(1)}]"
                totals[key] = totals.get(key, 0) + used
            used = 0
    return totals


def clients():
    """GPU nanoseconds used so far by each process that has the GPU open."""
    try:
        listing = subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "AGXDeviceUserClient", "-l", "-w", "0"],
                                 capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_clients(listing)


def others(before, after, owned_pids=()):
    """Milliseconds of GPU time used by processes outside the measured helper.

    When the caller lacks process identities, assume the busiest process is the helper.
    Only processes that took a millisecond or more are listed, largest first.
    """
    used = {name: (time - before.get(name, 0)) / 1e6 for name, time in after.items()}
    ranked = sorted(used.items(), key=lambda item: -item[1])
    if owned_pids:
        owned_suffixes = tuple(f"[{pid}]" for pid in owned_pids)
        ranked = [(name, ms) for name, ms in ranked if not name.endswith(owned_suffixes)]
    else:
        ranked = ranked[1:]
    return [(name, round(ms, 1)) for name, ms in ranked if ms >= 1]


def thermal_level():
    """macOS's thermal pressure level: 0 nominal, 1 moderate, 2 heavy and up. None when unknown."""
    try:
        answer = subprocess.run(["/usr/bin/notifyutil", "-g", "com.apple.system.thermalpressurelevel"],
                                capture_output=True, text=True, timeout=5).stdout.split()
        return int(answer[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


if __name__ == "__main__":
    import time

    reader = meter()
    seen = clients()
    for _ in range(3):
        time.sleep(1)
        now = clients()
        print(reader.read() if reader else None, others(seen, now), thermal_level())
        seen = now
