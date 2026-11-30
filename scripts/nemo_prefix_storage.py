"""Opt-in, evict-after-use read-ahead for numerically certified M5 Max final verifiers."""
from contextlib import contextmanager
import ctypes
import errno
import hashlib
import importlib.metadata as metadata
import json
import mmap
import os
from pathlib import Path
import platform
import plistlib
import shutil
import struct
import subprocess
import tempfile
import threading

SUPPORTED_BANKS = {
    154: "adc4f4bf48506c840a3d3c961f0538921151ff251bc8e1686735691d296cc201",
    264: "4ec15d7340444bcdbc837cb66f31bfb135d4d62a66bdbe0e423d275507ec689b",
    292: "7cf693fa870189942d048d9b48077b90bd9dc1e159be6172efa8ede471c0e305",
}
# Values identify both the exact generated bank and whether the six attention
# blocks must preserve the full target's K/V projection geometry.
GEOMETRIES = {
    **dict.fromkeys((153, 154, 155, 156, 160), (154, True)),
    **dict.fromkeys((165, 169, 176, 179, 182, 184, 185, 186, 188, 189, 190, 191, 192, 193,
                     194, 196, 197, 199, 202, 203, 207, 214), (264, True)),
    **dict.fromkeys((221, 231, 233, 237, 249, 258, 261, 262, 263, 264, 265, 269, 270, 275, 286),
                    (264, False)),
    **dict.fromkeys((292, 295), (292, True)),
}
LAYOUT_DIGEST = "65b9882d92c83da1edf9913973427bdd3d2207d2d8e16383bed7f93580a1b810"
MAPPED_BYTES = 15_646_720
AUDIO_COMMIT = "93cfb9ff82c10e610ce65570b1c2efc1f0f9411d"


def qualified_runtime(mx):
    """The measured verifier's kernels depend on the Apple GPU and MLX dispatch rules."""
    if platform.system() != "Darwin" or platform.machine() != "arm64" or mmap.PAGESIZE != 16384:
        return False
    info = mx.device_info()
    if (info.get("device_name"), info.get("architecture"), info.get("memory_size")) != (
            "Apple M5 Max", "applegpu_g17s", 128 * 2**30):
        return False
    if (metadata.version("mlx"), metadata.version("mlx-metal"), metadata.version("mlx-audio")) != (
            "0.32.4", "0.32.4", "0.6.8"):
        return False
    audio = json.loads(metadata.distribution("mlx-audio").read_text("direct_url.json") or "{}")
    if audio.get("vcs_info", {}).get("commit_id") != AUDIO_COMMIT:
        return False
    try:
        build = subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.osversion"], timeout=3).strip()
        if build != b"25F84":
            return False
        registry = subprocess.check_output(["/usr/sbin/ioreg", "-a", "-r", "-c", "AGXAccelerator", "-d", "1"],
                                           timeout=3)
        return [device.get("gpu-core-count") for device in plistlib.loads(registry)] == [40]
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException):
        return False


def predicted_total(wav, hint, max_tokens, lm, mtp):
    """Recover the final verifier's input length from Nemo's native PCM header."""
    if (not isinstance(wav, bytes) or len(wav) < 44 or wav[:4] != b"RIFF"
            or wav[8:16] != b"WAVEfmt " or wav[36:40] != b"data"
            or struct.unpack_from("<IHHIIHH", wav, 16) != (16, 1, 1, 48000, 96000, 2, 16)):
        return None
    size = int.from_bytes(wav[40:44], "little")
    if size != len(wav)-44 or size % 2 or not 5*96000 <= size <= 15*96000 or max_tokens < 2 or not hint:
        return None
    frames = (size//2 + 2)//3  # 48 kHz capture to 16 kHz model PCM
    positions = 64 + (frames//160 + 7)//8
    limit = max(mtp.PREVIEW_TOKENS, min(80, mtp.PREFILL_CHUNK-positions))
    offered = min(len(hint), limit, max_tokens-1)
    if offered and positions+offered <= mtp.PREFILL_CHUNK:
        return positions+offered
    padding = mtp.sorted_padding(lm, positions)
    return positions+padding if 0 < padding < max_tokens else None


class Sidecar:
    """An authenticated, unlinked read-only inode with independently evictable pages."""
    def __init__(self, path, digest, lib):
        import numpy as np
        self.lib = lib
        self.pages = MAPPED_BYTES // mmap.PAGESIZE
        with tempfile.TemporaryDirectory(prefix="nemo-prefix-") as directory:
            private = Path(directory)/"bank"
            if lib.clonefile(os.fsencode(path), os.fsencode(private), 0):
                if ctypes.get_errno() != errno.EXDEV:
                    raise OSError(ctypes.get_errno(), "clonefile")
                shutil.copyfile(path, private)
            private.chmod(0o400)
            with private.open("rb") as stream:
                if os.fstat(stream.fileno()).st_size != MAPPED_BYTES:
                    raise ValueError("unexpected prompt bank size")
                self.mem = mmap.mmap(stream.fileno(), 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
                private.unlink()
        try:
            if hashlib.sha256(self.mem).hexdigest() != digest:
                raise ValueError("prompt bank digest mismatch")
            self.address = ctypes.c_void_p(np.frombuffer(self.mem, dtype=np.uint8).ctypes.data)
            self.evict()
        except BaseException:
            self.mem.close()
            raise

    def resident(self):
        page_states = (ctypes.c_ubyte * self.pages)()
        if self.lib.mincore(self.address, MAPPED_BYTES, page_states):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(state & 1 for state in page_states)

    def evict(self):
        if self.lib.msync(self.address, MAPPED_BYTES, 2):  # Darwin MS_INVALIDATE
            raise OSError(ctypes.get_errno(), "msync")
        if self.resident():
            raise RuntimeError("prompt bank eviction failed")


class Read:
    def __init__(self, sidecar):
        self.sidecar = sidecar
        self.buffer = None
        self.error = None
        self.thread = threading.Thread(target=self.copy, name="nemo-final-prefix")
        self.thread.start()

    def copy(self):
        # This thread only reads CPU memory and never calls Metal or MLX.
        try:
            if self.sidecar.resident():
                raise RuntimeError("prompt bank was already resident")
            self.buffer = mmap.mmap(-1, MAPPED_BYTES)
            address = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
            ctypes.memmove(address, self.sidecar.address, MAPPED_BYTES)
        except Exception as error:
            self.error = error
        finally:
            try:
                self.sidecar.evict()
            except Exception as error:
                self.error = error

    def close(self):
        self.thread.join()
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None


class PrefixStorage:
    def __init__(self, model, directory, mx, mtp):
        self.lm = model.llm
        self.mx, self.mtp = mx, mtp
        self.pending = self.total = None
        self.enabled_trace = os.environ.get("NEMO_MLX_PREFIX_TRACE") == "1"
        self.used = False
        self.banks = {}
        layout = json.loads((directory/"layout.json").read_text())
        encoded = json.dumps([layout["sections"], layout["mixers"]], separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != LAYOUT_DIGEST:
            raise ValueError("unrecognized prompt bank layout")
        self.sections = layout["sections"]
        lib = ctypes.CDLL(None, use_errno=True)
        lib.clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
        lib.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        try:
            for seed, digest in SUPPORTED_BANKS.items():
                self.banks[seed] = Sidecar(directory/f"{digest}.bin", digest, lib)
        except BaseException:
            self.disable()
            raise

    def disable(self):
        for bank in self.banks.values():
            bank.mem.close()
        self.banks.clear()

    @contextmanager
    def arrays(self, base, pin):
        values = tuple(base[offset:offset + count].view(getattr(self.mx, dtype)).reshape(shape)
                       for offset, count, shape, dtype in self.sections)
        self.mx.eval(list(values))
        yield values, pin

    def applied(self, total):
        self.used = True

    def acquire(self, total):
        """Called only during the final verifier. A miss uses its full original target."""
        if self.pending is None or self.total != total:
            return None
        self.pending.thread.join()
        if self.pending.error is not None:
            return None
        import numpy as np
        try:
            base = self.mx.asarray(np.frombuffer(self.pending.buffer, dtype=np.uint8), copy=False)
            self.mx.eval(base)
        except (RuntimeError, TypeError, ValueError, MemoryError):
            return None
        return self.arrays(base, GEOMETRIES[total][1])

    @contextmanager
    def final(self, source, hint, max_tokens):
        self.used = False
        if self.banks and self.mtp._routes_ready and self.mtp._registers_ready:
            self.total = predicted_total(source, hint, max_tokens, self.lm, self.mtp)
            policy = GEOMETRIES.get(self.total)
            if policy:
                try:
                    self.pending = Read(self.banks[policy[0]])
                except (OSError, RuntimeError, MemoryError):
                    self.disable()
        try:
            yield
        finally:
            read, self.pending = self.pending, None
            total, self.total = self.total, None
            resident = 0
            if read is not None:
                failed = False
                try:
                    read.close()
                except (BufferError, OSError, RuntimeError):
                    # An importer can retain an anonymous buffer until its last GPU
                    # consumer retires. Drop our owner and all cold file mappings.
                    failed = True
                try:
                    resident = read.sidecar.resident()
                except OSError:
                    resident = None
                    failed = True
                if failed or read.error is not None or resident:
                    self.disable()
            if self.enabled_trace:
                print("[prefix-bank] " + json.dumps(dict(predicted_positions=total, applied=self.used,
                      resident_pages=resident, worker_alive=bool(read and read.thread.is_alive()),
                      buffer_released=read is None or read.buffer is None)), flush=True)


def configure(model, model_dir, directory, mx):
    """Configure an explicit bank directory only if its provisioning receipt still matches."""
    import nemo_mtp as mtp
    from nemo_prepare_prompt_banks import matches_model
    root = Path(directory)
    if not root.is_absolute() or not qualified_runtime(mx) or not matches_model(model_dir, root):
        return None
    storage = PrefixStorage(model, root, mx, mtp)
    mtp.configure_prefix_bank(model.llm, storage)
    return storage
