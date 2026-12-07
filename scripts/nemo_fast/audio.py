"""Convert captured mono PCM16 to the model's 16 kHz waveform."""

from copy import copy
from functools import lru_cache

MODEL_RATE = 16_000
CAPTURE_RATE = 48_000
DOWNSAMPLE = CAPTURE_RATE // MODEL_RATE


def normalize(pcm):
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    samples *= 1 / 32768
    return samples


@lru_cache(maxsize=1)
def capture_filter():
    import numpy as np

    return np.array(_CAPTURE_TAPS, dtype=np.float64)


@lru_cache(maxsize=1)
def _native_capture():
    import ctypes
    from pathlib import Path

    import numpy as np

    input32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    input64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    output32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    library = Path(__file__).resolve().parents[1] / "libnemo-capture-fir.dylib"
    try:
        kernel = ctypes.CDLL(str(library)).nemo_fir_v1
    except (OSError, AttributeError):
        return None
    kernel.argtypes = [input32, ctypes.c_size_t, input64, ctypes.c_size_t,
                       ctypes.POINTER(ctypes.c_double), output32, ctypes.c_size_t]
    kernel.restype = ctypes.c_int
    reversed_taps = capture_filter()[::-1].copy()
    if reversed_taps.shape != (385,) or reversed_taps.dtype != np.float64:
        raise ValueError("Invalid native capture filter")
    return kernel, reversed_taps


@lru_cache(maxsize=6)
def _capture_witness(event):
    # The Fast helper has one capture conversion owner and configures this
    # content-free logger before warmup.
    from .live import stage

    stage(event, None)


def _resample_capture(segment):
    import numpy as np

    if segment.ndim != 1 or segment.dtype != np.float32 or not segment.size:
        raise ValueError("Expected a nonempty mono float32 capture segment")
    native = _native_capture()
    if native is not None:
        kernel, taps = native
        samples = np.require(segment, requirements=("C", "A"))
        size = (samples.size + DOWNSAMPLE - 1) // DOWNSAMPLE
        output = np.empty(size, dtype=np.float32)
        status = kernel(samples, samples.size, taps, taps.size, None, output, output.size)
        if status == 0:
            _capture_witness("capture_resample_48khz_native_v1")
            return output
        if status != 2:
            raise RuntimeError(f"Native capture FIR failed ({status})")
        # Status 2 means the native scratch allocation failed.
        del output, samples

    from scipy.signal import resample_poly

    output = resample_poly(segment, 1, DOWNSAMPLE, window=capture_filter(), padtype="edge").astype("float32")
    _capture_witness("capture_resample_48khz_scipy_load_fallback" if native is None
                     else "capture_resample_48khz_scipy_allocation_fallback")
    return output


@lru_cache(maxsize=1)
def _native_capture_44100():
    import ctypes
    from pathlib import Path

    import numpy as np

    library = Path(__file__).resolve().parents[1] / "libnemo-capture-fir.dylib"
    try:
        kernel = ctypes.CDLL(str(library)).nemo_fir_44100_v1
    except (OSError, AttributeError):
        return None
    array32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    output32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    kernel.argtypes = [array32, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double), output32, ctypes.c_size_t]
    kernel.restype = ctypes.c_int
    return kernel


def _resample_capture_44100(segment):
    import numpy as np

    if segment.ndim != 1 or segment.dtype != np.float32 or not segment.size:
        raise ValueError("Expected a nonempty mono float32 capture segment")
    kernel = _native_capture_44100()
    if kernel is not None:
        samples = np.require(segment, requirements=("C", "A"))
        size = (samples.size * 160 + 440) // 441
        output = np.empty(size, dtype=np.float32)
        status = kernel(samples, samples.size, None, output, output.size)
        if status == 0:
            _capture_witness("capture_resample_44100hz_native_v1")
            return output
        if status != 2:
            raise RuntimeError(f"Native 44.1 kHz capture FIR failed ({status})")
        del output, samples

    from mlx_audio.resample import resample_audio_array

    output = resample_audio_array(segment, 44100, MODEL_RATE)
    _capture_witness("capture_resample_44100hz_scipy_load_fallback" if kernel is None
                     else "capture_resample_44100hz_scipy_allocation_fallback")
    return output


_GENERAL_COEFFICIENT_LIMIT = 3 * (1 << 19)
_GENERAL_WORK_LIMIT = 64 << 20
_GENERAL_COEFFICIENT_RESERVE = 16 << 20
_GENERAL_WITNESS_LIMIT = 16
_GENERAL_WITNESSES = set()
_GENERAL_DISABLED = False


@lru_cache(maxsize=1)
def _general_extensions():
    import sys

    if (sys.platform != "darwin" or sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 12, 12)):
        return None
    from os import uname

    if uname().machine != "arm64":
        return None

    from hashlib import sha256
    from importlib.metadata import PackageNotFoundError, distribution, version
    from importlib.util import module_from_spec, spec_from_file_location

    import numpy as np

    def namespace_clean(allow_registered=False):
        allowed = {"scipy.signal._upfirdn_apply"} if allow_registered else set()
        return not any(
            (name == "scipy.signal" or name.startswith("scipy.signal.")
             or name == "scipy.special" or name.startswith("scipy.special."))
            and name not in allowed
            for name in sys.modules
        )

    if not namespace_clean() or np.__version__ != "2.5.5":
        return None
    pins = (
        ("signal", "_upfirdn_apply", "7473575ea92fecd7a2e3bb92155bbdb78ad92ceb79de45c04279a2c6f9d8fbc6"),
        ("special", "_special_ufuncs", "651f24f15864d5a3e14ac9c8eafb697154fcd46aa3ef539da3746a67bcc3bbc3"),
    )
    try:
        scipy = distribution("scipy")
        if scipy.version != "1.18.1" or version("mlx-audio") != "0.6.3":
            return None
        extensions = []
        # Validate both on-disk extensions before either private initializer runs.
        for package, name, digest in pins:
            path = scipy.locate_file(f"scipy/{package}/{name}.cpython-312-darwin.so")
            if sha256(path.read_bytes()).hexdigest() != digest:
                return None
            extensions.append((name, path))
        def initialize(name, path):
            spec = spec_from_file_location(name, path)
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            if module.__file__ != str(path) or module.__spec__.origin != str(path):
                raise ValueError("Unexpected extension origin")
            return module

        poly = initialize(*extensions[0])
        if sys.modules.get("scipy.signal._upfirdn_apply") is not poly or not namespace_clean(allow_registered=True):
            return None
        special = initialize(*extensions[1])
        i0 = special.i0
        if (sys.modules.get("scipy.signal._upfirdn_apply") is not poly
                or not namespace_clean(allow_registered=True)
                or not isinstance(i0, np.ufunc) or "d->d" not in i0.types):
            return None
        if not all(callable(fn) for fn in (poly._apply, poly._output_len, poly.mode_enum)):
            return None
        return poly, i0, poly.mode_enum("edge")
    except (PackageNotFoundError, OSError, ImportError, AttributeError, RuntimeError, ValueError, SystemError):
        return None


def _general_phases(scaled, before, up, length):
    import numpy as np

    coefficients = np.zeros(length + (-length % up), dtype=np.float64)
    coefficients[before:before + scaled.size] = scaled
    return np.ascontiguousarray(coefficients.reshape(-1, up).T[:, ::-1].ravel())


@lru_cache(maxsize=4)
def _general_filter(up, down):
    import numpy as np

    _, i0, _ = _general_extensions()
    max_rate = max(up, down)
    taps = _general_tap_count(up, down)
    cutoff = np.asarray(0.9475937167399596 / max_rate, dtype=np.float64)
    n = np.arange(0, taps, dtype=np.float64)
    alpha = 0.5 * (taps - 1)
    m = n - alpha
    # Preserve the pinned firwin order and Float64 Kaiser implementation.
    h = cutoff * np.sinc(cutoff * m)
    h -= 0.0 * np.sinc(0.0 * m)
    beta = 14.769656459379492
    window = i0(beta * np.sqrt(1 - ((n - alpha) / alpha) ** 2.0)) / i0(np.asarray(beta, dtype=np.float64))
    h *= window
    h /= np.sum(h * np.cos(np.pi * m * 0.0))
    scaled = h * up
    half = (scaled.size - 1) // 2
    before = down - half % down
    crop = (before + half) // down
    length = before + scaled.size
    return scaled, before, crop, length, _general_phases(scaled, before, up, length)


def _general_convert(segment, up, down, poly, edge):
    import numpy as np

    scaled, before, crop, length, phases = _general_filter(up, down)
    frames = segment.size
    output_count = (frames * up + down - 1) // down
    output_size = poly._output_len(length, frames, up, down)
    if output_size < output_count + crop:
        maximum = length + down
        while output_size < output_count + crop and length < maximum:
            length += 1
            output_size = poly._output_len(length, frames, up, down)
        if output_size < output_count + crop:
            raise ValueError("Unexpected private capture geometry")
        phases = _general_phases(scaled, before, up, length)
    x64 = np.ascontiguousarray(segment, dtype=np.float64)
    output = np.zeros(output_size, dtype=np.float64)
    poly._apply(x64, phases, output, up, down, 0, edge, 0)
    return output[crop:crop + output_count].astype("float32")


def _general_witness(event, rate, **fields):
    # Live Fast serializes conversion. Keep early rate transitions observable
    # without allowing unusually varied input rates to grow a helper-long set.
    key = (event, rate)
    if key not in _GENERAL_WITNESSES and len(_GENERAL_WITNESSES) < _GENERAL_WITNESS_LIMIT:
        _GENERAL_WITNESSES.add(key)
        from .live import stage

        stage(event, None, capture_rate=rate, **fields)


def _general_tap_count(up, down):
    return 2 * 64 * max(up, down) + 1


def _general_coefficient_bytes(up, down):
    # Raw float64 taps plus the largest phase layout. The center prepends
    # at most down slots, the output fit appends at most down more, and
    # reordering rounds up to the next multiple of up.
    taps = _general_tap_count(up, down)
    padded = taps + 2 * down
    return 8 * (taps + padded + (-padded % up))


def _general_work_bytes(frames, up, down):
    # Held PCM16 and float32 input, a float64 input copy, and both outputs.
    # Leave room for the bounded filter cache, design temporaries and pins.
    out = (frames * up + down - 1) // down
    taps = _general_tap_count(up, down) + 2 * down
    padded_out = ((frames - 1) * up + taps - 1) // down + 1
    return frames * 14 + padded_out * 8 + out * 4 + _GENERAL_COEFFICIENT_RESERVE


def _resample_capture_general(segment, rate):
    from math import gcd
    import sys

    import numpy as np

    global _GENERAL_DISABLED
    if segment.ndim != 1 or segment.dtype != np.float32 or not segment.size:
        raise ValueError("Expected a nonempty mono float32 capture segment")
    common = gcd(rate, MODEL_RATE)
    up, down = MODEL_RATE // common, rate // common
    if _general_coefficient_bytes(up, down) > _GENERAL_COEFFICIENT_LIMIT:
        method = "oversize"
    elif _general_work_bytes(segment.size, up, down) > _GENERAL_WORK_LIMIT:
        method = "oversize-working-set"
    elif _GENERAL_DISABLED:
        method = "disabled"
    elif "scipy.signal" in sys.modules or "scipy.special" in sys.modules:
        method = "already-loaded"
    else:
        method = "unavailable"
        try:
            extensions = _general_extensions()
            if extensions is not None:
                poly, _, edge = extensions
                output = _general_convert(segment, up, down, poly, edge)
        except MemoryError:
            _GENERAL_DISABLED = True
            method = "allocation"
        except (ValueError, TypeError, OverflowError, RuntimeError, SystemError):
            # The validated input is still available for the stock converter.
            # Avoid repeating a failed private path in this helper.
            _GENERAL_DISABLED = True
            method = "conversion"
        else:
            if extensions is not None:
                _general_witness("capture_resample_general_native_v1", rate)
                return output

    from mlx_audio.resample import resample_audio_array

    output = resample_audio_array(segment, rate, MODEL_RATE)
    _general_witness("capture_resample_general_scipy_fallback", rate, method=method)
    return output


class CaptureAudio:
    """Keep the upstream FIR's right context until it arrives or capture ends."""

    def __init__(self, sample_rate, streaming):
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
            raise ValueError("Expected mono PCM16 at 8–192 kHz")
        streaming = streaming and sample_rate in (CAPTURE_RATE, MODEL_RATE)
        self.sample_rate = sample_rate
        self.streaming = streaming
        self._parts = []
        self._pending = bytearray()
        self._left_frames = 0
        self.frames = 0
        if streaming and sample_rate == CAPTURE_RATE:
            # Align the full FIR radius to the input decimation phase.
            self._halo = ((len(capture_filter()) // 2 + DOWNSAMPLE - 1)
                          // DOWNSAMPLE * DOWNSAMPLE)

    def fork(self):
        """Share completed float arrays, copying only mutable pending conversion state."""
        other = copy(self)
        other._parts = self._parts.copy()
        other._pending = self._pending.copy()
        return other

    def push(self, pcm):
        if len(pcm) % 2:
            raise ValueError("PCM16 chunks must contain whole samples")
        if not pcm:
            return
        self.frames += len(pcm) // 2
        if not self.streaming:
            self._pending.extend(pcm)
        elif self.sample_rate == MODEL_RATE:
            self._parts.append(normalize(pcm))
        else:
            self._pending.extend(pcm)
            self._convert_ready(final=False)

    def _convert_ready(self, *, final):
        available = len(self._pending) // 2 - self._left_frames
        ready = available if final else (available - self._halo) // DOWNSAMPLE * DOWNSAMPLE
        if ready <= 0:
            return
        segment = normalize(self._pending)
        converted = _resample_capture(segment)
        start = self._left_frames // DOWNSAMPLE
        end = start + (ready + DOWNSAMPLE - 1) // DOWNSAMPLE
        self._parts.append(converted[start:end].copy())
        if not final:
            drop = max(0, self._left_frames + ready - self._halo)
            self._left_frames += ready - drop
            del self._pending[:drop * 2]

    def finish(self):
        import numpy as np

        if not self.frames:
            raise ValueError("No audio was captured")
        if not self.streaming:
            segment = normalize(self._pending)
            if self.sample_rate == CAPTURE_RATE:
                return _resample_capture(segment)
            if self.sample_rate == 44100:
                return _resample_capture_44100(segment)
            if self.sample_rate == MODEL_RATE:
                return segment
            return _resample_capture_general(segment, self.sample_rate)
        if self.sample_rate == CAPTURE_RATE:
            self._convert_ready(final=True)
        return np.concatenate(self._parts)


# Generated from _polyphase_filter(48000, 16000) with mlx-audio 0.6.3, scipy 1.18.1, numpy 2.5.5.
# Little-endian float64 SHA-256: 3763c83dd8faea00b5e65cb2cfa0a2acda35758ceb8fb4852de735232d91151a
_CAPTURE_TAPS = (
    5.467061006722385e-09, 8.71801131881767e-09, 6.882354609397024e-10,
    -1.788020350373769e-08, -2.832601797578978e-08, -8.461946873411596e-09,
    3.7605316752126115e-08, 6.717452470303361e-08, 3.1775633617612894e-08,
    -6.306741197544736e-08, -1.345857204552343e-07, -8.472201853587636e-08,
    8.796087840215024e-08, 2.403030782671241e-07, 1.877093231115492e-07,
    -9.84751540926326e-08, -3.922298741074726e-07, -3.678961919715935e-07,
    7.007974106000358e-08, 5.929111651690608e-07, 6.585671077939519e-07,
    3.581954766508671e-08, -8.346355788368561e-07, -1.0969411205520011e-06,
    -2.748649745596032e-07, 1.0931868693060816e-06, 1.7198992313298409e-06,
    7.217030000926427e-07, -1.3204894121493082e-06, -2.5571777722207094e-06,
    -1.4700809068189181e-06, 1.4366600276342162e-06, 3.62172360339163e-06,
    2.6301367834270145e-06, -1.3222850602836369e-06, -4.897153279321069e-06,
    -4.3218972358855834e-06, 8.12061082933445e-07, 6.322605269803445e-06,
    6.664067109889081e-06, 3.0876479373953027e-07, -7.775713277362378e-06,
    -9.757401106391516e-06, -2.303485672001041e-06, 9.054937734141746e-06,
    1.366230780735881e-05, 5.4767654603340235e-06, -9.863035444998633e-06,
    -1.8370859469232216e-05, -1.0159455503291743e-05, 9.793973991164198e-06,
    2.3774057087011838e-05, 1.6683883399019703e-05, -8.326046145363614e-06,
    -2.9626001760608966e-05, -2.534857548356207e-05, 4.824240612127167e-06,
    3.55075018522324e-05, 3.637210157833278e-05, 1.444992849724601e-06,
    -4.0792532208268854e-05, -4.9836704023325676e-05, -1.128365035078654e-05,
    4.462177069941989e-05, 6.562356106791712e-05, 2.5514364104308454e-05,
    -4.58880698312828e-05, -8.334287703130193e-05, -4.49134055377892e-05,
    4.3239073240441886e-05, 0.00010226339932401458, 7.012432708913844e-05,
    -3.5102158496441175e-05, -0.00012124732080322311, -0.00010155371224875572,
    1.9736393227017106e-05, 0.00013869770074299262, 0.0001392524255034926,
    4.684828877216612e-06, -0.00015252638410683892, -0.00018278784555560048,
    -3.995837619658082e-05, 0.00016015077313995344, 0.00023111468119973037,
    8.770319538614715e-05, -0.00015852757864550534, -0.00028245393453570273,
    -0.0001491819171865668, 0.00014423075101693898, 0.00033419119697736954,
    0.00022509770390639582, -0.00011357910686254811, -0.00038280654160789923,
    -0.0003153748385257341, 6.281672525890762e-05, 0.00042384862533655684,
    0.0004189345415954433, 1.1653947466933525e-05, -0.00045196508175884083,
    -0.0005334801765578805, -0.000112990040196451, 0.00046099976605407003,
    0.0006553081025046438, 0.00024358505399796308, -0.00044416486862839256,
    -0.0007791616977512207, -0.0004047164643509039, 0.0003942923864145616,
    0.0008981462789953395, 0.0005961800003514668, -0.0003041650601070366,
    -0.00100372160237256, -0.000815929825555174, 0.00016692187335473532,
    0.0010857862511111543, 0.0010597462754938739, 2.3472126157463492e-05,
    -0.0011328644776894346, -0.0013209539763778348, -0.0002717072003595816,
    0.0011324010677323936, 0.0015902127805283992, 0.0005805817805997299,
    -0.0010711637277400273, -0.00185540177153515, -0.0009504508975136793,
    0.0009357456728011264, 0.0021016124577571704, 0.0013786965771766613,
    -0.0007131538989061532, -0.002311261108157642, -0.0018592469330951837,
    0.00039146153248179337, 0.0024643219761452642, 0.0023821685427635104,
    3.950383683935403e-05, -0.0025386729154730898, -0.002933351571573474,
    -0.0005874693041384854, 0.002510532569761536, 0.003494298406965368,
    0.0012570605169482454, -0.002354953660825301, -0.00404201348585708,
    -0.00204921927681194, 0.0020463191901438312, 0.004548973234932214,
    0.0029607333666393167, -0.0015587659395136426, -0.00498312824410715,
    -0.003983914120053015, 0.0008664290100635041, 0.00530785046465771,
    0.005106451824178571, 5.664483832153788e-05, -0.005481677493310766,
    -0.006311471350858973, -0.001237143010897119, 0.005457605845669146,
    0.007577800790869726, 0.002704055371038068, -0.005181507612237239,
    -0.008880454824592725, -0.0044917876166770485, 0.004588906559288813,
    0.010191322731542354, 0.006645971991025251, -0.0035986559946550676,
    -0.011480039039384401, -0.009234283990628695, 0.0021005241176674434,
    0.0127150036007365, 0.012367301256862367, 7.00218643867963e-05,
    -0.013864508111178139, -0.01624151622019305, -0.00318652293643326,
    0.014897918426519108, 0.02123735795230104, 0.007763134628678045,
    -0.015786857066262396, -0.02817677153727992, -0.014924212894398183,
    0.016506328406838706, 0.03915860421982965, 0.027725119419362197,
    -0.0170357304814409, -0.06139780049565317, -0.05841680154133898,
    0.017359702007564305, 0.14560696791530794, 0.2664678873898806,
    0.31586457129951045, 0.2664678873898806, 0.14560696791530794,
    0.017359702007564305, -0.05841680154133898, -0.06139780049565317,
    -0.0170357304814409, 0.027725119419362197, 0.03915860421982965,
    0.016506328406838706, -0.014924212894398183, -0.02817677153727992,
    -0.015786857066262396, 0.007763134628678045, 0.02123735795230104,
    0.014897918426519108, -0.00318652293643326, -0.01624151622019305,
    -0.013864508111178139, 7.00218643867963e-05, 0.012367301256862367,
    0.0127150036007365, 0.0021005241176674434, -0.009234283990628695,
    -0.011480039039384401, -0.0035986559946550676, 0.006645971991025251,
    0.010191322731542354, 0.004588906559288813, -0.0044917876166770485,
    -0.008880454824592725, -0.005181507612237239, 0.002704055371038068,
    0.007577800790869726, 0.005457605845669146, -0.001237143010897119,
    -0.006311471350858973, -0.005481677493310766, 5.664483832153788e-05,
    0.005106451824178571, 0.00530785046465771, 0.0008664290100635041,
    -0.003983914120053015, -0.00498312824410715, -0.0015587659395136426,
    0.0029607333666393167, 0.004548973234932214, 0.0020463191901438312,
    -0.00204921927681194, -0.00404201348585708, -0.002354953660825301,
    0.0012570605169482454, 0.003494298406965368, 0.002510532569761536,
    -0.0005874693041384854, -0.002933351571573474, -0.0025386729154730898,
    3.950383683935403e-05, 0.0023821685427635104, 0.0024643219761452642,
    0.00039146153248179337, -0.0018592469330951837, -0.002311261108157642,
    -0.0007131538989061532, 0.0013786965771766613, 0.0021016124577571704,
    0.0009357456728011264, -0.0009504508975136793, -0.00185540177153515,
    -0.0010711637277400273, 0.0005805817805997299, 0.0015902127805283992,
    0.0011324010677323936, -0.0002717072003595816, -0.0013209539763778348,
    -0.0011328644776894346, 2.3472126157463492e-05, 0.0010597462754938739,
    0.0010857862511111543, 0.00016692187335473532, -0.000815929825555174,
    -0.00100372160237256, -0.0003041650601070366, 0.0005961800003514668,
    0.0008981462789953395, 0.0003942923864145616, -0.0004047164643509039,
    -0.0007791616977512207, -0.00044416486862839256, 0.00024358505399796308,
    0.0006553081025046438, 0.00046099976605407003, -0.000112990040196451,
    -0.0005334801765578805, -0.00045196508175884083, 1.1653947466933525e-05,
    0.0004189345415954433, 0.00042384862533655684, 6.281672525890762e-05,
    -0.0003153748385257341, -0.00038280654160789923, -0.00011357910686254811,
    0.00022509770390639582, 0.00033419119697736954, 0.00014423075101693898,
    -0.0001491819171865668, -0.00028245393453570273, -0.00015852757864550534,
    8.770319538614715e-05, 0.00023111468119973037, 0.00016015077313995344,
    -3.995837619658082e-05, -0.00018278784555560048, -0.00015252638410683892,
    4.684828877216612e-06, 0.0001392524255034926, 0.00013869770074299262,
    1.9736393227017106e-05, -0.00010155371224875572, -0.00012124732080322311,
    -3.5102158496441175e-05, 7.012432708913844e-05, 0.00010226339932401458,
    4.3239073240441886e-05, -4.49134055377892e-05, -8.334287703130193e-05,
    -4.58880698312828e-05, 2.5514364104308454e-05, 6.562356106791712e-05,
    4.462177069941989e-05, -1.128365035078654e-05, -4.9836704023325676e-05,
    -4.0792532208268854e-05, 1.444992849724601e-06, 3.637210157833278e-05,
    3.55075018522324e-05, 4.824240612127167e-06, -2.534857548356207e-05,
    -2.9626001760608966e-05, -8.326046145363614e-06, 1.6683883399019703e-05,
    2.3774057087011838e-05, 9.793973991164198e-06, -1.0159455503291743e-05,
    -1.8370859469232216e-05, -9.863035444998633e-06, 5.4767654603340235e-06,
    1.366230780735881e-05, 9.054937734141746e-06, -2.303485672001041e-06,
    -9.757401106391516e-06, -7.775713277362378e-06, 3.0876479373953027e-07,
    6.664067109889081e-06, 6.322605269803445e-06, 8.12061082933445e-07,
    -4.3218972358855834e-06, -4.897153279321069e-06, -1.3222850602836369e-06,
    2.6301367834270145e-06, 3.62172360339163e-06, 1.4366600276342162e-06,
    -1.4700809068189181e-06, -2.5571777722207094e-06, -1.3204894121493082e-06,
    7.217030000926427e-07, 1.7198992313298409e-06, 1.0931868693060816e-06,
    -2.748649745596032e-07, -1.0969411205520011e-06, -8.346355788368561e-07,
    3.581954766508671e-08, 6.585671077939519e-07, 5.929111651690608e-07,
    7.007974106000358e-08, -3.678961919715935e-07, -3.922298741074726e-07,
    -9.84751540926326e-08, 1.877093231115492e-07, 2.403030782671241e-07,
    8.796087840215024e-08, -8.472201853587636e-08, -1.345857204552343e-07,
    -6.306741197544736e-08, 3.1775633617612894e-08, 6.717452470303361e-08,
    3.7605316752126115e-08, -8.461946873411596e-09, -2.832601797578978e-08,
    -1.788020350373769e-08, 6.882354609397024e-10, 8.71801131881767e-09,
    5.467061006722385e-09,
)
