from __future__ import annotations

import array
import ctypes
import math
import sys
from pathlib import Path


_LIBRARY_PATH = Path(__file__).resolve().parent / "build" / "native" / "libradio_rms.so"
_NATIVE_LIBRARY: ctypes.CDLL | None = None
NATIVE_RMS_ERROR = ""

try:
    _NATIVE_LIBRARY = ctypes.CDLL(str(_LIBRARY_PATH))
    _NATIVE_LIBRARY.radio_pcm16le_dbfs.argtypes = (
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_size_t,
    )
    _NATIVE_LIBRARY.radio_pcm16le_dbfs.restype = ctypes.c_double
except OSError as error:
    if _LIBRARY_PATH.exists():
        NATIVE_RMS_ERROR = str(error)


def pcm16le_dbfs(raw: bytes) -> float:
    usable_size = len(raw) - (len(raw) % 2)
    if usable_size == 0:
        return -90.0
    if _NATIVE_LIBRARY is not None:
        buffer = (ctypes.c_ubyte * usable_size).from_buffer_copy(raw[:usable_size])
        return float(
            _NATIVE_LIBRARY.radio_pcm16le_dbfs(buffer, usable_size)
        )

    samples = array.array("h")
    samples.frombytes(raw[:usable_size])
    if sys.byteorder == "big":
        samples.byteswap()
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    return max(-90.0, 20.0 * math.log10(max(rms / 32768.0, 1.0 / 32768.0)))
