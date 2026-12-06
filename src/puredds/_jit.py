"""Lets the decoders run without numba when setup.py has built the precompiled kernels."""
import os

_aot = None
if os.environ.get("PUREDDS_DISABLE_AOT", "") in ("", "0"):
    try:
        from . import _puredds_aot as _aot
    except ImportError:
        pass

AOT = _aot is not None


def _no_jit(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda func: func


if AOT:
    # Importing numba is slow, and its kernels would go unused.
    jit = _no_jit
else:
    try:
        from numba import jit
    except ImportError:
        jit = _no_jit


def _unavailable(name, reason):
    def unavailable(*args, **kwargs):
        raise ImportError(f"puredds can't decode {name.upper()}: {reason}")
    return unavailable


def kernel(name, jit_kernel):
    if AOT:
        precompiled = getattr(_aot, name, None)
        if precompiled is None:
            return _unavailable(name, "the precompiled kernels are out of date, rebuild them with setup.py")
        return precompiled
    if jit is not _no_jit:
        return jit_kernel
    return _unavailable(name, "install numba, or build the precompiled kernels with setup.py")
