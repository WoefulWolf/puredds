"""Precompiles the decoder kernels so puredds can decode without numba installed."""
import os
import sys
import warnings
from pathlib import Path

from setuptools import setup

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
# Keeps _jit on numba even when an earlier build's extension is present.
os.environ["PUREDDS_DISABLE_AOT"] = "1"

from numba import types
from numba.core.errors import NumbaPendingDeprecationWarning

with warnings.catch_warnings():
    warnings.simplefilter("ignore", NumbaPendingDeprecationWarning)
    from numba.pycc import CC

from puredds import _jit
from puredds.decompressors import bc1, bc2, bc3, bc4, bc5, bc6h, bc7


def arr(dtype, ndim, readonly=False):
    return types.Array(dtype, ndim, "C", readonly=readonly)


u8, u32, i64, f32 = types.uint8, types.uint32, types.int64, types.float32
dims = (i64, i64, i64, i64)
rgba_out = arr(u8, 3)

# Unlike the JIT, a precompiled kernel can't adapt to other argument types, so
# these must match exactly what decompress() passes.
KERNELS = {
    "bc1": (bc1.BC1Decompressor._process_blocks_jit,
            (arr(u8, 3), arr(u32, 1), rgba_out, *dims)),
    "bc2": (bc2.BC2Decompressor._process_blocks_jit,
            (arr(u8, 3), arr(u8, 2), arr(u32, 1), rgba_out, *dims)),
    "bc3": (bc3.BC3Decompressor._process_blocks_jit,
            (arr(u8, 3), arr(u8, 2), arr(i64, 1), arr(u32, 1), rgba_out, *dims)),
    "bc4": (bc4.BC4Decompressor._process_blocks_jit,
            (arr(u8, 2), arr(i64, 1), rgba_out, *dims)),
    "bc5": (bc5.BC5Decompressor._process_blocks_jit,
            (arr(u8, 2), arr(u8, 2), arr(i64, 1), arr(i64, 1), rgba_out, *dims)),
    "bc6h": (bc6h._process_blocks_jit,
             (arr(u8, 2, readonly=True), arr(f32, 3), *dims, types.boolean)),
    "bc7": (bc7._process_blocks_jit,
            (arr(u8, 2, readonly=True), rgba_out, *dims)),
}

# source_module decides which package the extension is built into.
cc = CC("_puredds_aot", source_module=_jit)
for name, (kernel, args) in KERNELS.items():
    cc.export(name, types.void(*args))(kernel.py_func)

setup(ext_modules=[cc.distutils_extension()])
