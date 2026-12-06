import os
import subprocess
import sys

import numpy as np

from puredds import _jit
from puredds.decompressors import (BC1Decompressor, BC2Decompressor, BC3Decompressor,
                                   BC4Decompressor, BC5Decompressor, BC6HDecompressor,
                                   BC7Decompressor)


def decode_all():
    decoders = {
        "bc1": (BC1Decompressor(), 8), "bc2": (BC2Decompressor(), 16),
        "bc3": (BC3Decompressor(), 16), "bc4": (BC4Decompressor(), 8),
        "bc5": (BC5Decompressor(), 16), "bc6h_u": (BC6HDecompressor(signed=False), 16),
        "bc6h_s": (BC6HDecompressor(signed=True), 16), "bc7": (BC7Decompressor(), 16),
    }
    rng = np.random.default_rng(1234)
    out = {}
    for name, (dec, block_size) in decoders.items():
        for w, h in [(1, 1), (13, 7), (64, 64)]:
            n = ((w + 3) // 4) * ((h + 3) // 4)
            data = rng.integers(0, 256, n * block_size, dtype=np.uint8).tobytes()
            out[f"{name}_{w}x{h}"] = dec.decompress(data, w, h)
            # bytes give read-only block arrays and bytearray writable ones; both must work.
            out[f"{name}_{w}x{h}_bytearray"] = dec.decompress(bytearray(data), w, h)
    return out


def test_precompiled_kernels_are_installed():
    assert _jit.AOT


def test_precompiled_kernels_match_jit(tmp_path):
    reference = tmp_path / "jit.npz"
    # PUREDDS_DISABLE_AOT is read at import, so the JIT reference needs its own process.
    subprocess.run([sys.executable, __file__, str(reference)], check=True,
                   env={**os.environ, "PUREDDS_DISABLE_AOT": "1"})
    jit = np.load(reference)
    for key, got in decode_all().items():
        np.testing.assert_array_equal(got, jit[key], strict=True, err_msg=key)


if __name__ == "__main__":
    assert not _jit.AOT
    np.savez(sys.argv[1], **decode_all())
