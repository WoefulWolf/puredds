import numpy as np

from puredds.decompressors.uncompressed import UncompressedDecompressor
from puredds.enums import DXGI_FORMAT


def pack_r11g11b10(r, g, b):
    return r | (g << 11) | (b << 22)


def test_r11g11b10_float():
    pixels = np.array([
        pack_r11g11b10(0x3C0, 0x380, 0x1C0),  # 1.0, 0.5, 0.5
        pack_r11g11b10(0x3A0, 0x340, 0x1E0),  # 0.75, 0.25, 1.0
        pack_r11g11b10(0x7C0, 0x000, 0x1D0),  # inf, 0.0, 0.75
    ], dtype="<u4")

    rgba = UncompressedDecompressor(DXGI_FORMAT.R11G11B10_FLOAT).decompress(pixels.tobytes(), 3, 1)

    np.testing.assert_array_equal(rgba[0], [
        [255, 127, 127, 255],
        [191, 63, 255, 255],
        [255, 0, 191, 255],
    ])
