"""The 1st-place 2x2x2 'plug' lookup table (Vesuvius Team, Vesuvius Challenge Surface Detection 2026).

Source: Kaggle notebook tonylica/nnunet-4-model-7-5-2-1-final-submit-so-long (version 2), function
create_plug_lut (Apache-2.0, Kaggle's default notebook licence). Each key is the 8-bit code of a 2x2x2
window (bit j = voxel (dz, dy, dx) with j = 4*dz + 2*dy + dx); its value is a bit-superset that adds the
voxels needed to make diagonal (edge/corner-only) contacts face-connected, which removes the 6-connected
tunnels that the metric's V-construction would otherwise count. The 128 other codes are left unchanged.

lut_plug applies the table to every window until no window changes. Windows anchored at points of
equal parity in all three axes are disjoint, so each of the 8 parity classes is one vectorised step.
"""
from __future__ import annotations

import numpy as np

PLUG_LUT = {
    6: 7, 9: 11, 18: 19, 20: 21, 22: 23, 24: 27, 25: 27, 26: 27,
    28: 29, 30: 31, 33: 35, 36: 39, 37: 39, 38: 39, 40: 42, 41: 43,
    44: 46, 45: 47, 52: 53, 54: 55, 56: 58, 57: 59, 60: 63, 61: 63,
    62: 63, 65: 69, 66: 71, 67: 71, 70: 71, 72: 76, 73: 77, 74: 78,
    75: 79, 82: 83, 86: 87, 88: 92, 89: 93, 90: 95, 91: 95, 94: 95,
    96: 112, 97: 113, 98: 114, 99: 115, 100: 116, 101: 117, 102: 119, 103: 119,
    104: 232, 105: 251, 106: 234, 107: 251, 108: 236, 109: 253, 110: 238, 111: 239,
    118: 119, 120: 248, 121: 127, 122: 127, 123: 127, 124: 127, 125: 127, 126: 127,
    129: 139, 130: 138, 131: 139, 132: 140, 133: 141, 134: 142, 135: 143, 137: 139,
    144: 176, 145: 177, 146: 178, 147: 179, 148: 212, 149: 213, 150: 223, 151: 223,
    152: 184, 153: 187, 154: 186, 155: 187, 156: 220, 157: 221, 158: 191, 159: 191,
    161: 163, 164: 172, 165: 175, 166: 174, 167: 175, 169: 171, 173: 175, 180: 244,
    181: 245, 182: 247, 183: 247, 185: 187, 188: 252, 189: 253, 190: 254, 193: 197,
    194: 202, 195: 207, 198: 206, 199: 207, 201: 205, 203: 207, 210: 242, 211: 243,
    214: 223, 215: 223, 217: 221, 218: 223, 219: 223, 222: 223, 225: 241, 227: 243,
    229: 245, 230: 238, 231: 247, 233: 239, 235: 251, 237: 253, 246: 247, 249: 253,
}
assert len(PLUG_LUT) == 128 and all(v & k == k for k, v in PLUG_LUT.items())

LUT_ARR = np.arange(256, dtype=np.uint8)
for _k, _v in PLUG_LUT.items():
    LUT_ARR[_k] = _v
OFFS = [(dz, dy, dx) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]  # bit j = 4dz + 2dy + dx


def lut_plug(mask: np.ndarray, max_passes: int = 50) -> np.ndarray:
    """Apply the plug table to all 2x2x2 windows until nothing changes (add-only)."""
    m = np.ascontiguousarray(mask, dtype=bool).copy()
    Z, Y, X = m.shape
    for _ in range(max_passes):
        changed = 0
        for pz, py, px in OFFS:
            nz, ny, nx = (Z - 2 - pz) // 2 + 1, (Y - 2 - py) // 2 + 1, (X - 2 - px) // 2 + 1
            if min(nz, ny, nx) <= 0:
                continue
            sls = [(slice(pz + dz, pz + dz + 2 * nz - 1, 2), slice(py + dy, py + dy + 2 * ny - 1, 2),
                    slice(px + dx, px + dx + 2 * nx - 1, 2)) for dz, dy, dx in OFFS]
            code = np.zeros((nz, ny, nx), dtype=np.uint8)
            for j, sl in enumerate(sls):
                code |= m[sl].view(np.uint8) << j
            new = LUT_ARR[code]
            diff = new != code
            if diff.any():
                changed += int(diff.sum())
                for j, sl in enumerate(sls):
                    m[sl] |= ((new >> j) & 1).astype(bool)
        if changed == 0:
            break
    return m
