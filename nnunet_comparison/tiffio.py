"""Atomically publish a canonical z-y-x TIFF, including on Windows."""
import os
import tempfile
from pathlib import Path

import tifffile


def write_tiff(path: Path, array, compress=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tif")
    os.close(fd)
    try:
        tifffile.imwrite(tmp, array, photometric="minisblack", metadata={"axes": "ZYX"},
                         compression="zlib" if compress else None)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
