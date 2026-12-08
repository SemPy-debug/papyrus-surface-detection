"""Render the task figure of the slide deck: one CT slice, and the same slice with its label drawn over it.

    python docs/slides/make_task_figure.py --image VOL_img.tif --label VOL_lab.tif --axis 0 --index 160 \
        --out docs/slides/img

Writes task_ct.png (the CT slice) and task_label.png (the slice with the label classes coloured), both upscaled with
nearest-neighbour sampling so that single voxels stay sharp in the PDF. Label classes: 1 = papyrus surface (orange),
0 = background near the traced sheets (CT shown unchanged), 2 = unlabelled, which the scorer sets to background in
both prediction and label (blue tint). The deck uses validation volume 3978531923 (scroll 53997), slice z = 160.
Data: Vesuvius Challenge - Surface Detection (Kaggle competition data).
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

SURFACE = np.array([0xF4, 0x72, 0x30], dtype=float)     # class 1, categorical slot 2 (orange)
UNLABELLED = np.array([0x25, 0x7D, 0xE0], dtype=float)  # class 2 tint, categorical slot 1 (blue)
TINT = 0.42                                              # share of the blue tint over the CT in class-2 voxels


def render(image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (CT RGB, CT RGB with label overlay) as uint8 arrays for one 2-D slice."""
    ct = np.repeat(image.astype(float)[..., None], 3, axis=-1)
    over = ct.copy()
    over[label == 2] = over[label == 2] * (1 - TINT) + UNLABELLED * TINT
    over[label == 1] = SURFACE
    return ct.astype(np.uint8), np.clip(over, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--label", type=Path, required=True)
    ap.add_argument("--axis", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--index", type=int, default=160)
    ap.add_argument("--scale", type=int, default=2, help="nearest-neighbour upscaling factor")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "img")
    a = ap.parse_args()
    image, label = tifffile.imread(a.image), tifffile.imread(a.label)
    if image.shape != label.shape:
        raise SystemExit(f"shape mismatch: image {image.shape} vs label {label.shape}")
    cut = [slice(None)] * 3
    cut[a.axis] = a.index
    ct, over = render(image[tuple(cut)], label[tuple(cut)])
    a.out.mkdir(parents=True, exist_ok=True)
    for name, arr in (("task_ct.png", ct), ("task_label.png", over)):
        img = Image.fromarray(arr, mode="RGB")
        img = img.resize((img.width * a.scale, img.height * a.scale), Image.NEAREST)
        img.save(a.out / name, optimize=True)
        print(f"wrote {a.out / name} ({img.width}x{img.height})")


if __name__ == "__main__":
    main()
