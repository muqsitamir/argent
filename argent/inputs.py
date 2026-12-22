"""From a T1 scan and its FastSurfer segmentation to ARGENT's two inputs: tissue maps and the local intensity rank."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRID = (192, 224, 192)  # the model's 1 mm box, centred on the brain
CLASSES = ["background", "cortex", "cerebral white matter", "lateral ventricles", "deep grey matter",
           "hippocampus and amygdala", "cerebellar cortex", "cerebellar white matter", "brainstem", "other"]
_LABELS = {  # FastSurfer's labels (aparc.DKTatlas+aseg.deep.mgz); cortical parcels are 1000 and above
    1: [3, 42], 2: [2, 41, 77, 251, 252, 253, 254, 255], 3: [4, 5, 43, 44],
    4: [10, 11, 12, 13, 26, 28, 49, 50, 51, 52, 58, 60], 5: [17, 18, 53, 54], 6: [8, 47], 7: [7, 46], 8: [16],
}


def group_labels(seg: np.ndarray) -> np.ndarray:
    """FastSurfer labels -> index into CLASSES (any other brain label is ``other``)."""
    out = np.where(seg > 0, len(CLASSES) - 1, 0).astype(np.uint8)
    for index, labels in _LABELS.items():
        out[np.isin(seg, labels)] = index
    out[seg >= 1000] = 1
    return out


def tissue_maps(seg: np.ndarray) -> np.ndarray:
    """Share of every class in each 2 x 2 x 2 mm block: uint8 x 255, [10, X/2, Y/2, Z/2]."""
    classes = group_labels(seg)
    x, y, z = (n // 2 for n in classes.shape)
    out = np.empty((len(CLASSES), x, y, z), np.uint8)
    for k in range(len(CLASSES)):
        share = (classes == k).reshape(x, 2, y, 2, z, 2).mean((1, 3, 5), dtype=np.float32)
        out[k] = np.round(share * 255)
    return out


def brain_mask(seg: np.ndarray) -> np.ndarray:
    """FastSurfer's brain, closed by two voxels and with its holes filled."""
    from scipy import ndimage

    closed = ndimage.binary_closing(seg > 0, ndimage.generate_binary_structure(3, 1), 2)
    return ndimage.binary_fill_holes(closed)


def local_rank(t1: np.ndarray, mask: np.ndarray, radius: int = 2, device: str = "cpu") -> np.ndarray:
    """Share of a voxel's 124 neighbours (5 x 5 x 5 mm) that are darker than it, ties counting half: uint8 x 255.
    It says where the brightness changes, never how bright the tissue is: any monotonic change of contrast leaves
    it exactly as it was."""
    import torch

    x = torch.from_numpy(np.where(mask, t1, 0).astype(np.float32)).to(device)
    padded, (nx, ny, nz) = torch.nn.functional.pad(x, (radius,) * 6), x.shape
    darker, n = torch.zeros_like(x), 0
    for shift in np.ndindex(*(2 * radius + 1,) * 3):
        if shift == (radius,) * 3:
            continue
        dx, dy, dz = shift
        neighbour = padded[dx:dx + nx, dy:dy + ny, dz:dz + nz]
        darker += neighbour < x
        darker += 0.5 * (neighbour == x)
        n += 1
    return np.where(mask, (darker / n * 255).round().to(torch.uint8).cpu().numpy(), 0).astype(np.uint8)


def robust_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Nonzero voxels clipped to their 1st to 99th percentiles and scaled to [0, 1]."""
    x = x.astype(np.float32, copy=True)
    inside = x != 0
    if inside.any():
        low, high = np.percentile(x[inside], [1, 99])
        if high <= low + eps:
            low, high = float(x[inside].min()), float(x[inside].max())
        x[inside] = np.clip((np.clip(x[inside], low, high) - low) / ((high - low) + eps), 0, 1)
    return x


@dataclass
class Scan:
    t1: np.ndarray  # 1 mm, [0, 1], RAS, the whole head
    affine: np.ndarray
    offset: tuple[int, int, int]  # where the model's box starts in t1
    maps: np.ndarray
    rank: np.ndarray
    mask: np.ndarray  # on the model's box

    def to_box(self, x: np.ndarray) -> np.ndarray:
        return crop(x, self.offset)

    def from_box(self, x: np.ndarray, outside: float = 0.0) -> np.ndarray:
        """Put a volume on the model's box back on the 1 mm scan's grid."""
        return place(x, self.offset, self.t1.shape, outside)


def _overlap(offset, shape):
    whole, box = [], []
    for o, g, n in zip(offset, GRID, shape):
        a, b = max(o, 0), min(o + g, n)
        whole.append(slice(a, max(a, b)))
        box.append(slice(a - o, max(a, b) - o))
    return tuple(whole), tuple(box)


def crop(x: np.ndarray, offset) -> np.ndarray:
    out = np.zeros(GRID, x.dtype)
    whole, box = _overlap(offset, x.shape)
    out[box] = x[whole]
    return out


def place(x: np.ndarray, offset, shape, outside: float = 0.0) -> np.ndarray:
    """The reverse of ``crop``: a volume on the model's box, put back on a grid of the given shape."""
    out = np.full(shape, outside, x.dtype)
    whole, box = _overlap(offset, shape)
    out[whole] = x[box]
    return out


def to_1mm(image) -> tuple[np.ndarray, np.ndarray]:
    """A nibabel image -> the whole head at 1 mm in RAS order, scaled to [0, 1], and its affine."""
    import nibabel as nib
    import torch
    import torch.nn.functional as F

    image = nib.as_closest_canonical(image)
    x = robust_normalize(image.get_fdata(dtype=np.float32))
    shape = tuple(max(1, int(round(n * float(s)))) for n, s in zip(x.shape, image.header.get_zooms()[:3]))
    scale = np.array([a / b for a, b in zip(x.shape, shape)])
    step = np.eye(4)
    step[:3, :3], step[:3, 3] = np.diag(scale), 0.5 * scale - 0.5
    x = F.interpolate(torch.from_numpy(np.ascontiguousarray(x))[None, None], size=shape, mode="trilinear",
                      align_corners=False)[0, 0].clamp(0, 1).numpy()
    return x, image.affine @ step


def inputs_from(x: np.ndarray, affine: np.ndarray, segmentation, device: str = "cpu") -> Scan:
    """ARGENT's inputs from a scan at 1 mm and its FastSurfer segmentation (a nibabel image)."""
    from nibabel.processing import resample_from_to

    seg = np.asarray(resample_from_to(segmentation, (x.shape, affine), order=0).dataobj).astype(np.int32)
    if not (seg > 0).any():
        raise ValueError("The segmentation holds no brain labels on this scan's grid. Do the two files belong together?")
    offset = tuple(int((i.min() + i.max() + 1) // 2 - g // 2) for i, g in zip(np.nonzero(seg > 0), GRID))
    seg_box = crop(seg, offset)
    mask = brain_mask(seg_box)
    return Scan(x, affine, offset, tissue_maps(seg_box), local_rank(crop(x, offset), mask, device=device), mask)


def prepare_scan(t1_path: str | Path, seg_path: str | Path) -> Scan:
    """Read a T1 and FastSurfer's aparc.DKTatlas+aseg.deep.mgz and build ARGENT's inputs, as in the paper."""
    import nibabel as nib

    return inputs_from(*to_1mm(nib.load(str(t1_path))), nib.load(str(seg_path)))
