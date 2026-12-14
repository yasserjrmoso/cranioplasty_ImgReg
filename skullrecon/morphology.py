"""Binary morphology in physical units (mm), via cropped Euclidean distance transforms.

Distance-transform morphology is exact for spherical structuring elements and,
because every operation is cropped to the mask's bounding box, stays fast and
memory-friendly on ~40 M-voxel head CTs.
"""

import numpy as np
from scipy import ndimage as ndi

CONN26 = ndi.generate_binary_structure(3, 3)


def bbox_slices(mask, pad=0):
    """Bounding box of a mask as a tuple of slices, padded by `pad` voxels. None if empty."""
    out = []
    for ax in range(mask.ndim):
        other = tuple(i for i in range(mask.ndim) if i != ax)
        nz = np.flatnonzero(mask.any(axis=other))
        if nz.size == 0:
            return None
        out.append(slice(max(nz[0] - pad, 0), min(nz[-1] + pad + 1, mask.shape[ax])))
    return tuple(out)


def _pad_vox(r_mm, spacing):
    return int(np.ceil(r_mm / min(spacing))) + 2


def dilate(mask, r_mm, spacing):
    mask = mask.astype(bool)
    if r_mm <= 0:
        return mask.copy()
    out = np.zeros(mask.shape, bool)
    sl = bbox_slices(mask, _pad_vox(r_mm, spacing))
    if sl is None:
        return out
    out[sl] = ndi.distance_transform_edt(~mask[sl], sampling=spacing) <= r_mm
    return out


def erode(mask, r_mm, spacing):
    mask = mask.astype(bool)
    if r_mm <= 0:
        return mask.copy()
    out = np.zeros(mask.shape, bool)
    sl = bbox_slices(mask, 2)
    if sl is None:
        return out
    out[sl] = ndi.distance_transform_edt(mask[sl], sampling=spacing) > r_mm
    return out


def opening(mask, r_mm, spacing):
    return dilate(erode(mask, r_mm, spacing), r_mm, spacing) & mask


def closing(mask, r_mm, spacing):
    return erode(dilate(mask, r_mm, spacing), r_mm, spacing) | mask


def fill_holes(mask):
    mask = mask.astype(bool)
    out = mask.copy()
    sl = bbox_slices(mask, 1)
    if sl is not None:
        out[sl] = ndi.binary_fill_holes(mask[sl])
    return out


def components(mask, spacing, min_volume_cm3=0.0):
    """Connected components (26-connectivity), largest first.

    Returns (labels, list of dicts with label, voxels, volume_cm3).
    """
    labels, n = ndi.label(mask, structure=CONN26)
    if n == 0:
        return labels, []
    counts = np.bincount(labels.ravel())[1:]
    vox_cm3 = float(np.prod(spacing)) / 1000.0
    comps = [
        {"label": i + 1, "voxels": int(c), "volume_cm3": float(c * vox_cm3)}
        for i, c in enumerate(counts)
        if c * vox_cm3 >= min_volume_cm3
    ]
    comps.sort(key=lambda d: d["voxels"], reverse=True)
    return labels, comps


def largest_component(mask):
    labels, n = ndi.label(mask, structure=CONN26)
    if n == 0:
        return np.zeros(mask.shape, bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == counts.argmax()


def ball_offsets(r_vox):
    r = int(np.ceil(r_vox))
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (g ** 2).sum(0) <= r_vox ** 2
