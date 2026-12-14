"""Overlap, surface-distance and landmark metrics."""

import csv

import numpy as np
from scipy import ndimage as ndi

from . import morphology as morph


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2.0 * (a & b).sum() / s) if s else float("nan")


def _surface(mask):
    return mask & ~ndi.binary_erosion(mask, border_value=0)


def surface_distances(a, b, spacing, region=None):
    """Symmetric surface distances between masks a and b (mm).

    Only surface points inside `region` (if given) are scored, so e.g. the defect can be
    excluded when judging registration on intact bone.
    Returns dict with assd_mm (average symmetric), hd95_mm and max_mm.
    """
    a, b = a.astype(bool), b.astype(bool)
    sl = morph.bbox_slices(a | b, 2)
    if sl is None or not a.any() or not b.any():
        return {"assd_mm": float("nan"), "hd95_mm": float("nan"), "max_mm": float("nan")}
    a, b = a[sl], b[sl]
    sa, sb = _surface(a), _surface(b)
    if region is not None:
        r = region[sl]
        score_a, score_b = sa & r, sb & r
    else:
        score_a, score_b = sa, sb
    d_ab = ndi.distance_transform_edt(~sb, sampling=spacing)[score_a]
    d_ba = ndi.distance_transform_edt(~sa, sampling=spacing)[score_b]
    d = np.concatenate([d_ab, d_ba])
    if d.size == 0:
        return {"assd_mm": float("nan"), "hd95_mm": float("nan"), "max_mm": float("nan")}
    return {
        "assd_mm": round(float(d.mean()), 3),
        "hd95_mm": round(float(max(np.percentile(d_ab, 95) if d_ab.size else 0,
                                   np.percentile(d_ba, 95) if d_ba.size else 0)), 3),
        "max_mm": round(float(d.max()), 3),
    }


def compare_masks(test, truth, spacing):
    vox = float(np.prod(spacing)) / 1000.0
    vt, vr = test.sum() * vox, truth.sum() * vox
    out = {
        "dice": round(dice(test, truth), 4),
        "volume_cm3": round(float(vt), 2),
        "reference_volume_cm3": round(float(vr), 2),
        "volume_diff_pct": round(float(100 * (vt - vr) / vr), 1) if vr else None,
    }
    out.update(surface_distances(test, truth, spacing))
    return out


def read_landmarks(path):
    rows = []
    with open(path) as fh:
        for row in csv.DictReader(line for line in fh if not line.startswith("#")):
            rows.append((row["name"],
                         np.array([float(row[f"pre_{c}"]) for c in "xyz"]),
                         np.array([float(row[f"post_{c}"]) for c in "xyz"])))
    return rows


def landmark_tre(path, transform_path):
    """Target registration error of paired landmarks through the pre->post point mapping."""
    from .registration import transform_points
    rows = read_landmarks(path)
    if not rows:
        return None
    pre = np.array([r[1] for r in rows])
    post = np.array([r[2] for r in rows])
    err = np.linalg.norm(transform_points(pre, transform_path) - post, axis=1)
    return {
        "n": len(rows),
        "mean_mm": round(float(err.mean()), 2),
        "max_mm": round(float(err.max()), 2),
        "per_landmark_mm": {r[0]: round(float(e), 2) for r, e in zip(rows, err)},
    }
