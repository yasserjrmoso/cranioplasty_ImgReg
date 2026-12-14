"""Defect extraction: bone present in a reference but missing in the current skull."""

import numpy as np

from . import imaging
from . import morphology as morph


def missing_bone(reference_bone, current_bone, valid, spacing, dcfg):
    """Clean 'reference minus current' bone difference.

    1. Dilate current bone by the misalignment tolerance, so a sub-mm offset does not
       leave a thin shell of false defect along every bone surface.
    2. Morphological opening removes remaining slivers.
    3. Geodesic re-growth restores the true defect border lost to steps 1-2.
    4. Restrict to the shared field of view (minus a margin).
    """
    tol = float(dcfg["misalignment_tolerance_mm"])
    op = float(dcfg["opening_mm"])
    valid_in = morph.erode(valid, float(dcfg["fov_margin_mm"]), spacing)

    core = reference_bone & ~morph.dilate(current_bone, tol, spacing) & valid_in
    core = morph.opening(core, op, spacing)
    allowed = reference_bone & ~current_bone & valid_in
    return morph.dilate(core, tol + op, spacing) & allowed


def select_components(mask, ref, dcfg):
    """Keep defect components per config; return (mask, component reports)."""
    spacing = tuple(ref.spacing)
    labels, comps = morph.components(mask, spacing, 0.0)
    min_v = float(dcfg["min_component_cm3"])
    kept = [c for c in comps if c["volume_cm3"] >= min_v]
    if dcfg.get("keep", "largest") == "largest":
        kept = kept[:1]
    keep_labels = {c["label"] for c in kept}
    out = np.isin(labels, list(keep_labels)) if keep_labels else np.zeros(mask.shape, bool)

    reports = []
    for c in comps[:10]:
        m = labels == c["label"]
        reports.append({
            "volume_cm3": round(c["volume_cm3"], 2),
            "kept": c["label"] in keep_labels,
            "centroid_mm": np.round(imaging.mask_centroid_mm(m, ref), 1).tolist(),
            "bbox_mm": imaging.mask_bbox_mm(m, ref),
        })
    noise = sum(c["volume_cm3"] for c in comps if c["volume_cm3"] < min_v)
    return out, {"components": reports, "n_components": len(comps),
                 "discarded_small_cm3": round(noise, 2)}
