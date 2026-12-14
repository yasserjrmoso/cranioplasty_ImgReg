"""Explanted bone-flap scans: HU (bone quality) analysis and fit check against a defect.

HU statistics follow the idea of Kubon et al., J Craniomaxillofac Surg 2024 (aseptic bone
necrosis post-cranioplasty): lower flap density indicates resorption / necrosis risk.
"""

import logging
import os

import ants
import numpy as np

from . import imaging, metrics, registration
from . import morphology as morph

log = logging.getLogger(__name__)


def segment_flap(ct, spacing, hu, closing_mm):
    """Flap = largest bone component; closed + filled so the diploe is included."""
    bone = (ct >= hu["bone_min"]) & (ct <= hu["bone_max"])
    flap_bone = morph.largest_component(bone)
    region = morph.fill_holes(morph.closing(flap_bone, closing_mm, spacing))
    return flap_bone, region


def hu_stats(ct, region, bone):
    vals = ct[region]
    bvals = ct[bone]
    return {
        "whole_flap": {
            "mean_hu": round(float(vals.mean()), 1),
            "median_hu": round(float(np.median(vals)), 1),
            "std_hu": round(float(vals.std()), 1),
            "p5_hu": round(float(np.percentile(vals, 5)), 1),
            "p95_hu": round(float(np.percentile(vals, 95)), 1),
        },
        "bone_voxels_only": {
            "mean_hu": round(float(bvals.mean()), 1),
            "median_hu": round(float(np.median(bvals)), 1),
        },
        "fraction_below_bone_threshold": round(float(1 - bone[region].mean()), 3),
    }


def _pca(mask, ref):
    pts = imaging.index_to_phys(np.argwhere(mask), ref)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts[:: max(1, len(pts) // 50000)] - c, full_matrices=False)
    e = vt.T
    if np.linalg.det(e) < 0:
        e[:, 2] *= -1
    return c, e


def _downsample(mask, ref, res):
    img = imaging.to_ants(mask, ref)
    return ants.resample_image(img, (res, res, res), use_voxels=False, interp_type=0)


def fit_check(flap_mask, flap_ref, defect_mask, defect_ref, work_dir, name, cfg):
    """Rigidly fit the flap into the defect (best of 4 PCA initialisations).

    Returns dice / surface distances between the fitted flap and the defect.
    """
    res = float(cfg["bone_flap"]["fit_resolution_mm"])
    fixed = _downsample(defect_mask, defect_ref, res)
    moving = _downsample(flap_mask, flap_ref, res)
    fixed_s = ants.smooth_image(fixed, 1.0)
    moving_s = ants.smooth_image(moving, 1.0)
    cf, ef = _pca(fixed.numpy() > 0.5, fixed)
    cm, em = _pca(moving.numpy() > 0.5, moving)

    best = None
    for k, s in enumerate([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]):
        A = em @ np.diag(s) @ ef.T  # fixed point -> moving point
        init = registration.write_affine(os.path.join(work_dir, f"{name}_init{k}.mat"),
                                         matrix=A, center=cf, translation=cm - cf)
        reg = ants.registration(fixed=fixed_s, moving=moving_s, type_of_transform="Rigid",
                                initial_transform=[init], aff_metric="meansquares",
                                outprefix=os.path.join(work_dir, f"{name}_fit{k}_"))
        tx = [f for f in reg["fwdtransforms"] if f.endswith(".mat")][0]
        warped = ants.apply_transforms(fixed=fixed, moving=moving, transformlist=[tx],
                                       interpolator="linear").numpy() > 0.5
        d = metrics.dice(warped, fixed.numpy() > 0.5)
        if best is None or d > best[0]:
            best = (d, tx, warped)
    d, tx, warped = best
    truth = fixed.numpy() > 0.5
    out = metrics.compare_masks(warped, truth, tuple(fixed.spacing))
    out["flap_volume_cm3"] = out.pop("volume_cm3")
    out["defect_volume_cm3"] = out.pop("reference_volume_cm3")
    out["transform"] = registration.describe_affine(tx)
    out["match"] = d >= float(cfg["bone_flap"]["min_fit_dice"])
    return out
