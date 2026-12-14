"""Symmetry-based reconstruction: needs only the post-op (defect) scan.

The image is flipped left-right and rigidly registered back onto itself; this implicitly
finds the mid-sagittal plane. Bone in the aligned mirror image where the patient has none
is the missing bone on the defect side.
"""

import logging
import os

import numpy as np

from . import defect, imaging, registration
from . import morphology as morph

log = logging.getLogger(__name__)


def flip_lr(img):
    """Mirror across the grid's central sagittal plane (x is left-right in LPS)."""
    return img.new_image_like(np.ascontiguousarray(img.numpy()[::-1, :, :]))


def mirror_missing_bone(ct_img, bone, head, valid, tx_dir, name, cfg):
    """Return (raw missing-bone mask, transform path) for a CT on an identity-direction grid."""
    hu = cfg["hu"]
    spacing = tuple(ct_img.spacing)
    flipped = flip_lr(ct_img)
    flipped_head = head[::-1, :, :]

    def candidate(tx):
        mir = registration.warp(flipped, ct_img, tx).numpy()
        mir_bone = (mir >= hu["bone_min"]) & (mir <= hu["bone_max"])
        mir_valid = valid & registration.warped_fov(flipped, ct_img, tx, valid[::-1, :, :])
        return defect.missing_bone(mir_bone, bone, mir_valid, spacing, cfg["defect"])

    def exclusion(tx):
        c = candidate(tx)
        c = morph.opening(c, 1.0, spacing)
        return morph.dilate(c, cfg["registration"]["defect_exclusion_margin_mm"], spacing)

    tx = registration.two_pass_rigid(ct_img, flipped, head, flipped_head, tx_dir, name, cfg, exclusion)
    log.info("  mirror plane registration: %s", registration.describe_affine(tx))
    return candidate(tx), tx
