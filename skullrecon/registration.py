"""Rigid registration with a robust initialisation and defect masking."""

import logging
import os
import shutil

import ants
import numpy as np

from . import imaging

log = logging.getLogger(__name__)


def configure_ants(cfg):
    """Seed ANTs' metric sampling; optionally force single-threaded deterministic mode."""
    if cfg.get("deterministic"):
        ants.config.set_ants_deterministic(True, cfg["seed"])
    else:
        ants.config._random_seed = int(cfg["seed"])


def write_affine(path, matrix=np.eye(3), center=(0, 0, 0), translation=(0, 0, 0)):
    tx = ants.create_ants_transform(
        transform_type="AffineTransform", dimension=3,
        matrix=np.asarray(matrix, float), center=list(map(float, center)),
        translation=list(map(float, translation)),
    )
    ants.write_transform(tx, path)
    return path


def read_affine(path):
    """Return (A, t, c) for an ITK affine file: T(x) = A (x - c) + t + c."""
    tx = ants.read_transform(path)
    p = np.asarray(tx.parameters, float)
    return p[:9].reshape(3, 3), p[9:12], np.asarray(tx.fixed_parameters, float)


def transform_points(points, path):
    """Map LPS points through an affine .mat (fixed space -> moving space, ANTs convention)."""
    A, t, c = read_affine(path)
    pts = np.asarray(points, float)
    return (pts - c) @ A.T + t + c


def describe_affine(path):
    A, t, c = read_affine(path)
    angle = np.degrees(np.arccos(np.clip((np.trace(A) - 1) / 2, -1, 1)))
    # translation of the rotation centre gives an intuitive "how far did it move"
    return {"rotation_deg": round(float(angle), 2), "translation_mm": np.round(t, 2).tolist()}


def rigid(fixed, moving, out_prefix, cfg, initial=None, fixed_mask=None):
    """One rigid ANTs registration. Returns path of the (collapsed) forward affine."""
    rc = cfg["registration"]
    kwargs = {}
    if fixed_mask is not None:
        kwargs["mask"] = fixed_mask
    reg = ants.registration(
        fixed=fixed, moving=moving, type_of_transform=rc.get("transform", "Rigid"),
        initial_transform=initial, aff_metric=rc.get("metric", "mattes"),
        outprefix=out_prefix, **kwargs,
    )
    fwd = [f for f in reg["fwdtransforms"] if f.endswith(".mat")]
    if len(fwd) != 1:
        raise RuntimeError(f"Expected one affine transform, got {reg['fwdtransforms']}")
    return fwd[0]


def initial_alignment(fixed_head, moving_head, fixed_ref, moving_ref, height_mm, path):
    """Translation aligning the centroids of the top `height_mm` of both heads."""
    cf = imaging.mask_centroid_mm(imaging.cap_mask(fixed_head, fixed_ref, height_mm), fixed_ref)
    cm = imaging.mask_centroid_mm(imaging.cap_mask(moving_head, moving_ref, height_mm), moving_ref)
    return write_affine(path, center=cf, translation=cm - cf)


def two_pass_rigid(fixed_img, moving_img, fixed_head, moving_head, tx_dir, name, cfg,
                   rough_exclusion_fn):
    """Rigid registration; pass 2 masks out the region returned by `rough_exclusion_fn`.

    rough_exclusion_fn(transform_path) -> bool array in fixed space to ignore (e.g. the
    dilated defect), or None.
    Returns the final transform path (copied to `<tx_dir>/<name>.mat`).
    """
    rc = cfg["registration"]
    hu = cfg["hu"]
    fct, mct = fixed_img.numpy(), moving_img.numpy()
    cf = imaging.mask_centroid_mm(imaging.cap_mask(fixed_head, fixed_img, rc["cap_height_mm"]), fixed_img)
    cm = imaging.mask_centroid_mm(imaging.cap_mask(moving_head, moving_img, rc["cap_height_mm"]), moving_img)
    init, _ = rotation_search(
        imaging.bone_mask(fct, fixed_head, hu["bone_min"], hu["bone_max"]),
        imaging.bone_mask(mct, moving_head, hu["bone_min"], hu["bone_max"]),
        fixed_img, moving_img, cf, cm, os.path.join(tx_dir, f"{name}_init.mat"))
    clip = rc["intensity_clip"]
    f = imaging.to_ants(imaging.registration_image(fct, fixed_head, clip), fixed_img)
    m = imaging.to_ants(imaging.registration_image(mct, moving_head, clip), moving_img)

    log.info("  %s: rigid pass 1", name)
    tx1 = rigid(f, m, os.path.join(tx_dir, f"{name}_pass1_"), cfg, initial=[init])
    exclude = rough_exclusion_fn(tx1)
    if exclude is None or not exclude.any():
        final = tx1
    else:
        log.info("  %s: rigid pass 2 (excluding %.1f cm3)", name,
                 exclude.sum() * np.prod(fixed_img.spacing) / 1000)
        mask = imaging.to_ants(fixed_head & ~exclude, fixed_img)
        final = rigid(f, m, os.path.join(tx_dir, f"{name}_pass2_"), cfg, initial=[tx1], fixed_mask=mask)
    out = os.path.join(tx_dir, f"{name}.mat")
    shutil.copyfile(final, out)
    return out


def warp(moving, fixed, transform, interpolator="linear", default=imaging.AIR_HU):
    return ants.apply_transforms(fixed=fixed, moving=moving, transformlist=[transform],
                                 interpolator=interpolator, defaultvalue=default)


def warped_fov(moving, fixed, transform, moving_fov=None):
    """Region of fixed space actually covered by the moving image (or its acquired FOV mask)."""
    m = np.ones(moving.shape, np.float32) if moving_fov is None else moving_fov.astype(np.float32)
    ones = moving.new_image_like(m)
    return warp(ones, fixed, transform, "nearestNeighbor", 0).numpy() > 0.5


# ------------------------------------------------------- rotation search
def euler_matrix(deg_xyz):
    rx, ry, rz = np.radians(deg_xyz)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rotation_search(fixed_bone, moving_bone, fixed_ref, moving_ref, cf, cm, path,
                    coarse=(-30, 30, 10), fine=(-6, 6, 3), res_mm=2.0):
    """Global search over rotations (about the fixed cap centroid) maximising bone overlap.

    Gradient-based rigid registration only finds the nearest optimum; with large head
    tilt between scans plus a hemicraniectomy that optimum can be wrong, so we first
    scan a rotation grid on 2 mm bone masks. Writes the best transform to `path`.
    """
    def down(mask, ref):
        return ants.resample_image(imaging.to_ants(mask, ref), (res_mm,) * 3, use_voxels=False,
                                   interp_type=0)

    fd, md = down(fixed_bone, fixed_ref), down(moving_bone, moving_ref)
    fmask = fd.numpy() > 0.5

    def score(angles):
        tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3,
                                        matrix=euler_matrix(angles), center=list(cf),
                                        translation=list(cm - cf))
        w = ants.apply_ants_transform_to_image(tx, md, fd, interpolation="linear").numpy() > 0.5
        return 2.0 * (w & fmask).sum() / (w.sum() + fmask.sum())

    def grid(centre, lo, hi, step):
        r = np.arange(lo, hi + 1e-6, step)
        return [tuple(np.add(centre, (a, b, c))) for a in r for b in r for c in r]

    best = max(grid((0, 0, 0), *coarse), key=score)
    best = max(grid(best, *fine), key=score)
    s = score(best)
    log.info("  rotation search: best %s deg, bone Dice %.3f (2 mm)", np.round(best, 1).tolist(), s)
    write_affine(path, matrix=euler_matrix(best), center=cf, translation=cm - cf)
    return path, s
