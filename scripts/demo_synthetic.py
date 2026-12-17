"""Run the complete algorithm on a synthetic head phantom. No patient data is used.

The phantom is a CT-like volume (HU) of a left-right symmetric head: scalp, a skull with
cortical tables and lower-density diploe, brain, facial bone, neck/vertebra and a scanner
headrest. Two scans are simulated:

  pre-op   intact skull
  post-op  the same head after a craniectomy (bone flap removed, soft tissue fills the gap),
           moved and tilted in the scanner, with a shorter field of view

Because the true defect and the true head motion are known, every stage can be scored
against ground truth, which is impossible on real patients.

  python scripts/demo_synthetic.py                 # main demo: figures + metrics
  python scripts/demo_synthetic.py --sweep 8       # + robustness sweep over random motions

Outputs: docs/figures/*.png and docs/figures/synthetic_metrics.json (small, committed);
demo_output/ (STL meshes, NIfTI volumes, transforms, git-ignored).
"""

import argparse
import json
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ants  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from skullrecon import defect, imaging, implant, metrics, mirror, registration  # noqa: E402
from skullrecon import morphology as morph  # noqa: E402
from skullrecon.config import load_config  # noqa: E402

log = logging.getLogger("demo")

FIG_DIR = os.path.join(ROOT, "docs", "figures")
OUT_DIR = os.path.join(ROOT, "demo_output")

# ---------------------------------------------------------------- phantom geometry (mm)
# 1 mm isotropic grid, LPS axes: x -> patient left, y -> posterior, z -> superior.
SHAPE = (176, 200, 172)
CENTRE = np.array([88.0, 100.0, 78.0])
AXES = np.array([62.0, 76.0, 58.0])          # outer table of the skull (semi-axes)
SKULL_MM = 7.0                                # skull thickness
SCALP_MM = 6.0
# craniectomy: right fronto-parietal flap = skull inside a cone around FLAP_DIR
FLAP_DIR = np.array([-0.78, -0.15, 0.61])     # patient right (-x), slightly anterior, superior
FLAP_HALF_ANGLE_DEG = 46.0

# main demo motion, similar in size to the real case (~30 deg)
MAIN_ROT = (6.0, -8.0, -26.0)
MAIN_SHIFT = (7.0, -10.0, 6.0)
POSTOP_FOV_ZMIN = 26                          # post-op scan starts higher (shorter FOV)


def euler(deg_xyz):
    return registration.euler_matrix(deg_xyz)


def _depth_mm(q):
    """Approximate depth below the outer skull table (mm, >0 inside), and d = ellipsoid radius."""
    d = np.linalg.norm((q - CENTRE) / AXES, axis=-1)
    return (1.0 - d) * AXES.mean(), d


def flap_cone(q):
    v = q - CENTRE
    n = np.linalg.norm(v, axis=-1) + 1e-9
    cosang = (v @ (FLAP_DIR / np.linalg.norm(FLAP_DIR))) / n
    return cosang >= np.cos(np.radians(FLAP_HALF_ANGLE_DEG))


def anatomy(q, with_defect):
    """Noise-free HU at anatomical points q[..., 3] and the true bone-flap mask."""
    depth, d = _depth_mm(q)
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    hu = np.full(q.shape[:-1], -1000.0, np.float32)

    # neck (soft tissue cylinder + vertebral column) below the skull base
    neck_r = np.hypot((x - CENTRE[0]) / 44.0, (y - CENTRE[1] - 12) / 50.0)
    neck = (z < CENTRE[2] - 20) & (neck_r <= 1.0)
    hu[neck] = 40.0
    vert = (z < CENTRE[2] - 25) & (np.hypot(x - CENTRE[0], y - CENTRE[1] - 18) <= 11)
    hu[vert] = 850.0

    scalp = depth >= -SCALP_MM
    hu[scalp] = 40.0
    skull = (depth >= 0) & (depth <= SKULL_MM)
    hu[skull] = 1500.0                                   # cortical tables
    hu[skull & (depth > 2.0) & (depth < SKULL_MM - 2.0)] = 700.0   # diploe
    brain = depth > SKULL_MM
    hu[brain] = 35.0
    vent = np.linalg.norm((q - CENTRE - [0, 0, 8]) / [14, 28, 10], axis=-1) <= 1  # ventricles
    hu[vent & brain] = 5.0

    # facial skeleton / skull base: anterior-inferior, left-right symmetric
    face = (np.abs(x - CENTRE[0]) < 32) & (y < CENTRE[1] - 40) & \
           (z > CENTRE[2] - 58) & (z < CENTRE[2] - 12) & (depth > -SCALP_MM - 14)
    hu[face] = 40.0
    face_bone = face & (np.abs(x - CENTRE[0]) < 26) & (z > CENTRE[2] - 52) & (z < CENTRE[2] - 18) \
        & (depth > -SCALP_MM - 8)
    hu[face_bone] = 950.0
    orbit = (np.hypot(np.abs(x - CENTRE[0]) - 15, z - (CENTRE[2] - 24)) < 8) & face_bone
    hu[orbit] = 40.0

    flap = skull & flap_cone(q)
    if with_defect:
        hu[flap] = 35.0                                  # soft tissue / brain fills the gap
    return hu, flap


def headrest(idx):
    """Curved plastic headrest fixed in scanner coordinates (does not move with the head)."""
    x, y, z = idx[..., 0], idx[..., 1], idx[..., 2]
    r = np.hypot((x - CENTRE[0]) / 82.0, (y - CENTRE[1]) / 96.0)
    return (r >= 1.0) & (r <= 1.07) & (y > CENTRE[1] + 30) & (z > 8) & (z < CENTRE[2] + 10)


def make_scan(with_defect, rot=(0, 0, 0), shift=(0, 0, 0), fov_zmin=0, seed=0):
    """Simulated CT: voxel p shows anatomy at R^T (p - c) + c - t (the head moved by R, t).

    Returns (ANTs image, acquired-FOV mask, true flap mask in this scan's frame).
    """
    idx = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in SHAPE], indexing="ij"), -1)
    R = euler(rot).astype(np.float32)
    q = (idx - CENTRE) @ R + CENTRE - np.asarray(shift, np.float32)
    hu, flap = anatomy(q, with_defect)
    hu[headrest(idx)] = 450.0
    hu = ndi.gaussian_filter(hu, 0.7)                    # scanner blur / partial volume
    hu += np.random.default_rng(seed).normal(0, 18, hu.shape).astype(np.float32)
    fov = np.zeros(SHAPE, bool)
    fov[:, :, fov_zmin:] = True
    hu[~fov] = imaging.AIR_HU
    img = ants.from_numpy(hu.astype(np.float32), origin=[0.0, 0.0, 0.0], spacing=[1.0, 1.0, 1.0])
    return img, fov, flap


def grid_points():
    return np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in SHAPE], indexing="ij"), -1)


def true_defect(pre_bone):
    """Ground truth in the pre-op frame: every pre-op bone voxel inside the flap cone.

    (Using the segmented bone rather than the ideal shell means CT blur at the bone
    surface is not counted as error.)
    """
    q = grid_points()
    depth, _ = _depth_mm(q)
    return pre_bone & flap_cone(q) & (depth > -3) & (depth < SKULL_MM + 3)


def true_point_map(pts, rot, shift):
    """Ground-truth mapping of pre-op points to post-op points (inverse of make_scan's q)."""
    return (np.asarray(pts) + np.asarray(shift) - CENTRE) @ euler(rot).T + CENTRE


# ------------------------------------------------------------------ the algorithm
def segment(img, cfg):
    ct = img.numpy()
    sp = tuple(img.spacing)
    head = imaging.head_mask(ct, cfg["hu"]["head_min"], sp)
    bone = imaging.bone_mask(ct, head, cfg["hu"]["bone_min"], cfg["hu"]["bone_max"])
    return ct, head, bone


def run(cfg, rot, shift, work, seed=0, ablation=True, make_meshes=True):
    """Pre-op/post-op reconstruction exactly as skullrecon.pipeline.run_case, scored vs truth."""
    t0 = time.time()
    os.makedirs(work, exist_ok=True)
    hu, dcfg, icfg = cfg["hu"], cfg["defect"], cfg["implant"]
    pre, pre_fov, _ = make_scan(False, seed=seed)
    post, post_fov, _ = make_scan(True, rot, shift, POSTOP_FOV_ZMIN, seed=seed + 1)
    sp = tuple(pre.spacing)
    pre_ct, pre_head, pre_bone = segment(pre, cfg)
    post_ct, post_head, post_bone = segment(post, cfg)
    truth = true_defect(pre_bone)
    raw_bone_pre = (pre_ct >= hu["bone_min"]) & (pre_ct <= hu["bone_max"])
    res = {"motion": {"rotation_deg": list(rot), "shift_mm": list(shift),
                      "rotation_angle_deg": registration.describe_affine(
                          registration.write_affine(os.path.join(work, "truth.mat"),
                                                    matrix=euler(rot)))["rotation_deg"]},
           "truth": {"defect_cm3": round(truth.sum() / 1000, 2)}}

    def score_defect(d):
        out = {"dice": round(metrics.dice(d, truth), 4), "volume_cm3": round(d.sum() / 1000, 2)}
        out.update(metrics.surface_distances(d, truth, sp))
        return out

    def tre(tx):
        pts = imaging.index_to_phys(np.argwhere(pre_bone)[::50], pre)
        err = np.linalg.norm(registration.transform_points(pts, tx) - true_point_map(pts, rot, shift), axis=1)
        return {"mean_mm": round(float(err.mean()), 2), "max_mm": round(float(err.max()), 2)}

    def defect_after(tx):
        reg_ct = registration.warp(post, pre, tx).numpy()
        valid = pre_fov & registration.warped_fov(post, pre, tx, post_fov)
        reg_head = imaging.head_mask(np.where(valid, reg_ct, imaging.AIR_HU), hu["head_min"], sp)
        reg_bone = imaging.bone_mask(reg_ct, reg_head, hu["bone_min"], hu["bone_max"])
        raw = defect.missing_bone(pre_bone, reg_bone, valid, sp, dcfg)
        dmask, drep = defect.select_components(raw, pre, dcfg)
        return reg_ct, valid, reg_head, reg_bone, dmask, drep

    # ---- baselines (ablation)
    if ablation:
        # (a) no registration: subtract the scans as acquired
        raw = defect.missing_bone(pre_bone, post_bone, pre_fov & post_fov, sp, dcfg)
        res["baseline_no_registration"] = {"defect": score_defect(defect.select_components(raw, pre, dcfg)[0])}
        # (b) rigid registration (single pass, centroid start) + plain subtraction:
        #     no head mask (headrest stays), every fragment >= min_component_cm3 is kept (not just the largest)
        f = imaging.to_ants(imaging.registration_image(pre_ct, np.ones(SHAPE, bool), cfg["registration"]["intensity_clip"]), pre)
        m = imaging.to_ants(imaging.registration_image(post_ct, np.ones(SHAPE, bool), cfg["registration"]["intensity_clip"]), post)
        init = registration.initial_alignment(pre_head, post_head, pre, post, cfg["registration"]["cap_height_mm"],
                                              os.path.join(work, "naive_init.mat"))
        tx_n = registration.rigid(f, m, os.path.join(work, "naive_"), cfg, initial=[init])
        reg_ct_n = registration.warp(post, pre, tx_n).numpy()
        valid_n = pre_fov & registration.warped_fov(post, pre, tx_n, post_fov)
        reg_bone_n = (reg_ct_n >= hu["bone_min"]) & (reg_ct_n <= hu["bone_max"])
        raw = defect.missing_bone(raw_bone_pre, reg_bone_n, valid_n, sp, dcfg)
        res["baseline_single_pass_rigid"] = {
            "registration_error": tre(tx_n),
            "defect": score_defect(defect.select_components(raw, pre, dict(dcfg, keep="all"))[0])}

    # ---- full method: rotation search + 2-pass rigid with the defect masked out
    def exclusion(tx):
        rc = registration.warp(post, pre, tx).numpy()
        rb = (rc >= hu["bone_min"]) & (rc <= hu["bone_max"])
        fov = pre_fov & registration.warped_fov(post, pre, tx, post_fov)
        rough = defect.missing_bone(pre_bone, rb, fov, sp, dcfg)
        rough, _ = defect.select_components(rough, pre, dict(dcfg, keep="all"))
        return morph.dilate(rough, cfg["registration"]["defect_exclusion_margin_mm"], sp)

    tx = registration.two_pass_rigid(pre, post, pre_head, post_head, work, "postop_to_preop_rigid", cfg, exclusion)
    reg_ct, valid, reg_head, reg_bone, dmask, drep = defect_after(tx)
    region = valid & ~morph.dilate(dmask, cfg["validation"]["exclusion_margin_mm"], sp)
    intact = {"dice": round(metrics.dice(pre_bone & region, reg_bone & region), 4)}
    intact.update(metrics.surface_distances(pre_bone & region, reg_bone & region, sp, region))
    res["method"] = {"registration_error": tre(tx), "estimated": registration.describe_affine(tx),
                     "intact_bone": intact, "defect": score_defect(dmask),
                     "defect_components": drep["n_components"]}

    # ---- implant from the detected defect, and the ideal implant from the true defect
    imp, irep = implant.design(dmask, reg_bone, sp, icfg)
    ideal, _ = implant.design(truth, pre_bone & ~truth, sp, icfg)
    gap_ok = not (imp & morph.dilate(reg_bone, icfg["edge_gap_mm"] - 0.01, sp)).any()
    res["method"]["implant"] = {k: irep[k] for k in ("volume_cm3", "thickness")}
    res["method"]["implant"]["vs_ideal_implant"] = metrics.compare_masks(imp, ideal, sp)
    res["method"]["implant"]["edge_gap_respected"] = bool(gap_ok)

    # ---- mirror (symmetry) method: post-op scan only
    mraw, _ = mirror.mirror_missing_bone(imaging.to_ants(reg_ct, pre), reg_bone, reg_head, valid,
                                         work, "midsagittal_mirror", cfg)
    mmask, _ = defect.select_components(mraw, pre, dcfg)
    mimp, _ = implant.design(mmask, reg_bone, sp, icfg) if mmask.any() else (mmask, {})
    res["mirror"] = {"defect": score_defect(mmask), "implant_vs_ideal": metrics.compare_masks(mimp, ideal, sp)}

    if make_meshes:
        mesh = implant.mask_to_mesh(imp, pre, icfg["mesh_smoothing_sigma_mm"], icfg["taubin_iterations"])
        res["method"]["implant"]["mesh"] = implant.mesh_report(mesh)
        implant.save_stl(mesh, os.path.join(work, "implant_preop_based.stl"))
        implant.save_stl(implant.transformed_mesh(mesh, tx), os.path.join(work, "implant_postop_space.stl"))
        imaging.save_nifti(dmask, pre, os.path.join(work, "defect_mask.nii.gz"))
    res["runtime_s"] = round(time.time() - t0, 1)
    arrays = dict(pre_ct=pre_ct, post_ct=post_ct, reg_ct=reg_ct, truth=truth, defect=dmask,
                  implant=imp, mirror=mimp, mirror_defect=mmask, reg_bone=reg_bone, pre=pre, tx=tx, post=post,
                  pre_bone=pre_bone, post_bone=post_bone, pre_head=pre_head, post_head=post_head,
                  pre_fov=pre_fov, post_fov=post_fov, valid=valid, reg_head=reg_head, work=work)
    return res, arrays


# ------------------------------------------------------------------------ figures
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894"]   # validated categorical slots 1-3


def _ct(ax, sl):
    ax.imshow(sl.T, cmap="gray", vmin=-150, vmax=1600, origin="lower", interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _contour(ax, m, color, lw=1.6, ls="solid"):
    if m.any():
        ax.contour(m.T.astype(float), levels=[0.5], colors=[color], linewidths=lw,
                   linestyles=ls, origin="lower")


def fig_pipeline(a, path):
    """Coronal + axial slices through the defect for each stage."""
    c = np.round(np.median(np.argwhere(a["truth"]), 0)).astype(int)
    views = {"Coronal": lambda v: v[:, c[1], :], "Axial": lambda v: v[:, :, c[2]]}
    cols = ["1  Pre-op CT\n(intact skull)", "2  Post-op CT as acquired\n(moved, tilted, flap removed)",
            "3  Post-op after registration\n(checkerboard with pre-op)",
            "4  Detected defect (red)\nvs ground truth (yellow)",
            "5  Implant designs\ngreen = pre-op based, magenta = mirror"]
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.6))
    for r, (name, f) in enumerate(views.items()):
        pre, post, reg = f(a["pre_ct"]), f(a["post_ct"]), f(a["reg_ct"])
        _ct(axes[r, 0], pre)
        _ct(axes[r, 1], post)
        yy, xx = np.indices(pre.shape)
        _ct(axes[r, 2], np.where(((xx // 16) + (yy // 16)) % 2 == 0, pre, reg))
        _ct(axes[r, 3], reg)
        d = f(a["defect"])
        ov = np.zeros(d.T.shape + (4,))
        ov[d.T] = (0.92, 0.15, 0.15, 0.65)
        axes[r, 3].imshow(ov, origin="lower", interpolation="nearest")
        _contour(axes[r, 3], f(a["truth"]), "yellow", 1.3, "dashed")
        _ct(axes[r, 4], reg)
        _contour(axes[r, 4], f(a["implant"]), "lime", 1.8)
        _contour(axes[r, 4], f(a["mirror"]), "magenta", 1.3, "dashed")
        axes[r, 0].set_ylabel(name, fontsize=13, color=INK)
        axes[r, 0].yaxis.set_visible(True)
        if r == 0:
            for k, t in enumerate(cols):
                axes[r, k].set_title(t, fontsize=11.5, color=INK)
    fig.suptitle("Synthetic phantom: every stage of the pipeline (no patient data)",
                 fontsize=15, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def fig_3d(a, path):
    import pyvista as pv
    pv.OFF_SCREEN = True
    skull = implant.mask_to_mesh(a["reg_bone"], a["pre"], 0.8, 15, downsample=2)
    imp = implant.mask_to_mesh(a["implant"], a["pre"], 0.5, 30)
    p = pv.Plotter(off_screen=True, window_size=(1500, 760), shape=(1, 2), border=False)
    for k, (az, el, title) in enumerate([(-125, 20, "Post-op skull + designed implant"),
                                         (-125, 20, "Implant alone (watertight STL)")]):
        p.subplot(0, k)
        p.set_background("white")
        if k == 0:
            p.add_mesh(skull, color="#EAE3D2", smooth_shading=True, specular=0.2)
            p.add_mesh(imp, color="#D7263D", smooth_shading=True, specular=0.3)
        else:
            p.add_mesh(imp, color="#D7263D", smooth_shading=True, specular=0.3)
        p.add_text(title, font_size=12, color=INK, position="upper_edge")
        p.camera_position = "yz"
        p.camera.azimuth = az
        p.camera.elevation = el
        p.camera.roll = 0
        p.reset_camera()
        p.camera.zoom(1.25 if k == 0 else 1.1)
    p.screenshot(path)
    p.close()


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_ablation(res, path):
    """Defect Dice vs ground truth for the two baselines and the method (main demo motion)."""
    names = ["No registration\n(subtract as acquired)", "Rigid registration,\nno head mask,\nall fragments kept",
             "This pipeline\n(head mask, 2-pass rigid,\nlargest component)"]
    vals = [res["baseline_no_registration"]["defect"]["dice"],
            res["baseline_single_pass_rigid"]["defect"]["dice"], res["method"]["defect"]["dice"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(range(3), vals, color=SERIES[0], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", color=INK, fontsize=12)
    ax.set_xticks(range(3), names, fontsize=10, color=INK)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Defect Dice vs ground truth", color=INK2)
    ax.set_title(f"Why each step matters (head moved {res['motion']['rotation_angle_deg']:.0f}° between scans)",
                 color=INK, fontsize=12, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def fig_sweep(rows, path):
    angles = np.array([r["motion"]["rotation_angle_deg"] for r in rows])
    order = np.argsort(angles)
    series = [("No registration", lambda r: r["baseline_no_registration"]["defect"]["dice"]),
              ("Rigid, no head mask, all fragments", lambda r: r["baseline_single_pass_rigid"]["defect"]["dice"]),
              ("This pipeline", lambda r: r["method"]["defect"]["dice"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for k, (name, f) in enumerate(series):
        v = np.array([f(r) for r in rows])[order]
        ax.plot(angles[order], v, "o", color=SERIES[k], ms=9, label=name,
                markeredgecolor="white", markeredgewidth=2)
    ax.set_xlabel("Head rotation between the two scans (degrees)", color=INK2)
    ax.set_ylabel("Defect Dice vs ground truth", color=INK2)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Robustness over {len(rows)} simulated head motions (one dot = one pre/post pair)", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", type=int, default=0, help="number of extra random head motions to evaluate")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = load_config()
    registration.configure_ants(cfg)

    log.info("main demo: rotation %s deg, shift %s mm", MAIN_ROT, MAIN_SHIFT)
    res, arrays = run(cfg, MAIN_ROT, MAIN_SHIFT, os.path.join(OUT_DIR, "main"), seed=args.seed)
    log.info(json.dumps({k: res[k] for k in ("method", "mirror")}, indent=1))
    fig_pipeline(arrays, os.path.join(FIG_DIR, "synthetic_pipeline.png"))
    fig_ablation(res, os.path.join(FIG_DIR, "synthetic_ablation.png"))
    try:
        fig_3d(arrays, os.path.join(FIG_DIR, "synthetic_3d.png"))
    except Exception as e:  # needs off-screen OpenGL
        log.warning("3D render skipped: %s", e)
    out = {"main": res}

    if args.sweep:
        rng = np.random.default_rng(args.seed)
        rows = [res]
        for i in range(args.sweep):
            rot = tuple(float(v) for v in np.round(rng.uniform(-1, 1, 3) * [10, 10, 30], 1))
            shift = tuple(float(v) for v in np.round(rng.uniform(-10, 10, 3), 1))
            log.info("sweep %d/%d: rotation %s, shift %s", i + 1, args.sweep, rot, shift)
            r, _ = run(cfg, rot, shift, os.path.join(OUT_DIR, f"sweep{i}"), seed=args.seed + 10 * (i + 1),
                       make_meshes=False)
            rows.append(r)
        out["sweep"] = rows
        fig_sweep(rows, os.path.join(FIG_DIR, "synthetic_sweep.png"))

    with open(os.path.join(FIG_DIR, "synthetic_metrics.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    log.info("wrote %s", FIG_DIR)


if __name__ == "__main__":
    main()
