"""Step-by-step visual explanation of the algorithm, on the synthetic phantom (no patient data).

  python scripts/explain_algorithm.py

Writes docs/figures/explainer/:
  00_overview.png             the whole algorithm on one page
  01_segmentation.png         head mask removes the scanner headrest; bone = 300-3000 HU in the head
  02_rotation_search.png      coarse global rotation search that initialises gradient descent
  02_registration.gif         post-op skull moving onto the pre-op skull, stage by stage
  02_registration_stages.png  the same as four still frames, with overlap scores
  03_defect_extraction.png    subtraction -> tolerance -> opening -> regrowth -> final defect
  04_implant_design.png       edge gap, single piece, thickness check
  05_mirror.png               symmetry method: flip, align, compare (no pre-op scan needed)
  06_skull_3d.gif             rotating 3D view of the skull with the designed implant
"""

import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import ants  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

import demo_synthetic as D  # noqa: E402
from skullrecon import defect, imaging, implant, metrics, mirror, registration  # noqa: E402
from skullrecon import morphology as morph  # noqa: E402
from skullrecon.config import load_config  # noqa: E402

log = logging.getLogger("explain")
OUT = os.path.join(ROOT, "docs", "figures", "explainer")
PAPER = False          # --paper: no figure-level titles (captions carry them), no GIFs
INK, INK2 = "#191919", "#666666"
RED, YELLOW, GREEN, MAGENTA, ORANGE, BLUE = "#ec4647", "#f2c300", "#22c55e", "#e040fb", "#f47230", "#257de0"


# ---------------------------------------------------------------- slice helpers
def cor(v, j):
    return v[:, j, :].T            # rows = z (superior up with origin='lower'), cols = x


def axl(v, k):
    return v[:, :, k].T[::-1]      # rows = y flipped, so anterior is up with origin='lower'; cols = x


def show_ct(ax, sl, origin="lower", crop=None):
    if crop is not None:
        sl = sl[crop]
    ax.imshow(sl, cmap="gray", vmin=-150, vmax=1600, origin=origin, interpolation="nearest")
    _clean(ax)


def overlay(ax, m, rgba, origin="lower", crop=None):
    if crop is not None:
        m = m[crop]
    ov = np.zeros(m.shape + (4,))
    ov[m.astype(bool)] = matplotlib.colors.to_rgba(rgba[0], rgba[1]) if isinstance(rgba, tuple) else \
        matplotlib.colors.to_rgba(rgba, 0.7)
    ax.imshow(ov, origin=origin, interpolation="nearest")


def contour(ax, m, color, origin="lower", crop=None, lw=1.5, ls="solid"):
    if crop is not None:
        m = m[crop]
    if m.any() and not m.all():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls, origin=origin)


def two_tone(a, b):
    """Magenta = only a, green = only b, white = both (colour-blind friendly pair)."""
    a, b = a.astype(float), b.astype(float)
    return np.dstack([a, b, a])


def _clean(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def title(ax, t, sub=None):
    ax.set_title(t, fontsize=12, color=INK, fontweight="bold", loc="left")
    if sub:
        ax.text(0, -0.02, sub, transform=ax.transAxes, va="top", ha="left", fontsize=9.5, color=INK2, wrap=True)


def save(fig, name, dpi=110):
    if PAPER:
        if fig._suptitle is not None:
            fig._suptitle.set_visible(False)
        for ax in fig.axes:
            if ax.get_title(loc="left").startswith("Step"):
                ax.set_title("", loc="left")
        dpi = max(dpi, 200)
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", p)


def write_gif(path, frames, durations_ms):
    from PIL import Image
    ims = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=list(durations_ms), loop=0,
                optimize=True, disposal=1)
    log.info("wrote %s (%d frames)", os.path.basename(path), len(frames))


# ---------------------------------------------------------------- transforms
def linear_form(path):
    """ITK affine file -> (A, b) with T(x) = A x + b (fixed point -> moving point)."""
    A, t, c = registration.read_affine(path)
    return A, t + c - A @ c


def interpolate(stages, n):
    """Yield (A, b) frames moving smoothly through a list of (A, b) stages."""
    for (A0, b0), (A1, b1) in zip(stages[:-1], stages[1:]):
        rots = Rotation.from_matrix(np.stack([A0, A1]))
        slerp = Slerp([0, 1], rots)
        for s in np.linspace(0, 1, n, endpoint=False):
            e = 0.5 - 0.5 * np.cos(np.pi * s)              # ease in/out
            yield slerp([e]).as_matrix()[0], (1 - e) * b0 + e * b1
    yield stages[-1]


def warp_mask(mask, moving_ref, fixed_ref, A, b, tmp):
    p = registration.write_affine(tmp, matrix=A, center=(0, 0, 0), translation=b)
    img = imaging.to_ants(mask, moving_ref)
    return registration.warp(img, fixed_ref, p, "linear", 0).numpy() > 0.5


# ---------------------------------------------------------------- figures
def fig_segmentation(a, cfg):
    k = int(D.CENTRE[2] - 12)
    ct = a["pre_ct"]
    thr = (ct >= cfg["hu"]["bone_min"]) & (ct <= cfg["hu"]["bone_max"])
    head, bone = a["pre_head"], a["pre_bone"]
    fig, axs = plt.subplots(1, 4, figsize=(17, 5.4))
    show_ct(axs[0], axl(ct, k), "lower")
    title(axs[0], "CT slice (HU)", "Skull, brain, scalp and the plastic\nheadrest of the scanner table (bottom).")
    show_ct(axs[1], axl(ct, k), "lower")
    overlay(axs[1], axl(thr & head, k), (BLUE, 0.75), "lower")
    overlay(axs[1], axl(thr & ~head, k), (ORANGE, 0.9), "lower")
    title(axs[1], "Threshold 300–3000 HU", "Blue: bone. Orange: the headrest is also\n> 300 HU and would be counted as bone.")
    show_ct(axs[2], axl(ct, k), "lower")
    overlay(axs[2], axl(head, k), (GREEN, 0.35), "lower")
    title(axs[2], "Head mask", "Largest connected body region\n(> −400 HU), holes filled. The headrest\nis not connected, so it drops out.")
    show_ct(axs[3], axl(ct, k), "lower")
    overlay(axs[3], axl(bone, k), (BLUE, 0.75), "lower")
    title(axs[3], "Bone mask = threshold ∩ head", f"Pre-op bone: {bone.sum() / 1000:.0f} cm³.\n"
          f"Headrest removed: {(thr & ~head).sum() / 1000:.0f} cm³ of false 'bone'.")
    fig.suptitle("Step 1 · Segmentation", fontsize=15, fontweight="bold", color=INK, x=0.01, ha="left")
    save(fig, "01_segmentation.png")


def fig_rotation_search(a, cfg):
    """Bone overlap as a function of two rotation angles (third fixed at its best value)."""
    res = 2.0
    pre, post = a["pre"], a["post"]

    def down(m, ref):
        return ants.resample_image(imaging.to_ants(m, ref), (res,) * 3, use_voxels=False, interp_type=0)
    fd, md = down(a["pre_bone"], pre), down(a["post_bone"], post)
    fm = fd.numpy() > 0.5
    h = cfg["registration"]["cap_height_mm"]
    cf = imaging.mask_centroid_mm(imaging.cap_mask(a["pre_head"], pre, h), pre)
    cm = imaging.mask_centroid_mm(imaging.cap_mask(a["post_head"], post, h), post)
    A, _, _ = registration.read_affine(os.path.join(a["work"], "postop_to_preop_rigid_init.mat"))
    best = Rotation.from_matrix(A).as_euler("ZYX", degrees=True)[::-1]   # (rx, ry, rz) for euler_matrix

    rxs, rzs = np.arange(-24, 25, 3.0), np.arange(-48, 49, 3.0)
    S = np.zeros((len(rxs), len(rzs)))
    for i, rx in enumerate(rxs):
        for j, rz in enumerate(rzs):
            tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3,
                                            matrix=registration.euler_matrix((rx, best[1], rz)),
                                            center=list(cf), translation=list(cm - cf))
            w = ants.apply_ants_transform_to_image(tx, md, fd, interpolation="linear").numpy() > 0.5
            S[i, j] = metrics.dice(w, fm)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(S, origin="lower", cmap="Blues", aspect="auto",
                   extent=[rzs[0] - 1.5, rzs[-1] + 1.5, rxs[0] - 1.5, rxs[-1] + 1.5])
    ax.plot(0, 0, "o", ms=11, mfc="white", mec=INK, mew=1.5)
    ax.annotate("start (no rotation)", (0, 0), (8, -16), color=INK, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=INK2))
    ax.plot(best[2], best[0], "*", ms=18, mfc=ORANGE, mec="white", mew=1.5)
    ax.annotate(f"best: {best[2]:.0f}° about z, {best[0]:.0f}° about x", (best[2], best[0]),
                (best[2] + 8, best[0] + 10), color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set_xlabel("rotation about z (head turned, degrees)", color=INK2)
    ax.set_ylabel("rotation about x (nod, degrees)", color=INK2)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("bone overlap (Dice, 2 mm grid)", color=INK2)
    ax.set_title("Step 2a · Global rotation search: score every rotation on a coarse grid, keep the best",
                 loc="left", color=INK, fontsize=12, fontweight="bold")
    save(fig, "02_rotation_search.png", 120)


def registration_frames(a, n=10):
    """Coronal + axial overlays of pre-op bone and (moving) post-op bone, through all stages."""
    w = a["work"]
    stages = [(np.eye(3), np.zeros(3)),
              linear_form(os.path.join(w, "postop_to_preop_rigid_init.mat")),
              linear_form(os.path.join(w, "postop_to_preop_rigid_pass1_0GenericAffine.mat")),
              linear_form(os.path.join(w, "postop_to_preop_rigid.mat"))]
    labels = ["As acquired: the head moved ~27° between scans",
              "After rotation search (coarse, 2 mm)",
              "After rigid pass 1 (whole head, mutual information)",
              "After rigid pass 2 (defect masked out) – final"]
    c = np.round(np.median(np.argwhere(a["truth"]), 0)).astype(int)
    tmp = os.path.join(w, "_frame.mat")
    intact = ~morph.dilate(a["truth"], 5, (1, 1, 1)) & a["valid"]
    frames, stills = [], []
    for si in range(len(stages)):
        seg = list(interpolate(stages[si:si + 2], n)) if si < len(stages) - 1 else [stages[-1]]
        for fi, (A, b) in enumerate(seg):
            reg = warp_mask(a["post_bone"], a["post"], a["pre"], A, b, tmp)
            is_stage = fi == 0
            score = metrics.dice(a["pre_bone"] & intact, reg & intact) if is_stage else None
            frames.append((reg, labels[si] if is_stage else "", score, is_stage))
            if is_stage:
                stills.append((reg, labels[si], score))
    return frames, stills, c


def fig_registration(a):
    frames, stills, c = registration_frames(a)
    pre = a["pre_bone"]
    k = int(D.CENTRE[2] - 4)

    def draw(fig, axs, reg, label, score):
        axs[0].imshow(two_tone(cor(pre, c[1]), cor(reg, c[1])), origin="lower", interpolation="nearest")
        axs[1].imshow(two_tone(axl(pre, k), axl(reg, k)), origin="lower", interpolation="nearest")
        for ax, t in zip(axs, ("coronal", "axial")):
            _clean(ax)
            ax.text(0.02, 0.97, t, transform=ax.transAxes, color="white", fontsize=10, va="top")
        fig.texts.clear()
        fig.text(0.01, 0.965, "Step 2 · Rigid registration of post-op onto pre-op", fontsize=14,
                 fontweight="bold", color=INK, va="top")
        fig.text(0.01, 0.905, label + (f"   ·   intact-bone Dice {score:.3f}" if score is not None else ""),
                 fontsize=11.5, color=INK, va="top")
        fig.text(0.01, 0.03, "magenta = pre-op bone   green = post-op bone   white = overlap", fontsize=10,
                 color=INK2)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.08, wspace=0.03)
    images, durations, last_label, last_score = [], [], "", None
    for i, (reg, label, score, is_stage) in enumerate(frames):
        if is_stage:
            last_label, last_score = label, score
        draw(fig, axs, reg, last_label, last_score)
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        durations.append(3000 if i == len(frames) - 1 else 1600 if is_stage else 70)  # pause on each stage
    plt.close(fig)
    write_gif(os.path.join(OUT, "02_registration.gif"), images, durations)

    fig_registration_stills(a, stills)


def fig_registration_stills(a, stills):
    pre = a["pre_bone"]
    c = np.round(np.median(np.argwhere(a["truth"]), 0)).astype(int)
    k = int(D.CENTRE[2] - 4)
    fig, axs = plt.subplots(2, 4, figsize=(18, 9.2))
    for i, (reg, label, score) in enumerate(stills):
        axs[0, i].imshow(two_tone(cor(pre, c[1]), cor(reg, c[1])), origin="lower", interpolation="nearest")
        axs[1, i].imshow(two_tone(axl(pre, k), axl(reg, k)), origin="lower", interpolation="nearest")
        _clean(axs[0, i]), _clean(axs[1, i])
        axs[0, i].set_title(f"{label}\nintact-bone Dice {score:.3f}", fontsize=10.5, color=INK, loc="left")
    fig.suptitle("Step 2 · Registration stages   (magenta = pre-op bone, green = post-op bone, white = overlap;"
                 " the magenta-only arc on the left (patient's right) is the removed flap)", fontsize=12.5,
                 fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "02_registration_stages.png", 100)


def fig_defect(a, cfg):
    dc = cfg["defect"]
    sp = (1.0, 1.0, 1.0)
    pre_bone, reg_bone, valid = a["pre_bone"], a["reg_bone"], a["valid"]
    tol, op = dc["misalignment_tolerance_mm"], dc["opening_mm"]
    valid_in = morph.erode(valid, dc["fov_margin_mm"], sp)
    raw = pre_bone & ~reg_bone & valid
    core = pre_bone & ~morph.dilate(reg_bone, tol, sp) & valid_in
    opened = morph.opening(core, op, sp)
    regrown = morph.dilate(opened, tol + op, sp) & pre_bone & ~reg_bone & valid_in
    final, rep = defect.select_components(regrown, a["pre"], dc)
    c = np.round(np.median(np.argwhere(a["truth"]), 0)).astype(int)
    j = c[1]

    def ncomp(m):
        return morph.components(m, sp)[1].__len__()
    steps = [(raw, "a · Subtract", "pre-op bone AND NOT post-op bone"),
             (core, f"b · Tolerance {tol:g} mm", "post-op bone dilated first, so a\nsub-mm offset leaves no thin rim"),
             (opened, f"c · Opening {op:g} mm", "removes remaining slivers\nand specks"),
             (regrown, "d · Re-grow", "restores the true border lost in b–c,\nonly into pre-op-only bone"),
             (final, "e · Keep largest component", "dashed yellow = ground truth")]
    fig, axs = plt.subplots(2, 5, figsize=(20, 6.6), gridspec_kw={"height_ratios": [1, 0.22]})
    zs, xs = np.flatnonzero(cor(a["truth"], j).any(1)), np.flatnonzero(cor(a["truth"], j).any(0))
    crop = (slice(max(zs[0] - 25, 0), zs[-1] + 25), slice(max(xs[0] - 25, 0), xs[-1] + 25))
    for i, (m, t, sub) in enumerate(steps):
        show_ct(axs[0, i], cor(a["pre_ct"], j), crop=crop)
        overlay(axs[0, i], cor(m, j), (RED, 0.8), crop=crop)
        if i == 4:
            contour(axs[0, i], cor(a["truth"], j), YELLOW, crop=crop, lw=1.6, ls="dashed")
        title(axs[0, i], t)
        axs[1, i].axis("off")
        axs[1, i].text(0, 1, f"{sub}\n\n{m.sum() / 1000:.1f} cm³ in {ncomp(m)} piece(s)", va="top",
                       fontsize=11, color=INK, transform=axs[1, i].transAxes)
    d = metrics.dice(final, a["truth"])
    fig.suptitle(f"Step 3 · Defect = bone that was there before and is gone now   "
                 f"(final Dice vs ground truth {d:.3f})", fontsize=14, fontweight="bold", color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "03_defect_extraction.png", 100)


def fig_implant(a, cfg):
    ic = cfg["implant"]
    sp = (1.0, 1.0, 1.0)
    skull, dmask, imp = a["reg_bone"], a["defect"], a["implant"]
    gap = morph.dilate(skull, ic["edge_gap_mm"], sp) & ~skull
    c = np.round(np.median(np.argwhere(a["truth"]), 0)).astype(int)
    j = c[1]
    zs, xs = np.flatnonzero(cor(dmask, j).any(1)), np.flatnonzero(cor(dmask, j).any(0))
    crop = (slice(max(zs[0] - 12, 0), zs[-1] + 12), slice(max(xs[0] - 12, 0), xs[-1] + 12))
    t, idx = implant.ridge_thickness_mm(imp, sp)

    fig, axs = plt.subplots(1, 4, figsize=(19, 5.8))
    show_ct(axs[0], cor(a["reg_ct"], j), crop=crop)
    overlay(axs[0], cor(dmask, j), (RED, 0.75), crop=crop)
    title(axs[0], "a · Detected defect", "Missing bone from step 3.")
    show_ct(axs[1], cor(a["reg_ct"], j), crop=crop)
    overlay(axs[1], cor(dmask & gap, j), (ORANGE, 0.95), crop=crop)
    overlay(axs[1], cor(imp, j), (GREEN, 0.7), crop=crop)
    title(axs[1], f"b · Edge gap {ic['edge_gap_mm']:g} mm",
          "Orange is trimmed so the implant does not\ntouch the remaining skull (fit clearance).")
    show_ct(axs[2], cor(a["reg_ct"], j), crop=crop)
    sel = np.abs(idx[:, 1] - j) <= 1
    p = idx[sel]
    sc = axs[2].scatter(p[:, 0] - crop[1].start, p[:, 2] - crop[0].start, c=t[sel], s=9, cmap="viridis",
                        vmin=0, vmax=10)
    cb = fig.colorbar(sc, ax=axs[2], fraction=0.04, pad=0.01)
    cb.set_label("local thickness (mm)", color=INK2)
    title(axs[2], f"c · Thickness ≥ {ic['min_thickness_mm']:g} mm",
          "Thickness measured on the medial ridge;\nthin spots would be thickened.")
    axs[3].axis("off")
    mesh = implant.mask_to_mesh(imp, a["pre"], ic["mesh_smoothing_sigma_mm"], ic["taubin_iterations"])
    rep = implant.mesh_report(mesh)
    shot = render_meshes([(mesh, "#D7263D")], (700, 600), azimuth=-120, elevation=25)
    axs[3].imshow(shot)
    title(axs[3], "d · Smoothed watertight STL",
          f"{rep['volume_cm3']:.1f} cm³, {rep['extents_mm'][0]:.0f}×{rep['extents_mm'][1]:.0f}×"
          f"{rep['extents_mm'][2]:.0f} mm, {rep['triangles']:,} triangles,\n"
          f"open edges {rep['open_edges']}, watertight = {rep['watertight']}")
    fig.suptitle("Step 4 · Implant design rules", fontsize=14, fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "04_implant_design.png", 100)


def fig_mirror(a, cfg):
    hu = cfg["hu"]
    ref = a["pre"]
    ct = imaging.to_ants(a["reg_ct"], ref)
    flipped = mirror.flip_lr(ct)
    tx = os.path.join(a["work"], "midsagittal_mirror.mat")
    mir = registration.warp(flipped, ct, tx).numpy()
    mir_bone = (mir >= hu["bone_min"]) & (mir <= hu["bone_max"]) & a["reg_head"]
    own = a["reg_bone"]
    k = int(D.CENTRE[2] + 12)
    fig, axs = plt.subplots(1, 4, figsize=(18, 5.6))
    show_ct(axs[0], axl(a["reg_ct"], k), "lower")
    title(axs[0], "a · Post-op CT only", "No pre-op scan is needed\nfor this method.")
    show_ct(axs[1], axl(flipped.numpy(), k), "lower")
    title(axs[1], "b · Flip left ↔ right", "The healthy side now covers\nthe defect side.")
    axs[2].imshow(two_tone(axl(own, k), axl(mir_bone, k)), origin="lower", interpolation="nearest")
    _clean(axs[2])
    title(axs[2], "c · Register the flip onto the original",
          "Rigid alignment = finding the mid-sagittal\nplane. magenta = own bone, green = mirror")
    show_ct(axs[3], axl(a["reg_ct"], k), "lower")
    overlay(axs[3], axl(a["mirror_defect"], k), (MAGENTA, 0.75), "lower")
    contour(axs[3], axl(a["truth"], k), YELLOW, "lower", lw=1.5, ls="dashed")
    d = metrics.dice(a["mirror_defect"], a["truth"])
    title(axs[3], "d · Mirror bone minus own bone",
          f"= reconstruction of the missing side\n(dashed = truth, defect Dice {d:.3f})")
    fig.suptitle("Step 5 · Mirror (symmetry) reconstruction – fallback when no pre-op CT exists",
                 fontsize=14, fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "05_mirror.png", 100)


# ---------------------------------------------------------------- 3D
def render_meshes(meshes, size, azimuth=-120, elevation=20, plotter=None):
    import pyvista as pv
    p = plotter or pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    for m, col in meshes:
        p.add_mesh(m, color=col, smooth_shading=True, specular=0.25)
    p.camera_position = "yz"
    p.camera.azimuth = azimuth
    p.camera.elevation = elevation
    p.reset_camera()
    p.camera.zoom(1.2)
    img = p.screenshot(return_img=True)
    if plotter is None:
        p.close()
    return img


def gif_3d(a, cfg):
    import pyvista as pv
    ic = cfg["implant"]
    skull = implant.mask_to_mesh(a["reg_bone"], a["pre"], 0.8, 15, downsample=2)
    imp = implant.mask_to_mesh(a["implant"], a["pre"], ic["mesh_smoothing_sigma_mm"], ic["taubin_iterations"])
    p = pv.Plotter(off_screen=True, window_size=(640, 560))
    p.set_background("white")
    p.add_mesh(skull, color="#EAE3D2", smooth_shading=True, specular=0.2)
    p.add_mesh(imp, color="#D7263D", smooth_shading=True, specular=0.3)
    p.add_text("Synthetic skull + designed implant", font_size=11, color=INK, position="upper_left")
    p.camera_position = "yz"
    p.camera.elevation = 25
    p.reset_camera()
    p.camera.zoom(1.25)
    frames = []
    for _ in range(0 if PAPER else 60):
        p.camera.Azimuth(6.0)                               # VTK call: rotate relative to current view
        p.render()
        frames.append(p.screenshot(return_img=True))
    p.close()
    if frames:
        write_gif(os.path.join(OUT, "06_skull_3d.gif"), frames, [80] * len(frames))
    return skull, imp


def fig_overview(a, skull, imp, frames_still):
    """One-page summary: six panels with arrows."""
    c = np.round(np.median(np.argwhere(a["truth"]), 0)).astype(int)
    j = c[1]
    fig = plt.figure(figsize=(21, 4.6))
    gs = fig.add_gridspec(1, 6, wspace=0.12, left=0.01, right=0.99, top=0.80, bottom=0.12)
    axs = [fig.add_subplot(gs[0, i]) for i in range(6)]
    show_ct(axs[0], np.vstack([cor(a["pre_ct"], j)[20:], np.full((4, a["pre_ct"].shape[0]), -1000),
                              cor(a["post_ct"], j)[20:]]))
    title(axs[0], "1 · Two CT scans", "bottom: pre-op (intact)\ntop: post-op (flap removed, head moved)")
    show_ct(axs[1], cor(a["pre_ct"], j))
    overlay(axs[1], cor(a["pre_bone"], j), (BLUE, 0.7))
    title(axs[1], "2 · Segment bone", "300–3000 HU inside the head\n(table/headrest removed)")
    axs[2].imshow(two_tone(cor(a["pre_bone"], j), cor(frames_still, j)), origin="lower", interpolation="nearest")
    _clean(axs[2])
    title(axs[2], "3 · Rigid registration", "rotation search, then 2 passes\n(defect masked in pass 2)")
    show_ct(axs[3], cor(a["reg_ct"], j))
    overlay(axs[3], cor(a["defect"], j), (RED, 0.8))
    title(axs[3], "4 · Defect", "pre-op bone minus post-op bone,\ncleaned morphologically")
    show_ct(axs[4], cor(a["reg_ct"], j))
    contour(axs[4], cor(a["implant"], j), GREEN, lw=2)
    contour(axs[4], cor(a["mirror"], j), MAGENTA, lw=1.4, ls="dashed")
    title(axs[4], "5 · Implant", "edge gap, one piece, min thickness;\nmirror method as cross-check")
    axs[5].imshow(render_meshes([(skull, "#EAE3D2"), (imp, "#D7263D")], (600, 600), -125, 20))
    _clean(axs[5])
    title(axs[5], "6 · STL + validation", "watertight mesh in scanner\ncoordinates; Dice / HD95 / QC flags")
    for i in range(5):
        x0 = axs[i].get_position().x1
        x1 = axs[i + 1].get_position().x0
        y = axs[i].get_position().y0 + axs[i].get_position().height / 2
        fig.patches.append(FancyArrowPatch((x0 + 0.001, y), (x1 - 0.001, y), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=18, color=INK2, lw=1.5))
    fig.suptitle("The algorithm at a glance (synthetic phantom, no patient data)", fontsize=15,
                 fontweight="bold", color=INK, x=0.01, ha="left", y=0.98)
    save(fig, "00_overview.png", 100)


def main():
    global OUT, PAPER
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT, help="output folder (default docs/figures/explainer)")
    ap.add_argument("--paper", action="store_true", help="no figure titles, no GIFs, 200 dpi (for the paper)")
    args = ap.parse_args()
    OUT, PAPER = os.path.abspath(args.out), args.paper
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    os.makedirs(OUT, exist_ok=True)
    cfg = load_config()
    registration.configure_ants(cfg)
    log.info("running the pipeline on the phantom ...")
    _, a = D.run(cfg, D.MAIN_ROT, D.MAIN_SHIFT, os.path.join(D.OUT_DIR, "explain"), seed=7,
                 ablation=False, make_meshes=False)
    fig_segmentation(a, cfg)
    fig_rotation_search(a, cfg)
    if PAPER:
        _, stills, _ = registration_frames(a, n=1)
        fig_registration_stills(a, stills)
    else:
        fig_registration(a)
    fig_defect(a, cfg)
    fig_implant(a, cfg)
    fig_mirror(a, cfg)
    skull, imp = gif_3d(a, cfg)
    final = warp_mask(a["post_bone"], a["post"], a["pre"],
                      *linear_form(os.path.join(a["work"], "postop_to_preop_rigid.mat")),
                      os.path.join(a["work"], "_frame.mat"))
    fig_overview(a, skull, imp, final)


if __name__ == "__main__":
    main()
