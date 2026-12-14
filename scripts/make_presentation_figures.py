"""
============================================================
SKULL RECONSTRUCTION — CONFERENCE VISUALS
============================================================
Generates publication / presentation-grade figures from the
NIfTI outputs produced by your reconstruction pipeline.

Produces:
  1. fig_3d_skull_defect.png      - translucent 3D skull + defect patch (hero shot)
  2. skull_rotation.gif           - rotating animation of the same scene
  3. fig_bone_flap_implant.png    - the isolated bone flap (the "implant"), with dimensions
  4. fig_volume_dashboard.png     - bone-volume bar chart + defect callouts
  5. fig_defect_montage.png       - grid of slices walking through the defect
  6. fig_registration_check.png   - pre-op vs registered post-op checkerboard

Dependencies:
    pip install numpy scikit-image matplotlib pyvista
    (SimpleITK is used for file IO and is already in your pipeline env;
     pyvista + scikit-image are only needed for the 3D figures + GIF)

Run:  python scripts/make_presentation_figures.py --case case01
(normally called by scripts/run_pipeline.py after the case is processed)
============================================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

# ------------------------------------------------------------
# CONFIG — paths are set per case by configure(); defaults to case01
# ------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def configure(case="case01", make_gif=True):
    """Point all inputs at data/processed/<case>/ and outputs at results/<case>/figures/presentation/."""
    global PREOP_BONE, POSTOP_BONE, RECON_BONE, DEFECT_MASK, PREOP_CT, POSTOP_REG, OUTPUT_DIR, MAKE_GIF
    d = os.path.join(ROOT, "data", "processed", case)
    PREOP_BONE  = os.path.join(d, "preop_bone.nii.gz")
    POSTOP_BONE = os.path.join(d, "postop_bone_registered.nii.gz")
    RECON_BONE  = os.path.join(d, "reconstructed_bone.nii.gz")
    DEFECT_MASK = os.path.join(d, "defect_mask.nii.gz")
    # Grayscale CT volumes (only needed for the checkerboard figure)
    PREOP_CT    = os.path.join(d, "preop_ct.nii.gz")
    POSTOP_REG  = os.path.join(d, "postop_ct_registered.nii.gz")
    OUTPUT_DIR  = os.path.join(ROOT, "results", case, "figures", "presentation")
    MAKE_GIF    = make_gif
    os.makedirs(OUTPUT_DIR, exist_ok=True)


configure()
OFF_SCREEN   = True          # True for headless servers; False to pop up windows

# A clean palette
BONE_COLOR   = "#EAE3D2"     # ivory skull
DEFECT_COLOR = "#D7263D"     # surgical red
ACCENT       = "#2A9D8F"     # teal accent for charts
BG_COLOR     = "white"

# ------------------------------------------------------------
# IO helpers
# ------------------------------------------------------------
def load_volume(path):
    """Return (array, spacing_mm) from a NIfTI file.

    Uses SimpleITK if available (already in your pipeline env), otherwise
    falls back to nibabel. Spacing is returned in the SAME axis order as the
    array so it can be passed straight to marching_cubes.
    """
    try:
        import SimpleITK as sitk
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img)            # array order is [z, y, x]
        spacing = tuple(float(s) for s in img.GetSpacing()[::-1])  # reverse -> [z, y, x]
        return arr, spacing
    except ImportError:
        import nibabel as nib
        img = nib.load(path)
        arr = np.asarray(img.get_fdata())
        spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
        return arr, spacing


def voxel_volume_cm3(spacing):
    return float(np.prod(spacing)) / 1000.0


def safe_load(path, label):
    if not os.path.exists(path):
        print(f"  [skip] {label}: file not found ({path})")
        return None, None
    arr, sp = load_volume(path)
    print(f"  [ok]   {label}: shape {arr.shape}, spacing {tuple(round(s,2) for s in sp)} mm")
    return arr, sp


# ============================================================
# 3D FIGURES (pyvista)
# ============================================================
def _mesh_from_mask(arr, spacing, level=0.5, step_size=1, smooth_iter=30):
    """Marching-cubes surface from a binary mask, wrapped as a pyvista mesh."""
    import pyvista as pv
    from skimage import measure
    verts, faces, _, _ = measure.marching_cubes(
        (arr > level).astype(np.float32), level=0.5,
        spacing=spacing, step_size=step_size,
    )
    faces_pv = np.column_stack(
        [np.full(len(faces), 3, dtype=np.int64), faces.astype(np.int64)]
    ).ravel()
    mesh = pv.PolyData(verts, faces_pv)
    if smooth_iter:
        mesh = mesh.smooth(n_iter=smooth_iter, relaxation_factor=0.1)
    return mesh


def fig_3d_skull_defect():
    """Hero shot: translucent reconstructed skull with the defect patch in red."""
    print("\n[1] 3D skull + defect ...")
    try:
        import pyvista as pv
    except ImportError:
        print("  pyvista not installed — `pip install pyvista` to enable 3D figures.")
        return

    recon, sp = safe_load(RECON_BONE, "reconstructed bone")
    defect, _ = safe_load(DEFECT_MASK, "defect mask")
    if recon is None or defect is None:
        return

    skull_mesh  = _mesh_from_mask(recon, sp, step_size=1, smooth_iter=40)
    defect_mesh = _mesh_from_mask(defect, sp, step_size=1, smooth_iter=20)

    pv.set_plot_theme("document")
    p = pv.Plotter(off_screen=OFF_SCREEN, window_size=(1400, 1100))
    p.set_background(BG_COLOR)
    p.add_mesh(skull_mesh, color=BONE_COLOR, opacity=0.32,
               smooth_shading=True, specular=0.3, name="skull")
    p.add_mesh(defect_mesh, color=DEFECT_COLOR, opacity=1.0,
               smooth_shading=True, specular=0.5, name="defect")
    p.enable_depth_peeling()
    p.camera_position = "iso"
    p.add_text("Reconstructed skull  |  bone flap (red)", font_size=14, color="black")
    out = os.path.join(OUTPUT_DIR, "fig_3d_skull_defect.png")
    p.show(screenshot=out)
    print(f"  saved: {out}")

    if MAKE_GIF:
        print("[2] rotating GIF ...")
        p2 = pv.Plotter(off_screen=True, window_size=(900, 800))
        p2.set_background(BG_COLOR)
        p2.add_mesh(skull_mesh, color=BONE_COLOR, opacity=0.32, smooth_shading=True)
        p2.add_mesh(defect_mesh, color=DEFECT_COLOR, opacity=1.0, smooth_shading=True)
        p2.enable_depth_peeling()
        p2.camera_position = "iso"
        gif_path = os.path.join(OUTPUT_DIR, "skull_rotation.gif")
        p2.open_gif(gif_path)
        n_frames = 48
        for _ in range(n_frames):
            p2.camera.Azimuth(360.0 / n_frames)
            p2.render()
            p2.write_frame()
        p2.close()
        print(f"  saved: {gif_path}")


def fig_bone_flap_implant():
    """The isolated bone flap rendered as a solid object — the 'implant' shape."""
    print("\n[3] isolated bone flap ...")
    try:
        import pyvista as pv
    except ImportError:
        print("  pyvista not installed — skipping flap render.")
        return

    defect, sp = safe_load(DEFECT_MASK, "defect mask")
    if defect is None:
        return

    flap = _mesh_from_mask(defect, sp, step_size=1, smooth_iter=30)

    # dimensions of the flap from its bounding box
    coords = np.argwhere(defect > 0.5)
    dims_mm = (coords.max(0) - coords.min(0) + 1) * np.array(sp)
    vol_cm3 = coords.shape[0] * voxel_volume_cm3(sp)

    pv.set_plot_theme("document")
    p = pv.Plotter(off_screen=OFF_SCREEN, window_size=(1200, 1000))
    p.set_background(BG_COLOR)
    p.add_mesh(flap, color=DEFECT_COLOR, smooth_shading=True, specular=0.4)
    p.camera_position = "iso"
    label = (f"Bone flap / implant\n"
             f"~ {dims_mm[0]:.0f} x {dims_mm[1]:.0f} x {dims_mm[2]:.0f} mm\n"
             f"volume {vol_cm3:.1f} cm3")
    p.add_text(label, font_size=13, color="black")
    out = os.path.join(OUTPUT_DIR, "fig_bone_flap_implant.png")
    p.show(screenshot=out)
    print(f"  saved: {out}")


# ============================================================
# QUANTITATIVE DASHBOARD
# ============================================================
def fig_volume_dashboard():
    """Bar chart of bone volumes + big defect callouts."""
    print("\n[4] volume dashboard ...")
    pre,  sp  = safe_load(PREOP_BONE,  "pre-op bone")
    post, _   = safe_load(POSTOP_BONE, "post-op bone")
    rec,  _   = safe_load(RECON_BONE,  "reconstructed bone")
    defect, _ = safe_load(DEFECT_MASK, "defect mask")
    if any(x is None for x in (pre, post, rec, defect)):
        print("  missing masks — skipping dashboard.")
        return

    vv = voxel_volume_cm3(sp)
    v_pre  = (pre  > 0.5).sum() * vv
    v_post = (post > 0.5).sum() * vv
    v_rec  = (rec  > 0.5).sum() * vv
    coords = np.argwhere(defect > 0.5)
    v_def  = coords.shape[0] * vv
    dims_mm = (coords.max(0) - coords.min(0) + 1) * np.array(sp)

    fig = plt.figure(figsize=(13, 6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.4, 1], wspace=0.25)

    # left: bar chart
    ax = fig.add_subplot(gs[0])
    labels = ["Pre-op", "Post-op", "Reconstructed"]
    vals = [v_pre, v_post, v_rec]
    colors = [ACCENT, DEFECT_COLOR, "#264653"]
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + max(vals)*0.01,
                f"{v:.0f} cm3", ha="center", va="bottom",
                fontsize=12, fontweight="bold")
    ax.set_ylabel("Bone volume (cm$^3$)", fontsize=12)
    ax.set_title("Skull bone volume across stages", fontsize=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # right: callouts
    ax2 = fig.add_subplot(gs[1]); ax2.axis("off")
    pct_missing = (1 - v_post / v_pre) * 100
    ax2.text(0.0, 0.92, "DEFECT", fontsize=15, fontweight="bold", color=DEFECT_COLOR)
    ax2.text(0.0, 0.74, f"{v_def:.1f} cm$^3$", fontsize=34, fontweight="bold")
    ax2.text(0.0, 0.62, "removed bone volume", fontsize=11, color="gray")
    ax2.text(0.0, 0.44, f"{dims_mm[0]:.0f} x {dims_mm[1]:.0f} x {dims_mm[2]:.0f} mm",
             fontsize=20, fontweight="bold")
    ax2.text(0.0, 0.34, "defect extent (bounding box)", fontsize=11, color="gray")
    ax2.text(0.0, 0.16, f"{pct_missing:.1f}% ", fontsize=24, fontweight="bold", color=DEFECT_COLOR)
    ax2.text(0.0, 0.07, "of skull bone removed at surgery", fontsize=11, color="gray")

    out = os.path.join(OUTPUT_DIR, "fig_volume_dashboard.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


# ============================================================
# DEFECT SLICE MONTAGE
# ============================================================
def _take(arr, axis, i):
    return np.take(arr, i, axis=axis)


def fig_defect_montage(axis=2, n=9):
    """Grid of evenly spaced slices through the defect, defect overlaid in red."""
    print("\n[5] defect slice montage ...")
    bg, sp    = safe_load(POSTOP_BONE, "post-op bone (background)")
    defect, _ = safe_load(DEFECT_MASK, "defect mask")
    if bg is None or defect is None:
        return

    coords = np.argwhere(defect > 0.5)
    lo, hi = coords[:, axis].min(), coords[:, axis].max()
    idxs = np.linspace(lo, hi, n).astype(int)

    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    fig.suptitle("Bone flap through the slices", fontsize=15, fontweight="bold")
    axes = np.atleast_1d(axes).ravel()

    for k, sl in enumerate(idxs):
        bg_sl  = np.flipud(_take(bg, axis, sl))
        def_sl = np.flipud(_take(defect, axis, sl))
        axes[k].imshow(bg_sl, cmap="gray", vmin=0, vmax=1)
        overlay = np.zeros((*def_sl.shape, 4))
        overlay[def_sl > 0.5] = [0.84, 0.15, 0.24, 0.85]
        axes[k].imshow(overlay)
        axes[k].set_title(f"slice {sl}", fontsize=9)
        axes[k].axis("off")
    for k in range(len(idxs), len(axes)):
        axes[k].axis("off")

    out = os.path.join(OUTPUT_DIR, "fig_defect_montage.png")
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


# ============================================================
# REGISTRATION CHECKERBOARD (methods slide)
# ============================================================
def _window_ct(sl, lo=-200, hi=2000):
    return np.clip((sl - lo) / (hi - lo), 0, 1)


def _checkerboard(a, b, n_tiles=12):
    tile = max(1, max(a.shape) // n_tiles)
    ii = (np.arange(a.shape[0])[:, None] // tile)
    jj = (np.arange(a.shape[1])[None, :] // tile)
    mask = ((ii + jj) % 2) == 0
    return np.where(mask, a, b)


def fig_registration_check(axis=2):
    """Checkerboard of pre-op vs registered post-op to show alignment quality."""
    print("\n[6] registration checkerboard ...")
    pre, sp = safe_load(PREOP_CT, "pre-op CT")
    reg, _  = safe_load(POSTOP_REG, "registered post-op CT")
    if pre is None or reg is None:
        print("  CT volumes not found — skipping checkerboard.")
        return

    sl = pre.shape[axis] // 2
    a = _window_ct(np.flipud(_take(pre, axis, sl)))
    b = _window_ct(np.flipud(_take(reg, axis, sl)))
    cb = _checkerboard(a, b)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, t in zip(axes, [a, b, cb],
                         ["Pre-op (fixed)", "Post-op (registered)", "Checkerboard overlay"]):
        ax.imshow(im, cmap="gray")
        ax.set_title(t, fontsize=12, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Registration quality — continuous bone edges = good alignment",
                 fontsize=14, fontweight="bold")
    out = os.path.join(OUTPUT_DIR, "fig_registration_check.png")
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


# ============================================================
# MAIN
# ============================================================
def main(case="case01", make_gif=True):
    configure(case, make_gif)
    print("=" * 60)
    print(f"GENERATING CONFERENCE VISUALS — {case}")
    print("=" * 60)
    fig_3d_skull_defect()
    fig_bone_flap_implant()
    fig_volume_dashboard()
    fig_defect_montage()
    fig_registration_check()
    print("\n" + "=" * 60)
    print(f"DONE — figures written to: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="case01")
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    main(a.case, not a.no_gif)
