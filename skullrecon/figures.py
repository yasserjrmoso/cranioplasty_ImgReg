"""QC figures (matplotlib only). Arrays are [x, y, z] on an isotropic identity grid."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

VIEWS = ("Axial", "Coronal", "Sagittal")


def view_slice(arr, view, idx):
    """2-D slice oriented for display with imshow(origin=...) returned alongside."""
    i, j, k = idx
    if view == "Axial":
        return arr[:, :, k].T, "upper"      # anterior up, patient left on the right (radiological)
    if view == "Coronal":
        return arr[:, j, :].T, "lower"      # superior up
    return arr[i, :, :].T, "lower"          # sagittal: superior up, anterior left


def _ct(ax, sl, origin):
    ax.imshow(sl, cmap="gray", vmin=-200, vmax=1800, origin=origin, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])


def _overlay(ax, mask_sl, origin, rgba):
    ov = np.zeros(mask_sl.shape + (4,))
    ov[mask_sl] = rgba
    ax.imshow(ov, origin=origin, interpolation="nearest")


def _contour(ax, mask_sl, origin, color):
    if mask_sl.any() and not mask_sl.all():
        ax.contour(mask_sl.astype(float), levels=[0.5], colors=[color], linewidths=1.2,
                   origin=origin)


def checkerboard(a, b, tiles=10):
    yy, xx = np.indices(a.shape)
    ty, tx = max(a.shape[0] // tiles, 1), max(a.shape[1] // tiles, 1)
    return np.where(((yy // ty) + (xx // tx)) % 2 == 0, a, b)


def qc_overview(path, pre, post_reg, defect, implant, mirror_implant=None, title=""):
    """Rows: axial/coronal/sagittal through the defect. Columns: pre-op, post-op+defect,
    checkerboard (alignment), implant(s)."""
    ref = implant if implant is not None and implant.any() else defect
    centre = tuple(int(v) for v in np.median(np.argwhere(ref), axis=0)) if ref.any() else \
        tuple(s // 2 for s in pre.shape)
    cols = ["Pre-op", "Post-op (registered) + defect", "Checkerboard pre/post",
            "Implant: green = pre-op based" + (", magenta = mirror" if mirror_implant is not None else "")]
    fig, axes = plt.subplots(3, 4, figsize=(22, 16))
    for r, view in enumerate(VIEWS):
        a, o = view_slice(pre, view, centre)
        b, _ = view_slice(post_reg, view, centre)
        d, _ = view_slice(defect, view, centre)
        _ct(axes[r, 0], a, o)
        _ct(axes[r, 1], b, o)
        _overlay(axes[r, 1], d, o, (1, 0, 0, 0.5))
        _ct(axes[r, 2], checkerboard(a, b), o)
        _ct(axes[r, 3], b, o)
        if implant is not None:
            _contour(axes[r, 3], view_slice(implant, view, centre)[0], o, "lime")
        if mirror_implant is not None:
            _contour(axes[r, 3], view_slice(mirror_implant, view, centre)[0], o, "magenta")
        axes[r, 0].set_ylabel(view, fontsize=14)
        for c in range(4):
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=12)
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def hu_histograms(path, flaps):
    """flaps: dict name -> (values array, stats dict)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (vals, st) in flaps.items():
        ax.hist(vals, bins=200, range=(-200, 2500), histtype="step", density=True,
                label=f"{name}  (mean {st['whole_flap']['mean_hu']:.0f} HU)")
    ax.set_xlabel("HU"), ax.set_ylabel("density")
    ax.set_title("Bone-flap density (whole flap incl. diploe)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
