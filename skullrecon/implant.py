"""Implant design rules and surface-mesh export."""

import logging

import numpy as np
from scipy import ndimage as ndi

from . import imaging
from . import morphology as morph

log = logging.getLogger(__name__)


# -------------------------------------------------------------- thickness
def ridge_thickness_mm(mask, spacing):
    """Thickness sampled on the medial ridge of the mask: 2 * EDT - voxel size.

    Returns (thickness values, ridge-voxel index array in full-volume coordinates).
    """
    sl = morph.bbox_slices(mask, 2)
    if sl is None:
        return np.array([]), np.zeros((0, 3), int)
    sub = mask[sl]
    edt = ndi.distance_transform_edt(sub, sampling=spacing)
    ridge = sub & (edt >= ndi.maximum_filter(edt, size=3)) & (edt > 0)
    idx = np.argwhere(ridge)
    t = 2.0 * edt[ridge] - min(spacing)
    offset = np.array([s.start for s in sl])
    return t, idx + offset


def thickness_stats(mask, spacing, min_mm, edge=None):
    """Ridge-thickness percentiles. Ridge points inside `edge` (the taper where the implant
    meets the skull) are excluded: there the thickness goes to zero by construction."""
    t, idx = ridge_thickness_mm(mask, spacing)
    if edge is not None and len(idx):
        t = t[~edge[tuple(idx.T)]]
    if t.size == 0:
        return {}
    return {
        "p5_mm": round(float(np.percentile(t, 5)), 2),
        "median_mm": round(float(np.median(t)), 2),
        "p95_mm": round(float(np.percentile(t, 95)), 2),
        "fraction_below_min": round(float((t < min_mm).mean()), 3),
    }


def design(raw, skull, spacing, icfg):
    """Apply design rules to a raw missing-bone mask.

    * edge gap: keep `edge_gap_mm` clearance from the remaining skull
    * one piece: largest component, internal holes filled
    * minimum thickness: thin ridges are grown to `min_thickness_mm` where clearance allows
    """
    gap = float(icfg["edge_gap_mm"])
    tmin = float(icfg["min_thickness_mm"])
    forbidden = morph.dilate(skull, gap, spacing) if gap > 0 else skull

    m = raw & ~forbidden
    if not m.any():
        return m, {"empty": True}
    m = morph.fill_holes(morph.largest_component(m))
    edge = morph.dilate(forbidden, float(icfg.get("edge_band_mm", 3.0)), spacing)
    before = thickness_stats(m, spacing, tmin, edge)

    t, idx = ridge_thickness_mm(m, spacing)
    interior = ~edge[tuple(idx.T)] if len(idx) else np.zeros(0, bool)
    thin = idx[(t < tmin) & interior]
    if len(thin):
        seeds = np.zeros(m.shape, bool)
        seeds[tuple(thin.T)] = True
        grown = morph.dilate(seeds, tmin / 2.0, spacing) & ~forbidden
        m = morph.fill_holes(morph.largest_component(m | grown))
    after = thickness_stats(m, spacing, tmin, edge)

    vox = float(np.prod(spacing)) / 1000.0
    return m, {
        "volume_cm3": round(float(m.sum() * vox), 2),
        "edge_gap_mm": gap,
        "min_thickness_mm": tmin,
        "thickness_note": f"measured > {icfg.get('edge_band_mm', 3.0)} mm from the skull edge",
        "thickness_before_rules": before,
        "thickness": after,
        "thickened_ridge_voxels": int(len(thin)),
    }


# ------------------------------------------------------------------ mesh
def mask_to_mesh(mask, ref, sigma_mm=0.5, taubin_iter=30, downsample=1):
    """Smooth, watertight triangle mesh of a binary mask, vertices in scanner LPS mm."""
    import pyvista as pv
    from skimage import measure

    spacing = np.asarray(ref.spacing, float)
    sl = morph.bbox_slices(mask, 3 * downsample + 3)
    sub = mask[sl].astype(np.float32)
    if downsample > 1:
        d = downsample
        crop = [s - s % d for s in sub.shape]
        sub = sub[:crop[0], :crop[1], :crop[2]]
        sub = sub.reshape(crop[0] // d, d, crop[1] // d, d, crop[2] // d, d).mean((1, 3, 5))
        spacing = spacing * d
    if sigma_mm > 0:
        sub = ndi.gaussian_filter(sub, sigma=sigma_mm / spacing)
    sub = np.pad(sub, 1)  # closed surface even where the mask touches the crop edge
    verts, faces, _, _ = measure.marching_cubes(sub, level=0.5, spacing=tuple(spacing))
    # padded index p <-> crop index p-1; a downsampled voxel's centre sits (d-1)/2 voxels in
    offset = (np.array([s.start for s in sl], float) + (downsample - 1) / 2.0) \
        * np.asarray(ref.spacing) - spacing
    verts = verts + offset + np.asarray(ref.origin)

    mesh = pv.PolyData(verts, np.column_stack([np.full(len(faces), 3), faces]).ravel())
    # degenerate triangles are dropped, not turned into line cells
    mesh = mesh.clean(polys_to_lines=False, lines_to_points=False).triangulate()
    if taubin_iter:
        mesh = mesh.smooth_taubin(n_iter=taubin_iter, pass_band=0.1)
    return _normals(mesh)


def _normals(mesh):
    return mesh.compute_normals(cell_normals=False, point_normals=True, auto_orient_normals=True,
                                consistent_normals=True, split_vertices=False)


def mesh_report(mesh):
    pts = np.asarray(mesh.points)
    centred = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(centred[:: max(1, len(pts) // 20000)], full_matrices=False)
    proj = centred @ vt.T
    extents = np.sort(proj.max(0) - proj.min(0))[::-1]
    open_edges = int(mesh.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                                manifold_edges=False,
                                                non_manifold_edges=False).n_cells)
    nonmanifold = int(mesh.extract_feature_edges(boundary_edges=False, feature_edges=False,
                                                 manifold_edges=False,
                                                 non_manifold_edges=True).n_cells)
    return {
        "triangles": int(mesh.n_cells),
        "volume_cm3": round(abs(float(mesh.volume)) / 1000.0, 2),
        "surface_area_cm2": round(float(mesh.area) / 100.0, 2),
        "extents_mm": np.round(extents, 1).tolist(),  # length, width, depth (principal axes)
        "open_edges": open_edges,
        "non_manifold_edges": nonmanifold,
        "watertight": open_edges == 0 and nonmanifold == 0,
    }


def transformed_mesh(mesh, transform_path):
    """Copy of `mesh` with vertices mapped through an affine (pre-op -> post-op coordinates)."""
    from .registration import transform_points
    out = mesh.copy()
    out.points = transform_points(np.asarray(mesh.points), transform_path)
    return _normals(out)


def save_stl(mesh, path):
    mesh.save(path, binary=True)
    log.info("  wrote %s", path)
