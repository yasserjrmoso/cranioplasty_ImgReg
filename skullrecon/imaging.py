"""DICOM loading, resampling, conversion and head/bone segmentation."""

import logging

import ants
import numpy as np
import pydicom
import SimpleITK as sitk

from . import morphology as morph

log = logging.getLogger(__name__)

AIR_HU = -1024.0


# ------------------------------------------------------------------ DICOM
def normalize_description(s):
    """Case- and whitespace-insensitive form of a SeriesDescription."""
    return " ".join(str(s).split()).lower()


def description_matches(found, wanted):
    """Exact (normalized) match. '2 Schaedel 1mm KF' must NOT match '2 Schaedel 1mm KF KM'."""
    return normalize_description(found) == normalize_description(wanted)


def find_series(folder, description):
    """Return (file list, first-slice dataset) of the series whose description matches exactly.

    If GDCM splits one description into several series IDs, the one with most slices wins.
    """
    reader = sitk.ImageSeriesReader()
    found, matches = [], []
    for sid in reader.GetGDCMSeriesIDs(folder):
        files = reader.GetGDCMSeriesFileNames(folder, sid)
        ds = pydicom.dcmread(files[0], stop_before_pixels=True)
        desc = getattr(ds, "SeriesDescription", "")
        found.append(f"{desc!r} ({len(files)} files)")
        if description_matches(desc, description):
            matches.append((len(files), files, ds))
    if not matches:
        raise ValueError(
            f"No series {description!r} in {folder}. Available: " + "; ".join(sorted(found))
        )
    if len(matches) > 1:
        log.warning("%d series match %r in %s; using the largest", len(matches), description, folder)
    matches.sort(key=lambda m: m[0], reverse=True)
    return matches[0][1], matches[0][2]


def tilt_geometry(ipp, iop, spacing_xy):
    """Geometry of a (possibly gantry-tilted) slice stack.

    ipp: [K,3] ImagePositionPatient per slice (sorted), iop: 6 direction cosines,
    spacing_xy: (column spacing, row spacing).

    With gantry tilt the slices are stacked along the table axis, not along the slice
    normal, so the true voxel grid is sheared. ITK assumes an orthogonal grid and ignores
    this, which distorts the skull (several mm at the vertex for 6-10 deg tilt).

    Returns (origin, direction 3x3 with columns r,c,n, normal spacing s_n, A, tilt_deg) where
    the orthogonal image built from (origin, direction, spacing) is mapped to true physical
    space by: Q = A (P - origin) + origin  (P = true point, Q = point in orthogonal image).
    """
    ipp = np.asarray(ipp, float)
    r, c = np.asarray(iop[:3], float), np.asarray(iop[3:], float)
    n = np.cross(r, c)
    if len(ipp) > 1:
        step = (ipp[-1] - ipp[0]) / (len(ipp) - 1)
    else:
        step = n.copy()
    s_n = float(step @ n)
    if s_n <= 0:
        raise ValueError("slices must be ordered along the slice normal (reverse them first)")
    shear = step - s_n * n
    A = np.eye(3) - np.outer(shear, n) / s_n
    tilt = float(np.degrees(np.arctan2(np.linalg.norm(shear), s_n)))
    return ipp[0], np.column_stack([r, c, n]), s_n, A, tilt


def load_dicom_series(folder, description):
    """Load a CT series in HU with correct geometry, plus non-identifying metadata.

    Returns (sitk image on an orthogonal grid, shear matrix A or None, meta).
    Pass both to resample_identity_iso(), which removes the gantry-tilt shear.
    """
    files, ds = find_series(folder, description)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    img = reader.Execute()

    dss = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    ipp = np.array([d.ImagePositionPatient for d in dss], float)
    iop = np.array(dss[0].ImageOrientationPatient, float)
    arr = sitk.GetArrayFromImage(img)  # [k, j, i], k in `files` order
    if len(ipp) > 1 and (ipp[-1] - ipp[0]) @ np.cross(iop[:3], iop[3:]) < 0:
        ipp, arr = ipp[::-1], arr[::-1]
    origin, direction, s_n, A, tilt = tilt_geometry(ipp, iop, img.GetSpacing()[:2])
    gaps = np.linalg.norm(np.diff(ipp, axis=0), axis=1) if len(ipp) > 1 else np.array([1.0])
    if gaps.size and (gaps.max() - gaps.min()) > 0.01 * gaps.mean():
        log.warning("%s: non-uniform slice spacing (%.3f-%.3f mm)", folder, gaps.min(), gaps.max())

    fixed = sitk.GetImageFromArray(np.ascontiguousarray(arr))
    fixed.SetOrigin(tuple(origin))
    fixed.SetSpacing((img.GetSpacing()[0], img.GetSpacing()[1], s_n))
    fixed.SetDirection(tuple(direction.ravel()))
    shear = A if tilt > 0.01 else None

    meta = {
        "series_description": str(getattr(ds, "SeriesDescription", "")),
        "study_date": str(getattr(ds, "StudyDate", "")),
        "slice_thickness_mm": float(getattr(ds, "SliceThickness", 0) or 0),
        "kernel": str(getattr(ds, "ConvolutionKernel", "")),
        "n_slices": len(files),
        "size": list(img.GetSize()),
        "spacing_mm": [round(v, 4) for v in fixed.GetSpacing()],
        "gantry_tilt_deg": round(tilt, 2),
    }
    log.info("Loaded %s: %s, %d slices, gantry tilt %.1f deg", folder, meta["series_description"],
             len(files), tilt)
    return fixed, shear, meta


# ------------------------------------------------------------- resampling
def resample_identity_iso(img, voxel_mm, shear=None, default=AIR_HU, interpolator=sitk.sitkLinear):
    """Resample to an axis-aligned (identity direction) isotropic grid covering the whole image.

    Keeps scanner (LPS) coordinates (nothing is re-centred) and, if `shear` is given
    (from load_dicom_series), corrects gantry tilt.
    """
    size = np.array(img.GetSize())
    spacing = np.array(img.GetSpacing())
    origin = np.array(img.GetOrigin())
    direction = np.array(img.GetDirection()).reshape(3, 3)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * (size - 1)
    phys = origin + (corners * spacing) @ direction.T          # orthogonal-image points Q
    if shear is not None:
        phys = origin + (phys - origin) @ np.linalg.inv(shear).T  # true points P
    lo, hi = phys.min(0), phys.max(0)
    new_size = (np.floor((hi - lo) / voxel_mm).astype(int) + 1).tolist()

    rs = sitk.ResampleImageFilter()
    rs.SetOutputDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    rs.SetOutputOrigin(lo.tolist())
    rs.SetOutputSpacing([float(voxel_mm)] * 3)
    rs.SetSize(new_size)
    rs.SetInterpolator(interpolator)
    rs.SetDefaultPixelValue(default)
    rs.SetOutputPixelType(sitk.sitkFloat32)
    if shear is not None:
        tx = sitk.AffineTransform(3)
        tx.SetMatrix(tuple(np.asarray(shear, float).ravel()))
        tx.SetCenter(tuple(origin))
        rs.SetTransform(tx)  # maps output (true) points P to input (orthogonal image) points Q
    return sitk_to_ants(rs.Execute(img))


def acquired_fov(img, voxel_mm, shear=None):
    """Region actually imaged by the scanner, on the same grid as resample_identity_iso().

    With gantry tilt the imaged slab is slanted inside its axis-aligned bounding box; the
    corners of the box hold no data and must not be read as 'no bone'.
    """
    ones = sitk.Image(img.GetSize(), sitk.sitkFloat32) + 1.0
    ones.CopyInformation(img)
    fov = resample_identity_iso(ones, voxel_mm, shear, default=0.0, interpolator=sitk.sitkNearestNeighbor)
    return fov.numpy() > 0.5


# ------------------------------------------------------------ conversion
def sitk_to_ants(img):
    arr = sitk.GetArrayFromImage(img).transpose(2, 1, 0).astype(np.float32)
    return ants.from_numpy(
        np.ascontiguousarray(arr),
        origin=list(img.GetOrigin()),
        spacing=list(img.GetSpacing()),
        direction=np.array(img.GetDirection()).reshape(3, 3),
    )


def to_ants(arr, ref):
    """Wrap an [x, y, z] array in the geometry of reference image `ref`."""
    if arr.dtype == bool:
        arr = arr.astype(np.float32)
    return ants.from_numpy(
        np.ascontiguousarray(arr.astype(np.float32)),
        origin=list(ref.origin), spacing=list(ref.spacing), direction=ref.direction,
    )


def save_nifti(arr, ref, path, dtype=np.uint8):
    """Save an [x, y, z] array with the geometry of `ref` (ANTs image). Masks -> uint8, CT -> int16."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr.astype(dtype).transpose(2, 1, 0)))
    img.SetOrigin(tuple(float(v) for v in ref.origin))
    img.SetSpacing(tuple(float(v) for v in ref.spacing))
    img.SetDirection(tuple(float(v) for v in np.asarray(ref.direction).ravel()))
    sitk.WriteImage(img, path, useCompression=True)


def index_to_phys(idx, ref):
    """Voxel indices [N,3] (x,y,z order) -> LPS mm. Assumes identity direction."""
    return np.asarray(ref.origin) + np.asarray(idx, float) * np.asarray(ref.spacing)


def mask_centroid_mm(mask, ref):
    idx = np.argwhere(mask)
    return index_to_phys(idx.mean(0), ref) if len(idx) else None


def mask_bbox_mm(mask, ref):
    sl = morph.bbox_slices(mask)
    if sl is None:
        return None
    lo = index_to_phys([s.start for s in sl], ref)
    hi = index_to_phys([s.stop - 1 for s in sl], ref)
    return {"min": lo.round(1).tolist(), "max": hi.round(1).tolist(), "size": (hi - lo).round(1).tolist()}


# ---------------------------------------------------------- segmentation
def head_mask(ct, hu_min, spacing):
    """Largest connected body region above `hu_min` HU, holes filled.

    Removes the scanner table / headrest, which are not connected to the head through
    tissue denser than `hu_min`.
    """
    body = morph.largest_component(ct > hu_min)
    # close small gaps (thin scalp, ear canals) before filling so internal air counts as head
    return morph.fill_holes(morph.closing(body, 2.0, spacing))


def bone_mask(ct, head, hu_min, hu_max):
    return (ct >= hu_min) & (ct <= hu_max) & head


def cap_mask(head, ref, height_mm):
    """Top `height_mm` of the head (superior is +z in LPS)."""
    zs = np.flatnonzero(head.any(axis=(0, 1)))
    if zs.size == 0:
        return head
    top = zs[-1]
    n = int(round(height_mm / ref.spacing[2]))
    out = np.zeros_like(head)
    out[:, :, max(top - n, 0):top + 1] = head[:, :, max(top - n, 0):top + 1]
    return out


def registration_image(ct, head, clip):
    """CT clipped to soft tissue..bone, zero outside the head, as a non-negative image."""
    lo, hi = clip
    return np.where(head, np.clip(ct, lo, hi) - lo, 0).astype(np.float32)
