"""Unit tests on synthetic skulls (ground truth known). Run:  python -m unittest discover tests"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ants  # noqa: E402

from skullrecon import (bone_flap, defect, imaging, implant, metrics, mirror,  # noqa: E402
                        registration)
from skullrecon import morphology as morph  # noqa: E402
from skullrecon.config import load_config  # noqa: E402

SHAPE = (96, 104, 92)
CENTRE = np.array([48.0, 52.0, 44.0])
AXES = np.array([34.0, 41.0, 33.0])  # distinct axes so rotation is identifiable


def _rot(deg_xyz):
    rx, ry, rz = np.radians(deg_xyz)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def anatomy(q):
    """HU at anatomical points q [...,3] (mm). Left-right symmetric skull with a 'face' block."""
    d = np.linalg.norm((q - CENTRE) / AXES, axis=-1)  # 1.0 on outer table
    hu = np.full(q.shape[:-1], -1000.0)
    hu[d <= 1.12] = 30.0                     # scalp
    hu[d <= 1.0] = 1200.0                    # skull
    hu[d <= 0.82] = 40.0                     # brain
    face = (np.abs(q[..., 0] - CENTRE[0]) < 14) & (q[..., 1] < CENTRE[1] - 28) & \
           (q[..., 2] < CENTRE[2] - 8) & (q[..., 2] > CENTRE[2] - 30) & (d < 1.25)
    hu[face] = 900.0
    return hu


def flap_region(q):
    """Craniectomy region: right-superior cap (x > centre + 12, z > centre)."""
    return (q[..., 0] > CENTRE[0] + 12) & (q[..., 2] > CENTRE[2] - 4)


def make_ct(with_defect, rot=(0, 0, 0), shift=(0, 0, 0)):
    """Image whose voxel p shows anatomy at R (p - c) + c - t (i.e. the head moved by R, t)."""
    idx = np.stack(np.meshgrid(*[np.arange(s, dtype=float) for s in SHAPE], indexing="ij"), -1)
    R = _rot(rot)
    q = (idx - CENTRE) @ R + CENTRE - np.asarray(shift, float)
    hu = anatomy(q)
    if with_defect:
        d = np.linalg.norm((q - CENTRE) / AXES, axis=-1)
        hole = flap_region(q) & (d > 0.82) & (d <= 1.0)
        hu[hole] = 30.0  # soft tissue fills the craniectomy
    return ants.from_numpy(hu.astype(np.float32), origin=[0.0, 0.0, 0.0], spacing=[1.0, 1.0, 1.0])


def truth_defect():
    ct_pre = make_ct(False).numpy()
    ct_post = make_ct(True).numpy()
    return (ct_pre >= 300) & (ct_post < 300)


def cfg_small():
    cfg = load_config()
    cfg["registration"]["cap_height_mm"] = 60
    cfg["defect"]["min_component_cm3"] = 0.5
    return cfg


def masks(img, cfg):
    ct = img.numpy()
    head = imaging.head_mask(ct, cfg["hu"]["head_min"], tuple(img.spacing))
    return ct, head, imaging.bone_mask(ct, head, cfg["hu"]["bone_min"], cfg["hu"]["bone_max"])


class TestSeriesMatching(unittest.TestCase):
    def test_exact_match_rejects_contrast_series(self):
        self.assertTrue(imaging.description_matches("2 Schaedel  1mm KF", "2 schaedel 1mm kf"))
        self.assertFalse(imaging.description_matches("2 Schaedel 1mm KF KM", "2 Schaedel 1mm KF"))


class TestGantryTilt(unittest.TestCase):
    def test_shear_maps_true_voxels_onto_orthogonal_grid(self):
        tilt = np.radians(10)
        r = np.array([1.0, 0, 0])
        c = np.array([0, np.cos(tilt), np.sin(tilt)])        # tilted rows, as in the real data
        table_step = np.array([0, 0, 0.8])                     # slices stacked along the table axis
        ipp = np.array([[-90, -100, -600]]) + np.arange(20)[:, None] * table_step
        origin, D, s_n, A, deg = imaging.tilt_geometry(ipp, np.r_[r, c], (0.4, 0.4))
        self.assertAlmostEqual(deg, 10.0, places=3)
        for i, j, k in [(0, 0, 0), (100, 50, 7), (511, 511, 19)]:
            P = ipp[k] + i * 0.4 * r + j * 0.4 * c                       # true position
            Q = origin + D @ (np.array([i * 0.4, j * 0.4, k * s_n]))     # orthogonal-grid position
            np.testing.assert_allclose(A @ (P - origin) + origin, Q, atol=1e-9)

    def test_resample_removes_shear(self):
        """A vertical rod imaged with tilt must come out vertical after resampling."""
        import SimpleITK as sitk
        tilt = np.radians(10)
        r, c = np.array([1.0, 0, 0]), np.array([0, np.cos(tilt), np.sin(tilt)])
        ipp = np.array([[0.0, 0, 0]]) + np.arange(40)[:, None] * np.array([0, 0, 1.0])
        origin, D, s_n, A, _ = imaging.tilt_geometry(ipp, np.r_[r, c], (1.0, 1.0))
        arr = np.full((40, 60, 30), -1000, np.int16)           # [k, j, i]
        for k in range(40):                                    # rod at true (x=15, y=20) for all z
            # in slice k, the point y=20 lies at row j with ipp_y + j*c_y = 20
            j = int(round((20 - ipp[k, 1]) / c[1]))
            arr[k, j - 1:j + 2, 14:17] = 1000
        img = sitk.GetImageFromArray(arr)
        img.SetOrigin(tuple(origin)); img.SetSpacing((1.0, 1.0, s_n)); img.SetDirection(tuple(D.ravel()))
        out = imaging.resample_identity_iso(img, 1.0, A).numpy()
        ys = [np.argwhere(out[:, :, z] > 0)[:, 1].mean() for z in range(8, 28) if (out[:, :, z] > 0).any()]
        self.assertLess(np.ptp(ys), 1.5)   # without the fix the rod drifts ~0.18 mm per mm of z


class TestMorphology(unittest.TestCase):
    def test_dilate_radius(self):
        m = np.zeros((21, 21, 21), bool)
        m[10, 10, 10] = True
        d = morph.dilate(m, 3.0, (1, 1, 1))
        self.assertTrue(d[13, 10, 10])
        self.assertFalse(d[14, 10, 10])
        e = morph.erode(d, 2.0, (1, 1, 1))
        self.assertTrue(e[10, 10, 10])
        self.assertFalse(e[13, 10, 10])

    def test_components_sorted(self):
        m = np.zeros((30, 30, 30), bool)
        m[2:5, 2:5, 2:5] = True
        m[10:20, 10:20, 10:20] = True
        _, comps = morph.components(m, (1, 1, 1))
        self.assertEqual([c["voxels"] for c in comps], [1000, 27])


class TestMetrics(unittest.TestCase):
    def test_dice_and_surface_distance(self):
        g = np.indices((60, 60, 60)) - 30
        r = np.sqrt((g ** 2).sum(0))
        a, b = r <= 10, r <= 12
        self.assertAlmostEqual(metrics.dice(a, a), 1.0)
        sd = metrics.surface_distances(a, b, (1, 1, 1))
        self.assertAlmostEqual(sd["assd_mm"], 2.0, delta=0.5)
        self.assertLess(sd["hd95_mm"], 3.0)


class TestTransforms(unittest.TestCase):
    def test_transform_points_matches_ants(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = registration.write_affine(os.path.join(tmp, "t.mat"), matrix=_rot((5, -8, 12)),
                                          center=(10, 20, 30), translation=(1, -2, 3))
            pt = np.array([12.0, -4.0, 55.0])
            expected = ants.read_transform(p).apply_to_point(tuple(pt))
            np.testing.assert_allclose(registration.transform_points(pt[None], p)[0], expected, atol=1e-4)


class TestPipelineStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = cfg_small()
        registration.configure_ants(cls.cfg)
        cls.truth = truth_defect()
        cls.pre = make_ct(False)
        cls.pre_ct, cls.pre_head, cls.pre_bone = masks(cls.pre, cls.cfg)

    def test_defect_without_motion(self):
        post = make_ct(True)
        _, _, post_bone = masks(post, self.cfg)
        raw = defect.missing_bone(self.pre_bone, post_bone, np.ones(SHAPE, bool), (1, 1, 1), self.cfg["defect"])
        d, rep = defect.select_components(raw, self.pre, self.cfg["defect"])
        self.assertGreater(metrics.dice(d, self.truth), 0.9)
        self.assertEqual(sum(c["kept"] for c in rep["components"]), 1)

    def test_rigid_registration_recovers_motion_and_defect(self):
        post = make_ct(True, rot=(4, -3, 6), shift=(3, -4, 2))
        _, post_head, post_bone = masks(post, self.cfg)
        sp = (1, 1, 1)
        with tempfile.TemporaryDirectory() as tmp:
            def excl(tx):
                rb = registration.warp(post, self.pre, tx).numpy() >= 300
                rough = defect.missing_bone(self.pre_bone, rb, registration.warped_fov(post, self.pre, tx), sp,
                                            self.cfg["defect"])
                return morph.dilate(rough, 3, sp)
            tx = registration.two_pass_rigid(self.pre, post, self.pre_head, post_head, tmp, "t", self.cfg, excl)
            reg = registration.warp(post, self.pre, tx).numpy()
            valid = registration.warped_fov(post, self.pre, tx)
        reg_bone = (reg >= 300) & (reg <= 3000)
        intact = valid & ~morph.dilate(self.truth, 3, sp)
        self.assertGreater(metrics.dice(self.pre_bone & intact, reg_bone & intact), 0.9)
        raw = defect.missing_bone(self.pre_bone, reg_bone, valid, sp, self.cfg["defect"])
        d, _ = defect.select_components(raw, self.pre, self.cfg["defect"])
        self.assertGreater(metrics.dice(d, self.truth), 0.8)

    def test_mirror_reconstruction(self):
        post = make_ct(True, rot=(0, 0, 3), shift=(2, 0, 0))  # head not centred: plane must be found
        post_ct, post_head, post_bone = masks(post, self.cfg)
        with tempfile.TemporaryDirectory() as tmp:
            raw, _ = mirror.mirror_missing_bone(post, post_bone, post_head, np.ones(SHAPE, bool),
                                                tmp, "m", self.cfg)
        d, _ = defect.select_components(raw, post, self.cfg["defect"])
        # truth in this post-op frame
        pre_moved = make_ct(False, rot=(0, 0, 3), shift=(2, 0, 0)).numpy() >= 300
        truth = pre_moved & ~post_bone
        truth = morph.opening(truth, 1.0, (1, 1, 1))
        self.assertGreater(metrics.dice(d, truth), 0.75)

    def test_implant_design_and_mesh(self):
        post = make_ct(True)
        _, _, post_bone = masks(post, self.cfg)
        icfg = dict(self.cfg["implant"], min_thickness_mm=2.0, edge_gap_mm=1.0)
        m, rep = implant.design(self.truth, post_bone, (1, 1, 1), icfg)
        self.assertTrue(m.any())
        self.assertFalse((m & morph.dilate(post_bone, 0.99, (1, 1, 1))).any(), "edge gap violated")
        mesh = implant.mask_to_mesh(m, post, sigma_mm=0.5, taubin_iter=20)
        mr = implant.mesh_report(mesh)
        self.assertTrue(mr["watertight"])
        self.assertAlmostEqual(mr["volume_cm3"], rep["volume_cm3"], delta=0.2 * rep["volume_cm3"])
        # mesh must sit where the mask is, in physical coordinates
        c_mask = imaging.mask_centroid_mm(m, post)
        np.testing.assert_allclose(np.asarray(mesh.points).mean(0), c_mask, atol=1.5)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "i.stl")
            implant.save_stl(mesh, p)
            self.assertGreater(os.path.getsize(p), 1000)

    def test_bone_flap_fit(self):
        # the "explanted flap" is the true defect, rotated and shifted into its own scan
        idx = np.argwhere(self.truth)
        flap_ct = make_ct(False, rot=(30, 10, -20), shift=(-5, 8, 3)).numpy()
        q_flap = make_ct(True, rot=(30, 10, -20), shift=(-5, 8, 3)).numpy()
        flap = (flap_ct >= 300) & (q_flap < 300)
        self.assertGreater(len(idx), 0)
        with tempfile.TemporaryDirectory() as tmp:
            res = bone_flap.fit_check(flap, self.pre, self.truth, self.pre, tmp, "f", self.cfg)
        self.assertGreater(res["dice"], 0.75)
        self.assertTrue(res["match"])


if __name__ == "__main__":
    unittest.main()
