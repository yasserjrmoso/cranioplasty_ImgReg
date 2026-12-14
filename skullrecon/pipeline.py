"""End-to-end pipeline for one case, and for the bone-flap scans."""

import csv
import json
import logging
import os
import time

import numpy as np

from . import bone_flap, defect, figures, imaging, implant, metrics, mirror, registration
from . import morphology as morph
from .config import abspath, case_dirs

log = logging.getLogger(__name__)


def _vol(mask, spacing):
    return round(float(mask.sum() * np.prod(spacing) / 1000.0), 2)


def _load(cfg, entry):
    sitk_img, shear, meta = imaging.load_dicom_series(abspath(cfg, entry["dir"]), entry["series"])
    img = imaging.resample_identity_iso(sitk_img, cfg["voxel_size_mm"], shear)
    ct = img.numpy()
    fov = imaging.acquired_fov(sitk_img, cfg["voxel_size_mm"], shear)
    head = imaging.head_mask(ct, cfg["hu"]["head_min"], tuple(img.spacing))
    bone = imaging.bone_mask(ct, head, cfg["hu"]["bone_min"], cfg["hu"]["bone_max"])
    return img, ct, head, bone, fov, meta


def _export_implant(mask, ref, name, dirs, icfg, postop_tx=None):
    mesh = implant.mask_to_mesh(mask, ref, icfg["mesh_smoothing_sigma_mm"], icfg["taubin_iterations"])
    rep = implant.mesh_report(mesh)
    p = os.path.join(dirs["implant"], f"{name}_preop_space.stl")
    implant.save_stl(mesh, p)
    rep["stl_preop_space"] = os.path.relpath(p, dirs["results"])
    if postop_tx:
        p2 = os.path.join(dirs["implant"], f"{name}_postop_space.stl")
        implant.save_stl(implant.transformed_mesh(mesh, postop_tx), p2)
        rep["stl_postop_space"] = os.path.relpath(p2, dirs["results"])
    return rep


def run_case(case, cfg, make_figures=True):
    t0 = time.time()
    ccfg = cfg["cases"][case]
    dirs = case_dirs(cfg, case)
    hu, dcfg, icfg = cfg["hu"], cfg["defect"], cfg["implant"]
    registration.configure_ants(cfg)
    flags = []
    out = {"case": case, "config": {k: cfg[k] for k in
                                    ("seed", "voxel_size_mm", "hu", "registration", "defect", "implant")}}

    has_preop = bool(ccfg.get("preop"))
    log.info("[%s] loading DICOM", case)
    post, post_ct, post_head, post_bone, post_fov, post_meta = _load(cfg, ccfg["postop"])
    out["inputs"] = {"postop": post_meta}

    if has_preop:
        pre, pre_ct, pre_head, pre_bone, pre_fov, pre_meta = _load(cfg, ccfg["preop"])
        out["inputs"]["preop"] = pre_meta
        sp = tuple(pre.spacing)

        # ------------------------------------------------ 1. rigid registration
        log.info("[%s] registering post-op -> pre-op (rigid, 2 passes)", case)

        def exclusion(tx):
            reg_ct = registration.warp(post, pre, tx).numpy()
            reg_bone = (reg_ct >= hu["bone_min"]) & (reg_ct <= hu["bone_max"])
            fov = pre_fov & registration.warped_fov(post, pre, tx, post_fov)
            rough = defect.missing_bone(pre_bone, reg_bone, fov, sp, dcfg)
            rough, _ = defect.select_components(rough, pre, dict(dcfg, keep="all"))
            return morph.dilate(rough, cfg["registration"]["defect_exclusion_margin_mm"], sp)

        tx = registration.two_pass_rigid(pre, post, pre_head, post_head, dirs["transforms"],
                                         "postop_to_preop_rigid", cfg, exclusion)
        reg_ct = registration.warp(post, pre, tx).numpy()
        valid = pre_fov & registration.warped_fov(post, pre, tx, post_fov)
        reg_head = imaging.head_mask(np.where(valid, reg_ct, imaging.AIR_HU), hu["head_min"], sp)
        reg_bone = imaging.bone_mask(reg_ct, reg_head, hu["bone_min"], hu["bone_max"])
        out["registration"] = {"method": "rigid (ANTs, Mattes MI, 2-pass with defect masked)",
                               "transform_file": os.path.relpath(tx, cfg["_root"]),
                               **registration.describe_affine(tx)}

        # ------------------------------------------------ 2. defect
        log.info("[%s] extracting defect", case)
        raw = defect.missing_bone(pre_bone, reg_bone, valid, sp, dcfg)
        dmask, drep = defect.select_components(raw, pre, dcfg)
        out["defect"] = {"volume_cm3": _vol(dmask, sp), **drep}
        if not dmask.any():
            flags.append("no defect found above min_component_cm3")

        # ------------------------------------------------ 3. validation (intact bone)
        log.info("[%s] validating registration on intact bone", case)
        region = valid & ~morph.dilate(dmask, cfg["validation"]["exclusion_margin_mm"], sp)
        intact = {"dice": round(metrics.dice(pre_bone & region, reg_bone & region), 4)}
        intact.update(metrics.surface_distances(pre_bone & region, reg_bone & region, sp, region))
        out["registration"]["intact_bone"] = intact
        if ccfg.get("landmarks"):
            out["registration"]["landmarks"] = metrics.landmark_tre(abspath(cfg, ccfg["landmarks"]), tx)
        if intact["dice"] < cfg["registration"]["min_intact_dice"]:
            flags.append(f"intact-bone Dice {intact['dice']} below {cfg['registration']['min_intact_dice']}")
        if intact["hd95_mm"] > cfg["registration"]["max_intact_hd95_mm"]:
            flags.append(f"intact-bone HD95 {intact['hd95_mm']} mm above {cfg['registration']['max_intact_hd95_mm']}")

        ref, ref_ct, skull, ref_valid = pre, reg_ct, reg_bone, valid
        postop_tx = tx
    else:
        # no pre-op: work in post-op space, mirror method only
        sp = tuple(post.spacing)
        ref, ref_ct, skull, ref_valid, postop_tx, dmask = post, post_ct, post_bone, post_fov, None, None
        reg_head = post_head

    # ---------------------------------------------------- 4. implant(s)
    implants = {}
    if dmask is not None and dmask.any():
        log.info("[%s] designing implant from pre-op bone", case)
        m, rep = implant.design(dmask, skull, sp, icfg)
        rep.update(mesh=_export_implant(m, ref, "implant_preop_based", dirs, icfg, postop_tx))
        implants["preop_based"] = (m, rep)

    if cfg["mirror"]["enabled"]:
        log.info("[%s] mirror (symmetry) reconstruction", case)
        mraw, mtx = mirror.mirror_missing_bone(imaging.to_ants(ref_ct, ref), skull, reg_head, ref_valid,
                                               dirs["transforms"], "midsagittal_mirror", cfg)
        mmask, mdrep = defect.select_components(mraw, ref, dcfg)
        if mmask.any():
            m2, rep2 = implant.design(mmask, skull, sp, icfg)
            rep2["detected_defect"] = mdrep
            rep2.update(mesh=_export_implant(m2, ref, "implant_mirror", dirs, icfg, postop_tx))
            if "preop_based" in implants:
                rep2["vs_preop_based"] = metrics.compare_masks(m2, implants["preop_based"][0], sp)
            implants["mirror"] = (m2, rep2)
        else:
            flags.append("mirror method found no defect")

    out["implants"] = {k: v[1] for k, v in implants.items()}
    for k, (_, rep) in implants.items():
        if not rep["mesh"]["watertight"]:
            flags.append(f"{k} implant mesh is not watertight")
        if rep.get("thickness", {}).get("fraction_below_min", 0) > 0.1:
            flags.append(f"{k} implant: >10% of ridge below min thickness")

    # ---------------------------------------------------- 5. volumes & outputs
    main_implant = implants.get("preop_based", implants.get("mirror", (np.zeros(ref.shape, bool), None)))[0]
    recon = skull | main_implant
    if has_preop:
        common = valid
        out["volumes_cm3_common_fov"] = {
            "preop_bone": _vol(pre_bone & common, sp),
            "postop_bone": _vol(reg_bone & common, sp),
            "reconstructed_bone": _vol(recon & common, sp),
            "note": "measured only where both scans have data, so FOV differences do not bias them",
        }

    log.info("[%s] saving volumes", case)
    P = lambda n: os.path.join(dirs["processed"], n)  # noqa: E731
    if has_preop:
        imaging.save_nifti(pre_ct, ref, P("preop_ct.nii.gz"), np.int16)
        imaging.save_nifti(pre_bone, ref, P("preop_bone.nii.gz"))
        imaging.save_nifti(dmask, ref, P("defect_mask.nii.gz"))
        imaging.save_nifti(valid, ref, P("postop_fov_mask.nii.gz"))
    imaging.save_nifti(ref_ct, ref, P("postop_ct_registered.nii.gz" if has_preop else "postop_ct.nii.gz"), np.int16)
    imaging.save_nifti(skull, ref, P("postop_bone_registered.nii.gz" if has_preop else "postop_bone.nii.gz"))
    imaging.save_nifti(recon, ref, P("reconstructed_bone.nii.gz"))
    for k, (m, _) in implants.items():
        imaging.save_nifti(m, ref, P(f"implant_{k}.nii.gz"))

    if icfg.get("export_skull_mesh"):
        mesh = implant.mask_to_mesh(recon, ref, 0.5, 10, downsample=2)
        implant.save_stl(mesh, os.path.join(dirs["implant"], "reconstructed_skull_1mm_preop_space.stl"))

    if make_figures:
        log.info("[%s] figures", case)
        figures.qc_overview(
            os.path.join(dirs["figures"], "qc_overview.png"),
            pre_ct if has_preop else ref_ct, ref_ct,
            dmask if dmask is not None else implants.get("mirror", (np.zeros(ref.shape, bool),))[0],
            implants.get("preop_based", (None,))[0], implants.get("mirror", (None,))[0],
            title=f"{case}: registration, defect and implant QC",
        )

    out["qc_flags"] = flags
    out["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(dirs["results"], "metrics.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    log.info("[%s] done in %.0fs; flags: %s", case, out["runtime_s"], flags or "none")
    return out


def run_bone_flaps(cfg, case_results):
    """HU analysis of every bone-flap scan, plus fit check against every case's defect."""
    root = os.path.join(cfg["_root"], "results", "bone_flaps")
    work = os.path.join(cfg["_root"], "data", "processed", "bone_flaps")
    os.makedirs(root, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    registration.configure_ants(cfg)
    hists, report = {}, {}
    for name, entry in cfg.get("bone_flaps", {}).items():
        log.info("[bone flap %s] loading", name)
        sitk_img, shear, meta = imaging.load_dicom_series(abspath(cfg, entry["dir"]), entry["series"])
        img = imaging.resample_identity_iso(sitk_img, cfg["voxel_size_mm"], shear)
        ct = img.numpy()
        flap_bone, region = bone_flap.segment_flap(ct, tuple(img.spacing), cfg["hu"],
                                                   cfg["bone_flap"]["closing_mm"])
        st = bone_flap.hu_stats(ct, region, flap_bone)
        mesh = implant.mask_to_mesh(region, img, 0.5, 20)
        implant.save_stl(mesh, os.path.join(root, f"{name}.stl"))
        imaging.save_nifti(region, img, os.path.join(work, f"{name}_mask.nii.gz"))
        report[name] = {"input": meta, "hu": st, "volume_cm3": _vol(region, img.spacing),
                        "mesh": implant.mesh_report(mesh), "fit": {}}
        hists[name] = (ct[region], st)

        for case in case_results:
            dpath = os.path.join(cfg["_root"], "data", "processed", case, "defect_mask.nii.gz")
            if not os.path.exists(dpath):
                continue
            import ants
            dimg = ants.image_read(dpath)
            dmask = dimg.numpy() > 0.5
            if not dmask.any():
                continue
            log.info("[bone flap %s] fit check vs %s", name, case)
            report[name]["fit"][case] = bone_flap.fit_check(region, img, dmask, dimg, work,
                                                            f"{name}_{case}", cfg)
    if hists:
        figures.hu_histograms(os.path.join(root, "hu_histograms.png"), hists)
    with open(os.path.join(root, "bone_flaps.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    return report


def write_summary(cfg, results, flaps):
    path = os.path.join(cfg["_root"], "results", "summary.csv")
    cols = ["case", "intact_dice", "intact_assd_mm", "intact_hd95_mm", "rotation_deg",
            "defect_cm3", "implant_cm3", "implant_watertight", "implant_extents_mm",
            "mirror_dice_vs_preop", "mirror_hd95_mm", "qc_flags"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in results.values():
            reg = r.get("registration", {})
            ib = reg.get("intact_bone", {})
            imp = r["implants"].get("preop_based") or r["implants"].get("mirror") or {}
            mir = r["implants"].get("mirror", {}).get("vs_preop_based", {})
            w.writerow([r["case"], ib.get("dice"), ib.get("assd_mm"), ib.get("hd95_mm"),
                        reg.get("rotation_deg"), r.get("defect", {}).get("volume_cm3"),
                        imp.get("volume_cm3"), imp.get("mesh", {}).get("watertight"),
                        "x".join(str(round(v)) for v in imp.get("mesh", {}).get("extents_mm", [])),
                        mir.get("dice"), mir.get("hd95_mm"), "; ".join(r["qc_flags"])])
    log.info("wrote %s", path)
    return path
