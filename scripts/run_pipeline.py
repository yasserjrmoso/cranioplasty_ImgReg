"""Run the full skull-reconstruction pipeline.

  python scripts/run_pipeline.py                 # all cases + bone flaps + figures
  python scripts/run_pipeline.py --case case01   # one case
  python scripts/run_pipeline.py --flaps-only    # bone-flap analysis (uses existing defects)

Outputs:
  data/processed/<case>/   NIfTI volumes + transforms
  results/<case>/          metrics.json, implant/*.stl, figures/
  results/bone_flaps/      HU stats, fit checks, flap meshes
  results/summary.csv      one row per case
"""

import argparse
import json
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skullrecon.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    ap.add_argument("--case", action="append", help="case name from the config (repeatable); default all")
    ap.add_argument("--no-flaps", action="store_true", help="skip bone-flap analysis")
    ap.add_argument("--flaps-only", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-presentation", action="store_true", help="skip 3D renders/GIF (QC figure still made)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg.get("deterministic"):
        os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(os.path.join(ROOT, "results", "pipeline.log"))],
    )
    from skullrecon import pipeline  # imports ANTs after the thread setting above

    cases = args.case or list(cfg["cases"])
    results = {}
    if not args.flaps_only:
        for case in cases:
            results[case] = pipeline.run_case(case, cfg, make_figures=not args.no_figures)
            if not args.no_figures and not args.no_presentation and cfg["figures"]["presentation"] \
                    and "preop_based" in results[case]["implants"]:
                sys.path.insert(0, os.path.join(ROOT, "scripts"))
                import make_presentation_figures as mpf
                try:
                    mpf.main(case, cfg["figures"]["gif"])
                except Exception as e:  # 3D rendering needs an OpenGL context; never fail the run on it
                    logging.warning("presentation figures failed for %s: %s", case, e)
    else:
        for case in cases:
            p = os.path.join(ROOT, "results", case, "metrics.json")
            if os.path.exists(p):
                results[case] = json.load(open(p))

    flaps = None
    if not args.no_flaps and cfg.get("bone_flaps"):
        flaps = pipeline.run_bone_flaps(cfg, results)
    if results and not args.flaps_only:
        pipeline.write_summary(cfg, results, flaps)


if __name__ == "__main__":
    main()
