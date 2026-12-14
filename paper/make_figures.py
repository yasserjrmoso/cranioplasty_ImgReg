"""Build every figure used by the paper into paper/figures/ (synthetic data only).

  python paper/make_figures.py            # explainer figures (re-runs the phantom, ~1 min) + charts
  python paper/make_figures.py --charts   # only the two charts, from docs/figures/synthetic_metrics.json

The charts are drawn from the metrics written by scripts/demo_synthetic.py --sweep 6.
"""

import argparse
import json
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, "figures")
METRICS = os.path.join(ROOT, "docs", "figures", "synthetic_metrics.json")

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894"]   # validated categorical slots 1-3 (CVD-safe as a set)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})

METHODS = [("No registration", "baseline_no_registration"),
           ("Rigid, no head mask,\nall fragments kept", "baseline_single_pass_rigid"),
           ("Proposed pipeline", "method")]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def charts():
    d = json.load(open(METRICS))
    rows = d["sweep"]

    # ---- ablation on the main motion: defect Dice per method
    m = d["main"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    vals = [m[k]["defect"]["dice"] for _, k in METHODS]
    bars = ax.bar(range(3), vals, color=SERIES[0], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", color=INK, fontsize=8)
    ax.set_xticks(range(3), ["No\nregistration", "Rigid, no head\nmask, all\nfragments kept", "Proposed\npipeline"],
                  fontsize=7, color=INK)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Defect Dice vs. ground truth", color=INK2, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ablation.pdf"))
    plt.close(fig)

    # ---- sweep: one dot per simulated scan pair
    ang = np.array([r["motion"]["rotation_angle_deg"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for k, (name, key) in enumerate(METHODS):
        ax.plot(ang, [r[key]["defect"]["dice"] for r in rows], "o", color=SERIES[k], ms=5.5,
                mec="white", mew=1.2, label=["No registration", "Rigid, no head mask", "Proposed"][k])
    ax.set_xlabel("Head rotation between scans (°)", color=INK2, fontsize=8)
    ax.set_ylabel("Defect Dice vs. ground truth", color=INK2, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3,
              handletextpad=0.2, columnspacing=0.8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sweep.pdf"))
    plt.close(fig)

    # ---- numbers quoted in the paper
    def stat(key, sub, field):
        v = np.array([r[key][sub][field] for r in rows], float)
        return f"{v.mean():.3f} ± {v.std(ddof=1):.3f} (range {v.min():.3f}-{v.max():.3f})"
    print("n =", len(rows), "rotations", np.round(np.sort(ang), 1).tolist())
    for name, key in METHODS:
        print(f"{name.replace(chr(10), ' '):40s} dice {stat(key, 'defect', 'dice')}  hd95 {stat(key, 'defect', 'hd95_mm')}")
    print("mirror".ljust(40), "dice", stat("mirror", "defect", "dice"), " hd95", stat("mirror", "defect", "hd95_mm"))
    tre = np.array([r["method"]["registration_error"]["mean_mm"] for r in rows])
    tmax = np.array([r["method"]["registration_error"]["max_mm"] for r in rows])
    print("registration error mean", tre.mean().round(3), "max over all", tmax.max())
    rt = np.array([r["runtime_s"] for r in rows])
    print("runtime incl. baselines", rt.mean().round(1), "s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--charts", action="store_true", help="only redraw the charts")
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    if not args.charts:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "explain_algorithm.py"),
                        "--out", FIG, "--paper"], check=True)
    charts()


if __name__ == "__main__":
    main()
