"""Data figures of the thesis, drawn from saved files only (no training, no images needed).

    python experiments/make_figures.py --qc tn3k_gt_mask_qc.csv

Writes to manuscript/figures/:
    dataset_overview.pdf   image width and relative nodule area by official source and label
    auto_benign_evidence.pdf   cancers among the n lowest-scored calibration nodules, against the
                               largest number Learn then Test allows (alpha = delta = 0.05)
    source_auc.pdf         test AUC on the pooled split, overall and by official source
The QC table (one row per image: official_split, label_name, image_width, mask_fraction) is
produced by the feature-extraction notebook.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
from ltt_design_resplits import RUNS, load_models  # noqa: E402
from source_breakdown import ID_FILES, auc_interval  # noqa: E402

OUT = REPO / "manuscript" / "figures"
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#555555"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def dataset_overview(qc):
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.4))
    bins = np.linspace(150, 1500, 46)
    for s, c, lab in (("trainval", BLUE, "trainval"), ("test", ORANGE, "official test")):
        ax[0].hist(qc[qc.official_split == s].image_width, bins, density=True, histtype="step", color=c, lw=1.4, label=lab)
    ax[0].set(xlabel="image width (pixels)", ylabel="density", yticks=[])
    ax[0].legend(frameon=False)
    bins = np.linspace(0, 60, 41)
    for s, c in (("benign", BLUE), ("malignant", ORANGE)):
        ax[1].hist(100 * qc[qc.label_name == s].mask_fraction, bins, density=True, histtype="step", color=c, lw=1.4,
                   ls="-" if s == "benign" else "--", label=s)
    ax[1].set(xlabel="nodule area (% of the image)", yticks=[])
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "dataset_overview.pdf")


def auto_benign_evidence(models):
    n = np.arange(1, 211)
    allowed = np.array([sum(binom.cdf(np.arange(m + 1), m, 0.05) <= 0.05) - 1 for m in n])
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    ok = allowed >= 0
    ax.fill_between(n[ok], -0.4, allowed[ok] + 0.0, step="mid", color="#cccccc", label="certified at 5%")
    for name, c, ls, lab in (("XGBoost (22 features)", ORANGE, "--", "XGBoost"),
                             ("LLM (mean of 3 seeds)", BLUE, "-", "language model, mean of 3 seeds")):
        p, y = models[name]["calibration"]
        ax.step(n, np.cumsum(y[np.argsort(p, kind="stable")])[:len(n)], where="mid", color=c, ls=ls, lw=1.4, label=lab)
    ax.set(xlabel="number of lowest-scored calibration nodules called benign", ylabel="cancers among them",
           xlim=(0, 210), ylim=(-0.4, 25))
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "auto_benign_evidence.pdf")


def source_auc(models):
    source = pd.read_csv(REPO / "splits" / "pooled_seed42.csv").set_index("sample_id")["official_split"]
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    names = [("XGBoost (22 features)", "XGBoost"), ("LLM (mean of 3 seeds)", "language model,\nmean of 3 seeds"),
             ("LLM run D (no TI-RADS)", "language model,\nno TI-RADS (run D)")]
    for j, (sel, c, mk, lab) in enumerate(((None, GREY, "o", "all test images (438)"), ("trainval", BLUE, "s", "from trainval (361)"),
                                           ("test", ORANGE, "^", "from official test (77)"))):
        for i, (name, _) in enumerate(names):
            p, y = models[name]["test"]
            s = source.loc[pd.read_csv(RUNS / ID_FILES[name].format("test"))["sample_id"]].to_numpy()
            m = np.ones(len(y), bool) if sel is None else s == sel
            a = roc_auc_score(y[m], p[m])
            lo, hi = auc_interval(y[m], p[m])
            ax.errorbar(a, -i - 0.22 * (j - 1), xerr=[[a - lo], [hi - a]], color=c, marker=mk, ms=4.5, lw=1.2,
                        label=lab if i == 0 else None)
    ax.set(yticks=[0, -1, -2], yticklabels=[n[1] for n in names], xlabel="test AUC (95% bootstrap interval)", xlim=(0.5, 1))
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.28), ncol=3, columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "source_auc.pdf", bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc", required=True)
    args = ap.parse_args()
    models = load_models()
    dataset_overview(pd.read_csv(args.qc))
    auto_benign_evidence(models)
    source_auc(models)
