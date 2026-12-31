"""Performance and triage on the pooled split, broken down by the official source of each image.

The pooled split mixes the two official TN3K sources (trainval and test), which are not
exchangeable with each other. This script asks how much of the pooled performance holds within
each source. It uses only saved probabilities and the split file; nothing is trained.

It prints, for XGBoost and the language models:
    1. test metrics of the whole pooled test set (AUC with a 95% bootstrap interval, sensitivity,
       specificity, predictive values at 0.5, Brier score, mean predicted probability);
    2. the same AUC within each official source;
    3. for the class-conditional (Mondrian) split conformal rule and for the quantile
       Learn-then-Test rule calibrated on the pooled calibration set, the errors per source.
The analysis was added after all other results were known and is exploratory.

    python experiments/source_breakdown.py > runs/2026-10-08_v2_pipeline/source_breakdown.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
from ltt_design_resplits import LLM_SEEDS, RUNS, certify, load_models, quantile_design  # noqa: E402

RUN_D = "Qwen2.5-1.5B_f16_e5_s42_pooled_seed42_v2_corr95"
XGB = "hybrid_xgb_llm/xgboost_probs_{}.csv"
ID_FILES = {"XGBoost (22 features)": XGB, "LLM (mean of 3 seeds)": XGB,
            "LLM run I (seed 42)": LLM_SEEDS[0] + "/probs_{}.csv", "LLM run D (no TI-RADS)": RUN_D + "/probs_{}.csv"}


def auc_interval(y, p, n_boot=2000, seed=0):
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def auc_gap_interval(y, p, first, n_boot=2000, seed=0):
    """Bootstrap interval for AUC(first group) - AUC(other group); the groups are resampled separately."""
    rng, out = np.random.default_rng(seed), []
    a, b = np.flatnonzero(first), np.flatnonzero(~first)
    for _ in range(n_boot):
        i, j = rng.choice(a, len(a)), rng.choice(b, len(b))
        if 0 < y[i].sum() < len(i) and 0 < y[j].sum() < len(j):
            out.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[j], p[j]))
    return np.percentile(out, [2.5, 97.5])


def conformal_threshold(scores, alpha):
    """Split conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest nonconformity score."""
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def main():
    source = pd.read_csv(REPO / "splits" / "pooled_seed42.csv").set_index("sample_id")["official_split"]
    for name, data in load_models().items():
        src = {s: source.loc[pd.read_csv(RUNS / ID_FILES[name].format(s))["sample_id"]].to_numpy()
               for s in ("calibration", "test")}
        (pc, yc), (pt, yt) = data["calibration"], data["test"]
        call = pt >= 0.5
        lo, hi = auc_interval(yt, pt)
        print(f"== {name}")
        print(f"   test: AUC {roc_auc_score(yt, pt):.3f} [{lo:.3f}, {hi:.3f}], sensitivity {call[yt == 1].mean():.3f}, "
              f"specificity {(~call)[yt == 0].mean():.3f}, PPV {yt[call].mean():.3f}, NPV {1 - yt[~call].mean():.3f}, "
              f"Brier {brier_score_loss(yt, pt):.3f}, mean probability {pt.mean():.3f} (malignant share {yt.mean():.3f})")
        q_mal = conformal_threshold(1 - pc[yc == 1], 0.05)
        q_ben = conformal_threshold(pc[yc == 0], 0.10)
        has_mal, has_ben = 1 - pt <= q_mal, pt <= q_ben
        order = quantile_design(*data["validation"])["malignant"]
        u = certify(pc, yc, order, "malignant")
        print(f"   auto-malignant threshold of the quantile design: {u}")
        for s in ("trainval", "test"):
            m = src["test"] == s
            lo, hi = auc_interval(yt[m], pt[m])
            ben = m & has_ben & ~has_mal
            line = (f"   source {s}: {m.sum()} test images ({yt[m].sum()} malignant), AUC {roc_auc_score(yt[m], pt[m]):.3f} "
                    f"[{lo:.3f}, {hi:.3f}]; Mondrian: cancers covered {has_mal[m & (yt == 1)].mean():.3f}, "
                    f"auto-benign {ben.sum()} of which malignant {yt[ben].sum()}")
            if u is not None:
                a = m & (pt >= u)
                line += f"; auto-malignant {a.sum()} of which benign {(yt[a] == 0).sum()}"
            print(line)
        first = src["test"] == "trainval"
        lo, hi = auc_gap_interval(yt, pt, first)
        gap = roc_auc_score(yt[first], pt[first]) - roc_auc_score(yt[~first], pt[~first])
        print(f"   AUC trainval - official test source: {gap:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print()


if __name__ == "__main__":
    main()
