"""Simulation check of conformal_selection.py: is the false discovery rate controlled when labels are known?

Scores are drawn from a fixed model of a classifier with moderate discrimination: the score of a cancer is
Beta(4, 3), the score of a benign nodule Beta(2, 4) (AUC about 0.82, between the language model and XGBoost). Each
repetition draws a calibration set and a test set of the pooled-split sizes (524 and 438 nodules, 35%
cancers), applies conformal selection at q = 5% (auto-benign) and q = 20% (auto-malignant) with the
functions of conformal_selection.py, and records the false discovery proportion (0 when nothing is
selected). The theorem of Jin & Candès says the mean over repetitions is at most q.

    python experiments/conformal_selection_simulation.py > runs/2026-10-08_v2_pipeline/conformal_selection_simulation.txt
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
from conformal_selection import Q, benjamini_hochberg, conformal_pvalues  # noqa: E402

N_CAL, N_TEST, PREVALENCE, N_REP, SEED = 524, 438, 0.35, 5000, 0


def draw(rng, n):
    y = (rng.random(n) < PREVALENCE).astype(int)
    s = np.where(y == 1, rng.beta(4, 3, n), rng.beta(2, 4, n))
    return s, y


def main():
    rng = np.random.default_rng(SEED)
    s, y = draw(rng, 200_000)
    print(f"Score model: cancer Beta(4, 3), benign Beta(2, 4); AUC {roc_auc_score(y, s):.3f}")
    print(f"{N_REP} repetitions, calibration {N_CAL}, test {N_TEST}, prevalence {PREVALENCE:.0%}\n")
    for side, error_label in (("benign", 1), ("malignant", 0)):
        fdp, selected, any_sel = [], [], []
        for _ in range(N_REP):
            sc, yc = draw(rng, N_CAL)
            st, yt = draw(rng, N_TEST)
            sel = benjamini_hochberg(conformal_pvalues(sc, yc, st, side), Q[side])
            fdp.append((yt[sel] == error_label).mean() if sel.any() else 0.0)
            selected.append(sel.mean())
            any_sel.append(sel.any())
        fdp = np.array(fdp)
        se = fdp.std(ddof=1) / np.sqrt(N_REP)
        print(f"auto-{side}: target q = {Q[side]:.0%}; mean false discovery proportion {fdp.mean():.2%} "
              f"(standard error {se:.2%}); something selected in {np.mean(any_sel):.0%} of repetitions; "
              f"mean share selected {np.mean(selected):.1%}; single repetition above q in {np.mean(fdp > Q[side]):.0%}")


if __name__ == "__main__":
    main()
