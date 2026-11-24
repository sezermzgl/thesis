# v2 pipeline runs: 2026-10-08 to 2026-10-09

**Notebook:** `experiments/tn3k_v2_pipeline_colab.ipynb` (Colab L4, bf16). Commits used: `09453c3` (first v2 run), `6f202b8` (all later runs: near-duplicate filter and full-precision prediction).
**Split:** `splits/pooled_seed42.csv` (train 2,095 / validation 436 / calibration 524 / test 438).
**Common settings:** 16 mRMR features, 5 epochs, batch 8 × accumulation 2, LR 2e-4, LoRA rank 16 on Q/V, seed 42, unless the table says otherwise. LTT risks as in the main notebook (R1 ≤ 5%, R2 ≤ 20%, δ = 0.05).

**Files:** one folder per run with `config.json` (incl. the selected features), `metrics.json`, `train_log.csv` and `probs_{validation,calibration,test}.csv` (one row per nodule). `summary.csv` collects the metrics; `xgboost_v1_vs_v2_pooled.csv` is Part B; `notebooks/` holds the executed notebooks. Adapters and checkpoints are not committed (on Drive).

## Feature extraction (Part A)

3,493 images, 0 errors, 102 features. On single-component masks the shared features match v1 exactly. The official-source check (trainval vs official test) is not smaller with relative shape features (AUC 0.709 vs 0.654 for pixel shape features), so the two TN3K sources differ beyond pixel scale. The pooled split mixes both sources in every split, so the conformal guarantees are not affected.

## XGBoost benchmark (Part B)

Test AUC; same split and mRMR order, untuned XGBoost.

| features | 8 | 16 | 32 | all |
|---|---|---|---|---|
| v1 | 0.695 | 0.723 | 0.738 | 0.793 (67) |
| v1, near-duplicates removed (\|r\| > 0.95) | 0.691 | 0.717 | 0.743 | 0.797 (44) |
| v2 | 0.723 | 0.780 | 0.803 | 0.800 (102) |
| v2, near-duplicates removed | 0.723 | **0.805** | 0.796 | 0.800 (54) |

No setting certifies the 5% auto-benign rule; the lowest 15% of calibration holds 2–11 cancers out of 78.

## LLM runs (Part C)

| run | model | features | filter | format | val | cal | test | minutes |
|---|---|---|---|---|---|---|---|---|
| A | Qwen2.5-1.5B | v2 | – | decimal | 0.753 | 0.757 | 0.750 | 26 |
| B | Qwen2.5-1.5B | v1 | 0.95 | decimal | 0.709 | 0.705 | 0.699 | 27 |
| C | Qwen2.5-7B | v2 | 0.95 | decimal | 0.708 | 0.705 | 0.713 | 90 |
| D | Qwen2.5-1.5B | v2 | 0.95 | decimal | 0.750 | 0.752 | 0.754 | 26 |
| E | Qwen2.5-1.5B | v2 | 0.95 | zscore | 0.729 | 0.756 | 0.759 | 37 |
| F | Qwen2.5-1.5B | v2 | 0.95 | percentile | 0.709 | 0.713 | 0.734 | 37 |
| H | Qwen2.5-1.5B | v2 | 0.95 | rich | 0.732 | 0.711 | 0.744 | 83 |
| I | Qwen2.5-1.5B | v2 + 6 TI-RADS features | 0.95 | decimal | 0.795 | 0.812 | **0.804** | 36 |
| J | Qwen2.5-1.5B | v2 + 7 TI-RADS features (adds solid-part echogenicity) | 0.95 | decimal | 0.786 | 0.802 | 0.781 | 37 |
| K | Qwen2.5-1.5B | v2 + 6 TI-RADS features | 0.95 | rich | 0.803 | 0.785 | 0.801 | 132 |
| L | Qwen2.5-7B, LR 5e-5, batch 4 × 4 | v2 + 6 TI-RADS features | 0.95 | decimal | 0.751 | 0.712 | 0.693 | 123 |
| M | Qwen2.5-1.5B, seed 1 (repeat of I) | v2 + 6 TI-RADS features | 0.95 | decimal | 0.771 | 0.777 | 0.768 | 37 |
| N | Qwen2.5-1.5B, seed 2 (repeat of I) | v2 + 6 TI-RADS features | 0.95 | decimal | 0.787 | 0.794 | 0.783 | 37 |
| O | Qwen2.5-1.5B, seed 1 (repeat of D) | v2 | 0.95 | decimal | 0.706 | 0.695 | 0.712 | 36 |
| P | Qwen2.5-1.5B, seed 2 (repeat of D) | v2 | 0.95 | decimal | 0.723 | 0.715 | 0.713 | 36 |
| G | Llama-2-7B, LR 1e-4, LoRA all layers (Ra et al. settings), batch 4 × 4, MAX_LENGTH 512 | v2 | 0.95 | decimal | 0.705 | 0.709 | 0.731 | 182 |

Paired bootstrap (2,000 resamples of the same nodules), 95% interval of the AUC difference:

| comparison | what changes | calibration | test |
|---|---|---|---|
| A − B | features (and filter) | [+0.015, +0.090] | [+0.013, +0.089] |
| C − A | model size (and filter) | [−0.083, −0.022] | [−0.069, −0.004] |
| E − D | z-score wording | [−0.016, +0.022] | [−0.017, +0.029] |
| F − D | percentile values | [−0.075, −0.005] | [−0.057, +0.022] |
| I − D | + TI-RADS-motivated features | [+0.028, +0.093] | [+0.015, +0.084] |
| H − D | rich (plain-language meaning added) | [−0.074, −0.011] | [−0.041, +0.023] |
| G − D | Llama-2-7B with Ra et al. settings vs Qwen2.5-1.5B | [−0.070, −0.016] | [−0.052, +0.007] |
| G − C | Llama-2-7B vs Qwen2.5-7B | [−0.014, +0.022] | [−0.002, +0.036] |
| J − I | + solid-part echogenicity ratio | [−0.027, +0.008] | [−0.043, −0.001] |
| K − I | rich instead of decimal, with TI-RADS features | [−0.049, −0.005] | [−0.031, +0.022] |
| K − H | + TI-RADS features, rich format | [+0.037, +0.111] | [+0.013, +0.101] |
| L − I | Qwen2.5-7B (LR 5e-5) vs 1.5B, both with TI-RADS features | [−0.137, −0.063] | [−0.148, −0.076] |
| M − I | training seed 1 vs 42, same settings | [−0.057, −0.013] | [−0.058, −0.014] |
| M − D | + TI-RADS features, seed 1 vs D's seed 42 | [−0.009, +0.058] | [−0.022, +0.051] |
| M − O | + TI-RADS features, both seed 1 | [+0.043, +0.121] | [+0.013, +0.098] |
| N − P | + TI-RADS features, both seed 2 | [+0.041, +0.116] | [+0.026, +0.112] |
| L − C | + TI-RADS features and LR 5e-5, both Qwen2.5-7B | [−0.031, +0.047] | [−0.062, +0.023] |
| D − B | features only (v2 vs v1, both filtered) | [+0.010, +0.085] | [+0.017, +0.093] |
| C − D | model size only (7B vs 1.5B, both v2 filtered) | [−0.078, −0.017] | [−0.072, −0.008] |

The D − B and C − D rows were added on 2026-11-24 from the saved `probs_*.csv` with `paired_bootstrap` of `experiments/hybrid_xgb_llm.py` (2,000 resamples, seed 0); they isolate one change each, which A − B and C − A do not.

Findings:

- **v2 features help the LLM**: about +0.05 AUC over v1 on calibration and test (B vs D differ only in the feature set: 0.699 → 0.754 on test).
- **Qwen2.5-7B is worse than 1.5B** with the same 16 features (C vs D). Its training did not settle: validation sensitivity at 0.5 swings 0.00 → 0.01 → 0.93 → 0.04 → 0.62, gradient norms reach 200, and the best epoch was epoch 2. LR 2e-4 is likely too high for 7B.
- **Llama-2-7B with the settings of Ra et al. (G) is not better than Qwen2.5-1.5B** (test 0.731 vs 0.754; worse on validation and calibration) and about equal to Qwen2.5-7B. Its training also started badly (epoch 2: all validation nodules called benign, validation loss 1.21) and recovered to validation AUC 0.70–0.71; 182 minutes on one L4.
- **The near-duplicate filter does not change the LLM** (A vs D, within ±0.005), although it lifts XGBoost with 16 v2 features from 0.780 to 0.805.
- **Number format**: stating the reference (z-score) changes nothing; percentiles, which compress the tails, lose 0.04 on validation and calibration. The LLM uses the magnitude of the values.
- **The rich format (H) does not help**: plain-language bands and meanings on top of the z-score give test 0.744 vs 0.754 and are worse on calibration (interval excludes zero). Validation AUC rose faster (0.719 after epoch 2) and then plateaued at 0.73. Prompts up to 780 tokens; 83 minutes.
- **TI-RADS-motivated features (run I, `conformal_triage/clinical.py`) help both models most.** XGBoost with mRMR 16 + the six features: 0.828/0.848/0.831 (vs 0.799/0.823/0.805; all 54 radiomics features give 0.796, the six alone 0.775). The LLM rises to 0.795/0.812/0.804 (+0.05 vs D, intervals exclude zero on all splits); the gap to XGBoost shrinks from ~0.05 to 0.027 and training is stable. Train AUCs of the features: taller-than-wide 0.658, solidity 0.367, anechoic fraction 0.409 (as TI-RADS expects); echogenicity ratio 0.552 and margin sharpness 0.563 (opposite to expectation), punctate foci 0.487 (no signal). Per-split AUCs are consistent. The echogenicity ratio correlates −0.78 with the anechoic fraction: it measures fluid, not tissue echogenicity.
- **Solid-part echogenicity (run J)**: computing the echogenicity ratio over the non-fluid pixels removes the reversed direction but adds no signal; seven features are slightly worse than six (test interval excludes zero by a hair). Run I's six features stay the default (`CLINICAL_EXCLUDE`).
- **Rich format with TI-RADS features (run K)** is as good as decimal (run I): validation +0.008, test −0.003 (intervals include zero), calibration −0.027 (interval excludes zero). Training was stable, so the weak rich runs without TI-RADS features (H) were not caused by prompt length alone. Decimal stays the default because it is equal or better and four times faster (132 vs 36 minutes).
- **Qwen2.5-7B with a lower LR and the TI-RADS features (run L) is clearly worse than 1.5B** (test 0.693 vs 0.804; intervals exclude zero on all splits). The lower LR calmed the swings in sensitivity (0.85 → 0.30 → 0.31 → 0.46 → 0.58) but gradient norms still reached 100–200, and validation AUC was still creeping up when the LR had decayed to zero (0.691 → 0.736 → 0.742 → 0.751 → 0.753). The TI-RADS features, which lift 1.5B by 0.05, give 7B nothing (L vs C, intervals include zero), and the gap between validation (0.751) and calibration/test (0.71/0.69) is larger than for any 1.5B run. Within this setup (QLoRA on Q/V, 5 epochs, ~2k training prompts) a larger backbone does not help; 1.5B stays the main model.
- **Seed repeat of run I (run M, seed 1)**: 0.771 / 0.777 / 0.768, i.e. 0.024–0.035 below seed 42 on every split, and the paired intervals exclude zero. The training seed alone moves the AUC by about 0.03, as much as several of the effects above. Against run D (no TI-RADS features, seed 42), seed 1 is still higher (+0.014 to +0.025) but the intervals include zero, so the TI-RADS gain for the LLM has to be judged on averages over seeds, with run D repeated as well. The average of the two seeds' probabilities gives 0.787 / 0.802 / 0.792 (the two runs correlate 0.91).
- **Three seeds of the best setting (runs I, M, N; seeds 42, 1, 2)**: validation 0.784 ± 0.012, calibration 0.794 ± 0.018, test 0.785 ± 0.018 (mean ± SD). Seed 42 was the upper end. This mean, not run I alone, is the number to report; the gap to XGBoost with the same features (test 0.835) is about 0.05, not 0.027. The TI-RADS gain for the LLM is confirmed with matched seeds: seed 1 with vs without the features (runs M and O) differs by +0.065 / +0.082 / +0.056 (intervals exclude zero on every split); averaging seeds 42 and 1 on each side gives 0.787 / 0.802 / 0.792 with the features vs 0.741 / 0.742 / 0.746 without (test interval [+0.011, +0.080]). Run D without TI-RADS features also varies by seed (0.754 with seed 42, 0.712 with seed 1).
- **TI-RADS features over three matched seeds (42, 1, 2)**:

  | | val | cal | test |
  |---|---|---|---|
  | with TI-RADS features (I, M, N), mean ± SD | 0.785 ± 0.012 | 0.794 ± 0.017 | 0.785 ± 0.018 |
  | without (D, O, P), mean ± SD | 0.727 ± 0.022 | 0.721 ± 0.029 | 0.726 ± 0.024 |
  | paired difference, mean (smallest) | +0.058 (+0.045) | +0.074 (+0.059) | +0.059 (+0.050) |
  | 3-seed average of probabilities, difference [95% CI] | +0.054 [+0.018, +0.092] | +0.067 [+0.033, +0.100] | +0.055 [+0.019, +0.094] |

  The gain is positive for every seed and split (at least +0.045) and each matched pair's test interval excludes zero. Run D (seed 42) was the best of the three runs without the features, so comparing single runs I and D understated nothing: the seed-averaged gain is about +0.06.
- **Run-to-run variation**: a repeat of run H with the same settings and seed (only MAX_LENGTH 1536 instead of 1024, i.e. more padding) gave 0.717 / 0.682 / 0.698 instead of 0.732 / 0.711 / 0.744. Its files were overwritten on Drive and the notebook was not kept; the numbers come from the executed notebook output. Differences of up to ~0.05 between single runs can therefore come from training noise alone.
- **LTT certifies nothing in any run under the planned procedure.** Best tail: run E, lowest 15% of calibration with 1 cancer out of 78; at threshold 0.20, 90 nodules with 3 cancers (1 error would need ≥ 93 nodules, 3 errors ≥ 153).
- **Exploratory miss-rate rule** (cancers sent to auto-benign ≤ 5%): the test miss rate ranges from 2.6% to 8.6% across runs (run D: 8.6% at t = 0.16), so a single run can exceed the target (run G: t = 0.17, test miss rate 0.7% with 7.8% automated).

## LTT with a validation-ordered sequence (exploratory)

The planned fixed sequence starts at the strictest threshold (u = 0.95 / t = 0.05), where few nodules fall, and stops at the first failure. Ordering the candidates by their validation p-values instead (validation is independent of calibration, so the guarantee holds) certifies, for run I, auto-malignant at u = 0.85: calibration 50 nodules, 4 benign, p = 0.018; test 43 nodules (9.8% of test), 5 benign (11.6% ≤ 20%). Nothing for runs D and E; nothing on the auto-benign side. The rule was chosen after seeing run I, so it must be fixed in advance and confirmed on another seed or split.

## Split conformal prediction (computed afterwards from the saved probabilities)

Score 1 − P(label); thresholds from calibration, applied to test. Single-label sets are automatic decisions, two-label sets are referred. Full table (marginal α 0.10 and 0.05, Mondrian): `split_cp_test.csv`. The notebook computes the same table in cell C12 for new runs.

Mondrian, α = 0.10 for benign and 0.05 for malignant nodules (at most ~5% of cancers get the single label "benign"):

| run | cancers covered | auto-benign | cancers in auto-benign | auto-malignant | benign in auto-malignant | referred |
|---|---|---|---|---|---|---|
| A | 0.901 | 22.8% | 15.0% | 19.6% | 30.2% | 57.5% |
| B | 0.914 | 17.1% | 17.3% | 17.8% | 34.6% | 65.1% |
| C | 0.941 | 18.7% | 11.0% | 16.4% | 41.7% | 64.8% |
| D | 0.908 | 21.7% | 14.7% | 17.4% | 30.3% | 61.0% |
| E | 0.934 | 22.8% | 10.0% | 16.7% | 27.4% | 60.5% |
| F | 0.928 | 18.5% | 13.6% | 15.8% | 39.1% | 65.8% |
| G | 0.954 | 18.0% | 8.9% | 14.6% | 35.9% | 67.4% |
| H | 0.987 | 8.7% | 5.3% | 12.3% | 27.8% | 79.0% |
| I | 0.941 | 18.3% | 11.3% | 22.8% | 22.0% | 58.9% |
| J | 0.914 | 24.7% | 12.0% | 22.4% | 27.6% | 53.0% |
| K | 0.954 | 16.2% | 9.9% | 21.5% | 21.3% | 62.3% |
| P | 0.941 | 12.8% | 16.1% | 15.5% | 29.4% | 71.7% |
| O | 0.967 | 12.8% | 8.9% | 13.0% | 40.4% | 74.2% |
| N | 0.928 | 21.9% | 11.5% | 20.3% | 23.6% | 57.8% |
| M | 0.914 | 19.6% | 15.1% | 19.2% | 26.2% | 61.2% |
| L | 0.908 | 14.6% | 21.9% | 18.5% | 33.3% | 66.9% |

- Marginal coverage holds (α = 0.10: 0.88–0.93; α = 0.05: 0.93–0.97 across runs A–P), but it is carried by the benign majority: at α = 0.10 only 66–92% of cancers are covered.
- Mondrian gives a guarantee on missed cancers (like the miss-rate rule) for about a fifth of the nodules, but the auto-benign sets still hold 10–17% cancers, so it does not meet R1 (≤ 5% cancers among auto-benign calls). This is why LTT certifies nothing while split CP "works".
- Cancer coverage is below the 0.95 target in 12 of 16 runs. All runs share one calibration and one test draw, so this is a single realization, not independent failures. Re-splitting calibration + test 4,000 times with the model fixed (`conformal_checks.txt`) gives an average cancer coverage of 0.950–0.951 for every model checked: the guarantee holds and our split was unlucky by about one SD.

Notes:

- The executed Llama notebook had a cell that printed the Hugging Face token; that output was removed before committing.
- Run A predicted under the Trainer's bf16 autocast, so its probabilities are rounded (195 distinct values on 524 calibration nodules). Runs B–F predict in full precision (524 of 524).
- Differences below about 0.02 AUC between single runs are within seed-to-seed variation (the two earlier 1.5B runs on the official split gave 0.672 and 0.667 on test).
- XGBoost with the same 16 v2 features (0.805) stays about 0.05 above the best LLM run.

## Does the LLM add information beyond XGBoost? (late fusion, computed afterwards)

`experiments/hybrid_xgb_llm.py`, output in `hybrid_xgb_llm/`. XGBoost is trained on exactly the 22 features of run I (6 TI-RADS + 16 mRMR, same preprocessing, Part B settings); the LLM is the average of runs I, M and N (seeds 42, 1 and 2). The two are combined by averaging probabilities, averaging ranks, or a logistic regression on the two logits fitted on validation only (calibration and test untouched).

| model | val | cal | test |
|---|---|---|---|
| XGBoost (same 22 features) | 0.827 | 0.848 | 0.835 |
| LLM (mean of 3 seeds) | 0.792 | 0.803 | 0.793 |
| mean of probabilities | 0.820 | 0.838 | 0.824 |
| stacking (fitted on validation) | 0.827 | 0.848 | 0.834 |

- The two models' probabilities correlate 0.87–0.88 (Pearson) on every split: they rank the nodules almost the same way.
- The LLM is 0.04–0.05 below XGBoost (paired intervals exclude zero). Averaging the two is slightly worse than XGBoost alone (−0.011 on test, interval [−0.023, +0.001]).
- Stacking gives the LLM a weight of −0.04 against 0.99 for XGBoost, i.e. it learns to ignore the LLM; its AUC equals XGBoost's.
- Mondrian split CP on test: XGBoost sends 28.1% of nodules to auto-benign with 7.3% cancers there; the LLM 19.2% with 11.9%. Fusion does not improve on XGBoost.
- Conclusion: on these features the fine-tuned LLM carries no information that XGBoost does not already use. It reproduces a weaker version of the tabular model's ranking.

## Pre-registered LTT design over re-splits (2026-10-13)

`experiments/ltt_design_resplits.py` (design committed in `4f42659` before it was run), output `ltt_design_resplits.txt`. Candidates at quantiles of the validation scores (5%, 10%, …, 30% of nodules per side), ordered by their validation p-values, fixed-sequence test on calibration; α 5% / 20%, δ 0.05. Models fixed; calibration + test re-split 2,000 times.

| model | auto-benign 5%: certified | auto-malignant 20%, planned design: certified | auto-malignant 20%, quantile design: certified | when certified: test automation | error among them (test / all 962) |
|---|---|---|---|---|---|
| XGBoost (22 features) | 0% | 0% | 38% | 10.7% | 14.9% / 11.2% |
| LLM, mean of 3 seeds | 0% | 1% | **99%** | 7.9% | 7.4% / 6.4% |
| LLM run I | 0% | 13% | 22% | 11.5% | 18.4% / 13.6% |
| LLM run D (no TI-RADS) | 0% | 0% | 8% | 6.8% | 22.6% / 13.8% |

- **Auto-benign at 5% is never certified**, for any model or design: this side is out of reach of the current models, not a matter of procedure.
- **Auto-malignant at 20% becomes attainable with the quantile design**: for the seed-averaged LLM in 99% of re-splits (about 8% of nodules decided automatically, 6–7% of them benign); on our split u = 0.833, 9.8% of test nodules, 14.0% benign. XGBoost only in 38%: its validation order puts its top-5% candidate first, which is dirty on calibration (3 benign of 7 at P ≥ 0.95), so the sequence stops there. The ordering gains power only where validation and calibration agree.
- The error share over all 962 nodules below the chosen threshold never exceeds α in any re-split. The test-only share does for run D (93%): in a fixed pool, a re-split whose calibration part is clean leaves a dirtier test part, so conditioning on certification biases the test share upwards; the guarantee concerns the population risk.
- Caveat: the design was written after the exploratory validation-ordered result on run I, and the models were selected on these data. The re-splits vary only the calibration/test assignment. A confirmation needs new data (retraining on new splits or a second dataset).

## Peritumoral radiomics (2026-10-13)

Notebook A4b and B2 (commit `7d4e3c3`); `conformal_triage/peritumoral.py`. PyRadiomics (all families except shape, same scaling and 64 grey levels as v2) in a ring around the nodule: width half the equivalent radius, at least 5 px, nodule and outside-sector pixels excluded; 93 features, 49 after the near-duplicate filter. Decision rule fixed before running: add the ring features to the LLM only if adding mRMR 8 of them to XGBoost helps on calibration (paired interval above zero).

| XGBoost features | n | val | cal | test | cancers in lowest 15% of cal |
|---|---|---|---|---|---|
| nodule mRMR 16 + TI-RADS | 22 | 0.828 | 0.848 | 0.831 | 2/78 |
| + ring mRMR 8 | 30 | 0.832 | 0.851 | 0.834 | 2/78 |
| + all ring (49) | 71 | 0.831 | 0.853 | 0.832 | 3/78 |
| joint mRMR 16 (nodule + ring) + TI-RADS | 22 | 0.836 | 0.840 | 0.821 | 3/78 |
| ring mRMR 16 only | 16 | 0.699 | 0.671 | 0.693 | 8/78 |

Adding ring mRMR 8: calibration +0.002 [−0.009, +0.014], test +0.003 [−0.010, +0.016]. **No gain; by the rule, no LLM run.** The ring carries signal on its own (0.69) but it is redundant with the nodule and TI-RADS features; the selected ring features are mostly brightness statistics (Maximum, Range, 90Percentile, Entropy), close to what the echogenicity ratio already compares.

