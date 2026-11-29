# Version 2 tables (T12 to T16)

Networks: US Climate Reference Network (USCRN, 76 stations) and the OzNet soil moisture network in Australia (OzNet, 12 stations). Intervals are 95% station bootstrap intervals (5000 resamples). Damage is the increase in RMSE caused by RFI; recovery is the reduction in RMSE by a mitigation, both in 10^-3 m³/m³ where stated.

## T12a. Hypothesis results (research questions as declared)

CSV: `results/aggregate/T12_v2_hypotheses_summary.csv`

| Hypothesis | Research question | Status | Result | Smallest Holm-adjusted p |
|---|---|---|---|---|
| H1 | RQ2 | formal test (final Holm family of 116 tests) | 24 of 38 tests significant | < 0.001 |
| H2 | RQ2 | formal test (final Holm family of 116 tests) | 0 of 26 tests significant | 0.187 |
| H3 | RQ3 | formal test (final Holm family of 116 tests) | 7 of 26 tests significant | < 0.001 |
| H4 | RQ3 | formal test (final Holm family of 116 tests) | 26 of 26 tests significant | < 0.001 |
| H5 | RQ1 | descriptive (no formal test) | Drought alert skill on clean input (harmonic mean of alert precision and recall) across models: OzNet, cross-validation 31 to 61%; OzNet, transfer from USCRN 1 to 41%; USCRN, cross-validation 33 to 43%. Alerts flipped by RFI on 1.3 to 9.4% of contaminated overpasses at severity P90 (USCRN, cross-validation) | not tested |
| H6 | RQ4 | descriptive (no formal test); classes with fewer than 5 stations descriptive only | USCRN, tree models on the three radar feature sets: grassland (61 stations): damage 0.02 to 0.32 (10^-3 m³/m³); shrubland (5 stations): damage 0.06 to 1.39 (10^-3 m³/m³); bare or sparse (5 stations): damage 0.15 to 1.52 (10^-3 m³/m³); cropland (3 stations): damage 0.23 to 2.10 (10^-3 m³/m³); other (2 stations): damage 0.12 to 1.34 (10^-3 m³/m³) | not tested |

## T12b. Every test in the final Holm family (116 tests)

CSV: `results/aggregate/T12_v2_hypotheses_tests.csv`

| Hypothesis | Research question | Evaluation | Feature set | Model | Test | Estimate [95% station bootstrap interval] | Quantity | p (one-sided Wilcoxon) | Holm-adjusted p (116 tests) | Significant at 0.05 after Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Gradient boosting | Slope of damage over severity levels > 0 | 0.241 [0.100, 0.386] | mean station slope of damage (10^-3 m³/m³ per level) | 0.002 | 0.092 | no |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Gradient boosting | Slope of damage over extent levels > 0 | 0.232 [0.087, 0.377] | mean station slope of damage (10^-3 m³/m³ per level) | 0.002 | 0.125 | no |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Random forest | Slope of damage over severity levels > 0 | 0.175 [0.069, 0.277] | mean station slope of damage (10^-3 m³/m³ per level) | 0.003 | 0.137 | no |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Random forest | Slope of damage over extent levels > 0 | 0.169 [0.066, 0.274] | mean station slope of damage (10^-3 m³/m³ per level) | 0.004 | 0.174 | no |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Slope of damage over severity levels > 0 | 0.142 [0.052, 0.233] | mean station slope of damage (10^-3 m³/m³ per level) | 0.005 | 0.242 | no |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Slope of damage over extent levels > 0 | 0.138 [0.046, 0.234] | mean station slope of damage (10^-3 m³/m³ per level) | 0.006 | 0.275 | no |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Ridge regression | Slope of damage over severity levels > 0 | 0.033 [0.015, 0.052] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.016 | yes |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Ridge regression | Slope of damage over extent levels > 0 | 0.032 [0.014, 0.049] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.014 | yes |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Inner-selected model | Slope of damage over severity levels > 0 | 0.033 [0.013, 0.051] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.016 | yes |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | Inner-selected model | Slope of damage over extent levels > 0 | 0.032 [0.014, 0.049] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.014 | yes |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | XGBoost | Slope of damage over severity levels > 0 | 0.290 [0.136, 0.447] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.030 | yes |
| H1 | RQ2 | USCRN, cross-validation | Without rain features | XGBoost | Slope of damage over extent levels > 0 | 0.289 [0.135, 0.439] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.031 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Slope of damage over severity levels > 0 | 0.151 [0.075, 0.225] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.013 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Slope of damage over extent levels > 0 | 0.143 [0.065, 0.222] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.031 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest | Slope of damage over severity levels > 0 | 0.116 [0.059, 0.176] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.004 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest | Slope of damage over extent levels > 0 | 0.115 [0.057, 0.177] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.009 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Slope of damage over severity levels > 0 | 0.111 [0.065, 0.161] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | < 0.001 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Slope of damage over extent levels > 0 | 0.111 [0.064, 0.160] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.001 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Ridge regression | Slope of damage over severity levels > 0 | 0.031 [0.000, 0.062] | mean station slope of damage (10^-3 m³/m³ per level) | 0.032 | 1.000 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Ridge regression | Slope of damage over extent levels > 0 | 0.032 [-0.003, 0.065] | mean station slope of damage (10^-3 m³/m³ per level) | 0.038 | 1.000 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Inner-selected model | Slope of damage over severity levels > 0 | 0.031 [0.000, 0.062] | mean station slope of damage (10^-3 m³/m³ per level) | 0.032 | 1.000 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | Inner-selected model | Slope of damage over extent levels > 0 | 0.032 [-0.002, 0.066] | mean station slope of damage (10^-3 m³/m³ per level) | 0.038 | 1.000 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | XGBoost | Slope of damage over severity levels > 0 | 0.195 [0.111, 0.283] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.003 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter | XGBoost | Slope of damage over extent levels > 0 | 0.190 [0.101, 0.281] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.008 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Slope of damage over severity levels > 0 | 0.180 [0.089, 0.275] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.023 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Slope of damage over extent levels > 0 | 0.171 [0.079, 0.265] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.042 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Slope of damage over severity levels > 0 | 0.153 [0.079, 0.229] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.014 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Slope of damage over extent levels > 0 | 0.152 [0.080, 0.227] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.011 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Slope of damage over severity levels > 0 | 0.130 [0.072, 0.191] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.002 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Slope of damage over extent levels > 0 | 0.130 [0.071, 0.189] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.002 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | Slope of damage over severity levels > 0 | 0.047 [0.011, 0.082] | mean station slope of damage (10^-3 m³/m³ per level) | 0.005 | 0.240 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | Slope of damage over extent levels > 0 | 0.048 [0.008, 0.084] | mean station slope of damage (10^-3 m³/m³ per level) | 0.006 | 0.285 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | Slope of damage over severity levels > 0 | 0.054 [0.014, 0.092] | mean station slope of damage (10^-3 m³/m³ per level) | 0.002 | 0.093 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | Slope of damage over extent levels > 0 | 0.056 [0.014, 0.096] | mean station slope of damage (10^-3 m³/m³ per level) | 0.002 | 0.121 | no |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Slope of damage over severity levels > 0 | 0.211 [0.104, 0.318] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.016 | yes |
| H1 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Slope of damage over extent levels > 0 | 0.203 [0.094, 0.314] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | 0.031 | yes |
| H1 | RQ2 | USCRN, cross-validation | Change detection (VV only) | Change detection | Slope of damage over severity levels > 0 | 0.097 [0.072, 0.124] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | < 0.001 | yes |
| H1 | RQ2 | USCRN, cross-validation | Change detection (VV only) | Change detection | Slope of damage over extent levels > 0 | 0.091 [0.068, 0.115] | mean station slope of damage (10^-3 m³/m³ per level) | < 0.001 | < 0.001 | yes |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | Random forest | Selected detector recovers more than rolling z-score (detect and fill) | -0.819 [-2.663, 0.988] | mean recovery difference (10^-3 m³/m³) | 0.802 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | Random forest | Selected detector recovers more than rolling z-score (detect and discard) | 5.131 [2.769, 7.748] | mean recovery difference (10^-3 m³/m³) | < 0.001 | 0.006 | yes |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | XGBoost | Selected detector recovers more than rolling z-score (detect and fill) | -0.349 [-2.641, 1.839] | mean recovery difference (10^-3 m³/m³) | 0.551 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | XGBoost | Selected detector recovers more than rolling z-score (detect and discard) | 6.318 [4.274, 8.572] | mean recovery difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | Gradient boosting | Selected detector recovers more than rolling z-score (detect and fill) | -0.943 [-2.986, 1.103] | mean recovery difference (10^-3 m³/m³) | 0.799 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | Gradient boosting | Selected detector recovers more than rolling z-score (detect and discard) | 5.692 [3.622, 7.893] | mean recovery difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Selected detector recovers more than rolling z-score (detect and fill) | -0.964 [-2.678, 0.649] | mean recovery difference (10^-3 m³/m³) | 0.852 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Selected detector recovers more than rolling z-score (detect and discard) | 5.099 [2.759, 7.631] | mean recovery difference (10^-3 m³/m³) | < 0.001 | 0.005 | yes |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest | Selected detector recovers more than rolling z-score (detect and fill) | -1.611 [-2.874, -0.381] | mean recovery difference (10^-3 m³/m³) | 0.996 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest | Selected detector recovers more than rolling z-score (detect and discard) | 4.739 [2.090, 7.503] | mean recovery difference (10^-3 m³/m³) | 0.001 | 0.072 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | XGBoost | Selected detector recovers more than rolling z-score (detect and fill) | -1.772 [-3.156, -0.401] | mean recovery difference (10^-3 m³/m³) | 0.988 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | XGBoost | Selected detector recovers more than rolling z-score (detect and discard) | 4.924 [2.352, 7.725] | mean recovery difference (10^-3 m³/m³) | < 0.001 | 0.051 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Selected detector recovers more than rolling z-score (detect and fill) | -1.451 [-2.861, -0.028] | mean recovery difference (10^-3 m³/m³) | 0.977 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Selected detector recovers more than rolling z-score (detect and discard) | 5.435 [2.793, 8.251] | mean recovery difference (10^-3 m³/m³) | < 0.001 | 0.042 | yes |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Selected detector recovers more than rolling z-score (detect and fill) | -1.786 [-2.903, -0.635] | mean recovery difference (10^-3 m³/m³) | 0.998 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Selected detector recovers more than rolling z-score (detect and discard) | 4.857 [2.344, 7.565] | mean recovery difference (10^-3 m³/m³) | < 0.001 | 0.043 | yes |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Selected detector recovers more than rolling z-score (detect and fill) | -2.829 [-4.443, -1.141] | mean recovery difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Selected detector recovers more than rolling z-score (detect and discard) | 4.113 [1.630, 6.787] | mean recovery difference (10^-3 m³/m³) | 0.003 | 0.169 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Selected detector recovers more than rolling z-score (detect and fill) | -2.358 [-4.095, -0.583] | mean recovery difference (10^-3 m³/m³) | 0.990 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Selected detector recovers more than rolling z-score (detect and discard) | 4.592 [1.995, 7.441] | mean recovery difference (10^-3 m³/m³) | 0.003 | 0.167 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Selected detector recovers more than rolling z-score (detect and fill) | -1.736 [-3.323, -0.108] | mean recovery difference (10^-3 m³/m³) | 0.981 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Selected detector recovers more than rolling z-score (detect and discard) | 5.365 [2.709, 8.223] | mean recovery difference (10^-3 m³/m³) | < 0.001 | 0.021 | yes |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Selected detector recovers more than rolling z-score (detect and fill) | -2.858 [-4.424, -1.339] | mean recovery difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Selected detector recovers more than rolling z-score (detect and discard) | 4.454 [2.042, 7.087] | mean recovery difference (10^-3 m³/m³) | 0.001 | 0.075 | no |
| H3 | RQ3 | USCRN, cross-validation | Change detection (VV only) | Change detection | Selected detector recovers more than rolling z-score (detect and fill) | -6.149 [-7.976, -4.329] | mean recovery difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H3 | RQ3 | USCRN, cross-validation | Change detection (VV only) | Change detection | Selected detector recovers more than rolling z-score (detect and discard) | 0.136 [-3.121, 3.403] | mean recovery difference (10^-3 m³/m³) | 0.471 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | Random forest | Consecutive block damage > random-overpass damage | 0.061 [-0.078, 0.205] | mean damage difference (10^-3 m³/m³) | 0.281 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | Random forest | Whole station damage > random-overpass damage | 0.065 [-0.052, 0.186] | mean damage difference (10^-3 m³/m³) | 0.370 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | XGBoost | Consecutive block damage > random-overpass damage | 0.029 [-0.121, 0.174] | mean damage difference (10^-3 m³/m³) | 0.531 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | XGBoost | Whole station damage > random-overpass damage | 0.025 [-0.164, 0.222] | mean damage difference (10^-3 m³/m³) | 0.535 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | Gradient boosting | Consecutive block damage > random-overpass damage | 0.077 [-0.051, 0.213] | mean damage difference (10^-3 m³/m³) | 0.217 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | Gradient boosting | Whole station damage > random-overpass damage | 0.060 [-0.095, 0.224] | mean damage difference (10^-3 m³/m³) | 0.317 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Consecutive block damage > random-overpass damage | 0.053 [-0.063, 0.176] | mean damage difference (10^-3 m³/m³) | 0.222 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Whole station damage > random-overpass damage | 0.059 [-0.042, 0.169] | mean damage difference (10^-3 m³/m³) | 0.388 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest | Consecutive block damage > random-overpass damage | 0.110 [-0.060, 0.278] | mean damage difference (10^-3 m³/m³) | 0.104 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest | Whole station damage > random-overpass damage | -0.725 [-1.045, -0.421] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | XGBoost | Consecutive block damage > random-overpass damage | 0.046 [-0.141, 0.234] | mean damage difference (10^-3 m³/m³) | 0.422 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | XGBoost | Whole station damage > random-overpass damage | -1.092 [-1.533, -0.678] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Consecutive block damage > random-overpass damage | -0.031 [-0.228, 0.161] | mean damage difference (10^-3 m³/m³) | 0.614 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Whole station damage > random-overpass damage | -0.925 [-1.269, -0.573] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Consecutive block damage > random-overpass damage | 0.068 [-0.065, 0.200] | mean damage difference (10^-3 m³/m³) | 0.170 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Whole station damage > random-overpass damage | -0.696 [-1.000, -0.408] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Consecutive block damage > random-overpass damage | -0.253 [-0.558, 0.052] | mean damage difference (10^-3 m³/m³) | 0.880 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Whole station damage > random-overpass damage | -1.061 [-1.523, -0.599] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Consecutive block damage > random-overpass damage | -0.532 [-0.950, -0.124] | mean damage difference (10^-3 m³/m³) | 0.987 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Whole station damage > random-overpass damage | -1.425 [-2.021, -0.843] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Consecutive block damage > random-overpass damage | -0.473 [-0.860, -0.096] | mean damage difference (10^-3 m³/m³) | 0.986 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Whole station damage > random-overpass damage | -1.218 [-1.720, -0.732] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Consecutive block damage > random-overpass damage | -0.195 [-0.443, 0.045] | mean damage difference (10^-3 m³/m³) | 0.856 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Whole station damage > random-overpass damage | -0.923 [-1.317, -0.531] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H2 | RQ2 | USCRN, cross-validation | Change detection (VV only) | Change detection | Consecutive block damage > random-overpass damage | 0.248 [0.055, 0.438] | mean damage difference (10^-3 m³/m³) | 0.004 | 0.187 | no |
| H2 | RQ2 | USCRN, cross-validation | Change detection (VV only) | Change detection | Whole station damage > random-overpass damage | -0.715 [-0.915, -0.529] | mean damage difference (10^-3 m³/m³) | 1.000 | 1.000 | no |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | Random forest | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 0.840 [0.453, 1.258] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | 0.003 | yes |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | Random forest | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 0.826 [0.454, 1.253] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | 0.004 | yes |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | XGBoost | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.108 [0.736, 1.508] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | XGBoost | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.080 [0.712, 1.483] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | Gradient boosting | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.063 [0.722, 1.454] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | Gradient boosting | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.043 [0.694, 1.440] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 0.785 [0.458, 1.158] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Without rain features | Random forest (tuned) | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 0.773 [0.453, 1.156] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.088 [0.616, 1.608] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.079 [0.612, 1.605] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | XGBoost | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.243 [0.722, 1.800] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | XGBoost | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.251 [0.742, 1.817] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.015 [0.561, 1.499] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | Gradient boosting | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.021 [0.562, 1.534] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.065 [0.618, 1.541] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter | Random forest (tuned) | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.054 [0.611, 1.527] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.480 [0.935, 2.032] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.470 [0.960, 2.045] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.606 [1.049, 2.210] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | XGBoost | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.576 [1.039, 2.212] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.331 [0.809, 1.865] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.338 [0.841, 1.874] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 1.428 [0.908, 1.976] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 1.421 [0.914, 1.996] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Change detection (VV only) | Change detection | Image-domain suppression (scaled) with U-Net (baseline) better than detect and fill with rolling z-score | 2.401 [1.559, 3.330] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |
| H4 | RQ3 | USCRN, cross-validation | Change detection (VV only) | Change detection | Image-domain suppression (scaled) with STFT mask better than detect and fill with rolling z-score | 2.399 [1.557, 3.325] | mean RMSE difference (10^-3 m³/m³) | < 0.001 | < 0.001 | yes |

## T13. Image-domain comparison on RFI-Patch (both test scenes). RFI-Patch holds one copied interference pattern; the U-Net run is an implementation replication of the baseline, not a reproduction.

CSV: `results/aggregate/T13_image_comparison.csv`

| Signal-to-interference ratio (dB) | Suppressor | Maps | PSNR before (dB) | PSNR after (dB) | SSIM before | SSIM after | Leftover RFI power before (dB) | Leftover RFI power after (dB) | Power remaining factor |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Oracle (true flags) | 2048 | 23.07 | 16.41 | 0.936 | 0.570 | -2.5 | -0.8 | 1.50155 |
| 0 | STFT mask | 2048 | 23.07 | 29.12 | 0.936 | 0.940 | -2.5 | -12.9 | 0.09223 |
| 0 | U-Net (baseline) | 2048 | 23.07 | 43.68 | 0.936 | 0.994 | -2.5 | -28.3 | 0.00263 |
| 0 | Rolling z-score | 2048 | 23.07 | 22.88 | 0.936 | 0.929 | -2.5 | -2.3 | 1.04805 |
| -10 | Oracle (true flags) | 2048 | 19.96 | 16.41 | 0.862 | 0.570 | 8.1 | -0.8 | 0.12907 |
| -10 | STFT mask | 2048 | 19.96 | 25.91 | 0.862 | 0.875 | 8.1 | -9.4 | 0.01756 |
| -10 | U-Net (baseline) | 2048 | 19.96 | 41.92 | 0.862 | 0.990 | 8.1 | -26.5 | 0.00035 |
| -10 | Rolling z-score | 2048 | 19.96 | 19.94 | 0.862 | 0.860 | 8.1 | 8.1 | 0.99013 |
| -20 | Oracle (true flags) | 2048 | 17.16 | 16.41 | 0.679 | 0.570 | 18.2 | -0.8 | 0.01256 |
| -20 | STFT mask | 2048 | 17.16 | 20.82 | 0.679 | 0.699 | 18.2 | -3.8 | 0.00630 |
| -20 | U-Net (baseline) | 2048 | 17.16 | 39.21 | 0.679 | 0.981 | 18.2 | -24.0 | 0.00006 |
| -20 | Rolling z-score | 2048 | 17.16 | 17.18 | 0.679 | 0.679 | 18.2 | 18.2 | 0.98699 |
| -30 | Oracle (true flags) | 2048 | 13.70 | 16.41 | 0.403 | 0.570 | 27.9 | -0.8 | 0.00137 |
| -30 | STFT mask | 2048 | 13.70 | 15.53 | 0.403 | 0.433 | 27.9 | 4.2 | 0.00431 |
| -30 | U-Net (baseline) | 2048 | 13.70 | 34.23 | 0.403 | 0.946 | 27.9 | -20.1 | 0.00002 |
| -30 | Rolling z-score | 2048 | 13.70 | 13.74 | 0.403 | 0.405 | 27.9 | 27.8 | 0.98700 |

## T14a (appendix). All soil moisture models, outer evaluation

CSV: `results/aggregate/T14a_models.csv`

| Evaluation | Feature set | Model | Outer RMSE, clean input (m³/m³) | Outer RMSE, RFI (m³/m³) | Damage [95% interval] (10^-3 m³/m³) | Damage significant | Inner-selected in folds (share) |
|---|---|---|---|---|---|---|---|
| OzNet, cross-validation | Without rain features | Gradient boosting | 0.0780 | 0.0779 | -0.126 [-0.381, 0.144] | no | 0.4 |
| OzNet, cross-validation | Without rain features | Random forest | 0.0790 | 0.0788 | -0.134 [-0.370, 0.154] | no | 0.0 |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | 0.0768 | 0.0768 | -0.036 [-0.223, 0.150] | no | 0.4 |
| OzNet, cross-validation | Without rain features | Ridge regression | 0.0779 | 0.0779 | 0.063 [-0.098, 0.247] | no | 0.2 |
| OzNet, cross-validation | Without rain features | Inner-selected model | 0.0814 | 0.0813 | -0.088 [-0.271, 0.128] | no | per-fold choice |
| OzNet, cross-validation | Without rain features | XGBoost | 0.0775 | 0.0774 | -0.156 [-0.459, 0.204] | no | 0.0 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | 0.0695 | 0.0698 | 0.264 [0.072, 0.428] | yes | 0.2 |
| OzNet, cross-validation | Relative backscatter | Random forest | 0.0712 | 0.0713 | 0.097 [-0.011, 0.197] | no | 0.0 |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | 0.0701 | 0.0701 | 0.032 [-0.069, 0.135] | no | 0.2 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | 0.0725 | 0.0726 | 0.050 [0.004, 0.091] | yes | 0.0 |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | 0.0676 | 0.0677 | 0.094 [-0.068, 0.249] | no | per-fold choice |
| OzNet, cross-validation | Relative backscatter | XGBoost | 0.0649 | 0.0651 | 0.188 [0.007, 0.337] | yes | 0.6 |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | 0.0701 | 0.0702 | 0.139 [-0.225, 0.462] | no | 0.2 |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | 0.0715 | 0.0715 | 0.051 [-0.073, 0.161] | no | 0.0 |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | 0.0704 | 0.0705 | 0.052 [-0.066, 0.155] | no | 0.4 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | 0.0713 | 0.0714 | 0.084 [0.046, 0.124] | yes | 0.0 |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | 0.0691 | 0.0693 | 0.148 [-0.020, 0.336] | no | per-fold choice |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | 0.0681 | 0.0683 | 0.178 [-0.068, 0.440] | no | 0.4 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | 0.0806 | 0.0807 | 0.111 [0.069, 0.162] | yes | 0.0 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | 0.1358 | 0.1371 | 1.250 [0.911, 1.546] | yes | 0.0 |
| OzNet, transfer from USCRN | Without rain features | Random forest | 0.1418 | 0.1429 | 1.096 [0.702, 1.507] | yes | 0.0 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | 0.1389 | 0.1399 | 0.957 [0.579, 1.326] | yes | 0.0 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | 0.0915 | 0.0915 | 0.027 [0.024, 0.031] | yes | 1.0 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | 0.0915 | 0.0915 | 0.027 [0.024, 0.031] | yes | per-fold choice |
| OzNet, transfer from USCRN | Without rain features | XGBoost | 0.1472 | 0.1484 | 1.215 [0.860, 1.558] | yes | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | 0.1187 | 0.1193 | 0.568 [0.228, 0.947] | yes | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | 0.1178 | 0.1180 | 0.232 [0.066, 0.405] | yes | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | 0.1154 | 0.1156 | 0.184 [0.044, 0.335] | yes | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | 0.0836 | 0.0837 | 0.154 [-0.002, 0.339] | no | 1.0 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | 0.0836 | 0.0837 | 0.154 [-0.001, 0.332] | no | per-fold choice |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | 0.1289 | 0.1295 | 0.588 [0.207, 1.045] | yes | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | 0.1131 | 0.1137 | 0.563 [0.235, 0.872] | yes | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | 0.1121 | 0.1123 | 0.167 [-0.022, 0.386] | no | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | 0.1124 | 0.1125 | 0.119 [-0.027, 0.295] | no | 0.0 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | 0.0890 | 0.0892 | 0.171 [-0.075, 0.459] | no | 1.0 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | 0.0890 | 0.0892 | 0.171 [-0.076, 0.461] | no | per-fold choice |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | 0.1230 | 0.1237 | 0.641 [0.127, 1.143] | yes | 0.0 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | 0.0847 | 0.0848 | 0.102 [0.061, 0.159] | yes | 0.0 |
| USCRN, cross-validation | Without rain features | Gradient boosting | 0.1112 | 0.1117 | 0.456 [0.068, 0.810] | yes | 0.0 |
| USCRN, cross-validation | Without rain features | Random forest | 0.1137 | 0.1139 | 0.257 [-0.036, 0.563] | no | 0.0 |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | 0.1129 | 0.1131 | 0.219 [-0.031, 0.487] | no | 0.0 |
| USCRN, cross-validation | Without rain features | Ridge regression | 0.1007 | 0.1008 | 0.037 [-0.021, 0.088] | no | 1.0 |
| USCRN, cross-validation | Without rain features | Inner-selected model | 0.1007 | 0.1008 | 0.037 [-0.019, 0.090] | no | per-fold choice |
| USCRN, cross-validation | Without rain features | XGBoost | 0.1126 | 0.1132 | 0.537 [0.136, 0.903] | yes | 0.0 |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | 0.1177 | 0.1179 | 0.200 [-0.024, 0.457] | no | 0.0 |
| USCRN, cross-validation | Relative backscatter | Random forest | 0.1103 | 0.1105 | 0.188 [0.033, 0.356] | yes | 0.0 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | 0.1074 | 0.1076 | 0.180 [0.041, 0.329] | yes | 0.0 |
| USCRN, cross-validation | Relative backscatter | Ridge regression | 0.0998 | 0.0998 | 0.034 [-0.049, 0.122] | no | 1.0 |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | 0.0998 | 0.0998 | 0.034 [-0.050, 0.117] | no | per-fold choice |
| USCRN, cross-validation | Relative backscatter | XGBoost | 0.1198 | 0.1201 | 0.274 [0.022, 0.551] | yes | 0.0 |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | 0.1145 | 0.1147 | 0.219 [-0.010, 0.455] | no | 0.0 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | 0.1071 | 0.1074 | 0.227 [0.041, 0.421] | yes | 0.0 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | 0.1051 | 0.1052 | 0.180 [0.027, 0.343] | yes | 0.2 |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | 0.0996 | 0.0996 | 0.061 [-0.025, 0.151] | no | 0.8 |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | 0.1004 | 0.1005 | 0.074 [-0.014, 0.168] | no | per-fold choice |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | 0.1164 | 0.1168 | 0.328 [0.043, 0.612] | yes | 0.0 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | 0.1269 | 0.1270 | 0.091 [0.061, 0.125] | yes | 0.0 |

## T14b (appendix). All detectors, detection quality by severity

CSV: `results/aggregate/T14b_detectors.csv`

| Evaluation | Detector | Severity level | Precision | Recall | False alarm rate | Harmonic mean of precision and recall | Inner selection |
|---|---|---|---|---|---|---|---|
| OzNet, cross-validation | Gradient boosted classifier | P10 | 0.192 | 0.792 | 0.776 | 0.309 |  |
| OzNet, cross-validation | Gradient boosted classifier | P25 | 0.194 | 0.799 | 0.776 | 0.312 |  |
| OzNet, cross-validation | Gradient boosted classifier | P50 | 0.198 | 0.819 | 0.771 | 0.318 |  |
| OzNet, cross-validation | Gradient boosted classifier | P75 | 0.201 | 0.831 | 0.768 | 0.324 |  |
| OzNet, cross-validation | Gradient boosted classifier | P90 | 0.206 | 0.850 | 0.763 | 0.331 |  |
| OzNet, cross-validation | Logistic regression | P10 | 0.189 | 0.993 | 0.992 | 0.317 |  |
| OzNet, cross-validation | Logistic regression | P25 | 0.190 | 0.993 | 0.991 | 0.318 |  |
| OzNet, cross-validation | Logistic regression | P50 | 0.189 | 0.994 | 0.991 | 0.317 |  |
| OzNet, cross-validation | Logistic regression | P75 | 0.189 | 0.994 | 0.990 | 0.318 |  |
| OzNet, cross-validation | Logistic regression | P90 | 0.189 | 0.995 | 0.990 | 0.318 |  |
| OzNet, cross-validation | Oracle (true flags) | P10 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, cross-validation | Oracle (true flags) | P25 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, cross-validation | Oracle (true flags) | P50 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, cross-validation | Oracle (true flags) | P75 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, cross-validation | Oracle (true flags) | P90 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, cross-validation | Random forest classifier | P10 | 0.192 | 0.794 | 0.779 | 0.309 |  |
| OzNet, cross-validation | Random forest classifier | P25 | 0.193 | 0.797 | 0.778 | 0.311 |  |
| OzNet, cross-validation | Random forest classifier | P50 | 0.196 | 0.815 | 0.774 | 0.317 |  |
| OzNet, cross-validation | Random forest classifier | P75 | 0.200 | 0.829 | 0.770 | 0.323 |  |
| OzNet, cross-validation | Random forest classifier | P90 | 0.204 | 0.844 | 0.768 | 0.328 |  |
| OzNet, cross-validation | Selected detector | P10 | 0.190 | 0.877 | 0.870 | 0.312 | Gradient boosted classifier in 3 folds, Random forest classifier in 2 folds |
| OzNet, cross-validation | Selected detector | P25 | 0.192 | 0.882 | 0.869 | 0.315 | Gradient boosted classifier in 3 folds, Random forest classifier in 2 folds |
| OzNet, cross-validation | Selected detector | P50 | 0.193 | 0.894 | 0.865 | 0.318 | Gradient boosted classifier in 3 folds, Random forest classifier in 2 folds |
| OzNet, cross-validation | Selected detector | P75 | 0.196 | 0.902 | 0.862 | 0.321 | Gradient boosted classifier in 3 folds, Random forest classifier in 2 folds |
| OzNet, cross-validation | Selected detector | P90 | 0.198 | 0.911 | 0.859 | 0.325 | Gradient boosted classifier in 3 folds, Random forest classifier in 2 folds |
| OzNet, cross-validation | Rolling z-score | P10 | 0.198 | 0.076 | 0.071 | 0.109 |  |
| OzNet, cross-validation | Rolling z-score | P25 | 0.207 | 0.079 | 0.070 | 0.114 |  |
| OzNet, cross-validation | Rolling z-score | P50 | 0.228 | 0.086 | 0.068 | 0.125 |  |
| OzNet, cross-validation | Rolling z-score | P75 | 0.243 | 0.091 | 0.066 | 0.132 |  |
| OzNet, cross-validation | Rolling z-score | P90 | 0.263 | 0.095 | 0.062 | 0.140 |  |
| OzNet, cross-validation | Rolling z-score (tuned) | P10 | 0.197 | 0.187 | 0.178 | 0.192 |  |
| OzNet, cross-validation | Rolling z-score (tuned) | P25 | 0.203 | 0.192 | 0.176 | 0.198 |  |
| OzNet, cross-validation | Rolling z-score (tuned) | P50 | 0.222 | 0.210 | 0.171 | 0.216 |  |
| OzNet, cross-validation | Rolling z-score (tuned) | P75 | 0.238 | 0.224 | 0.167 | 0.231 |  |
| OzNet, cross-validation | Rolling z-score (tuned) | P90 | 0.257 | 0.241 | 0.162 | 0.249 |  |
| OzNet, transfer from USCRN | Gradient boosted classifier | P10 | 0.196 | 0.424 | 0.406 | 0.268 |  |
| OzNet, transfer from USCRN | Gradient boosted classifier | P25 | 0.199 | 0.431 | 0.405 | 0.272 |  |
| OzNet, transfer from USCRN | Gradient boosted classifier | P50 | 0.213 | 0.466 | 0.399 | 0.293 |  |
| OzNet, transfer from USCRN | Gradient boosted classifier | P75 | 0.225 | 0.490 | 0.395 | 0.308 |  |
| OzNet, transfer from USCRN | Gradient boosted classifier | P90 | 0.240 | 0.524 | 0.388 | 0.329 |  |
| OzNet, transfer from USCRN | Logistic regression | P10 | 0.190 | 0.986 | 0.983 | 0.318 |  |
| OzNet, transfer from USCRN | Logistic regression | P25 | 0.190 | 0.987 | 0.983 | 0.318 |  |
| OzNet, transfer from USCRN | Logistic regression | P50 | 0.190 | 0.990 | 0.982 | 0.319 |  |
| OzNet, transfer from USCRN | Logistic regression | P75 | 0.191 | 0.991 | 0.982 | 0.320 |  |
| OzNet, transfer from USCRN | Logistic regression | P90 | 0.191 | 0.992 | 0.982 | 0.320 |  |
| OzNet, transfer from USCRN | Oracle (true flags) | P10 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, transfer from USCRN | Oracle (true flags) | P25 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, transfer from USCRN | Oracle (true flags) | P50 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, transfer from USCRN | Oracle (true flags) | P75 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, transfer from USCRN | Oracle (true flags) | P90 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| OzNet, transfer from USCRN | Random forest classifier | P10 | 0.197 | 0.485 | 0.462 | 0.280 |  |
| OzNet, transfer from USCRN | Random forest classifier | P25 | 0.199 | 0.490 | 0.461 | 0.283 |  |
| OzNet, transfer from USCRN | Random forest classifier | P50 | 0.213 | 0.529 | 0.453 | 0.304 |  |
| OzNet, transfer from USCRN | Random forest classifier | P75 | 0.224 | 0.554 | 0.447 | 0.319 |  |
| OzNet, transfer from USCRN | Random forest classifier | P90 | 0.239 | 0.591 | 0.440 | 0.340 |  |
| OzNet, transfer from USCRN | Selected detector | P10 | 0.197 | 0.485 | 0.462 | 0.280 | Random forest classifier in 1 fold |
| OzNet, transfer from USCRN | Selected detector | P25 | 0.199 | 0.490 | 0.461 | 0.283 | Random forest classifier in 1 fold |
| OzNet, transfer from USCRN | Selected detector | P50 | 0.213 | 0.529 | 0.453 | 0.304 | Random forest classifier in 1 fold |
| OzNet, transfer from USCRN | Selected detector | P75 | 0.224 | 0.554 | 0.447 | 0.319 | Random forest classifier in 1 fold |
| OzNet, transfer from USCRN | Selected detector | P90 | 0.239 | 0.591 | 0.440 | 0.340 | Random forest classifier in 1 fold |
| OzNet, transfer from USCRN | Rolling z-score | P10 | 0.200 | 0.076 | 0.071 | 0.110 |  |
| OzNet, transfer from USCRN | Rolling z-score | P25 | 0.206 | 0.078 | 0.070 | 0.113 |  |
| OzNet, transfer from USCRN | Rolling z-score | P50 | 0.227 | 0.086 | 0.068 | 0.124 |  |
| OzNet, transfer from USCRN | Rolling z-score | P75 | 0.241 | 0.089 | 0.066 | 0.130 |  |
| OzNet, transfer from USCRN | Rolling z-score | P90 | 0.264 | 0.095 | 0.062 | 0.140 |  |
| OzNet, transfer from USCRN | Rolling z-score (tuned) | P10 | 0.198 | 0.188 | 0.178 | 0.193 |  |
| OzNet, transfer from USCRN | Rolling z-score (tuned) | P25 | 0.203 | 0.192 | 0.176 | 0.197 |  |
| OzNet, transfer from USCRN | Rolling z-score (tuned) | P50 | 0.221 | 0.208 | 0.171 | 0.214 |  |
| OzNet, transfer from USCRN | Rolling z-score (tuned) | P75 | 0.238 | 0.224 | 0.167 | 0.231 |  |
| OzNet, transfer from USCRN | Rolling z-score (tuned) | P90 | 0.259 | 0.242 | 0.161 | 0.250 |  |
| USCRN, cross-validation | Gradient boosted classifier | P10 | 0.198 | 0.557 | 0.525 | 0.292 |  |
| USCRN, cross-validation | Gradient boosted classifier | P25 | 0.203 | 0.572 | 0.521 | 0.300 |  |
| USCRN, cross-validation | Gradient boosted classifier | P50 | 0.221 | 0.622 | 0.510 | 0.326 |  |
| USCRN, cross-validation | Gradient boosted classifier | P75 | 0.234 | 0.661 | 0.503 | 0.346 |  |
| USCRN, cross-validation | Gradient boosted classifier | P90 | 0.250 | 0.708 | 0.494 | 0.370 |  |
| USCRN, cross-validation | Logistic regression | P10 | 0.193 | 0.757 | 0.738 | 0.307 |  |
| USCRN, cross-validation | Logistic regression | P25 | 0.195 | 0.764 | 0.736 | 0.310 |  |
| USCRN, cross-validation | Logistic regression | P50 | 0.200 | 0.788 | 0.732 | 0.319 |  |
| USCRN, cross-validation | Logistic regression | P75 | 0.204 | 0.805 | 0.729 | 0.326 |  |
| USCRN, cross-validation | Logistic regression | P90 | 0.210 | 0.827 | 0.725 | 0.335 |  |
| USCRN, cross-validation | Oracle (true flags) | P10 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| USCRN, cross-validation | Oracle (true flags) | P25 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| USCRN, cross-validation | Oracle (true flags) | P50 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| USCRN, cross-validation | Oracle (true flags) | P75 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| USCRN, cross-validation | Oracle (true flags) | P90 | 1.000 | 1.000 | 0.000 | 1.000 |  |
| USCRN, cross-validation | Random forest classifier | P10 | 0.204 | 0.498 | 0.453 | 0.289 |  |
| USCRN, cross-validation | Random forest classifier | P25 | 0.211 | 0.517 | 0.449 | 0.300 |  |
| USCRN, cross-validation | Random forest classifier | P50 | 0.237 | 0.583 | 0.435 | 0.337 |  |
| USCRN, cross-validation | Random forest classifier | P75 | 0.256 | 0.631 | 0.426 | 0.365 |  |
| USCRN, cross-validation | Random forest classifier | P90 | 0.279 | 0.689 | 0.415 | 0.397 |  |
| USCRN, cross-validation | Selected detector | P10 | 0.204 | 0.498 | 0.453 | 0.289 | Random forest classifier in 5 folds |
| USCRN, cross-validation | Selected detector | P25 | 0.211 | 0.517 | 0.449 | 0.300 | Random forest classifier in 5 folds |
| USCRN, cross-validation | Selected detector | P50 | 0.237 | 0.583 | 0.435 | 0.337 | Random forest classifier in 5 folds |
| USCRN, cross-validation | Selected detector | P75 | 0.256 | 0.631 | 0.426 | 0.365 | Random forest classifier in 5 folds |
| USCRN, cross-validation | Selected detector | P90 | 0.279 | 0.689 | 0.415 | 0.397 | Random forest classifier in 5 folds |
| USCRN, cross-validation | Rolling z-score | P10 | 0.208 | 0.051 | 0.045 | 0.082 |  |
| USCRN, cross-validation | Rolling z-score | P25 | 0.220 | 0.054 | 0.045 | 0.087 |  |
| USCRN, cross-validation | Rolling z-score | P50 | 0.259 | 0.063 | 0.042 | 0.101 |  |
| USCRN, cross-validation | Rolling z-score | P75 | 0.293 | 0.071 | 0.040 | 0.115 |  |
| USCRN, cross-validation | Rolling z-score | P90 | 0.344 | 0.086 | 0.038 | 0.137 |  |
| USCRN, cross-validation | Rolling z-score (tuned) | P10 | 0.208 | 0.157 | 0.139 | 0.179 |  |
| USCRN, cross-validation | Rolling z-score (tuned) | P25 | 0.219 | 0.165 | 0.137 | 0.188 |  |
| USCRN, cross-validation | Rolling z-score (tuned) | P50 | 0.257 | 0.195 | 0.131 | 0.222 |  |
| USCRN, cross-validation | Rolling z-score (tuned) | P75 | 0.286 | 0.218 | 0.126 | 0.248 |  |
| USCRN, cross-validation | Rolling z-score (tuned) | P90 | 0.325 | 0.250 | 0.121 | 0.283 |  |

## T14c (appendix). Recovery for every model, detector and method (damage significance flags kept)

CSV: `results/aggregate/T14c_recovery.csv`

| Evaluation | Feature set | Model | Role | Method | Detector | Damage (10^-3 m³/m³) | Damage significant | Recovery [95% interval] (10^-3 m³/m³) | Share of damage recovered |
|---|---|---|---|---|---|---|---|---|---|
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | -0.126 | no | -1.217 [-7.271, 4.993] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Logistic regression | -0.126 | no | -0.562 [-3.445, 2.494] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Oracle (true flags) | -0.126 | no | -0.565 [-1.221, 0.163] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Random forest classifier | -0.126 | no | -0.557 [-5.007, 5.271] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Selected detector | -0.126 | no | -0.409 [-6.522, 6.553] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Rolling z-score | -0.126 | no | -0.393 [-1.744, 0.873] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | -0.126 | no | -1.894 [-3.652, 0.054] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | -0.126 | no | 1.592 [-20.122, 16.037] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Logistic regression | -0.126 | no | 43.672 [19.497, 65.122] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Oracle (true flags) | -0.126 | no | -0.107 [-0.360, 0.150] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Random forest classifier | -0.126 | no | 22.411 [8.088, 38.219] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Selected detector | -0.126 | no | 0.186 [-53.451, 38.208] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Rolling z-score | -0.126 | no | 0.589 [-0.452, 1.956] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | -0.126 | no | 3.573 [0.329, 7.218] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and fill | Gradient boosted classifier | -0.134 | no | -1.283 [-7.249, 4.704] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and fill | Logistic regression | -0.134 | no | -1.224 [-4.163, 1.863] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and fill | Oracle (true flags) | -0.134 | no | -0.582 [-1.168, 0.092] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and fill | Random forest classifier | -0.134 | no | 1.448 [-3.657, 7.984] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and fill | Selected detector | -0.134 | no | 1.537 [-5.157, 8.995] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and fill | Rolling z-score | -0.134 | no | -0.317 [-1.260, 0.700] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and fill | Rolling z-score (tuned) | -0.134 | no | -1.534 [-2.978, 0.282] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and discard | Gradient boosted classifier | -0.134 | no | 0.311 [-16.724, 13.456] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and discard | Logistic regression | -0.134 | no | 41.216 [11.247, 71.057] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and discard | Oracle (true flags) | -0.134 | no | -0.121 [-0.367, 0.156] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and discard | Random forest classifier | -0.134 | no | 22.238 [6.553, 37.811] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and discard | Selected detector | -0.134 | no | 4.442 [-42.891, 35.550] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and discard | Rolling z-score | -0.134 | no | 1.074 [-0.187, 2.626] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest | primary | Detect and discard | Rolling z-score (tuned) | -0.134 | no | 4.155 [0.650, 8.220] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | -0.036 | no | -3.085 [-8.586, 2.643] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Logistic regression | -0.036 | no | 0.636 [-2.639, 4.590] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | -0.036 | no | -0.689 [-1.296, -0.056] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Random forest classifier | -0.036 | no | 0.509 [-4.592, 6.793] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Selected detector | -0.036 | no | 0.358 [-6.137, 7.506] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Rolling z-score | -0.036 | no | -0.548 [-1.541, 0.480] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | -0.036 | no | -1.485 [-3.096, 0.333] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | -0.036 | no | -0.249 [-16.588, 13.308] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Logistic regression | -0.036 | no | 39.935 [10.221, 70.154] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | -0.036 | no | -0.035 [-0.245, 0.155] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Random forest classifier | -0.036 | no | 19.926 [5.919, 33.348] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Selected detector | -0.036 | no | 0.894 [-45.370, 30.517] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Rolling z-score | -0.036 | no | 1.014 [-0.248, 2.528] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | -0.036 | no | 4.355 [1.087, 8.019] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.063 | no | -3.848 [-7.776, -0.275] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.063 | no | -4.013 [-8.674, 0.370] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.063 | no | -0.507 [-0.901, -0.105] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.063 | no | -1.217 [-4.060, 2.169] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.063 | no | -2.578 [-7.108, 1.885] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.063 | no | -0.536 [-1.212, 0.201] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.063 | no | -1.072 [-2.273, 0.297] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.063 | no | -0.139 [-15.384, 15.251] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.063 | no | 34.697 [-14.441, 59.883] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.063 | no | 0.055 [-0.124, 0.256] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.063 | no | 16.127 [0.404, 30.025] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.063 | no | 0.853 [-36.775, 28.901] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.063 | no | 1.416 [-0.303, 3.471] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.063 | no | 5.465 [1.325, 10.043] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | -0.088 | no | -0.879 [-6.233, 4.968] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | -0.088 | no | -1.068 [-3.596, 1.770] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | -0.088 | no | -0.425 [-1.006, 0.266] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | -0.088 | no | 0.250 [-3.643, 5.984] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | -0.088 | no | 0.995 [-3.698, 7.303] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | -0.088 | no | -0.109 [-1.096, 1.016] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | -0.088 | no | -1.365 [-2.811, 0.454] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | -0.088 | no | 5.537 [-13.837, 21.226] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | -0.088 | no | 43.560 [12.102, 69.853] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | -0.088 | no | -0.062 [-0.268, 0.141] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | -0.088 | no | 20.249 [2.179, 38.123] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | -0.088 | no | 7.332 [-41.443, 40.383] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | -0.088 | no | 1.499 [0.061, 3.445] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | -0.088 | no | 5.027 [1.035, 9.733] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Gradient boosted classifier | -0.156 | no | -0.687 [-5.767, 4.323] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Logistic regression | -0.156 | no | -2.252 [-6.195, 2.224] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Oracle (true flags) | -0.156 | no | -0.620 [-1.117, 0.014] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Random forest classifier | -0.156 | no | 0.427 [-3.901, 5.377] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Selected detector | -0.156 | no | 0.767 [-4.567, 6.474] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Rolling z-score | -0.156 | no | -0.246 [-1.069, 0.566] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | -0.156 | no | -2.328 [-3.594, -0.505] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Gradient boosted classifier | -0.156 | no | 0.825 [-18.622, 14.164] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Logistic regression | -0.156 | no | 50.178 [20.885, 71.745] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Oracle (true flags) | -0.156 | no | -0.133 [-0.423, 0.214] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Random forest classifier | -0.156 | no | 23.396 [7.745, 42.526] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Selected detector | -0.156 | no | 2.778 [-47.666, 40.337] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Rolling z-score | -0.156 | no | 0.724 [-0.128, 1.910] | not interpretable (damage not significant) |
| OzNet, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | -0.156 | no | 3.352 [0.062, 6.988] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 0.264 | yes | -5.037 [-8.629, -1.877] | -19.08 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Logistic regression | 0.264 | yes | -6.194 [-11.599, -0.381] | -23.46 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 0.264 | yes | -1.199 [-1.812, -0.678] | -4.54 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Random forest classifier | 0.264 | yes | -2.972 [-7.153, 0.568] | -11.26 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Selected detector | 0.264 | yes | -4.386 [-8.481, -0.690] | -16.61 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Rolling z-score | 0.264 | yes | -2.112 [-3.618, -0.748] | -8.00 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 0.264 | yes | -3.876 [-5.730, -2.060] | -14.68 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 0.264 | yes | 3.530 [-7.302, 16.019] | 13.37 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Logistic regression | 0.264 | yes | nan [nan, nan] | nan |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 0.264 | yes | -0.223 [-0.502, 0.066] | -0.84 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Random forest classifier | 0.264 | yes | 6.739 [-13.978, 21.197] | 25.53 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Selected detector | 0.264 | yes | 12.555 [-10.824, 27.299] | 47.56 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Rolling z-score | 0.264 | yes | -0.639 [-2.210, 1.129] | -2.42 |
| OzNet, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 0.264 | yes | 0.201 [-3.968, 4.564] | 0.76 |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Gradient boosted classifier | 0.097 | no | -5.384 [-8.509, -2.097] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Logistic regression | 0.097 | no | -4.682 [-8.639, -1.006] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Oracle (true flags) | 0.097 | no | -1.119 [-1.707, -0.458] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Random forest classifier | 0.097 | no | -1.934 [-6.214, 2.844] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Selected detector | 0.097 | no | -3.823 [-8.234, 1.317] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Rolling z-score | 0.097 | no | -1.940 [-3.446, -0.406] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 0.097 | no | -3.488 [-4.738, -2.202] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Gradient boosted classifier | 0.097 | no | -2.234 [-14.165, 11.125] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Logistic regression | 0.097 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Oracle (true flags) | 0.097 | no | -0.096 [-0.304, 0.093] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Random forest classifier | 0.097 | no | 10.339 [-2.519, 22.321] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Selected detector | 0.097 | no | 4.368 [-15.952, 30.369] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Rolling z-score | 0.097 | no | -0.438 [-2.184, 1.612] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 0.097 | no | 1.095 [-3.603, 6.068] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.032 | no | -5.556 [-8.793, -2.262] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.032 | no | -2.502 [-4.868, -0.051] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.032 | no | -1.098 [-1.691, -0.489] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.032 | no | -1.977 [-5.902, 2.167] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.032 | no | -3.988 [-8.108, 0.712] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.032 | no | -1.592 [-3.212, -0.018] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.032 | no | -3.073 [-4.505, -1.586] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.032 | no | -1.506 [-12.772, 12.458] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.032 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.032 | no | -0.056 [-0.190, 0.085] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.032 | no | 8.646 [-3.845, 20.578] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.032 | no | 3.762 [-17.626, 28.546] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.032 | no | -0.281 [-1.814, 1.635] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.032 | no | 1.596 [-2.983, 6.694] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.050 | yes | -6.497 [-10.027, -3.130] | -129.82 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.050 | yes | 0.888 [-1.346, 3.375] | 17.74 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.050 | yes | -1.058 [-1.525, -0.641] | -21.14 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.050 | yes | -2.249 [-4.301, -0.485] | -44.94 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.050 | yes | -4.893 [-8.760, -1.596] | -97.78 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.050 | yes | -2.047 [-3.412, -0.833] | -40.91 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.050 | yes | -3.376 [-4.876, -2.030] | -67.45 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.050 | yes | -6.808 [-22.013, 17.389] | -136.04 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.050 | yes | nan [nan, nan] | nan |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.050 | yes | -0.023 [-0.152, 0.112] | -0.46 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.050 | yes | 12.098 [-0.420, 22.604] | 241.74 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.050 | yes | -10.892 [-33.302, 29.557] | -217.64 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.050 | yes | 0.071 [-1.462, 1.923] | 1.42 |
| OzNet, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.050 | yes | 2.209 [-2.487, 7.598] | 44.13 |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.094 | no | -4.654 [-7.859, -1.485] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.094 | no | -3.317 [-5.912, 0.393] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.094 | no | -0.935 [-1.466, -0.404] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.094 | no | -1.744 [-5.517, 2.301] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.094 | no | -3.233 [-7.087, 1.178] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.094 | no | -1.646 [-3.222, -0.110] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.094 | no | -3.198 [-4.976, -1.491] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.094 | no | -0.893 [-11.883, 11.441] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.094 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.094 | no | -0.068 [-0.248, 0.111] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.094 | no | 9.636 [-3.293, 19.742] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.094 | no | 10.229 [-7.239, 23.833] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.094 | no | -0.319 [-1.602, 1.280] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.094 | no | 1.111 [-3.223, 5.491] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Gradient boosted classifier | 0.188 | yes | -6.152 [-8.768, -3.646] | -32.81 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Logistic regression | 0.188 | yes | -7.158 [-13.112, -1.151] | -38.17 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Oracle (true flags) | 0.188 | yes | -1.182 [-1.676, -0.694] | -6.30 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Random forest classifier | 0.188 | yes | -3.408 [-6.548, -0.528] | -18.17 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Selected detector | 0.188 | yes | -5.164 [-8.272, -2.063] | -27.54 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Rolling z-score | 0.188 | yes | -1.717 [-3.384, -0.151] | -9.16 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 0.188 | yes | -3.314 [-5.127, -1.567] | -17.67 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Gradient boosted classifier | 0.188 | yes | 0.357 [-11.426, 14.795] | 1.90 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Logistic regression | 0.188 | yes | nan [nan, nan] | nan |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Oracle (true flags) | 0.188 | yes | -0.237 [-0.548, 0.032] | -1.26 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Random forest classifier | 0.188 | yes | 7.090 [-6.076, 16.508] | 37.81 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Selected detector | 0.188 | yes | 1.919 [-16.894, 21.228] | 10.23 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Rolling z-score | 0.188 | yes | -0.130 [-1.431, 1.430] | -0.69 |
| OzNet, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 0.188 | yes | 1.393 [-2.929, 5.991] | 7.43 |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 0.139 | no | -6.091 [-10.050, -1.870] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Logistic regression | 0.139 | no | -2.906 [-6.589, 0.498] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 0.139 | no | -1.329 [-1.981, -0.719] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Random forest classifier | 0.139 | no | -3.184 [-7.659, 0.995] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Selected detector | 0.139 | no | -4.888 [-9.179, -0.468] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Rolling z-score | 0.139 | no | -1.910 [-3.902, 0.072] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 0.139 | no | -4.568 [-6.883, -2.110] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 0.139 | no | 3.920 [-8.881, 18.216] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Logistic regression | 0.139 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 0.139 | no | -0.304 [-1.118, 0.614] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Random forest classifier | 0.139 | no | 10.385 [-7.994, 22.638] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Selected detector | 0.139 | no | 11.353 [-13.025, 30.808] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Rolling z-score | 0.139 | no | -0.286 [-2.619, 2.151] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 0.139 | no | 1.994 [-2.661, 6.834] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Gradient boosted classifier | 0.051 | no | -6.082 [-9.517, -2.175] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Logistic regression | 0.051 | no | -3.846 [-6.294, -1.338] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Oracle (true flags) | 0.051 | no | -1.119 [-1.654, -0.540] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Random forest classifier | 0.051 | no | -1.792 [-6.164, 3.003] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Selected detector | 0.051 | no | -4.356 [-8.996, 1.131] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Rolling z-score | 0.051 | no | -2.274 [-3.758, -0.695] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 0.051 | no | -4.018 [-5.450, -2.645] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Gradient boosted classifier | 0.051 | no | -0.891 [-13.611, 13.893] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Logistic regression | 0.051 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Oracle (true flags) | 0.051 | no | -0.014 [-0.515, 0.549] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Random forest classifier | 0.051 | no | 12.795 [0.040, 24.337] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Selected detector | 0.051 | no | 5.340 [-17.428, 34.246] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Rolling z-score | 0.051 | no | -0.452 [-2.420, 1.933] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 0.051 | no | 1.265 [-3.711, 6.895] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.052 | no | -6.417 [-9.605, -2.871] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.052 | no | -3.214 [-5.287, -0.964] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.052 | no | -1.106 [-1.590, -0.625] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.052 | no | -1.697 [-5.576, 2.324] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.052 | no | -4.648 [-8.754, 0.177] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.052 | no | -1.998 [-3.340, -0.560] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.052 | no | -3.657 [-5.098, -2.257] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.052 | no | -0.593 [-12.909, 14.639] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.052 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.052 | no | -0.048 [-0.510, 0.473] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.052 | no | 11.390 [-1.447, 22.852] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.052 | no | 6.159 [-16.259, 32.614] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.052 | no | -0.210 [-2.103, 2.228] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.052 | no | 1.365 [-3.789, 6.707] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.084 | yes | -7.918 [-11.642, -4.249] | -94.23 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.084 | yes | 0.741 [-0.740, 2.328] | 8.82 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.084 | yes | -1.073 [-1.552, -0.673] | -12.77 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.084 | yes | -2.772 [-5.062, -0.941] | -32.98 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.084 | yes | -5.894 [-9.665, -2.548] | -70.15 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.084 | yes | -1.798 [-3.351, -0.284] | -21.40 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.084 | yes | -3.611 [-5.447, -2.055] | -42.97 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.084 | yes | -6.604 [-23.243, 19.564] | -78.59 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.084 | yes | nan [nan, nan] | nan |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.084 | yes | -0.364 [-0.909, 0.120] | -4.34 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.084 | yes | 12.037 [0.436, 21.810] | 143.25 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.084 | yes | -14.712 [-38.584, 29.059] | -175.09 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.084 | yes | -0.094 [-1.942, 1.904] | -1.12 |
| OzNet, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.084 | yes | 2.121 [-2.831, 7.472] | 25.24 |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.148 | no | -5.922 [-9.487, -2.263] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.148 | no | -2.768 [-4.908, -0.494] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.148 | no | -1.174 [-1.683, -0.654] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.148 | no | -1.657 [-5.516, 2.231] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.148 | no | -3.931 [-7.974, 0.562] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.148 | no | -1.974 [-3.412, -0.481] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.148 | no | -3.861 [-5.439, -2.337] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.148 | no | -0.090 [-12.811, 14.777] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.148 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.148 | no | -0.354 [-0.949, 0.266] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.148 | no | 10.922 [-2.882, 22.971] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.148 | no | 10.972 [-13.438, 32.017] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.148 | no | -0.312 [-2.221, 2.090] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.148 | no | 0.956 [-3.991, 6.465] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Gradient boosted classifier | 0.178 | no | -6.851 [-10.583, -2.856] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Logistic regression | 0.178 | no | -5.652 [-11.043, -0.627] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Oracle (true flags) | 0.178 | no | -1.431 [-2.031, -0.899] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Random forest classifier | 0.178 | no | -3.432 [-8.280, 0.640] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Selected detector | 0.178 | no | -6.212 [-10.864, -1.647] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Rolling z-score | 0.178 | no | -2.114 [-3.628, -0.514] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 0.178 | no | -4.234 [-5.952, -2.425] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Gradient boosted classifier | 0.178 | no | -1.605 [-13.874, 13.186] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Logistic regression | 0.178 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Oracle (true flags) | 0.178 | no | -0.559 [-1.283, 0.253] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Random forest classifier | 0.178 | no | 12.224 [-2.868, 23.524] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Selected detector | 0.178 | no | 4.314 [-16.352, 30.021] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Rolling z-score | 0.178 | no | -0.336 [-2.254, 2.123] | not interpretable (damage not significant) |
| OzNet, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 0.178 | no | 0.489 [-4.346, 6.065] | not interpretable (damage not significant) |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Gradient boosted classifier | 0.111 | yes | -23.914 [-31.529, -16.090] | -216.13 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Logistic regression | 0.111 | yes | 0.104 [-0.097, 0.385] | 0.94 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Oracle (true flags) | 0.111 | yes | -3.854 [-5.163, -2.670] | -34.83 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Random forest classifier | 0.111 | yes | -15.067 [-23.446, -7.690] | -136.18 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Selected detector | 0.111 | yes | -21.097 [-29.440, -12.529] | -190.67 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Rolling z-score | 0.111 | yes | -5.383 [-8.604, -2.729] | -48.65 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Rolling z-score (tuned) | 0.111 | yes | -9.359 [-13.948, -5.557] | -84.58 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Gradient boosted classifier | 0.111 | yes | -17.150 [-32.279, -3.169] | -155.00 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Logistic regression | 0.111 | yes | 1.682 [-24.145, 15.820] | 15.20 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Oracle (true flags) | 0.111 | yes | 0.019 [-0.077, 0.103] | 0.17 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Random forest classifier | 0.111 | yes | 5.315 [-4.843, 11.964] | 48.04 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Selected detector | 0.111 | yes | -31.518 [-65.380, 3.169] | -284.85 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Rolling z-score | 0.111 | yes | -0.510 [-1.646, 0.769] | -4.61 |
| OzNet, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Rolling z-score (tuned) | 0.111 | yes | -1.367 [-4.387, 2.727] | -12.35 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 1.250 | yes | 10.120 [4.098, 15.952] | 8.09 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and fill | Logistic regression | 1.250 | yes | 1.937 [-0.380, 4.550] | 1.55 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 1.250 | yes | 0.738 [-0.151, 1.532] | 0.59 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and fill | Random forest classifier | 1.250 | yes | 15.549 [7.494, 22.773] | 12.44 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and fill | Selected detector | 1.250 | yes | 15.549 [7.494, 22.773] | 12.44 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and fill | Rolling z-score | 1.250 | yes | 3.191 [1.375, 4.928] | 2.55 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 1.250 | yes | 5.162 [2.024, 7.870] | 4.13 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 1.250 | yes | -1.604 [-8.574, 6.116] | -1.28 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and discard | Logistic regression | 1.250 | yes | -30.276 [-49.135, 14.562] | -24.21 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 1.250 | yes | 1.207 [0.832, 1.532] | 0.97 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and discard | Random forest classifier | 1.250 | yes | -3.648 [-12.780, 4.681] | -2.92 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and discard | Selected detector | 1.250 | yes | -3.648 [-12.780, 4.681] | -2.92 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and discard | Rolling z-score | 1.250 | yes | 0.320 [-1.972, 2.908] | 0.26 |
| OzNet, transfer from USCRN | Without rain features | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 1.250 | yes | -1.631 [-5.143, 2.126] | -1.30 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and fill | Gradient boosted classifier | 1.096 | yes | 9.802 [4.885, 14.860] | 8.94 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and fill | Logistic regression | 1.096 | yes | 4.661 [2.185, 7.001] | 4.25 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and fill | Oracle (true flags) | 1.096 | yes | 0.442 [-0.540, 1.349] | 0.40 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and fill | Random forest classifier | 1.096 | yes | 15.733 [8.399, 22.199] | 14.35 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and fill | Selected detector | 1.096 | yes | 15.733 [8.399, 22.199] | 14.35 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and fill | Rolling z-score | 1.096 | yes | 2.895 [1.365, 4.391] | 2.64 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 1.096 | yes | 4.996 [1.840, 7.857] | 4.56 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and discard | Gradient boosted classifier | 1.096 | yes | -3.529 [-11.533, 4.478] | -3.22 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and discard | Logistic regression | 1.096 | yes | -29.682 [-51.962, 42.736] | -27.07 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and discard | Oracle (true flags) | 1.096 | yes | 1.056 [0.606, 1.526] | 0.96 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and discard | Random forest classifier | 1.096 | yes | -4.272 [-14.020, 4.945] | -3.90 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and discard | Selected detector | 1.096 | yes | -4.272 [-14.020, 4.945] | -3.90 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and discard | Rolling z-score | 1.096 | yes | 0.240 [-1.999, 2.781] | 0.22 |
| OzNet, transfer from USCRN | Without rain features | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 1.096 | yes | -2.243 [-5.724, 1.428] | -2.05 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.957 | yes | 8.913 [3.774, 13.962] | 9.32 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.957 | yes | 4.166 [1.340, 6.668] | 4.35 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.957 | yes | 0.469 [-0.495, 1.354] | 0.49 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.957 | yes | 14.472 [6.823, 21.362] | 15.13 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.957 | yes | 14.472 [6.823, 21.362] | 15.13 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.957 | yes | 2.763 [1.173, 4.257] | 2.89 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.957 | yes | 4.522 [1.422, 7.370] | 4.73 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.957 | yes | -3.121 [-10.835, 4.896] | -3.26 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.957 | yes | -24.857 [-46.612, 43.992] | -25.98 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.957 | yes | 0.918 [0.474, 1.353] | 0.96 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.957 | yes | -4.672 [-14.207, 4.117] | -4.88 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.957 | yes | -4.672 [-14.207, 4.117] | -4.88 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.957 | yes | 0.304 [-1.913, 2.747] | 0.32 |
| OzNet, transfer from USCRN | Without rain features | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.957 | yes | -2.058 [-5.365, 1.484] | -2.15 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.027 | yes | -0.869 [-2.690, 0.682] | -32.37 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.027 | yes | -14.532 [-19.521, -9.309] | -541.02 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.027 | yes | -0.319 [-0.489, -0.157] | -11.87 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.027 | yes | 2.377 [-0.076, 4.493] | 88.49 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.027 | yes | 2.377 [-0.076, 4.493] | 88.49 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.027 | yes | 0.444 [-0.487, 1.552] | 16.54 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.027 | yes | -0.238 [-1.333, 0.748] | -8.84 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.027 | yes | -1.260 [-6.510, 4.667] | -46.90 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.027 | yes | 36.573 [21.161, 50.793] | 1361.59 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.027 | yes | 0.032 [-0.015, 0.076] | 1.20 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.027 | yes | 0.447 [-5.301, 6.828] | 16.64 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.027 | yes | 0.447 [-5.301, 6.828] | 16.64 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.027 | yes | -0.531 [-1.586, 0.590] | -19.78 |
| OzNet, transfer from USCRN | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.027 | yes | -1.074 [-3.316, 2.078] | -39.97 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.027 | yes | -0.869 [-2.685, 0.701] | -32.37 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.027 | yes | -14.532 [-19.283, -9.253] | -541.02 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.027 | yes | -0.319 [-0.491, -0.156] | -11.87 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.027 | yes | 2.377 [-0.075, 4.486] | 88.49 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.027 | yes | 2.377 [-0.075, 4.486] | 88.49 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.027 | yes | 0.444 [-0.524, 1.533] | 16.54 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.027 | yes | -0.238 [-1.366, 0.737] | -8.84 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.027 | yes | -1.260 [-6.484, 4.656] | -46.90 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.027 | yes | 36.573 [21.061, 50.852] | 1361.59 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.027 | yes | 0.032 [-0.015, 0.076] | 1.20 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.027 | yes | 0.447 [-5.317, 6.729] | 16.64 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.027 | yes | 0.447 [-5.317, 6.729] | 16.64 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.027 | yes | -0.531 [-1.559, 0.568] | -19.78 |
| OzNet, transfer from USCRN | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.027 | yes | -1.074 [-3.289, 2.061] | -39.97 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and fill | Gradient boosted classifier | 1.215 | yes | 10.945 [5.274, 16.530] | 9.01 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and fill | Logistic regression | 1.215 | yes | 3.690 [0.239, 7.624] | 3.04 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and fill | Oracle (true flags) | 1.215 | yes | 0.768 [-0.154, 1.657] | 0.63 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and fill | Random forest classifier | 1.215 | yes | 16.297 [8.650, 23.164] | 13.41 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and fill | Selected detector | 1.215 | yes | 16.297 [8.650, 23.164] | 13.41 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and fill | Rolling z-score | 1.215 | yes | 3.252 [1.580, 4.929] | 2.68 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 1.215 | yes | 5.521 [2.447, 8.327] | 4.54 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and discard | Gradient boosted classifier | 1.215 | yes | -3.787 [-11.721, 4.766] | -3.12 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and discard | Logistic regression | 1.215 | yes | -16.824 [-38.761, 26.432] | -13.85 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and discard | Oracle (true flags) | 1.215 | yes | 1.180 [0.821, 1.540] | 0.97 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and discard | Random forest classifier | 1.215 | yes | -5.067 [-13.873, 2.943] | -4.17 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and discard | Selected detector | 1.215 | yes | -5.067 [-13.873, 2.943] | -4.17 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and discard | Rolling z-score | 1.215 | yes | -0.086 [-2.551, 2.522] | -0.07 |
| OzNet, transfer from USCRN | Without rain features | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 1.215 | yes | -2.620 [-6.455, 1.185] | -2.16 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 0.568 | yes | 1.418 [-3.007, 5.602] | 2.50 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and fill | Logistic regression | 0.568 | yes | 17.277 [5.790, 30.045] | 30.42 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 0.568 | yes | -0.053 [-0.848, 0.689] | -0.09 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and fill | Random forest classifier | 0.568 | yes | -4.137 [-7.555, -0.858] | -7.28 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and fill | Selected detector | 0.568 | yes | -4.137 [-7.555, -0.858] | -7.28 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and fill | Rolling z-score | 0.568 | yes | -1.153 [-2.648, 0.153] | -2.03 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 0.568 | yes | 0.818 [-1.613, 3.252] | 1.44 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 0.568 | yes | -2.210 [-8.732, 4.795] | -3.89 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and discard | Logistic regression | 0.568 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 0.568 | yes | 0.531 [0.043, 0.942] | 0.94 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and discard | Random forest classifier | 0.568 | yes | -5.674 [-13.684, 2.701] | -9.99 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and discard | Selected detector | 0.568 | yes | -5.674 [-13.684, 2.701] | -9.99 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and discard | Rolling z-score | 0.568 | yes | -1.668 [-3.406, 0.188] | -2.94 |
| OzNet, transfer from USCRN | Relative backscatter | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 0.568 | yes | -2.313 [-4.710, 0.271] | -4.07 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and fill | Gradient boosted classifier | 0.232 | yes | -0.636 [-3.209, 1.456] | -2.74 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and fill | Logistic regression | 0.232 | yes | 11.180 [5.686, 17.613] | 48.22 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and fill | Oracle (true flags) | 0.232 | yes | -0.044 [-0.483, 0.396] | -0.19 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and fill | Random forest classifier | 0.232 | yes | -3.944 [-5.938, -2.263] | -17.01 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and fill | Selected detector | 0.232 | yes | -3.944 [-5.938, -2.263] | -17.01 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and fill | Rolling z-score | 0.232 | yes | -0.421 [-1.543, 0.746] | -1.82 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 0.232 | yes | 0.549 [-0.927, 2.016] | 2.37 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and discard | Gradient boosted classifier | 0.232 | yes | -6.968 [-15.284, 1.789] | -30.05 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and discard | Logistic regression | 0.232 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and discard | Oracle (true flags) | 0.232 | yes | 0.245 [0.075, 0.390] | 1.06 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and discard | Random forest classifier | 0.232 | yes | -7.383 [-16.274, 1.153] | -31.84 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and discard | Selected detector | 0.232 | yes | -7.383 [-16.274, 1.153] | -31.84 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and discard | Rolling z-score | 0.232 | yes | -1.408 [-2.967, 0.262] | -6.07 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 0.232 | yes | -2.376 [-4.815, 0.130] | -10.25 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.184 | yes | -1.817 [-4.172, 0.283] | -9.86 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.184 | yes | 5.488 [1.941, 9.181] | 29.78 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.184 | yes | -0.198 [-0.581, 0.172] | -1.07 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.184 | yes | -4.677 [-6.718, -2.925] | -25.38 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.184 | yes | -4.677 [-6.718, -2.925] | -25.38 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.184 | yes | -0.888 [-1.913, 0.173] | -4.82 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.184 | yes | -0.513 [-1.986, 0.881] | -2.78 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.184 | yes | -7.596 [-16.867, 1.916] | -41.22 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.184 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.184 | yes | 0.141 [0.005, 0.260] | 0.76 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.184 | yes | -7.158 [-17.022, 2.297] | -38.84 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.184 | yes | -7.158 [-17.022, 2.297] | -38.84 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.184 | yes | -1.665 [-3.157, -0.061] | -9.04 |
| OzNet, transfer from USCRN | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.184 | yes | -2.683 [-5.321, 0.136] | -14.56 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.154 | yes | -4.265 [-7.421, -1.078] | -27.66 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.154 | yes | 4.073 [0.385, 7.790] | 26.41 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.154 | yes | -0.455 [-1.022, 0.083] | -2.95 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.154 | yes | -6.123 [-10.647, -2.127] | -39.71 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.154 | yes | -6.123 [-10.647, -2.127] | -39.71 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.154 | yes | -1.362 [-2.758, -0.139] | -8.83 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.154 | yes | -2.622 [-4.414, -0.806] | -17.00 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.154 | yes | 2.314 [-2.714, 7.704] | 15.01 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.154 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.154 | yes | 0.046 [-0.242, 0.390] | 0.30 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.154 | yes | 2.267 [-3.875, 9.299] | 14.70 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.154 | yes | 2.267 [-3.875, 9.299] | 14.70 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.154 | yes | -0.855 [-2.552, 0.672] | -5.54 |
| OzNet, transfer from USCRN | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.154 | yes | -0.686 [-3.624, 3.130] | -4.45 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.154 | yes | -4.265 [-7.433, -1.000] | -27.66 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.154 | yes | 4.073 [0.391, 7.839] | 26.41 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.154 | yes | -0.455 [-1.036, 0.104] | -2.95 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.154 | yes | -6.123 [-10.674, -1.875] | -39.71 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.154 | yes | -6.123 [-10.674, -1.875] | -39.71 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.154 | yes | -1.362 [-2.767, -0.103] | -8.83 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.154 | yes | -2.622 [-4.392, -0.738] | -17.00 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.154 | yes | 2.314 [-2.661, 7.858] | 15.01 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.154 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.154 | yes | 0.046 [-0.242, 0.385] | 0.30 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.154 | yes | 2.267 [-3.951, 9.244] | 14.70 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.154 | yes | 2.267 [-3.951, 9.244] | 14.70 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.154 | yes | -0.855 [-2.494, 0.704] | -5.54 |
| OzNet, transfer from USCRN | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.154 | yes | -0.686 [-3.654, 3.038] | -4.45 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and fill | Gradient boosted classifier | 0.588 | yes | 3.345 [-0.733, 7.610] | 5.69 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and fill | Logistic regression | 0.588 | yes | 20.143 [8.731, 35.553] | 34.24 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and fill | Oracle (true flags) | 0.588 | yes | 0.284 [-0.453, 1.016] | 0.48 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and fill | Random forest classifier | 0.588 | yes | -4.824 [-7.483, -2.629] | -8.20 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and fill | Selected detector | 0.588 | yes | -4.824 [-7.483, -2.629] | -8.20 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and fill | Rolling z-score | 0.588 | yes | -0.591 [-2.073, 0.958] | -1.00 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 0.588 | yes | 1.770 [-0.248, 3.599] | 3.01 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and discard | Gradient boosted classifier | 0.588 | yes | -3.880 [-10.169, 2.331] | -6.60 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and discard | Logistic regression | 0.588 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and discard | Oracle (true flags) | 0.588 | yes | 0.672 [0.321, 1.038] | 1.14 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and discard | Random forest classifier | 0.588 | yes | -5.518 [-13.678, 2.215] | -9.38 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and discard | Selected detector | 0.588 | yes | -5.518 [-13.678, 2.215] | -9.38 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and discard | Rolling z-score | 0.588 | yes | -1.356 [-3.409, 0.691] | -2.30 |
| OzNet, transfer from USCRN | Relative backscatter | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 0.588 | yes | -3.907 [-6.277, -1.336] | -6.64 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 0.563 | yes | -0.293 [-4.071, 3.279] | -0.52 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Logistic regression | 0.563 | yes | 11.556 [2.551, 21.143] | 20.52 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 0.563 | yes | -0.120 [-0.886, 0.642] | -0.21 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Random forest classifier | 0.563 | yes | -5.921 [-9.556, -2.118] | -10.51 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Selected detector | 0.563 | yes | -5.921 [-9.556, -2.118] | -10.51 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Rolling z-score | 0.563 | yes | -0.558 [-2.219, 0.889] | -0.99 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 0.563 | yes | 0.570 [-1.835, 3.224] | 1.01 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 0.563 | yes | -3.851 [-11.348, 3.925] | -6.84 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Logistic regression | 0.563 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 0.563 | yes | 0.336 [-0.275, 0.840] | 0.60 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Random forest classifier | 0.563 | yes | -7.453 [-17.085, 1.893] | -13.23 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Selected detector | 0.563 | yes | -7.453 [-17.085, 1.893] | -13.23 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Rolling z-score | 0.563 | yes | -0.841 [-2.911, 1.341] | -1.49 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 0.563 | yes | -2.195 [-4.881, 0.726] | -3.90 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and fill | Gradient boosted classifier | 0.167 | no | -3.265 [-6.659, -0.487] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and fill | Logistic regression | 0.167 | no | 9.386 [5.102, 14.241] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and fill | Oracle (true flags) | 0.167 | no | -0.339 [-0.900, 0.193] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and fill | Random forest classifier | 0.167 | no | -8.257 [-11.298, -5.509] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and fill | Selected detector | 0.167 | no | -8.257 [-11.298, -5.509] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and fill | Rolling z-score | 0.167 | no | -1.043 [-1.850, -0.222] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 0.167 | no | -0.598 [-2.203, 0.675] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and discard | Gradient boosted classifier | 0.167 | no | -10.909 [-20.571, -0.778] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and discard | Logistic regression | 0.167 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and discard | Oracle (true flags) | 0.167 | no | 0.249 [-0.224, 0.762] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and discard | Random forest classifier | 0.167 | no | -11.583 [-22.252, -1.348] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and discard | Selected detector | 0.167 | no | -11.583 [-22.252, -1.348] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and discard | Rolling z-score | 0.167 | no | -1.932 [-3.606, -0.104] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 0.167 | no | -3.398 [-6.567, -0.196] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.119 | no | -2.935 [-6.057, -0.200] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.119 | no | 5.237 [1.992, 8.654] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.119 | no | -0.253 [-0.724, 0.220] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.119 | no | -6.922 [-9.573, -4.681] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.119 | no | -6.922 [-9.573, -4.681] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.119 | no | -0.900 [-2.105, 0.185] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.119 | no | -1.028 [-3.180, 1.045] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.119 | no | -8.687 [-18.590, 1.302] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.119 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.119 | no | 0.100 [-0.217, 0.431] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.119 | no | -8.892 [-19.544, 0.873] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.119 | no | -8.892 [-19.544, 0.873] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.119 | no | -1.556 [-3.193, 0.194] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.119 | no | -2.722 [-5.717, 0.354] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.171 | no | -6.905 [-11.522, -2.465] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.171 | no | 5.309 [-0.779, 11.380] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.171 | no | -0.554 [-1.078, -0.056] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.171 | no | -9.068 [-16.130, -2.797] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.171 | no | -9.068 [-16.130, -2.797] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.171 | no | -1.162 [-3.308, 0.865] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.171 | no | -3.409 [-6.564, -0.358] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.171 | no | 2.836 [-2.647, 9.271] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.171 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.171 | no | -0.346 [-1.006, 0.262] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.171 | no | 3.293 [-4.310, 11.622] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.171 | no | 3.293 [-4.310, 11.622] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.171 | no | -1.594 [-3.549, 0.134] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.171 | no | -1.820 [-5.243, 2.217] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.171 | no | -6.905 [-11.337, -2.468] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.171 | no | 5.309 [-0.583, 11.354] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.171 | no | -0.554 [-1.066, -0.033] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.171 | no | -9.068 [-16.122, -2.675] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.171 | no | -9.068 [-16.122, -2.675] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.171 | no | -1.162 [-3.328, 0.876] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.171 | no | -3.409 [-6.461, -0.364] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.171 | no | 2.836 [-2.534, 9.378] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.171 | no | nan [nan, nan] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.171 | no | -0.346 [-1.045, 0.263] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.171 | no | 3.293 [-4.237, 11.658] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.171 | no | 3.293 [-4.237, 11.658] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.171 | no | -1.594 [-3.612, 0.137] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.171 | no | -1.820 [-5.294, 2.155] | not interpretable (damage not significant) |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Gradient boosted classifier | 0.641 | yes | -1.056 [-5.078, 2.663] | -1.65 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Logistic regression | 0.641 | yes | 12.886 [1.028, 26.437] | 20.10 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Oracle (true flags) | 0.641 | yes | -0.165 [-1.053, 0.720] | -0.26 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Random forest classifier | 0.641 | yes | -10.343 [-14.001, -6.971] | -16.13 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Selected detector | 0.641 | yes | -10.343 [-14.001, -6.971] | -16.13 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Rolling z-score | 0.641 | yes | -1.105 [-2.805, 0.732] | -1.72 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 0.641 | yes | 0.699 [-1.106, 2.446] | 1.09 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Gradient boosted classifier | 0.641 | yes | -8.213 [-14.910, -0.699] | -12.81 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Logistic regression | 0.641 | yes | nan [nan, nan] | nan |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Oracle (true flags) | 0.641 | yes | 0.825 [0.126, 1.693] | 1.29 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Random forest classifier | 0.641 | yes | -9.959 [-18.411, -1.180] | -15.53 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Selected detector | 0.641 | yes | -9.959 [-18.411, -1.180] | -15.53 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Rolling z-score | 0.641 | yes | -1.492 [-3.819, 0.936] | -2.33 |
| OzNet, transfer from USCRN | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 0.641 | yes | -4.308 [-7.307, -1.078] | -6.72 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and fill | Gradient boosted classifier | 0.102 | yes | -15.048 [-24.645, -7.250] | -147.10 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and fill | Logistic regression | 0.102 | yes | 0.102 [-0.021, 0.242] | 1.00 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and fill | Oracle (true flags) | 0.102 | yes | -3.637 [-5.096, -2.437] | -35.56 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and fill | Random forest classifier | 0.102 | yes | -18.549 [-27.253, -11.458] | -181.34 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and fill | Selected detector | 0.102 | yes | -18.549 [-27.253, -11.458] | -181.34 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and fill | Rolling z-score | 0.102 | yes | -4.983 [-8.221, -2.392] | -48.72 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and fill | Rolling z-score (tuned) | 0.102 | yes | -8.762 [-13.665, -4.937] | -85.66 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and discard | Gradient boosted classifier | 0.102 | yes | -18.539 [-26.932, -11.166] | -181.24 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and discard | Logistic regression | 0.102 | yes | -19.705 [-58.808, -6.712] | -192.64 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and discard | Oracle (true flags) | 0.102 | yes | 0.013 [-0.053, 0.080] | 0.13 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and discard | Random forest classifier | 0.102 | yes | -23.601 [-31.018, -16.476] | -230.72 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and discard | Selected detector | 0.102 | yes | -23.601 [-31.018, -16.476] | -230.72 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and discard | Rolling z-score | 0.102 | yes | -2.405 [-3.772, -0.890] | -23.51 |
| OzNet, transfer from USCRN | Change detection (VV only) | Change detection | primary | Detect and discard | Rolling z-score (tuned) | 0.102 | yes | -6.226 [-9.503, -3.086] | -60.87 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 0.456 | yes | -0.132 [-2.674, 2.223] | -0.29 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Logistic regression | 0.456 | yes | 2.888 [-1.828, 8.342] | 6.34 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 0.456 | yes | 0.049 [-0.424, 0.456] | 0.11 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Random forest classifier | 0.456 | yes | -0.681 [-3.466, 1.784] | -1.49 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Selected detector | 0.456 | yes | -0.681 [-3.466, 1.784] | -1.49 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Rolling z-score | 0.456 | yes | -0.417 [-0.918, -0.001] | -0.92 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 0.456 | yes | -0.260 [-1.240, 0.592] | -0.57 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 0.456 | yes | 0.913 [-8.559, 10.775] | 2.00 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Logistic regression | 0.456 | yes | 12.012 [-7.629, 35.750] | 26.35 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 0.456 | yes | 0.486 [0.096, 0.833] | 1.07 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Random forest classifier | 0.456 | yes | 0.710 [-6.210, 7.941] | 1.56 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Selected detector | 0.456 | yes | 0.710 [-6.210, 7.941] | 1.56 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Rolling z-score | 0.456 | yes | -0.045 [-0.729, 0.671] | -0.10 |
| USCRN, cross-validation | Without rain features | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 0.456 | yes | 1.553 [0.876, 2.379] | 3.41 |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and fill | Gradient boosted classifier | 0.257 | no | -0.474 [-2.685, 1.750] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and fill | Logistic regression | 0.257 | no | 2.684 [-1.570, 8.145] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and fill | Oracle (true flags) | 0.257 | no | -0.117 [-0.456, 0.208] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and fill | Random forest classifier | 0.257 | no | -0.979 [-3.304, 1.309] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and fill | Selected detector | 0.257 | no | -0.979 [-3.304, 1.309] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and fill | Rolling z-score | 0.257 | no | -0.338 [-0.737, 0.004] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 0.257 | no | -0.197 [-0.938, 0.543] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and discard | Gradient boosted classifier | 0.257 | no | -0.100 [-7.917, 7.485] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and discard | Logistic regression | 0.257 | no | 5.159 [-14.399, 27.008] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and discard | Oracle (true flags) | 0.257 | no | 0.281 [0.002, 0.574] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and discard | Random forest classifier | 0.257 | no | 0.139 [-5.441, 6.209] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and discard | Selected detector | 0.257 | no | 0.139 [-5.441, 6.209] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and discard | Rolling z-score | 0.257 | no | 0.240 [-0.401, 0.917] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 0.257 | no | 1.359 [0.684, 2.145] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.219 | no | -0.665 [-2.765, 1.409] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.219 | no | 1.805 [-1.596, 5.867] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.219 | no | -0.161 [-0.460, 0.121] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.219 | no | -1.091 [-3.276, 0.996] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.219 | no | -1.091 [-3.276, 0.996] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.219 | no | -0.326 [-0.695, -0.020] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.219 | no | -0.319 [-1.015, 0.361] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.219 | no | -0.366 [-8.381, 7.651] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.219 | no | 4.742 [-15.353, 26.278] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.219 | no | 0.242 [-0.003, 0.496] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.219 | no | 0.040 [-5.901, 6.458] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.219 | no | 0.040 [-5.901, 6.458] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.219 | no | 0.215 [-0.429, 0.907] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.219 | no | 1.246 [0.588, 2.019] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.037 | no | -1.588 [-2.518, -0.737] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.037 | no | 0.319 [-1.110, 1.708] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.037 | no | -0.294 [-0.406, -0.190] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.037 | no | -1.506 [-2.525, -0.554] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.037 | no | -1.506 [-2.525, -0.554] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.037 | no | -0.543 [-0.831, -0.285] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.037 | no | -0.577 [-0.955, -0.232] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.037 | no | 2.166 [-1.964, 6.731] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.037 | no | -5.970 [-16.723, 5.056] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.037 | no | 0.040 [-0.024, 0.099] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.037 | no | 2.377 [-0.816, 6.000] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.037 | no | 2.377 [-0.816, 6.000] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.037 | no | 0.343 [-0.114, 0.844] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.037 | no | 1.061 [0.331, 1.797] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.037 | no | -1.588 [-2.517, -0.755] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.037 | no | 0.319 [-1.129, 1.736] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.037 | no | -0.294 [-0.409, -0.194] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.037 | no | -1.506 [-2.506, -0.586] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.037 | no | -1.506 [-2.506, -0.586] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.037 | no | -0.543 [-0.845, -0.296] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.037 | no | -0.577 [-0.966, -0.235] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.037 | no | 2.166 [-2.030, 6.714] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.037 | no | -5.970 [-16.718, 5.364] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.037 | no | 0.040 [-0.026, 0.099] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.037 | no | 2.377 [-0.748, 6.002] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.037 | no | 2.377 [-0.748, 6.002] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.037 | no | 0.343 [-0.102, 0.837] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.037 | no | 1.061 [0.362, 1.798] | not interpretable (damage not significant) |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Gradient boosted classifier | 0.537 | yes | -0.012 [-2.880, 2.740] | -0.02 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Logistic regression | 0.537 | yes | 5.296 [-1.228, 13.411] | 9.86 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Oracle (true flags) | 0.537 | yes | 0.052 [-0.455, 0.478] | 0.10 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Random forest classifier | 0.537 | yes | -0.206 [-3.394, 2.576] | -0.38 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Selected detector | 0.537 | yes | -0.206 [-3.394, 2.576] | -0.38 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Rolling z-score | 0.537 | yes | -0.325 [-0.818, 0.061] | -0.61 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 0.537 | yes | -0.069 [-1.172, 0.860] | -0.13 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Gradient boosted classifier | 0.537 | yes | 0.919 [-8.928, 10.442] | 1.71 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Logistic regression | 0.537 | yes | 11.563 [-8.905, 34.890] | 21.52 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Oracle (true flags) | 0.537 | yes | 0.563 [0.136, 0.947] | 1.05 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Random forest classifier | 0.537 | yes | 1.286 [-5.279, 8.351] | 2.39 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Selected detector | 0.537 | yes | 1.286 [-5.279, 8.351] | 2.39 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Rolling z-score | 0.537 | yes | 0.130 [-0.523, 0.882] | 0.24 |
| USCRN, cross-validation | Without rain features | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 0.537 | yes | 1.622 [0.888, 2.514] | 3.02 |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 0.200 | no | -1.453 [-3.215, 0.212] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Logistic regression | 0.200 | no | -0.323 [-3.327, 3.083] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 0.200 | no | -0.248 [-0.627, 0.144] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Random forest classifier | 0.200 | no | -1.444 [-3.256, 0.401] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Selected detector | 0.200 | no | -1.444 [-3.256, 0.401] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Rolling z-score | 0.200 | no | -0.530 [-1.021, -0.162] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 0.200 | no | -0.663 [-1.261, -0.131] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 0.200 | no | 2.152 [-4.638, 9.630] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Logistic regression | 0.200 | no | 2.713 [-14.883, 21.473] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 0.200 | no | 0.232 [-0.021, 0.541] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Random forest classifier | 0.200 | no | 1.031 [-4.295, 7.406] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Selected detector | 0.200 | no | 1.031 [-4.295, 7.406] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Rolling z-score | 0.200 | no | 0.306 [-0.375, 0.987] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 0.200 | no | 1.719 [0.493, 2.865] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Gradient boosted classifier | 0.188 | yes | -1.172 [-2.530, 0.148] | -6.24 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Logistic regression | 0.188 | yes | 0.317 [-1.635, 2.424] | 1.68 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Oracle (true flags) | 0.188 | yes | -0.287 [-0.608, 0.047] | -1.53 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Random forest classifier | 0.188 | yes | -1.531 [-3.129, 0.057] | -8.14 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Selected detector | 0.188 | yes | -1.531 [-3.129, 0.057] | -8.14 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Rolling z-score | 0.188 | yes | -0.563 [-1.058, -0.164] | -2.99 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 0.188 | yes | -0.859 [-1.508, -0.283] | -4.57 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Gradient boosted classifier | 0.188 | yes | 2.105 [-3.800, 8.226] | 11.20 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Logistic regression | 0.188 | yes | -0.828 [-15.345, 15.212] | -4.40 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Oracle (true flags) | 0.188 | yes | 0.193 [0.032, 0.389] | 1.03 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Random forest classifier | 0.188 | yes | 1.408 [-2.874, 6.474] | 7.49 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Selected detector | 0.188 | yes | 1.408 [-2.874, 6.474] | 7.49 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Rolling z-score | 0.188 | yes | 0.207 [-0.407, 0.850] | 1.10 |
| USCRN, cross-validation | Relative backscatter | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 0.188 | yes | 1.353 [0.209, 2.527] | 7.20 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.180 | yes | -1.332 [-2.608, -0.072] | -7.39 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.180 | yes | -0.179 [-1.728, 1.408] | -0.99 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.180 | yes | -0.362 [-0.669, -0.036] | -2.01 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.180 | yes | -1.741 [-3.229, -0.234] | -9.66 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.180 | yes | -1.741 [-3.229, -0.234] | -9.66 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.180 | yes | -0.569 [-1.020, -0.183] | -3.15 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.180 | yes | -0.815 [-1.426, -0.257] | -4.52 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.180 | yes | 2.467 [-2.979, 7.976] | 13.68 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.180 | yes | -1.562 [-15.124, 13.798] | -8.66 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.180 | yes | 0.179 [0.038, 0.361] | 0.99 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.180 | yes | 1.976 [-2.136, 6.473] | 10.96 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.180 | yes | 1.976 [-2.136, 6.473] | 10.96 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.180 | yes | 0.350 [-0.280, 0.992] | 1.94 |
| USCRN, cross-validation | Relative backscatter | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.180 | yes | 1.581 [0.411, 2.746] | 8.77 |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.034 | no | -1.308 [-2.324, -0.318] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.034 | no | -1.565 [-3.713, 0.635] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.034 | no | -0.438 [-0.629, -0.258] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.034 | no | -1.288 [-2.250, -0.300] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.034 | no | -1.288 [-2.250, -0.300] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.034 | no | -0.511 [-0.920, -0.153] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.034 | no | -0.562 [-0.973, -0.168] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.034 | no | 3.296 [-1.006, 7.594] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.034 | no | -6.015 [-14.886, 3.210] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.034 | no | 0.047 [-0.039, 0.134] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.034 | no | 3.388 [0.275, 6.749] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.034 | no | 3.388 [0.275, 6.749] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.034 | no | 0.553 [0.049, 1.077] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.034 | no | 1.006 [0.099, 1.902] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.034 | no | -1.308 [-2.322, -0.324] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.034 | no | -1.565 [-3.707, 0.544] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.034 | no | -0.438 [-0.625, -0.250] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.034 | no | -1.288 [-2.298, -0.286] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.034 | no | -1.288 [-2.298, -0.286] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.034 | no | -0.511 [-0.920, -0.144] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.034 | no | -0.562 [-0.982, -0.158] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.034 | no | 3.296 [-1.063, 7.644] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.034 | no | -6.015 [-14.869, 3.130] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.034 | no | 0.047 [-0.036, 0.135] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.034 | no | 3.388 [0.214, 6.696] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.034 | no | 3.388 [0.214, 6.696] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.034 | no | 0.553 [0.054, 1.085] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.034 | no | 1.006 [0.145, 1.875] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Gradient boosted classifier | 0.274 | yes | -1.981 [-3.857, -0.178] | -7.23 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Logistic regression | 0.274 | yes | -0.783 [-3.882, 2.619] | -2.86 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Oracle (true flags) | 0.274 | yes | -0.265 [-0.659, 0.150] | -0.97 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Random forest classifier | 0.274 | yes | -2.052 [-3.955, -0.126] | -7.49 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Selected detector | 0.274 | yes | -2.052 [-3.955, -0.126] | -7.49 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Rolling z-score | 0.274 | yes | -0.636 [-1.191, -0.216] | -2.32 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 0.274 | yes | -0.839 [-1.486, -0.281] | -3.06 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Gradient boosted classifier | 0.274 | yes | 0.682 [-6.273, 7.509] | 2.49 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Logistic regression | 0.274 | yes | 0.881 [-17.464, 19.644] | 3.21 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Oracle (true flags) | 0.274 | yes | 0.277 [0.007, 0.597] | 1.01 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Random forest classifier | 0.274 | yes | 0.454 [-5.121, 6.627] | 1.66 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Selected detector | 0.274 | yes | 0.454 [-5.121, 6.627] | 1.66 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Rolling z-score | 0.274 | yes | 0.198 [-0.499, 0.884] | 0.72 |
| USCRN, cross-validation | Relative backscatter | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 0.274 | yes | 1.561 [0.367, 2.731] | 5.69 |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Gradient boosted classifier | 0.219 | no | -1.849 [-3.632, -0.012] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Logistic regression | 0.219 | no | -1.499 [-3.611, 0.593] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Oracle (true flags) | 0.219 | no | -0.389 [-0.821, 0.072] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Random forest classifier | 0.219 | no | -2.122 [-4.152, -0.072] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Selected detector | 0.219 | no | -2.122 [-4.152, -0.072] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Rolling z-score | 0.219 | no | -0.844 [-1.391, -0.355] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and fill | Rolling z-score (tuned) | 0.219 | no | -0.871 [-1.518, -0.241] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Gradient boosted classifier | 0.219 | no | 1.754 [-5.496, 8.982] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Logistic regression | 0.219 | no | 2.153 [-15.560, 19.897] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Oracle (true flags) | 0.219 | no | 0.022 [-0.273, 0.340] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Random forest classifier | 0.219 | no | 1.011 [-4.757, 7.423] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Selected detector | 0.219 | no | 1.011 [-4.757, 7.423] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Rolling z-score | 0.219 | no | 0.133 [-0.578, 0.848] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Gradient boosting | primary | Detect and discard | Rolling z-score (tuned) | 0.219 | no | 1.479 [0.364, 2.559] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Gradient boosted classifier | 0.227 | yes | -2.384 [-4.155, -0.596] | -10.52 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Logistic regression | 0.227 | yes | -0.516 [-2.260, 1.369] | -2.28 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Oracle (true flags) | 0.227 | yes | -0.533 [-0.966, -0.092] | -2.35 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Random forest classifier | 0.227 | yes | -2.820 [-4.790, -0.827] | -12.44 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Selected detector | 0.227 | yes | -2.820 [-4.790, -0.827] | -12.44 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Rolling z-score | 0.227 | yes | -0.869 [-1.409, -0.372] | -3.84 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and fill | Rolling z-score (tuned) | 0.227 | yes | -1.420 [-2.212, -0.645] | -6.27 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Gradient boosted classifier | 0.227 | yes | 1.590 [-4.156, 7.389] | 7.01 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Logistic regression | 0.227 | yes | -0.113 [-14.004, 14.959] | -0.50 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Oracle (true flags) | 0.227 | yes | 0.025 [-0.195, 0.274] | 0.11 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Random forest classifier | 0.227 | yes | 1.010 [-3.313, 5.809] | 4.45 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Selected detector | 0.227 | yes | 1.010 [-3.313, 5.809] | 4.45 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Rolling z-score | 0.227 | yes | 0.115 [-0.476, 0.721] | 0.51 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest | primary | Detect and discard | Rolling z-score (tuned) | 0.227 | yes | 1.075 [-0.072, 2.206] | 4.74 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Gradient boosted classifier | 0.180 | yes | -2.388 [-4.044, -0.747] | -13.28 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Logistic regression | 0.180 | yes | -0.851 [-2.301, 0.544] | -4.73 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Oracle (true flags) | 0.180 | yes | -0.572 [-0.962, -0.188] | -3.18 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Random forest classifier | 0.180 | yes | -2.829 [-4.734, -1.039] | -15.73 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Selected detector | 0.180 | yes | -2.829 [-4.734, -1.039] | -15.73 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Rolling z-score | 0.180 | yes | -0.838 [-1.384, -0.355] | -4.66 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and fill | Rolling z-score (tuned) | 0.180 | yes | -1.268 [-2.027, -0.555] | -7.05 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Gradient boosted classifier | 0.180 | yes | 2.323 [-2.904, 7.653] | 12.91 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Logistic regression | 0.180 | yes | -0.558 [-13.907, 13.635] | -3.10 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Oracle (true flags) | 0.180 | yes | 0.019 [-0.154, 0.229] | 0.10 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Random forest classifier | 0.180 | yes | 1.874 [-1.964, 6.480] | 10.42 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Selected detector | 0.180 | yes | 1.874 [-1.964, 6.480] | 10.42 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Rolling z-score | 0.180 | yes | 0.271 [-0.351, 0.907] | 1.51 |
| USCRN, cross-validation | Relative backscatter with recent history | Random forest (tuned) | primary | Detect and discard | Rolling z-score (tuned) | 0.180 | yes | 1.379 [0.240, 2.544] | 7.67 |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.061 | no | -1.913 [-3.200, -0.669] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Logistic regression | 0.061 | no | -2.264 [-4.863, 0.265] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Oracle (true flags) | 0.061 | no | -0.675 [-0.910, -0.451] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Random forest classifier | 0.061 | no | -1.590 [-2.767, -0.393] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Selected detector | 0.061 | no | -1.590 [-2.767, -0.393] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score | 0.061 | no | -0.571 [-1.021, -0.127] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.061 | no | -0.749 [-1.279, -0.220] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.061 | no | 2.820 [-1.455, 7.161] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Logistic regression | 0.061 | no | -6.444 [-15.041, 2.637] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Oracle (true flags) | 0.061 | no | -0.159 [-0.292, -0.025] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Random forest classifier | 0.061 | no | 2.996 [-0.224, 6.367] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Selected detector | 0.061 | no | 2.996 [-0.224, 6.367] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score | 0.061 | no | 0.515 [0.005, 1.063] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Ridge regression | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.061 | no | 0.749 [-0.158, 1.718] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Gradient boosted classifier | 0.074 | no | -1.953 [-3.266, -0.588] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Logistic regression | 0.074 | no | -2.444 [-5.075, 0.118] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Oracle (true flags) | 0.074 | no | -0.598 [-0.839, -0.360] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Random forest classifier | 0.074 | no | -1.710 [-2.994, -0.358] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Selected detector | 0.074 | no | -1.710 [-2.994, -0.358] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score | 0.074 | no | -0.538 [-1.033, -0.068] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and fill | Rolling z-score (tuned) | 0.074 | no | -0.753 [-1.416, -0.149] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Gradient boosted classifier | 0.074 | no | 2.932 [-1.750, 7.685] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Logistic regression | 0.074 | no | -7.027 [-16.096, 2.716] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Oracle (true flags) | 0.074 | no | -0.114 [-0.240, 0.018] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Random forest classifier | 0.074 | no | 2.766 [-0.515, 6.250] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Selected detector | 0.074 | no | 2.766 [-0.515, 6.250] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score | 0.074 | no | 0.340 [-0.145, 0.841] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | Inner-selected model | not informative for recovery | Detect and discard | Rolling z-score (tuned) | 0.074 | no | 0.617 [-0.362, 1.583] | not interpretable (damage not significant) |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Gradient boosted classifier | 0.328 | yes | -2.432 [-4.797, -0.294] | -7.42 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Logistic regression | 0.328 | yes | -1.447 [-4.032, 1.044] | -4.42 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Oracle (true flags) | 0.328 | yes | -0.541 [-1.023, -0.061] | -1.65 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Random forest classifier | 0.328 | yes | -2.797 [-5.112, -0.551] | -8.54 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Selected detector | 0.328 | yes | -2.797 [-5.112, -0.551] | -8.54 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Rolling z-score | 0.328 | yes | -0.997 [-1.613, -0.490] | -3.04 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and fill | Rolling z-score (tuned) | 0.328 | yes | -1.357 [-2.161, -0.622] | -4.14 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Gradient boosted classifier | 0.328 | yes | 0.461 [-5.725, 7.063] | 1.41 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Logistic regression | 0.328 | yes | 0.528 [-17.426, 18.081] | 1.61 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Oracle (true flags) | 0.328 | yes | -0.034 [-0.354, 0.324] | -0.10 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Random forest classifier | 0.328 | yes | -0.052 [-5.089, 5.921] | -0.16 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Selected detector | 0.328 | yes | -0.052 [-5.089, 5.921] | -0.16 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Rolling z-score | 0.328 | yes | -0.102 [-0.843, 0.617] | -0.31 |
| USCRN, cross-validation | Relative backscatter with recent history | XGBoost | primary | Detect and discard | Rolling z-score (tuned) | 0.328 | yes | 1.160 [-0.097, 2.348] | 3.54 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Gradient boosted classifier | 0.091 | yes | -6.217 [-8.269, -4.408] | -68.03 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Logistic regression | 0.091 | yes | -1.867 [-3.747, -0.074] | -20.43 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Oracle (true flags) | 0.091 | yes | -1.250 [-1.635, -0.913] | -13.68 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Random forest classifier | 0.091 | yes | -6.118 [-8.160, -4.369] | -66.94 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Selected detector | 0.091 | yes | -6.118 [-8.160, -4.369] | -66.94 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Rolling z-score | 0.091 | yes | -1.623 [-2.303, -1.058] | -17.76 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and fill | Rolling z-score (tuned) | 0.091 | yes | -2.555 [-3.260, -1.950] | -27.96 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Gradient boosted classifier | 0.091 | yes | -2.211 [-6.762, 2.311] | -24.20 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Logistic regression | 0.091 | yes | -4.556 [-14.243, 5.476] | -49.85 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Oracle (true flags) | 0.091 | yes | 0.077 [0.049, 0.106] | 0.85 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Random forest classifier | 0.091 | yes | -0.153 [-3.902, 3.420] | -1.67 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Selected detector | 0.091 | yes | -0.153 [-3.902, 3.420] | -1.67 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Rolling z-score | 0.091 | yes | -1.013 [-1.796, -0.269] | -11.09 |
| USCRN, cross-validation | Change detection (VV only) | Change detection | primary | Detect and discard | Rolling z-score (tuned) | 0.091 | yes | -0.261 [-1.311, 0.740] | -2.86 |

## T15. Pilot outcomes of the old H3, H5 and H6 (unchanged)

CSV: `results/aggregate/T15_pilot_outcomes.csv`

| Pilot hypothesis | Feature set | Stations | Median difference or estimate | p | Holm-adjusted p (pilot family) | Pilot verdict (unchanged) |
|---|---|---|---|---|---|---|
| Old H3: mediation (indirect effect of mitigation via backscatter error) | All features (with rain) | 76 | 0.00064 | < 0.001 | 0.001 | not supported |
| Old H5: RFI-aware training adds recovery to detect and fill | All features (with rain) | 76 | -0.00127 | 0.999 | 1.000 | not supported |
| Old H6: moderation by vegetation (NDVI upper tercile) | All features (with rain) | 76 | 0.00070 | 0.493 | 1.000 | not supported |
| Old H6: moderation by polarisation (VH contaminated) | All features (with rain) | 76 | -0.00032 | 0.394 | 1.000 | not supported |
| Old H3: mediation (indirect effect of mitigation via backscatter error) | Without rain features | 76 | 0.00030 | 0.218 | 0.870 | not supported |
| Old H5: RFI-aware training adds recovery to detect and fill | Without rain features | 76 | -0.00103 | 0.999 | 1.000 | not supported |
| Old H6: moderation by vegetation (NDVI upper tercile) | Without rain features | 76 | 0.00018 | 0.927 | 1.000 | not supported |
| Old H6: moderation by polarisation (VH contaminated) | Without rain features | 76 | -0.00090 | 0.116 | 0.582 | not supported |
| Old H3: mediation (indirect effect of mitigation via backscatter error) | Relative backscatter | 76 | 0.00034 | 0.034 | 0.170 | not supported |
| Old H5: RFI-aware training adds recovery to detect and fill | Relative backscatter | 76 | -0.00224 | 1.000 | 1.000 | not supported |
| Old H6: moderation by vegetation (NDVI upper tercile) | Relative backscatter | 76 | -0.00405 | 0.152 | 0.608 | not supported |
| Old H6: moderation by polarisation (VH contaminated) | Relative backscatter | 76 | -0.00086 | 0.415 | 1.000 | not supported |

## T16. Analyses added after seeing results, and their labels

CSV: `results/aggregate/T16_added_analyses.csv`

| Analysis | When added | Label | Result file | In the Holm family |
|---|---|---|---|---|
| Discard on the same overpasses (clean error on exactly the overpasses each detector kept) | after seeing the H3 results | added after seeing results, sensitivity analysis | stage7_detector_discard_same_rows.csv | no |
| Subgroups by soil moisture state, recent rain, NDVI tercile and season | after seeing the H1 results | exploratory (not part of the formal hypotheses) | stage7_subgroups_metrics.csv, stage7_subgroups_tests.csv | no |
| Stress test beyond the observed severity and extent (P90 to P100) | declared before the run, as a sensitivity analysis | sensitivity analysis | stage7_stress_summary.csv, stage7_stress_breakpoints.csv | no |
| Within-station correlation of clean predictions (ridge regression diagnostic figure) | while making the figures | descriptive, derived from stored per-row predictions | figure only (no new result file) | no |
| Drought alert transitions from clean to contaminated predictions | while making the figures | descriptive, derived from stored per-row predictions | figure only (no new result file) | no |
| Share of overpasses kept after discard | while making the figures | descriptive, derived from stored station sums | figure only (no new result file) | no |
