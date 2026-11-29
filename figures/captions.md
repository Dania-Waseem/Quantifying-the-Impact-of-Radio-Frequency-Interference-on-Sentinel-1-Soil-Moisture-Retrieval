# Draft captions, figures 18 to 47 (version 2)

Networks: US Climate Reference Network (USCRN, 76 stations) and the OzNet soil moisture network in Australia (OzNet, 12 stations). Unless stated otherwise, panels show the USCRN cross-validation (5 folds, 76 stations), and intervals are 95% station bootstrap intervals (5000 resamples). "Damage" is the increase in RMSE caused by RFI, and "recovery" is the reduction in RMSE by a mitigation; both are given in 10⁻³ m³/m³. Feature sets: "Without rain features" (absolute VV, VH, their ratio, incidence angle, NDVI, site and day of year), "Relative backscatter" (VV and VH relative to each station's own median, with no site or rain features), "Relative backscatter with recent history" (relative backscatter plus the previous overpass, the change since it and a five-overpass median), and "Change detection (VV only)". Severity and extent levels are percentiles of the RFI observed in the OpenSAR patches.

**Figure 18 (private, not in the repository).** Locations of the 88 stations: (a) 76 USCRN stations, (b) 12 OzNet stations. The map is kept out of the repository because the project does not publish per-station locations.

**Figure 19.** Stations per network and per land cover class (ESA WorldCover). Grassland dominates USCRN (61 of 76 stations). The shrubland, bare and cropland classes have 5 or fewer stations each.

**Figure 20.** Injected backscatter error (dB) per severity level, for (a) VV and (b) VH, with one line per extent level. Within one setting every contaminated overpass receives the same error, so a box plot would collapse to a line; the spread shown is across the five extent levels. Tick labels give the signal-to-interference ratio of each severity level.

**Figure 21 (private, not in the repository).** One USCRN station in the reference setting (median severity and extent, seed 0). (a) Clean VV backscatter, with the injected RFI overpasses as green points. (b) True flags and the flags of the rolling z-score and of the selected detector (random forest classifier in every USCRN fold). Of the 76 USCRN stations, this one's share of overpasses flagged by the rolling z-score (8.6%) is closest to the network median. Kept out of the repository because it shows one station's series.

**Figure 22.** Damage against severity level, one line per model, for (a) without rain features, (b) relative backscatter, (c) relative backscatter with recent history and (d) change detection. Damage is small (at most about 1.2 × 10⁻³ m³/m³ at the strongest level) and rises with severity.

**Figure 23.** Damage against extent level, same layout as Figure 22.

**Figure 24.** Damage over the 25 severity and extent settings for (a) the random forest on relative backscatter and (b) XGBoost without rain features. The numbers are cell values in 10⁻³ m³/m³.

**Figure 25.** H1: mean station slope of damage over (a) severity and (b) extent levels, with intervals. Filled markers are significant after Holm adjustment in the final family of 116 tests, and open markers are not (24 of 38 tests significant). Ridge regression and the inner-selected model (ridge regression in most folds) are shown in italic: they use the radar weakly, so their slopes are close to zero. The slopes are small in absolute terms.

**Figure 26.** H2, persistence: damage for RFI on random overpasses, on a consecutive block of overpasses, and on every overpass of a station (all 8 persistence settings pooled). This is a null result: none of the 26 tests of persistent minus random damage is significant after Holm adjustment (smallest adjusted p = 0.19). With relative backscatter and change detection, RFI on a whole station does less damage, because a shift that covers the whole station cancels out against the station's own reference. For change detection the whole-station damage is zero.

**Figure 27.** Detection quality by severity level: (a, d) precision, (b, e) recall, (c, f) false alarm rate, for the rule-based detectors (a to c) and the learned detectors (d to f). The oracle is shown in both rows. The selected detector is the per-fold choice by inner validation on training stations. It is the random forest classifier in all USCRN folds, so its line lies on top of that classifier's line.

**Figure 28.** Confusion matrices, normalised by row, for the rolling z-score, the selected detector and the oracle at the weakest (P10, top) and the strongest (P90, bottom) severity. The rolling z-score flags few overpasses (recall 5 to 9%). The selected detector flags about half of all overpasses, clean ones included.

**Figure 29.** Precision against recall, one point per detector and severity level, with marker size showing severity: (a) rule-based detectors, (b) learned detectors. No detector except the oracle reaches a precision above 0.35.

**Figure 30.** Recovery with detect and fill (filled circles) and with detect and discard (open squares) for the rolling z-score, the selected detector and the oracle, one panel per feature set. Grey bands mark models whose damage is not significant; their recovery is not interpretable. Detect and fill does not recover damage, even with the oracle's true flags. Detect and discard looks positive, but on the same overpasses it is not better than clean input (Figure 31), so its apparent gain is a selection effect.

**Figure 31.** Sensitivity analysis added after seeing results. For detect and discard, the error on the kept overpasses minus the clean-input error on exactly the same overpasses, against the share of overpasses kept (one point per detector and model). Learned detectors keep 19 to 40% of overpasses and are 1 to 4 × 10⁻³ m³/m³ worse than clean input on those overpasses for relative backscatter. This is outside the declared H3 test and the Holm family.

**Figure 32.** Share of damage recovered, (a) detect and fill and (b) detect and discard. Rows whose damage is not significant are masked (grey crosses). Values beyond the axis range are written next to an arrow. Shares are unstable because damage is small: a share of −66.9 means the mitigation adds 66.9 times the damage it was meant to remove.

**Figure 33.** Image domain, RFI-Patch (both test scenes, 2048 maps per level): (a) PSNR gain and (b) SSIM gain by signal-to-interference ratio, for the U-Net (baseline), the STFT mask, the rolling z-score and the oracle (line fills). PSNR and SSIM are 8-bit, as in the baseline paper. RFI-Patch holds one copied interference pattern, and the U-Net run is an implementation replication of the baseline, not a reproduction. The selected detector is not applicable to images, because it needs station features that a single-channel image does not have.

**Figure 34.** Leftover RFI power relative to the clean map, before (grey) and after (colour) suppression, per suppressor and signal-to-interference ratio. The U-Net leaves −20 to −28 dB. The oracle line fill leaves about −1 dB at every level, so at 0 dB it adds error, because filling replaces weak interference with neighbouring lines.

**Figure 35.** One RFI-Patch map at −20 dB (scene s3, middle line of the interference block): (a) clean, (b) contaminated, (c) U-Net (baseline), (d) STFT mask, (e) rolling z-score (this line is not flagged, so it is unchanged) and (f) oracle line fill. All panels share one magnitude scale. This is an illustration: the stored checkpoint was run on this one map in memory, and no array was saved.

**Figure 36.** Mean PSNR gain against the share of soil moisture damage recovered with image-domain suppression (scaled), one point per suppressor, for XGBoost on the three radar feature sets and for change detection. The scaled variant assumes that the measured power reduction carries over fully to the backscatter, so these recoveries are an upper bound and the H4 result (26 of 26 tests significant) is largely built in. Only four suppressors are shown, so the rank correlation (Spearman 0.6 to 1.0) is descriptive.

**Figure 37.** Drought alert confusion matrices (alert when soil moisture is below the station's own 30th percentile), normalised by row, on the contaminated overpasses at the strongest severity (P90). Rows: XGBoost on relative backscatter, and change detection. Columns: clean input and RFI without mitigation. Alert skill is weak even on clean input (44% and 42% of droughts flagged). RFI lowers both hits and false alarms.

**Figure 38.** Alert transitions from clean to contaminated predictions on the contaminated overpasses at severity P90 (20,053 overpasses), per model. The remaining overpasses keep the same alert. In every model the share of wrong alerts that become correct (2.7 to 6.8%) is at least as large as the share of correct alerts that become wrong (2.3 to 3.9%). This happens because RFI pushes predictions in one direction against a weak baseline.

**Figure 39.** Flip rate on contaminated overpasses (a, c) and drought alert F1 score (b, d) against severity, for clean input, RFI without mitigation, and detect and fill with the rolling z-score and with the selected detector. Rows: XGBoost on relative backscatter, and change detection. Detect and fill increases flips, and the selected detector does so already at the weakest severity. The drought alert F1 score is 38 to 42% for these two models, and no variant improves it.

**Figure 40.** Sensitivity analysis (outside the Holm family): damage as a share of the clean RMSE beyond the observed range (severity P90 to P100, extent P100, half of the overpasses contaminated). The dashed line is 5% and the dotted line 10%. Only the absolute-backscatter models (without rain features) cross 10%, and change detection stays below 4%.

**Figure 41.** Outer RMSE on clean input and with RFI per model and feature set, with intervals. Text gives how often a model was chosen by inner validation. Ridge regression (italic) has the lowest RMSE and is inner-selected in most folds, but it uses the radar weakly, so its damage is near zero.

**Figure 42.** Ridge regression diagnostic: mean correlation within stations between clean predictions and observations (reference setting, seed 0) against damage. Colour shows the model and marker shape the feature set. Models that follow soil moisture changes within a station (tree models, correlation about 0.45 to 0.53) also take more damage than ridge regression and change detection (about 0.27 to 0.30). This is a descriptive analysis derived from stored per-row predictions while making the figures.

**Figure 43.** Predicted against observed soil moisture for XGBoost on relative backscatter, on the contaminated overpasses at severity P90 (20,053 overpasses): (a) clean input, (b) RFI without mitigation. Colour is a log scale of overpasses per cell, and the line is the 1:1 line.

**Figure 44.** RMSE per station for XGBoost on relative backscatter, by network, for clean input and RFI without mitigation (all settings pooled). The station-to-station spread is far larger than the effect of RFI.

**Figure 45.** H6, descriptive only: (a) damage and (b) recovery by land cover class for XGBoost on relative backscatter, with the number of stations on the bars. Classes with fewer than 5 stations (cropland, other) have no interval and are hatched. In (b), filled bars are detect and fill and open bars are detect and discard. Damage is larger in shrubland and bare classes than in grassland, but those classes have only 5 stations each.

**Figure 46.** Exploratory analysis (not part of the formal hypotheses): damage in the reference setting by (a) soil moisture state relative to the station median and (b) heavy rain in the three days before the overpass, for the tree models on relative backscatter and for change detection. For the tree models, damage concentrates in drier-than-median conditions.

**Figure 47.** Exploratory analysis, same layout as Figure 46: damage by (a) NDVI tercile within each station and (b) season (four-month blocks). No clear pattern: these are null results.
