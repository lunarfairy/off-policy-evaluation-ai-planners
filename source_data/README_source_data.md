# Source Data

## Figure files (Source_Data_Fig1.csv … Source_Data_Fig6.csv)

Each file is extracted directly from the plotted matplotlib objects and holds one row per plotted value, so it
reproduces exactly what is drawn. Columns: `figure` and `panel` identify the panel; `panel_title`, `x_axis`,
`y_axis` and `subplot` repeat the panel's labels; `element` is the kind of graphical object (`line/marker`,
`scatter`, `interval` with end point `x_end`/`y_end`, `bar` with `bar_start`, `band vertex` for the outline of a
shaded interval, `heatmap cell` with `value`); `series` is the legend label; `x` and `y` are the plotted
coordinates in data units; `x_category` and `y_category` give the tick label for categorical axes; `style` records
colour, line style and marker; `marker_area` is the scatter marker area in points². Some panels (Figs 2b, 3a, 4a)
offset points horizontally for legibility, so the unshifted values are also provided in the tables below.

## Underlying tables

`Source_Data_Fig2a_table.csv`. Whole-game diagnostics per target and logger: design-only and Jensen bounds on log10 E[W^2] (M1, M2, bot model), descriptive logged-path product, zero-weight games. Columns: target, logging, factorised, n_groups, design_log10_bound, pathprod_log10_mean, pathprod_log10_min, pathprod_inf, traj_ESS, n_zero_weight, max_log10_w, sm_M1_inf_frac, sm_M1_jensen_log10, sm_M1_plugin_log10, sm_M1_log10_sd, sm_M2_inf_frac, sm_M2_jensen_log10, sm_M2_plugin_log10, sm_M2_log10_sd, sm_McKee_inf_frac, sm_McKee_jensen_log10, sm_McKee_plugin_log10, sm_McKee_log10_sd, grad_score, grad_score_se, grad_support_violation, grad_DM_lam0.1, grad_DM_lam0.02, jensen_min.

`Source_Data_Fig2b_Fig3a_onestep_table.csv`. All one-step target–logger pairs for documented and estimated propensities, full-sample and cross-fitted: IS, SNIS, DM, DR contrasts, standard errors (CR1, CR2), CAL statistic, ESS fraction, support-violation share. Columns: logging, propensity, target, model, fit, subset, support_violation, IS_diff, IS_diff_se, IS_diff_se2, DR_diff, DR_diff_se, DR_diff_se2, DM_diff, DM_diff_se, DM_diff_se2, CAL, CAL_se, CAL_se2, IS, IS_se, IS_se2, SNIS, SNIS_se, DR, DR_se, DR_se2, DM, DM_se, DM_se2, onpolicy, onpolicy_se, onpolicy_se2, DR_diff_se_gr, CAL_se_gr, ESS_frac, max_w, n_units, G, ess_games, mean_k_changed, tcrit.

`Source_Data_Fig2b_Fig3b_reliability_table.csv`. Reliability label per evaluable target: minimum DR coverage and maximum absolute bias across truths T1–T5. Columns: logging, target, min_cov, worst_truth, max_absbias, reliable, ESS_real.

`Source_Data_Fig3b_synthetic_table.csv`. Semi-synthetic performance per truth and target: coverage (t and normal), bias, RMSE for DR, DM and IS. Columns: truth, logging, target, n, truth_diff, ESS, M1_IS_diff_bias, M1_IS_diff_rmse, M1_IS_diff_cov_n, M1_IS_diff_cov_t, M1_IS_diff_width, M1_DR_diff_bias, M1_DR_diff_rmse, M1_DR_diff_cov_n, M1_DR_diff_cov_t, M1_DR_diff_width, M1_DM_diff_bias, M1_DM_diff_rmse, M1_DM_diff_cov_n, M1_DM_diff_cov_t, M1_DM_diff_width, M2_IS_diff_bias, M2_IS_diff_rmse, M2_IS_diff_cov_n, M2_IS_diff_cov_t, M2_IS_diff_width, M2_DR_diff_bias, M2_DR_diff_rmse, M2_DR_diff_cov_n, M2_DR_diff_cov_t, M2_DR_diff_width, M2_DM_diff_bias, M2_DM_diff_rmse, M2_DM_diff_cov_n, M2_DM_diff_cov_t, M2_DM_diff_width.

`Source_Data_Fig3c_calibration_null.csv`. Parametric-bootstrap replicates of the calibration statistic sum z^2/k under each truth. Columns: truth, rep, X_M1, k_M1, Xk_M1, Xk_M1_random, Xk_M1_neutral, Xk_M1_encouragement, X_M2, k_M2, Xk_M2, Xk_M2_random, Xk_M2_neutral, Xk_M2_encouragement.

`Source_Data_Fig4a_lopo_table.csv`. Leave-one-planner-out backtest: observed final cooperation and held-out predictions (bot model, M1, M2) with intervals. Columns: cond, obs, obs_lo, obs_hi, McKee, M1, M1_lo, M1_hi, M1_err_lo, M1_err_hi, M1_covers, M2, M2_lo, M2_hi, M2_err_lo, M2_err_hi, M2_covers.

`Source_Data_Fig6_table.csv`. Logging designs: model-predicted cooperation (M1, M2, bot), ESS fraction per direction, effective units per game. Columns: kind, par, Y_M2, Y_M1, Y_bot, median_ess, min_ess, n_support_violation, eff_cd_cut1, eff_cd_add1, eff_min, ess_CC_absent(add)->0, ess_CC_absent(add)->1, ess_CC_present(delete)->0, ess_CC_present(delete)->1, ess_CD_absent(add)->0, ess_CD_absent(add)->1, ess_CD_present(delete)->0, ess_CD_present(delete)->1, ess_DD_absent(add)->0, ess_DD_absent(add)->1, ess_DD_present(delete)->0, ess_DD_present(delete)->1, whole_exclusion, whole_conciliation, whole_random, whole_neutral, whole_cd_a0.50_d0.50.

## Derived results (`../derived_results/`)

`real/` holds the outputs of `run_rev.py` on the OSF data: `audits.json` (data and propensity audits),
`invariance.json` and `perm.json` (likelihood-ratio statistics and their permutation replicates),
`planner_values_point.json` and `planner_values_boot.json` (model-based planner values and 200 bootstrap refits),
`lopo.json` (backtests), `onestep.csv` (all one-step estimates), `is_diagnostics.csv` (whole-game diagnostics and
policy derivatives), `logging_design.json` (logging designs) and `run_meta_real.json` (run parameters, seeds,
library versions and wall time). `synthetic/` holds the gzipped semi-synthetic replicate files of `run_synth2.py`,
the whole-game truths and the run metadata. `tables/` and `numbers.json` are written by `make_numbers.py` from these
files. `toy.json` is the output of `toy_second_moment.py`. Probabilities and cooperation rates are fractions in [0, 1];
contrasts are differences in next-round or final-round cooperation probability; ESS fractions are Kish effective
sample sizes divided by the number of eligible units.
