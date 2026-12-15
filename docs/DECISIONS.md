# Design decisions

Numbered log. Each entry gives the decision, the reason, and the evidence where it was checked. Later changes are added as new entries that reference the old number. Entries are never rewritten silently. After the `prereg-v1` tag, changes to frozen items are marked **DEVIATION**.

Sources of evidence:
- **[data]** data-feasibility check of the live archive, 2026-11-08;
- **[compute]** timing runs on this laptop;
- **[verify]** API checks the lead ran on interpret 0.7.8;
- **[method]** the method-design draft;
- **[lit]** `LITERATURE.md`.

---

## Data

**D-01. Source: Binance public archive, spot monthly klines. No raw data in the repository.**
- *Reason:* it is public, has long history, and has checksummed monthly files. Spot data avoids funding and perp-basis confounds.
- *Evidence [data]:* S3 listing via `s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=…`; `.CHECKSUM` files are sha256sum-format and all of about 435 downloaded files verified.
- *Parser note:* objects uploaded from 2025-02 onward carry `ChecksumAlgorithm`/`ChecksumType` XML elements that silently broke a regex parser. Use an XML parser.

*(Superseded by D-34.)* **D-02. Symbols: BTCUSDT, ETHUSDT, BNBUSDT, LTCUSDT, XRPUSDT. Reserves: ADAUSDT, TRXUSDT.**
- *Reason:* the five longest continuous USDT spot histories among liquid pairs.
- *Evidence [data]:* first months are BTC and ETH 2017-08, BNB 2017-11, LTC 2017-12, XRP 2018-05; all have files through 2026-10 with no missing months. The lead independently re-listed the XRP and LTC first/last files.
- SOL (2020-08) is too short for 83 windows.
- Open question O-3 (BNB).

*(Amended by D-34 for SOL.)* **D-03. Common range 2018-06-01 to 2026-10-31.**
- *Reason:* it starts after XRP's partial first month and after the 2018-02-08/09 outage (32 h).
- *Evidence [data]:* gaps are exchange-wide (BTC and ETH identical). None occur in 2022 or from 2024 onward. Inside the range the largest gaps are 10 h.

**D-04. Download 15m klines, model on 1h bars aggregated from them.**
- *Reason:* 1h modelling bars carry less microstructure noise and fewer gap bars, while 15m sub-bars give better realised-variance estimates for features and targets.
- *Evidence:*
  - [compute] row count barely drives EBM cost (4× rows ≈ 2.7× time), so this is a statistical choice, not a computational one;
  - the data sub-agent and the method draft both recommended 1h.
- 15m modelling (h = 16) is a Tier 2 sensitivity arm.
- Open question O-1.

*(Superseded by D-33.)* **D-05. Primary horizon h = 4 hours. Secondary h = 24.**
- *Reason:* with overlapping labels, n_eff per 12-month window is about n/h. That gives about 2,190 at h = 4 against about 365 at h = 24.
- *Conflict resolved:* the method draft suggested h = 24 as primary. Rejected, because n_eff ≈ 365 per window would leave direction-target shapes almost entirely noise.
- One shared h across targets keeps the purge and overlap structure identical.

*(Gap tolerance revised by D-43.)* **D-06. Cleaning rules.**
- *Rules:* units normalised by magnitude (values above 1e14 are µs); off-grid bars snapped to the grid; O=H=L=C zero-volume bars treated as missing; truncated bars flagged; no forward-fill across gaps; 1h bars valid only if all four 15m sub-bars are valid; feature and label validity masks.
- *Evidence [data]:*
  - spot timestamps are µs from the 2025-01 file onward, documented in the README and confirmed in the files (`1735689600000000`); futures are unaffected;
  - 2018-02-09/11 bars are offset by +28m14s;
  - BTC 1h has 4 zero-volume placeholders and 15 truncated bars.
- Each file's sha256 and Last-Modified go into a manifest, because Binance replaces files occasionally (README `updates/` note).

## Features and targets

*(Amended by D-35: 16 features.)* **D-07. A fixed set of 14 scale-free features** (PLAN §5.1).
- *Reason:* it matches your generic list (returns, RV, volume z-scores, range and position in range, time). It is large enough for interesting shapes and small enough to compare.
- Every continuous feature is normalised by its own trailing history, so a vol regime shift does not slide feature distributions along the x-axis and look like shape drift [method, pitfall 1].
- Feature selection is out of scope.

*(Day of week confirmed under D-35.)* **D-08. Hour of day and day of week are nominal features.**
- *Reason:* a sin/cos pair produces two shape functions that cannot be read on their own.
- Day of week is added beyond your list because crypto has a strong weekend vol pattern. Confirm under O-4.

**D-09. Three targets.**
- Direction (near-noise).
- Normalised forward log RV, log(RV_fwd / RV_168h) (positive control).
- Direction circularly shifted by a fixed random offset of 90–400 days that is not a multiple of 24 h or 168 h (no-signal control).
- *Reason:*
  - the vol target is known to be learnable [lit: Corsi 2009; Dudek et al. 2025], so stable explanations there are not "stable because nothing was learned";
  - the circular shift keeps the label's autocorrelation and overlap, so the control has the same n_eff as direction; an iid permutation would not.
- Normalised rather than raw vol: open question O-2.

## Models

**D-10. Hyperparameters fixed across all windows. No per-window tuning.**
- *Reason:* per-window tuning creates explanation drift by itself [lit: Müller et al. 2023].

**D-11. Primary EBM = interpret 0.7.8 defaults (outer_bags = 14, max_bins = 1024, …) with `interactions=0`, explicit seeds and `n_jobs=1`.**
- *Reason:*
  - Q2 is about the variance a practitioner sees from a single default fit;
  - interactions=0 gives a clean GAM with identifiable main effects and the same model class as logistic regression.
- *Conflict resolved:* the compute sub-agent recommended a reduced config (outer_bags = 4, interactions = 10, max_bins = 256) to save time. Rejected for the primary arm. Measured cost of 14 bags without pairs is 3.0 s per fit at 8,760 rows [verify], so defaults are affordable, and reducing bags would change the very variance we measure.
- *Evidence [compute]:* same-seed fits are bit-identical at n_jobs = 1 and −1, so parallelising across fits is safe.

*(Pair count for 16 features in D-35.)* **D-12. Interactions are studied in a separate arm with `interactions=5`. Pairs are purified before pair-shape comparison.**
- *Reason:* the default "3x" means 42 pairs for 14 features, which dilutes everything and costs about 85 s per fit.
- *Evidence [verify]:* on 0.7.8, main-effect `term_scores_` are bit-identical (max abs diff 0.0) between interactions = 0 and 5 with the same seed and bags. Pairs are fitted after the mains, with the mains frozen. Only the intercept moves, by about 3e-4. So the pair arm cannot contaminate the primary analysis.
- Pairs are only mean-centred by default (`purify_result=False` [method, source-read]), hence explicit purification [lit: Lengerich et al. 2020].

**D-13. Internal validation uses time-ordered `bags`. Layout: last 15% of the window is validation, h-row purge before it, per-bag 85% of contiguous 168-row training blocks. Array shape (n_samples, outer_bags).**
- *Reason:* EBM's default random 15% validation split leaks with overlapping labels, makes early stopping overrun, and inflates instability.
- *Correction [verify]:* the method draft read the GitHub develop branch and claimed the shape must be (outer_bags, n_samples). On the pinned 0.7.8 that shape raises `ValueError: bags has 8760 bags and self.outer_bags is 14 bags`, while (n_samples, outer_bags) works, matching the documentation.
- This behaviour is pinned in `tests/test_interpret_api.py`.
- At least one −1 row is required, otherwise early stopping is disabled [method, source-read].

## Metrics

*(16 features since D-35.)* **D-14. Primary rank metric: weighted Kendall τ, with hyperbolic top-weighting.**
- *Reason:* the bottom of a 14-feature ranking is near-zero noise, and plain Spearman or Kendall penalise churn there as much as at the top. Weighted τ handles ties and is one library call.
- RBO is a sensitivity check [lit: Webber et al. 2010].

*(Centring wording amended by D-46.)* **D-15. Shapes are compared as cell-averaged contributions on 50 pooled equal-probability cells of a pair-specific reference sample, re-centred under that common density.**
- *Reason:* fits have different bin edges, and each fit is centred under its own window density.
- *Evidence [verify]:* the bin-weighted mean of a term is about 1e-17, i.e. each fit is centred under its own density. len(term_scores_) = cuts + 3, with missing and unseen bins at the ends.
- Equal-probability cells make every summary density-weighted automatically, so sparse tails cannot dominate.
- The same estimator is used for EBM (`eval_terms`), XGB (SHAP) and LR (β·x).

**D-16. Primary drift statistic: DR_tot = between-window shape distance / noise-floor distance. Headline at Δ = 12 months (zero overlap). Equivalence margin [0.8, 1.25]; "drift" requires the CI lower bound above 1.25.**
- *Reason:*
  - normalising by an empirical floor answers the question as posed and is comparable across features, targets and models;
  - Δ = 12 removes the artificial similarity of overlapping windows.
- *Change from the method draft:* the draft used "lower bound > 1" for drift. Changed to 1.25 for symmetry with the equivalence margin, so that "drift" means material drift. A CI inside [0.8, 1.25] that excludes 1 is reported as "detectable but negligible".

**D-17. Noise floor: R_s = 5 seed-only full fits, plus R_b = 10 fits on independent half-samples of contiguous 168-h blocks.**
- *Reason:*
  - half-samples drawn without replacement reproduce the full-n sampling variance (σ²/n);
  - they avoid duplicate rows that interact with EBM binning and min_samples_leaf;
  - 10 replicates give about 18 df for a pooled two-window floor.
- The internal outer-bag SD (`standard_deviations_`) is only a diagnostic. It understates sampling noise.

**D-18. The floor is calibrated empirically: G0 gate on the shuffled control and on 3 stationary surrogates per symbol (BTC, ETH). Pre-specified fallback DR* = DR / median surrogate DR.**
- *Reason:* the σ²/n argument holds only for smooth estimators, and early-stopped boosting may not obey it.

## Design

*(Amended by D-34: SOL has 56 retrains.)* **D-19. Rolling 12-month windows, 1-month step: 83 retrains per symbol (τ = 2019-12 to 2026-10). Expanding windows only as illustration.**
- *Reason:* expanding windows stabilise by construction. A 12-month window gives about 8,700 rows. With a 1-month step, consecutive retrains differ by one month added and one dropped, which makes regime-change covariates precise.
- 6- and 24-month windows are exploratory.

*(Amended by D-44: the trailing-2-year R1 is primary.)* **D-20. Regimes: R1 = trailing 30-day RV percentile within the symbol's expanding history (primary); R2 = 90-day trend t-statistic; R3 = Amihud liquidity percentile. The full-sample HMM is descriptive only.**
- *Reason:* the three are simple, causal and distinct. Volatility is the most persistent and best-measured state.
- A full-sample HMM uses the future, so it lives in a separate module and every figure that uses it is labelled.

*(Direction-skill SE updated by D-33: about 0.06 AUC at h = 8.)* **D-21. Early-warning test.**
- Only leads k ≥ 0 count, because k = −1 is mechanical.
- Primary test: an incremental panel regression controlling for regime change, vol level, covariate shift (PSI) and prediction drift.
- Placebos: circular shifts of at least 6 months (999 draws), time-shuffled windows, and drift computed from the shuffled-target models.
- Vol target as primary. An equivalence bound (|partial r| < 0.2) defines "no useful early warning".
- *Reason:* drift and decay are both driven by the regime shift itself, so a raw correlation would fool us. n_eff ≈ 25–35 limits power, so "inconclusive" must be a possible outcome. Monthly direction-target skill is too noisy (SE ≈ 0.04 AUC).

**D-22. Statistics.**
- Stationary bootstrap over windows, with `arch` optimal block length floored at max(3, Δ); identical time blocks across symbols.
- n_eff reported for every estimate.
- Holm on the six primary tests; BH q = 0.10 on everything else.
- *Reason:* overlapping targets and autocorrelated windows invalidate naive SEs [lit: Politis & Romano 1994; Politis & White 2004; Patton et al. 2009].
- Crypto symbols are not independent replications.

**D-23. The XGBoost arm uses interventional TreeSHAP with a common 100-row background drawn from each pair's X_ref, on about 2,000-row evaluation sets, and only lags Δ ∈ {1, 12}.**
- *Reason:* path-dependent SHAP uses each model's own training cover as the background, which confounds drift.
- *Evidence [verify]:* interventional SHAP costs 1.3 s per 2,000 rows (3–9 s per 5,000) against about 0.5 s for the fit, so restricting lags keeps the arm at about 1.5 wall-h.

**D-24. In XGBoost, hour and day of week are integer codes. In the linear models they are one-hot, and coefficients are mapped back to raw units.**
- *Reason:* shap's interventional explainer support for native XGBoost categorical splits is not established. Integer codes still let trees isolate hours.
- Converting LR coefficients to raw units stops each window's scaler from redefining the axis.

## Engineering

**D-25. Parallelism across fits: 16 joblib loky workers, each fit single-threaded.**
- *Evidence [compute]:* about 4,300 reduced-config fits per hour, against 680–990 for sequential multi-threaded fits. About 10.5 effective cores. Results are deterministic across n_jobs.

**D-26. Content-addressed cache with one job per fit.**
- The key is a hash of the prereg config, the git SHA of `src/`, the data-manifest hash and the job fields.
- Writes are atomic, and the runner skips finished keys.
- A second cached stage computes pair metrics.
- *Reason:* the grid is resumable after a kill, and results are traceable to code and data versions.

*(Amended by D-37: plus a Zenodo record.)* **D-27. Pre-registration is frozen as git tag `prereg-v1` before the first slice touches real data. Only the fallbacks in PLAN §9.7 may change afterwards. Anything else is a logged DEVIATION, and the affected hypothesis is demoted to exploratory.**
- *Reason:* the slice uses BTC data that is also in the confirmatory grid. Freezing first keeps the slice from steering the hypotheses.

*(Amended by D-33: h = 8.)* **D-28. First slice: BTCUSDT, h = 4, EBM interactions = 0, all three targets, all 83 windows, R = 5 + 10, plus 1 surrogate. Under 1 wall-hour.**
- *Reason:* it is the minimum that can show whether the idea holds. A noise floor plus drift on the near-noise target alone could not tell "the market changed" from "there was never a signal". The vol and shuffled targets add only about 0.2 h, so they are included.
- The go/no-go criteria are in PLAN M2.

*(Confirmed and extended by D-38.)* **D-29. Licensing: MIT for code (proposed); data not hosted; derived artefacts under CC BY-NC-SA 4.0 with attribution to Binance Vision.**
- *Evidence [data, re-checked by lead]:* the Binance Vision Dataset Terms v1.0 (last updated 2026-08-26) license the datasets under CC BY-NC-SA 4.0, prohibit hosting, and require derivative works to keep the licence and credit. https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md
- Open question O-6.

**D-30. Pinned environment: interpret-core 0.7.8, xgboost 3.4.1, shap 0.54.1, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, joblib 1.6.0, Python 3.13.2; `arch` to be added at M0.**
- *Reason:* D-12, D-13 and D-15 depend on version-specific `interpret` behaviour that differs between the docs, the develop branch and the release. Any version bump must pass `test_interpret_api.py`.

**D-31. Literature: arXiv 2512.15780 was rejected.**
- The sub-agent described it as showing explanation drift ahead of AUROC drops in financial ML. Its landing page is an adversarial-robustness paper.
- The lead also re-checked the five most load-bearing preprints, and added three adjacent works it verified itself [lit].

**D-32. Only the timing script is committed at the planning stage (`scripts/time_fits.py`, synthetic data only).**
- The lead's API verification checks (D-12, D-13, D-15) become pytest tests in M1 rather than a loose script.

---

## Revision 1: your answers of 2026-11-08

**D-33. Primary horizon h = 8 hours on 1h bars; secondary h = 24. Supersedes D-05.**
- *Reason:* your choice (O-1).
- *Consequences:*
  - n_eff per 12-month window ≈ 8,760 / 8 ≈ 1,095;
  - the purge and the validation-tail gap are 8 rows;
  - the forward-vol target uses 32 fifteen-minute sub-bars;
  - one test month has n_eff ≈ 90, so monthly direction-skill SE ≈ 0.06 AUC. That strengthens the case for running H4 on the vol target;
  - the 15m sensitivity arm uses h = 32 bars.
- Compute is unchanged.

**D-34. Symbols are BTCUSDT, ETHUSDT, XRPUSDT, SOLUSDT, each on its own range, analysed as an unbalanced panel with a balanced-panel sensitivity check. Supersedes D-02, amends D-03 and D-19.**
- *Reason:* your choice (O-3).
- SOL is used from 2020-09-01, the first full month, giving τ_1 = 2022-03-01 and 56 retrains (44 Δ = 12 pairs). BTC, ETH and XRP keep 83. Total: 305 retrains.
- Cutting every symbol to SOL's range would have discarded 27 retrains each from BTC, ETH and XRP, including the 2020–21 cycle.
- *Evidence [lead, 2026-11-08]:*
  - S3 listing: SOLUSDT 1h and 15m monthly files cover 2020-08 to 2026-10 (75 each), and all 150 sha256 checks pass;
  - first bar 2020-08-11 06:00 UTC;
  - 1h: 19 missing bars out of 54,546, in 10 runs; 15m: 93 out of 218,184;
  - 3 zero-volume placeholders and 6 truncated bars;
  - every gap falls on the exchange-wide outage dates already seen in BTC (largest: 2021-08-13, 4 h).
- BNB and LTC are dropped.
- The regime label R1 for SOL exists from 2021-09.

**D-35. Two features added, for 16 in total. Day of week kept. Amends D-07 and D-08.**
- `taker_imb_4h`: share of taker-buy quote volume over the last 4h, minus 0.5.
- `xret_4h`: the partner asset's vol-normalised 4h return. The partner is BTC for ETH, XRP and SOL, and ETH for BTC.
- *Reason:* your choice (O-4).
- The partner for BTC is ETH because a BTC-on-BTC copy would duplicate `ret_4h`, and EBM splits shape mass between duplicates at random, which would create artificial instability.
- Drift is measured within symbol, where the feature is fixed, so the asymmetry does not bias the main metrics.
- With 16 features there are P = 120 possible pairs, and the default "3x" setting would select 48.
- The timing runs already used 16 features, so the compute estimates stand.

**D-36. Positive-control target confirmed: log(RV_fwd,h / RV_168h). Raw log RV is exploratory. Confirms D-09.**
- *Reason:* your choice (O-2).

**D-37. Pre-registration: annotated git tag `prereg-v1` + SHA-256 hash list + an embargoed Zenodo record that you deposit. Amends D-27.**
- *Reason:* you asked for my recommendation (O-5).
  - A git tag alone can be rewritten.
  - An embargoed Zenodo record has public metadata and a DOI immediately, keeps the files private until a chosen date, and the hashes in its description prove the content.
  - Researchers already use Zenodo embargoes for exactly this, e.g. https://zenodo.org/records/23839234 [lead, web check].
- *Why not OSF:* OSF is running a "Project Transition". A library guide (https://lib.guides.umd.edu/c.php?g=1136217&p=8292722) reports no new OSF projects from 2026-11-16 and read-only projects from 2027-02-19, and OSF's help page says a registration creates a connected project (https://help.osf.io/article/330-welcome-to-registrations). Too uncertain to depend on now.
- Creating the Zenodo record needs your account. I prepare the files.

**D-38. Licensing confirmed: MIT for code; derived data, figures and model artefacts under CC BY-NC-SA 4.0 with attribution to Binance Vision; no raw or processed data in the repository. Extends D-29.**
- *Reason:* your answer (O-6).

**D-39. Compute budget accepted: Tier 1 ≈ 3.6 h (≈ 5 h with margin), Tier 2 ≈ 4.7 h (≈ 6.5 h). Tier 2 is kept in full.**
- *Reason:* your answer (O-7). Recomputed for 305 retrains.

---

## M0: data pipeline (2026-11-08)

**D-40. Archive self-inconsistency rule: hours whose prices disagree between the archive's 1h and 15m files are invalid; hours where only volume disagrees are flagged `volume_suspect`. Extends D-06.**
- *Evidence [M0 build]:* each 1h bar aggregated from the 15m files was compared with the archive's own 1h file.
  - Hours compared, valid in both: BTC 80,466; ETH 80,406; XRP 74,352; SOL 54,514.
  - Prices match exactly everywhere except one XRP hour (2022-04-29 09:00: close 0.6315 from the 15m files, 0.6313 in the 1h file).
  - Volume and trade counts disagree in 8 (BTC), 7 (ETH), 4 (XRP) and 4 (SOL) hours. In every case the 1h file reports *more*, by a factor of 1.000–1.52 (e.g. BTC 2017-12-04 09:00).
  - Several of these hours are shared across symbols (2021-04-22 02:00, 2021-04-23 01:00 and 02:00).
  - The one XRP price conflict falls in an hour that also disagrees on volume.
- *Reason:*
  - Our aggregation is verified against hand-computed bars in `tests/test_bars.py`, so the disagreement lies between the archive's own files.
  - We cannot tell which file is right. Prices drive returns, RV and targets, so any price doubt invalidates the hour. Volume doubt only affects volume features, which treat flagged hours as missing.
- This affects 1 invalid hour and ≤ 8 flagged hours per symbol. It is pinned in `tests/test_data_archive.py`.

**D-41. The full available history is downloaded, not only the analysis range. The archive's 1h files are downloaded only as a cross-check.**
- *Reason:*
  - The regime label R1 uses each symbol's expanding history from its first bar.
  - The cross-check is what found D-40.
  - Extra cost: 798 files, 74 MB.
- Download policy:
  - The terms (§7.1) publish no numeric rate limit. We use 4 threads, retries with exponential backoff on 429/5xx, and a generic User-Agent.
  - Every file is verified against its `.CHECKSUM` before it is kept.
  - Re-runs re-verify and skip existing files.

**D-42. M0 acceptance results.**
- All 798 files verified (manifest hash `bf30026133152753…`).
- The µs switch is at the 2025-01 file for all 4 symbols and both intervals.
- Missing-bar counts reproduce the independent planning audit exactly (1h archive: BTC 127, ETH 127, XRP 87, SOL 19; 15m: BTC 562, SOL 93).
- First bars: BTC 2017-08-17 04:00, XRP 2018-05-04 08:00, SOL 2020-08-11 06:00.
- Invalid hours inside the analysis ranges: BTC, ETH and XRP 113 of 73,800 each (0.153%, the same exchange-wide outages); SOL 32 of 54,048 (0.059%). The longest invalid run is 10 h (2018-06-26).
- Candidate volume-regime breaks for R3 are listed in `notebooks/00_data_audit.ipynb` §6, for example BTC 2023-04 (log quote volume −1.59). Their causes are not yet established; they must be dated before H3 is interpreted.

---

## M1: features, targets, regimes, splits (2026-11-09)

Implemented by four sub-agents (one per module, each with its own files). The lead wrote the shared primitives (`series.py`) and the configs, reviewed the code, and verified it independently (D-47).

**D-43. Gap tolerance has two classes. Revises D-06.**
- **Window rule:** an aggregation over k raw hourly values needs ceil(0.90·k) of them (`series.MIN_FRAC`).
- **History rule:** a reference or history window over derived values needs ceil(0.50·n) (`series.MIN_FRAC_HISTORY`). This covers the 180-day `rv_level_pct` history, the 30 lagged `qv_z_24h` values, and the 30/90/365-day windows of daily regime inputs.
- Labels stay strict.
- *Reason [features and regimes implementers, confirmed by lead]:* the single 0.95 rule cascaded. One outage of 9 h or more blanked σ for a week, `rv_level_pct` for up to 180 days, and R1 for 30 days. BTC lost 13% of its feature rows (37% in 2019; 124 undefined R1 days after first definition).
- *After the change:*
  - `features_ok` from analysis_start: BTC 0.990, ETH 0.990, XRP 0.969, SOL 0.962.
  - No undefined R1 days after first definition.
  - The longest in-range outage (10 h) is below the 16 h a 168 h window tolerates.
- Decided before any model was fitted.

**D-44. Primary R1 is the trailing-2-year percentile (`r1_vol_2y`). The expanding-history version (`r1_vol`) becomes a sensitivity check. Amends D-20 and PLAN §8.**
- *Reason [regimes implementer's smoke run]:* crypto volatility trends down, so against an expanding history the "high" state almost disappears after 2022. BTC has 0% high in 2023 and 2025, the H3 covariate C has median 0, and only 13 retrains have C ≥ 0.5. That label could not test H3.
- *Under the 2-year version (BTC):* high share 23% overall; C mean 0.33, median 0.10; 29 retrains with C ≥ 0.5.
- The two versions are identical until 730 days of history exist.
- The decision uses only the distribution of the regime labels, never any model output or target relationship.
- **Confirmed by the user on 2026-11-09.**

**D-45. Rows that are 0 in every bag must not be passed to `fit`. The M2 model wrapper drops them.**
- *Evidence [lead, pinned in `tests/test_interpret_api.py::test_labels_of_rows_excluded_from_every_bag`]:* in interpret 0.7.8 the labels of such rows (the purge before the validation tail) leave every shape function bit-identical, but they move the **intercept**, for the classifier and the regressor alike.
- Dropping the rows removes the effect exactly.
- Validation (−1) rows also enter the intercept. That is acceptable: their labels are observed by τ.

**D-46. Further interpret 0.7.8 facts pinned by the splits implementer.**
- **Centring:** `bin_weights_` counts every row passed to `fit` (+1, 0 and −1), so each fit is centred under the density of all rows passed, not only its +1 rows. This amends the wording of D-15. Cross-window comparisons re-centre under the pooled density anyway.
- **Bin lookup:** score index = `np.digitize(x, cuts) + 1` with `right=False` (a value exactly on a cut goes to the upper bin); NaN goes to index 0.
- **Replication counts:** counts > 1 in `bags` are accepted and act approximately like integer sample weights, so protocol (ii) is usable.
- **Determinism:** `n_jobs` does not change results.
- **Early stopping:** `best_iteration_` ≈ 1,200 rounds against `max_rounds` 50,000 with time-ordered bags.
- **Purge size:** the h-row purge from `label_time(ts) = ts + (h+1) h ≤ τ` drops exactly h rows on a full grid. PLAN §7's "i + h ≤ τ" is shorthand for this.

**D-47. M1 verification by the lead.**
- `tests/test_m1_handcheck.py` re-derives every feature, both targets at h = 8 and h = 24, and the R1 (both versions) and R2 states for 25 random real BTC rows or 15 random days. It uses a separate numpy code path from the raw 15m grid and none of the package's helpers.
  - Agreement is within 1e-9 relative.
  - A deliberate off-by-one (hour t inside the `qv_z_1h` reference window) would change the value by 6%, so the check can fail.
- End-to-end truncation test on real data at 2019-05-15 03:00, 2021-04-23 01:00, 2023-03-24 12:00 and 2025-01-01:
  - features before the cut, labels whose label time is at or before the cut, and regime states of days ending before the cut are bit-identical with and without all later raw data.
- `series.forward_mean_strict` was rewritten after the targets implementer found that a running rolling sum carried about 1e-16 from beyond t+h. That is not information leakage, but it broke bit-exact no-lookahead tests.
- Full suite: all tests pass (see M1 summary).

**D-48. M1 descriptive facts, for the record (no models fitted).**
- **Shuffle offsets:** BTC 239.6 days, SOL 231.5 days.
- **Direction base rate:** BTC h=8 is 0.515 from 2018-06.
- **Exact-zero 8h returns** are dropped: SOL 0.34% (tick-size discreteness at low prices), BTC 5 rows.
- **Mean of `y_vol_h8`:** BTC −0.40 (a log-mean below a log-mean of a right-skewed variance; expected).
- **Usable training rows per window (features plus h=8 labels):** 8,415–8,775 across all 305 windows.
- **Primary R1 coverage of the first training window:** BTC and ETH 100%, XRP 54%, SOL 51%, because those symbols need 365 days of history first (PLAN §8).
- **R1 flicker:** R1 changes state about 10–17 times a year. Short runs near the tercile cuts inflate the event indicator E. C, the primary H3 covariate, is a share-based measure and less affected. No hysteresis is added (not pre-registered).

---

## Pre-registration freeze (2026-11-17)

**D-49. Consistency pass before the freeze. No model had been fitted on real data.**
- PLAN §2, §3, §9 and `configs/prereg.yaml` were checked against D-01 to D-48. Fixed:
  - PLAN §8 still called the expanding-history R1 primary and the trailing-2-year version the sensitivity check, the reverse of D-44. Corrected; PLAN §2 now names `r1_vol_2y` as the primary R1, and H3's covariate C uses it.
  - PLAN §8 said only SOL's first windows are partly labelled. XRP's are too (D-48). The first defined R1 days, read from the panel (regime labels only), are 2018-09-05 (BTC), 2018-09-08 (ETH), 2019-05-19 (XRP) and 2021-08-26 (SOL).
  - PLAN §12 says `prereg.yaml` holds "metrics, thresholds", but it held only targets, windows, validation, replicates and regimes. Added, transcribed from PLAN §2, §6, §7, §9, §13 and D-11, D-23, D-24, D-43, D-45, D-46: symbols, gap tolerance, the purge rule, the EBM, XGBoost and linear configurations, the explain and stability settings, the surrogate design, every hypothesis threshold, the statistics settings, the §9.7 fallbacks and the M2 go/no-go criteria. Existing keys are unchanged.
  - The EBM defaults recorded in `prereg.yaml` were read from the installed interpret 0.7.8 signatures (`inspect.signature`, no fitting) and match PLAN §7.
  - PLAN §6.1 said each term is centred under its own *training* weights; D-46 found the weights count every row passed to `fit`. Wording corrected, and the D-46 lookup convention (`right=False`, NaN to index 0) added.
  - PLAN §7 now states the exact purge (D-46) and the D-45 rule that rows which are 0 in every bag are dropped before `fit`.
  - `configs/features.yaml` described the old 0.95 gap tolerance. Corrected to D-43 (0.90 window rule, 0.50 history rule).
  - Amendment markers added in front of D-06, D-12, D-14, D-15, D-20 and D-21, pointing to the later entries that changed them (D-21's SE of 0.04 AUC was for h = 4).
  - "DRAFT" note removed from `prereg.yaml`; PLAN status line updated.
- The test suite passes unchanged (145 tests).

**D-50. Clarifications written into the pre-registration before the freeze.** Each fills a gap the plan left open. None uses any model output.
- **Surrogate mean block length: 252 hours**, the midpoint of the pre-stated "1–2 weeks". Rows from [τ_1 − 12 months, τ_last + 1 month) are resampled circularly in time order, features and targets jointly, and placed on the original timestamps so that windows, purge, bags and test months are built as for real data.
- **G0 fallback check.** The shuffled control has no surrogate counterpart, so its DR* uses the direction-target surrogate. DR* passes if the 95% CI of its median at Δ = 12 lies inside [0.8, 1.25] for the shuffled control and for the surrogates themselves. The surrogate check tests only dispersion, because its median is 1 by construction.
- **X_ref for a pair** is the union of the rows the two windows pass to `fit` (overlapping rows count once), capped at 20,000.
- **Per-window SNR** (used by H1-dir and M2 criterion 3): A²_j is the mean of A²_{m,j} over the 5 seed-only fits; A²_j and σ²_tot,j are both computed on X_ref = the window's own rows. Summaries over windows are medians.
- **Primary skill** uses the seed-ensemble mean prediction (mean of the 5 seed-only full-window fits) on the test month; per-fit skill is also reported. Vol climatology is the training-window mean of `y_vol`; the direction base rate is the training-window mean of `y_dir`.
- **M2 wall-time estimate** for criterion 4, from the PLAN §11.2 unit costs: 6,225 fits, about 20,200 CPU-seconds, **0.53 wall-hours** at 10.5 effective cores (PLAN §13).

**D-51. Freeze.** `configs/prereg.yaml`, `configs/features.yaml`, `docs/PLAN.md`, `docs/DECISIONS.md` and `src/` are frozen by the annotated tag `prereg-v1`. Their SHA-256 hashes, and how to recompute them, are in `docs/PREREG_HASHES.txt`. The Zenodo deposit is prepared in `docs/ZENODO_DEPOSIT.md`, added after the tag because it quotes the tagged commit; the DOI is recorded in a later entry. From here on, any change to a frozen item other than a PLAN §9.7 fallback is a **DEVIATION** (D-27).

---

## After the freeze

**D-52. DEVIATION from D-37 and PLAN §2 (pre-registration rule) and §13: no Zenodo record. The pre-registration rests on the annotated git tag `prereg-v1` and the SHA-256 list in `docs/PREREG_HASHES.txt` only.** (2026-11-17)
- *Reason:* your decision, before any model was fitted on real data.
- *Consequence:* there is no third-party timestamp. A reader has to trust the git history (the tag, its commit date, and the hashes) that the plan was fixed before the slice. The paper must say so plainly and must not call the study "registered" in the sense of a public registry.
- *Scope:* this changes how the freeze is evidenced, not what is frozen. No hypothesis, metric, target, horizon, feature or test changes, so no hypothesis is demoted to exploratory.
- M2 starts without the DOI condition of PLAN §13; open question O-9 is closed.

---

## M2: first slice (2026-11-17)

Implemented by five sub-agents (models, runner, explain, stability metrics, surrogate), one per module, each against the interface spec `docs/M2_SPEC.md` written by the lead. The lead wrote the shared primitives (`panel.py`, `stats/bootstrap.py`), the comparison stage (`runner/compare.py`), the go/no-go evaluation (`report/slice.py`), reviewed the code, and verified it independently (D-54).

**D-53. Engineering choices made during M2 (none touches a frozen item).**
- **Fit cache key (amends D-26).** The key hashes the files that determine a fit (`config.py`, `series.py`, `panel.py`, `splits/*`, `models/*`, `stability/surrogate.py`, `runner/jobs.py`, `runner/execute.py`, plus the interpret version), not the git SHA of all of `src/`. *Reason:* a key over all of `src/` would invalidate every fit whenever metric or report code changed, and the metric stage reads fits without changing them. The git HEAD SHA and a dirty flag are still stored in every fit's metadata. The prereg part of the key hashes `configs/prereg.yaml` and `configs/features.yaml` with LF line endings; the data part hashes the manifest hash and the panel file.
- **Storage.** Term scores are float32 (PLAN §11.2); continuous bin cuts are stored as float64, so that bin membership of any value is exactly what the fitted model used; nominal categories as int64. Nothing is pickled. About 190 KB per fit.
- **Classifier labels.** The panel stores `y_dir` and `y_shuf` as float 0.0/1.0. interpret 0.7.8 turns float labels into the string classes `'0.0'`/`'1.0'`, so the fit job casts them to int64 (after checking they are 0/1).
- **Surrogates.** `hour` and `dow` travel with their source row like every other column (PLAN §9.3: "(feature, target) rows" resampled jointly), so in a surrogate they need not match the new timestamp.
- **Not implemented at M2 (secondary metrics):** the noise-floor ratio for the importance TV distance (PLAN §6.3 does not define its floor), the feature-family distance, local monotonicity on decile steps. They are added before M3.

**D-54. M2 slice results and verification (BTCUSDT, h = 8; 6,225 fits; `notebooks/01_slice_noise_floor_and_drift.ipynb`).**
- *Lead's verification (independent of the implementers):*
  - `tests/test_m2_verify.py` with the naive reference `tests/m2_reference.py` (written from PLAN §6 without reading the implementers' code). Known answers: identical shapes give 0; a sign flip gives d² = 4A², ρ = −1, SA = 0, nd² = 4; a difference beyond the data is invisible, and one confined to the top cell gives exactly δ²ω(1 − ω); step functions with different bin edges, or with a centring offset, give identical shapes; `drift_pair` matches the reference to 1e-9.
  - `scripts/verify_floor_synthetic.py`: real EBM fits (prereg settings) on a stationary synthetic process, 48 windows, 1,440 fits. Implementation agrees with the reference to 1e-15. At Δ = 12: DR = 1.11 [0.93, 1.24] (regression target), 0.83 [0.72, 1.08] (weak-signal classifier). At Δ < 12, DR_adj is well above 1 (1.4–2.3): shifting a window by a month moves an early-stopped EBM more than its 1/12 data turnover predicts. Short-lag γ therefore has to be read against the surrogate's γ at the same Δ (PLAN §9.3).
  - Kill-and-resume on the real grid (`scripts/kill_resume_trial.py`): hard kill of the process tree after 151 s. No partial or temporary files, no surviving processes, no fit appeared or vanished after the kill; the restart skipped all 467 finished fits. **16 fits were lost** (one per busy worker), which is the design bound but one more than the pre-registered "fewer than 16": criterion 1 fails by one.
- *Go / no-go (PLAN §13 M2):*
  1. End-to-end run with resume: passes except the strict count (16 lost, criterion says < 16).
  2. **G0 fails, and so does the DR* fallback.** Median DR_tot at Δ = 12 (n = 71, 95% CI): shuffled 0.44 [0.28, 0.60]; surrogate dir 0.64 [0.49, 1.03]; surrogate vol 1.25 [1.15, 1.34]. DR*: shuffled 0.69 [0.44, 0.94]; surrogate dir CI [0.77, 1.61]; surrogate vol [0.92, 1.07].
  3. Positive control passes: 8 features with median vol SNR > 4 (hour 17.1, range_1h 16.5, qv_z_1h 12.6, dow 11.0, rv_ratio_4h 9.4, rv_ratio_24h 8.4, rv_level_pct 6.2, pos_range_168h 4.6); vol OOS R² > 0 in 83 of 83 months, median 0.35. Direction skill is about 0 (median log-loss skill 0.002), the shuffled control 0.000.
  4. Wall time passes: 0.64 h against 0.53 h (ratio 1.21).
- *Diagnosis of the G0 failure (control arms only).* The full-window fits behave as σ²/n estimators: on the shuffled target the cross-window distance at Δ = 12 is about twice the fitted-noise amplitude A² of a full fit, as theory says. The half-sample floor does not: half-sample fits carry 4.6× (not 2×) the full fit's noise amplitude, and σ²_tot is 2.8× A²_full (theory: 1). Boosting rounds do not shrink with n (≈ 2,800 for classifiers, ≈ 9,700 for regressors, half and full alike), so with half the rows an EBM fits disproportionately more noise per bin. The PLAN §6.4 argument that half-samples reproduce σ²/n holds only for smooth estimators, as §9.3 warned. Where signal dominates (surrogate vol) the bias reverses, which is why a single DR* rescaling cannot fix both.
- *Consequence (PLAN §2):* the floor must be fixed before any real-target drift result is looked at. Real-target γ(Δ), DR over time, per-feature DR and the shape gallery are withheld from the notebook. **Disclosure:** a summary printout during the run also showed the real dir and vol γ medians to the lead; they have not been interpreted or used.
- The seed share is about 2% for every target, but it is σ²_seed / σ²_tot with the inflated σ²_tot, so it is not interpretable either until the floor is fixed.
- *Re-timed compute (PLAN §11.4):* mean single-thread fit 4.3 s (classifier, full window), 3.3 s (classifier, half-sample), 8.2 s (regressor, full), 7.5 s (regressor, half): 1.4–1.9× the synthetic timings of §11.1, because real data runs more boosting rounds. The 16 loky workers deliver 14.1 effective cores, not 10.5, so wall time grows only 1.2×. Tier 1 EBM arms: about 1.2× the §11.2 figures.

---

## Fixing the noise floor (2026-11-17)

**D-55. DEVIATION (pre-specified before any result): candidate replacements for the half-sample floor, tested on control arms only, with a fixed adoption rule.** Written before any candidate was fitted.
- *Why:* G0 and its DR* fallback failed (D-54). Half-sample fits carry 4.6× (not 2×) the full fit's fitted noise, so the floor is inflated on noise-dominated shapes. PLAN §2 requires the floor to be fixed before any real-target drift result is looked at.
- *What stays unchanged:* the full-window seed-only fits (protocol i) and the cross-window distance d̄²_cross, the cells, the metrics, the targets, G0's statistic and band. Only σ²_tot,j (the denominator of DR) is replaced.
- *Candidate B, full-n stationary bootstrap (the pre-registered protocol ii, used as the floor):* 10 fits per window. Each draws stationary-bootstrap replication counts over the pre-tail training rows (mean block 168 h, the prereg block length) with a fresh model seed; each of the 14 outer bags uses the counts on its own time-ordered 85% of blocks; validation tail −1. Rows drawn 0 times are 0 in every bag and are dropped before `fit` (D-45). σ²_B,j = ½ · mean over replicate pairs of d²_j.
- *Candidate R, rate-corrected disjoint subsampling:* per window, 4 random partitions of the 168-h blocks into 2 disjoint halves (8 fits) and 2 random partitions into 4 disjoint quarters (8 fits); pre-tail and validation-tail blocks are partitioned separately, so every part has its own tail; fresh model seed per fit. Only fits from the same partition are paired, so paired fits share no rows. V2,j = ½ · mean over disjoint half pairs of d²_j and V4,j likewise for quarters. The convergence rate per window, pooled over features: β = log2(Σ_j V4,j / Σ_j V2,j). Floor at full n: σ²_R,j = V2,j · 2^(−β).
- *Evaluation:* on the three control arms only (real `shuf`, `surrogate:0` dir, `surrogate:0` vol), for BTCUSDT: median DR_tot at Δ = 12 over the 71 zero-overlap pairs, with the pre-registered 95% stationary-bootstrap CI. DR_tot = Σ_j d̄²_cross,j / Σ_j (σ²_a,j + σ²_b,j), every quantity computed on the pair's X_ref as before.
- *Adoption rule:* a candidate passes if its CI lies inside [0.8, 1.25] on all three arms. If exactly one passes, adopt it. If both pass, adopt the one with the smaller max over arms of |log median DR|. If neither passes, stop and report; no further candidate is tried without the user's decision.
- *Scope of the deviation:* the adopted floor replaces protocol (iii) in DR, DR_adj (σ²_samp = max(0, σ² − σ²_seed)), SNR, the seed share and the sign-agreement noise SD, for all primary analyses. Whether H1–H5 keep confirmatory status is the user's decision, recorded in a later entry.
- *Implementation:* `src/ebmregime/floorexp.py` (resampling) and `scripts/floor_experiment.py` (fits and evaluation), kept outside the fit-code hash of the runner so that the 6,225 cached slice fits stay valid during the experiment. If a candidate is adopted, it moves into `splits/` and the runner before M3.

**D-56. Floor-fix result (D-55): neither candidate passes; stopped per the adoption rule.** 6,474 candidate fits on the control arms (89 min wall, 0 errors; `data/cache/floor_exp/31eb6e7c1d9e`), evaluated by `scripts/floor_experiment.py eval` (`results/floor_exp/`). Real dir and vol targets were not touched.
- *G0 at Δ = 12 (median DR_tot over 71 zero-overlap pairs, 95% CI; band [0.8, 1.25]):*

  | arm | (iii) half-sample | B bootstrap | R rate-corrected |
  |---|---|---|---|
  | real shuf | 0.44 [0.28, 0.60] | 1.11 [0.78, 1.44] | 0.44 [0.24, 0.53] |
  | surrogate dir | 0.64 [0.49, 1.03] | 2.14 [1.25, 2.27] | 0.49 [0.39, 0.86] |
  | surrogate vol | 1.25 [1.15, 1.34] | 1.62 [1.58, 1.80] | 0.73 [0.67, 0.89] |

- *B* is about right where there is no signal (shuf: median 1.11, though the CI's upper end is 1.44), but too small where there is signal (surrogate dir 2.1, vol 1.6). The bootstrap replicates vary less than independent windows do. One possible cause, not tested: every replicate keeps the same validation tail, so early stopping is correlated across replicates.
- *R* overstates the floor on every arm. The per-window rate β = log2(ΣV4/ΣV2) is very noisy: 10th–90th percentile −0.54 to 3.17 (shuf), −1.50 to 2.94 (dir), −0.27 to 0.74 (vol). For the vol regressor it is about 0 (median 0.09): quarter-sample fits are barely noisier than half-sample fits, so the rate cannot be extrapolated to full n.
- *Status:* G0 is still unmet. The real-target drift results stay withheld. No further candidate is tried without the user's decision (D-55).

**D-57. DEVIATION (pre-specified before any new surrogate is fitted and before any real dir or vol drift result is examined): a surrogate-referenced floor replaces the within-window floor.** The user chose this route after D-56.
- *Why:* three within-window floors (half-sample, bootstrap, rate-corrected subsamples) failed in different directions (D-54, D-56). An early-stopped boosted EBM is not a smooth σ²/n estimator, so a resampling scheme inside one window does not predict how far two independent windows' shapes lie apart. A stationary surrogate runs the exact pipeline on data without regime change, so its cross-window distance contains every source of fit-to-fit variation (seeds, early stopping on the tail, binning, sample composition). This is the standard surrogate-data test.
- *Surrogates:* BTCUSDT, h = 8, indices 0–19 (20 in total; prereg `surrogates.per_symbol` was 3), generated by the frozen generator (`stability/surrogate.py`, mean block 252 h, prereg seed stream). Per surrogate and target (dir, vol, shuf): the 5 seed-only fits per window (protocol i, prereg replicate seeds), 83 windows. Half-sample fits are not needed. Surrogate 0's existing dir and vol fits are reused.
- *Statistic, per data set D (real or surrogate s), target and pair (τa, τb) at lag Δ:* g_D,j = d̄²_cross,j and G_D = Σ_j g_D,j, computed exactly as in the slice (pair X_ref, 50 cells, re-centred shapes, the seed-only fits of both windows). The seed term is S_D = Σ_j (σ²_seed,a,j + σ²_seed,b,j).
  - DR_sur(pair) = G_real / mean_s G_s; per feature, DR_sur,j = g_real,j / mean_s g_s,j. The adjusted version is DR_sur,adj = (G_real − S_real) / mean_s (G_s − S_s).
  - Summary at each Δ: the median over pairs with the prereg 95% stationary-bootstrap CI (as G0).
  - Rank test: T_D(Δ) = median over pairs of G_D; one-sided p = (1 + #{s : T_s ≥ T_real}) / 21.
  - At Δ < 12 the surrogate has the same window overlap as the real data, so short-lag γ needs no separate correction.
  - The per-window SNR becomes A²_j(τ) / σ²_sur,j(τ), with σ²_sur,j(τ) = ½ · the mean over surrogates and over the Δ = 12 pairs containing τ of g_s,j. A² comes from the window's own cells, the floor from the pair cells; this mismatch is accepted.
- *Checks; real dir and vol drift is computed only if (a), (b) and (c) all pass:*
  - (a) *Calibration, leave one surrogate out.* For each s in 0–19 and each target in {dir, vol}, compute DR_sur of surrogate s against the other 19. Passes if, for each target, (i) the median over s of the held-out median DR_sur at Δ = 12 lies in [0.9, 1.11], and (ii) at least 18 of the 20 held-out 95% CIs contain 1. Reported at every lag.
  - (b) *Negative control on real data (replaces G0).* Real `shuf`, referenced to `shuf` on all 20 surrogates. Passes if the 95% CI of the median DR_sur at Δ = 12 lies inside [0.8, 1.25] (the frozen G0 band).
  - (c) *Power, synthetic planted break.* The stationary synthetic process of `scripts/verify_floor_synthetic.py`, lengthened to 2019-01 to 2026-01 (vol target, 72 windows, τ from 2020-01 to 2025-12), with a break at 2022-07-01: the `rv_level_pct` effect flips sign (+0.3x to −0.3x, the strong change) and the `rv_ratio_4h` effect halves (0.4 tanh to 0.2 tanh, the moderate change). Every other feature is unchanged. 9 surrogates of the synthetic panel come from the same generator (252 h). Fits are the 5 seed-only fits per window. The "opposite-side" pairs are those at Δ ∈ {12, 24} whose two windows lie on opposite sides of the break, neither containing it. Passes if, on the opposite-side pairs, the 95% CI lower bound of the median DR_sur,j for `rv_level_pct` is above 1.25 (the H1 threshold) and that of DR_sur,tot is above 1.
  - Reported, not gating: the moderate feature on the opposite-side pairs; the unchanged features; same-side pairs at Δ = 12. The surrogate of a series with a break mixes both regimes, so its windows vary more than either regime alone. The reference is therefore conservative under real non-stationarity, and the same-side pairs measure how conservative.
- *Exploratory, not eligible for adoption:* bootstrap floor B with a resampled validation tail ("B-tail"). Tail rows are repeated according to stationary-bootstrap counts (mean block 168 h) drawn over the tail, every copy is −1 in all bags, and training rows are as in B. 10 fits per window on the three control arms; median DR at Δ = 12 is reported against the D-56 table. This tests whether B's under-dispersion comes from the shared tail (D-56). It cannot replace D-57.
- *Later sensitivity check (not run now):* the surrogate mean block at 1 and 3 months (720 h, 2,160 h), 9 surrogates each, dir and vol.
- *Scope:* if the checks pass, DR_sur replaces DR wherever PLAN uses DR (γ(Δ), DR over time, H1 thresholds, SNR, the seed share). The 252-h surrogate defines "no regime change": the claim is drift beyond a stationary process with dependence up to about 10 days. Whether H1–H5 stay confirmatory (under an amended pre-registration with disclosed deviations) is the user's decision.
- *Code:* lead-owned `src/ebmregime/surfloor.py` and `scripts/surrogate_floor.py`, outside the fit-code hash; fits run through the runner cache.

**D-58. DEVIATION (written before any surrogate result was computed): the D-57 gates use the surrogates' own null distribution, not the bootstrap CI.**
- *Finding (simulation only, no project data):* the prereg CI for a median (stationary bootstrap, block floor max(3, Δ), percentile) under-covers badly on the lag-12 pair series:
  - Two pairs share a window up to 2Δ = 24 months apart, so 71 pairs from 95 months carry about 4 independent pieces of information.
  - `scripts/ci_coverage_sim.py` builds the same overlap structure: 30-dimensional monthly shocks, 12-month window means, pair G = squared distance, ratio to the mean of 20 independent references, 200 replications. 95% intervals covered the true median 76% of the time with the prereg block and 70% with the pre-registered sensitivity block (×2).
  - On i.i.d. series the coverage was 90% (n = 71); on AR(0.9) series it was 69%.
  - Under the null, the median of a ratio of skewed distances also sits slightly below 1 (0.96–0.985 in these simulations).
  - So D-57 gate (a)(ii) ("at least 18 of 20 CIs contain 1") would test the bootstrap, not the floor. The prereg CIs of G0 and H1 are too narrow in general (anti-conservative). Fixing that for H1–H5 is the user's decision; this entry changes only the D-57 gates.
- *Null distribution:* m = median over pairs of DR_sur. For each surrogate s, m_s is the median of surrogate s's DR_sur against the other 19 (leave one out). The 20 values m_s form the null distribution of m, already including its small downward bias. Inference compares an observed m with them, and does not need a bootstrap.
- *Revised gates (replace D-57 (a)–(c); the bootstrap CIs are still reported alongside):*
  - (a) For dir and vol at Δ = 12, the median of the 20 m_s lies in [0.9, 1.11] (D-57 (a)(i), kept). (a)(ii) is dropped: coverage by exchangeable held-out surrogates is guaranteed by construction, so it tests nothing.
  - (b) Real `shuf` at Δ = 12, against `shuf` on all 20 surrogates. Three conditions must all hold:
    1. m_real lies within [min, max] of the 20 shuf m_s (two-sided rank test, size about 2/21);
    2. m_real lies in [0.8, 1.25];
    3. precision: the 2.5% and 97.5% empirical quantiles of the 20 shuf m_s lie within [0.8, 1.25], which is the analogue of "CI inside the band".
  - (c) Synthetic break, opposite-side pairs. The null values are the leave-one-out m of the 9 synthetic surrogates (each against the other 8) on the same pairs. The strong feature's m must exceed both 1.25 and the largest null value, and the total m must exceed both 1 and the largest null value.
- *For later analyses (proposal, the user's decision):* H1-type inference by the same rank comparison against held-out surrogates, which needs more surrogates per symbol (39 for a one-sided 2.5% test).

**D-59. Surrogate-floor result (D-57/D-58): checks (a) and (b) fail; the surrogate generator leaks training rows into the validation tail.** 24,070 seed-only fits on surrogates 0–19 (0 errors), 34,282 control pairs (`results/surfloor/`). Real dir and vol drift not computed.
- *Gate (a), calibration (m = median over the 71 lag-12 pairs of DR_sur, leave one surrogate out):*
  - vol: median of the 20 m_s = 0.96 (2.5–97.5%: 0.81–1.14). Passes.
  - dir: median of the 20 m_s = 0.48 (0.31–1.21). Fails.
  - Across lags, vol m_s rises from 0.64 (Δ = 1) to about 0.97 (Δ ≥ 12); dir stays at 0.34–0.53.
- *Gate (b), real shuf against 20 surrogates:* m_real = 0.17, below every null value (null 0.21–1.63, median 0.36), outside the band, and the null is far wider than [0.8, 1.25]. Fails. The pattern holds at every lag.
- *Diagnosis (control arms only, `scripts/surrogate_leakage_diag.py`):*
  - Across surrogates, classifier distances are extremely heavy-tailed. At a given pair, the largest surrogate distance is typically 10× the median (90th percentile 26× for dir, 51× for shuf); for vol it is 1.9×.
  - Real shuf's median distance (0.0054) lies below every surrogate's (0.0060–0.031). Every feature is affected.
  - *Cause:* the surrogate draws 252-h blocks with replacement from the whole 8-year range. A 12-month window's validation tail can therefore contain source rows that also sit in its training part, or within 8 h of them (overlapping 8-h labels). Every surrogate window has some such tail rows (median 7% of the tail). Real windows have none, because of the purge.
  - Early stopping on a tail that repeats training rows rewards memorising: when more than 30% of the tail is near-duplicate, boosting rounds rise (3,270 against 2,820) and the lag-12 distance is 3–9× larger. With little leakage (under 10%), surrogate shuf distances are 1.2–2× real shuf.
  - The noise-dominated classifiers are hit hardest; the signal-dominated vol regressor much less (rank correlation of leakage with distance: 0.36 shuf, 0.43 dir, 0.20 vol).
- *Consequences:*
  - (i) The frozen surrogate is not a valid null for early-stopped fits. Its windows are leakier than real windows by construction.
  - (ii) This also contaminates every earlier surrogate-arm result: G0's surrogate arms (D-54) and candidates B and R on the surrogate arms (D-56). On the one uncontaminated control, real shuf, candidate B gave 1.11 [0.78, 1.44].
  - (iii) Gate (a) for vol passing shows the leave-one-out machinery works where leakage matters little.
- *Status:* stopped. No new surrogate generator or floor is tried without the user's decision. Checks (c) and the exploratory B-tail run as pre-specified and are reported when done; (c) uses the same with-replacement generator on synthetic data.
- *Check (c), power on the synthetic break (3,600 fits, `results/surfloor/check_c_power.csv`): passes.*
  - On the 14 opposite-side pairs, the strong change gives m = 30.9 for `rv_level_pct` (null max 3.2) and 6.3 in total (null max 1.28).
  - The moderate change (`rv_ratio_4h` effect halved) is also detected: 1.84 against a null max of 1.47.
  - The unchanged features give 0.23–1.24, every one below its null max.
  - On the 37 same-side pairs, total m = 0.72 (null 0.80–1.17): the reference is conservative, as expected for surrogates that mix both regimes and, here, also leak. One of the 16 features (`taker_imb_4h`, 1.44) exceeds its null max of 1.25, consistent with a 9-surrogate null.
  - The method has power, but this check does not rescue (a) and (b).
- *Exploratory B-tail (2,490 fits, `results/floor_exp/g0_Btail.csv`; not eligible for adoption):* median DR at Δ = 12 is 0.44 [0.35, 0.69] for real shuf, 1.06 [0.70, 1.24] for surrogate dir and 1.39 [1.30, 1.45] for surrogate vol.
  - Resampling the validation tail makes the replicates much noisier: on real shuf the floor grows about 2.5× over B, which gave 1.11.
  - The tail realisation that early stopping sees is a large source of fit-to-fit variation. A fixed tail understates it; a bootstrapped tail with repeated rows overstates it.
  - The surrogate-arm numbers carry the D-59 leakage and are not interpreted.

**D-60. DEVIATION (pre-specified before any fit with it): a leakage-free block-permutation surrogate replaces the with-replacement surrogate for the D-57/D-58 checks.** The user approved the rebuild after D-59.
- *Generator ("perm"):* the rows with `start <= ts < end` (as in D-50; BTCUSDT `[2018-12-01, 2026-11-01)`) are cut into consecutive source blocks. Block lengths are geometric with mean 252 rows (the prereg mean block), drawn until the range is covered, with the last block truncated. The blocks are put in a uniformly random order without replacement and laid end to end on the original timestamps, so every source row appears exactly once.
  - *Purge:* for every block except the one that ends at the end of the range, all `y_*_h{H}` targets of its last H source rows are set to NaN (H = 8 and 24), so no label window reaches into another block. In the synthetic check (c) the same rule applies to `y_vol` with H = 8.
  - Seed: `stable_seed(prereg.surrogates.seed, symbol, "perm_surrogate", i)`; synthetic `"SYNTH_BREAK"`, `"perm_surrogate"`, i.
  - *Property:* no validation-tail row of any window is within H source rows of a training row from another block. A unit test asserts this.
- *Fits:* surrogates perm:0–19, targets dir, vol and shuf, 5 seed-only fits per window (prereg replicate seeds), all 83 windows. They run through the unchanged runner fit function (`execute.run_fit_job`) with the surrogate panel swapped for the perm panel, in a separate cache (`data/cache/fits_perm`). The key is the normal key with the code hash extended by the perm module's hash. The frozen runner files, and so the cached real and slice fits, are unchanged.
- *Statistic, checks and gates:* identical to D-57 as amended by D-58: (a) calibration for dir and vol, (b) real shuf against the 20 shuf surrogates, (c) power on the synthetic break with 9 perm surrogates of the synthetic panel. Real dir and vol drift is computed only if all three pass. The leakage diagnostic of D-59 is rerun on the perm surrogates.
- *Not run now:* re-testing candidate B against the perm surrogates (exploratory only, D-59 (ii)) and the block-length sensitivity check (D-57).

**D-61. Perm-surrogate result (D-60): leakage removed, real shuf now exchangeable with the null, but gates (a) and (b) still fail as written; (c) passes.** 24,898 seed-only fits (0 errors), 34,282 pairs, 3,590 synthetic fits (`results/surfloor/perm_*`). Real dir and vol drift not computed.
- *Leakage, corrected measure* (`surfloor_perm.leakage`; all 20 surrogates × 83 windows × 3 targets):
  - The measure counts tail rows that copy a fitted training row, or share label hours with one (fewer than H source rows apart). Fitted rows exclude those purged before the tail, and the tail start is computed as in the fit.
  - perm generator: no leakage in any window.
  - Frozen generator: duplicates in 71% of windows; label overlap in 72%, median 6.6% of the tail, up to 70%.
  - *Correction to D-59:* its diagnostic also counted the window's own purged boundary rows, so "every surrogate window" and "median 7%" are replaced by these figures. The conclusions of D-59 stand.
- *Fit cost:* the perm fits used 133k CPU-seconds against 472k for the frozen generator's: leaky tails made early stopping run longer.
- *Gate (a), lag 12, median of the 20 leave-one-out m_s:*
  - vol: 0.96 (2.5–97.5%: 0.84–1.15). Passes.
  - dir: 0.73 (0.41–1.03). Fails; it was 0.48 with the frozen generator.
- *Gate (b), real shuf:*
  - m_real = 0.44, inside the null range 0.29–0.93 (rank 13 of 21; ranks 12–18 at every lag; with the frozen generator it was below every null value). So condition 1 passes.
  - Conditions 2 (in [0.8, 1.25]) and 3 (null 2.5–97.5% inside the band) fail.
- *Why the gates still fail:* across surrogates, classifier distances remain right-skewed. At a given pair the largest surrogate distance is 5–7× the median (frozen generator: 10–12×), and the mean is 1.4–1.7× the median (vol: 1.02).
  - DR_sur divides by the surrogates' mean, so every classifier ratio, the null's included, centres well below 1 (shuf null median 0.53). The fixed bands of D-58 assumed a centre near 1.
  - Real shuf / median surrogate = 0.83. This is a property of the statistic, not of the null.
  - The classifier null is also wide (factor about 3 between its 2.5% and 97.5% quantiles): with 5 seed fits and 12-month windows, drift in noise-dominated shapes is imprecise.
- *Gate (c), power on the synthetic break:* passes.
  - Strong change: m = 26.2 (null max 3.4). Total: 7.3 (null max 1.32). Moderate change: 2.31 (null max 1.76).
  - No unchanged feature on the opposite-side pairs exceeds its null max; 1 of 17 on the same-side pairs does.
- *Status:* stopped; the gates are not changed without the user's decision. Any change now would be made after seeing control-arm results only (real dir and vol never computed).

**D-62. DEVIATION (pre-specified after the control-arm results of D-61 and before any real dir or vol drift result): the D-58 gates use a pooled rank statistic and a median-referenced ratio.** The user approved amending the gates after D-61.
- *Why:* D-61 showed that the gates failed because of the statistic, not the null. Classifier distances are right-skewed across surrogates, so a ratio to the surrogates' *mean* centres below 1 even on exchangeable data. A rank is free of this bias, and a ratio to the *median* is robust to it. The frozen G0 fallback already referenced the median surrogate (`hypotheses.g0.fallback`).
- *Disclosure:* this is chosen after seeing control-arm results only. Known before writing: real shuf / median surrogate ≈ 0.83 at Δ = 12 (D-61), and real shuf ranks 12–18 of 21 at every lag. Not known: any of the statistics below for dir, vol or the synthetic break, and every real dir or vol result.
- *Pool:* the data sets compared together. Calibration (a) and precision (d): the 20 perm surrogates. Real targets (b) and later: real plus the 20 perm surrogates (21). Power (c): the synthetic panel plus its 9 perm surrogates (10).
- *Statistic, for each data set D in a pool, target and lag Δ* (G = Σ_j g_j as in D-57; per feature, g_j in place of G):
  - Per pair p: u_D(p) = (#{E ≠ D : G_E(p) < G_D(p)} + ½ #{ties}) / (k − 1), with k the pool size, the mid-rank of D among the other members. r_D(p) = G_D(p) / median_{E ≠ D} G_E(p).
  - Ū_D = mean over pairs of u_D(p) (rank statistic; 0.5 in expectation under exchangeability). M_D = median over pairs of r_D(p) (effect size, "DR_med").
  - Every member is referenced to the other k − 1, so under the null (no drift beyond the surrogate) all k values are exchangeable. The test of D is exact: p_upper = #{E : Ū_E ≥ Ū_D} / k, rank from the top among the k.
  - Seed-adjusted versions (G − S) are reported, not gating. The prereg bootstrap CI is no longer reported (D-58: it under-covers).
- *Gates (replace D-58 (a)–(c); real dir and vol drift is computed only if (a), (b) and (c) all pass):*
  - (a) *Calibration.* For dir and vol at Δ = 12, the median of the 20 surrogate M_s lies in [0.9, 1.11] (band unchanged). The rank statistic needs no calibration check: its centre is exact by construction.
  - (b) *Negative control.* Real shuf in the 21-member shuf pool at Δ = 12. Passes if (1) Ū_real lies within [min, max] of the 20 surrogates' Ū (two-sided rank test, size about 2/21) and (2) M_real lies in [0.8, 1.25] (band unchanged).
  - (c) *Power.* Synthetic break, opposite-side pairs, 10-member pool. Passes if, for `rv_level_pct` and for the total, the synthetic panel's Ū is the largest of the 10, and M_synth exceeds both the largest surrogate M and the threshold (1.25 for `rv_level_pct`, 1 for the total).
- *Precision (d), per target, not a stop rule:* a target is precise if the 2.5% and 97.5% quantiles of its 20 surrogate M_s at Δ = 12 lie within [0.8, 1.25] (D-58 (b)(3), moved from shuf to each target). A target that is not precise cannot separate drift of 1.25 from the null. Its later drift results are exploratory, reported with its null range. Real shuf's precision is reported.
- *Reported, not gating:* every lag, the seed-adjusted versions, and per-feature Ū and M; for (c), the moderate feature, the unchanged features and the same-side pairs, as in D-57.
- *Scope:* for later analyses, M replaces DR_sur as the effect size and the pooled rank replaces the bootstrap CI for inference. With 21 members, the smallest attainable one-sided p is 1/21 ≈ 0.048. Whether H1–H5 stay confirmatory, and whether more surrogates are fitted for a finer p (D-58), is the user's decision.
- *Code:* `surfloor.pooled_stats`, `check_calibration_rank`, `check_negative_control_rank`, `surfloor_power.summarise_rank`; outputs `results/surfloor/perm_rank_*`. The D-58 functions and outputs stay as they are.

**D-63. Amended-gate result (D-62): gates (a), (b) and (c) pass; vol is precise, dir is not.** Computed on the stored perm pairs of D-61 (no new fits; `scripts/surrogate_floor.py check-rank`, `results/surfloor/perm_rank_*`). The D-62 text was hashed before this run (sha256 `715587149a37…`, 2026-11-19T06:08Z). Real dir and vol drift not computed.
- *Gate (a), Δ = 12, median of the 20 surrogate M_s:* dir 1.05, vol 0.98. Both pass. Every lag lies in 0.94–1.06 for every target.
- *Precision (d), 2.5–97.5% of the 20 surrogate M_s at Δ = 12:*
  - vol: 0.87–1.17. Precise.
  - dir: 0.62–1.53. Not precise, so dir drift results are exploratory.
  - shuf: 0.53–1.78. Not precise.
- *Gate (b), real shuf in the 21-member pool, Δ = 12:* passes.
  - Ū_real = 0.49, within the surrogates' 0.40–0.61. Rank 12 of 21 (p_upper = 0.57).
  - M_real = 0.83, in [0.8, 1.25] (known approximately before D-62, as disclosed there).
  - At every lag, real shuf ranks 11–19 of 21. M_real is 0.72–0.87, below the surrogate median at every lag, but always inside the surrogate range.
- *Gate (c), synthetic break, opposite-side pairs, 10-member pool:* passes.
  - Strong change: Ū = 1 (rank 1); M = 52.5 against a surrogate max of 4.0.
  - Total: Ū = 1 (rank 1); M = 8.3 against 1.43.
  - Moderate change: rank 1; M = 2.57 against 2.00.
  - The 14 unchanged features: none ranks first by Ū; one (`pos_range_168h`, M = 2.42 against 2.28) exceeds its surrogate max by M.
- *Caveat on per-feature results, same-side pairs (Δ = 12, 37 pairs, no change inside any pair):*
  - Total: rank 10 of 10, M = 0.73 below the surrogate min of 0.80. The reference is conservative, as D-57 expected.
  - But 5 of the 16 features rank first by Ū (chance: about 1.6), each only just above the surrogate max (Ū 0.61–0.66 against 0.60–0.65). By M, 1 of 16 does (`taker_imb_4h`).
  - So per-feature rank results can flag unchanged features when the real series has a regime change elsewhere. A plausible cause: surrogates that mix regimes fit a weaker main effect, which changes early stopping and so the noise in every other shape. This is one synthetic series and is not tested further.
  - Per-feature Ū results on real data are therefore exploratory, reported with M.
- *Status:* by D-62, real dir and vol drift may now be computed (`scripts/surrogate_floor.py real-rank`; every real seed fit is already cached). It has not been run. vol is eligible for confirmatory status; dir is exploratory by (d). Whether H1–H5 stay confirmatory is the user's decision.

**D-64. Real dir and vol drift under the D-62 gates (first look at any real dir or vol drift result beyond the D-54 printout).** Run after D-62/D-63 were committed (`d4230a0`). 1,124 real pairs from the cached seed fits (`scripts/surrogate_floor.py real-rank`, `results/surfloor/perm_rank_real*.csv`). Pool: real plus the 20 perm surrogates. The smallest attainable p is 1/21 = 0.048.
- *vol (precise, D-63):*
  - Δ = 12: M = 1.31, rank 1 of 21 (p = 0.048), above every surrogate (max 1.17). Ū = 0.67 against a surrogate max of 0.63. The seed-adjusted version is the same (1.31).
  - Drift grows with lag: M = 0.98 at Δ = 6 (rank 11), 1.47 at Δ = 18, 1.48 at Δ = 24, 2.14 at Δ = 36. Every lag from 12 up ranks first.
  - At Δ = 1–3, real vol ranks last or near last (M = 0.84–0.88, at or below the surrogate minimum). Nearby windows are more alike than in any surrogate. On the synthetic panel the same-side pairs showed the same pattern (D-63). Surrogates that mix regimes are noisier than either regime, so the reference is conservative and M understates drift.
  - *Against H1 as frozen:* the point estimate 1.31 is just above the 1.25 threshold, but D-62 gives no interval. So "CI lower bound above 1.25" cannot be assessed. With the Holm family of six, p = 0.048 cannot reach 0.05/6 ≈ 0.0083, which would need at least 120 pool members.
- *dir (exploratory, not precise):* no drift beyond the surrogates at any lag. At Δ = 12, M = 0.87 (rank 17 of 21); across lags, M = 0.80–1.00 (ranks 8–19). A dir drift of 1.25 cannot be separated from the null (surrogate range 0.53–1.51). The prereg SNR condition for dir (`h1.dir_requires_snr_above_shuffled`) was not evaluated.
- *Per feature, Δ = 12 (exploratory, D-63 caveat):*
  - vol, rank 1 of 21: `hour` (M = 2.27 against a surrogate max of 1.34), `xret_4h` (1.75 against 1.19), `pos_range_168h` (1.77 against 1.64), `rv_level_pct` (1.34, below its max of 1.71). That is 4 of 16, against about 0.8 by chance; the synthetic panel showed 5 of 16 on unchanged features.
  - The three that exceed their surrogate max by M as well are the most credible. The largest is the intraday (`hour`) profile of volatility.
  - dir, rank 1 of 21: only `ret_4h` (M = 2.32 against 1.50), about what chance gives.
- *Status:* vol drifts beyond a stationary 252-h block surrogate at lags of 12 months and more, and dir does not. Confirmatory status of H1–H5, the H1 interval rule under D-62, and more surrogates for a Holm-level p are the user's decisions.

**D-65. DEVIATION (pre-specified before any new fit): 100 more perm surrogates for vol, so the pooled rank test can reach the Holm level.** The user approved this after D-64.
- *Disclosure:* this is decided after seeing D-64, where real vol ranked first of 21 at Δ ≥ 12. Extending the null after a minimum-p result is a sequential choice. So the 21-member result of D-64 stays on record, and the extended result is reported whatever it shows. No other extension follows from it.
- *Fits:* perm surrogates 20–119 (indices as in D-60, same generator, seed stream and cache), vol only, 5 seed-only fits per window, all 83 windows (41,500 fits). Pairs at every prereg lag, as in D-61. Code: `src/ebmregime/surfloor_ext.py`; `surfloor_perm.py` is not changed, so its cache keys stay valid.
- *Pool and statistic:* D-62 unchanged, with real plus surrogates 0–119 (121 members). The smallest attainable p is 1/121 ≈ 0.0083, at or below the Holm bound for the smallest p in a family of six (0.05/6 ≈ 0.0083).
- *Conditions, Δ = 12, using the 120 surrogates:*
  - D-62 (a): the median of the 120 vol M_s lies in [0.9, 1.11]. If this fails, the 121-member result is reported but not used.
  - D-62 (d): precision is recomputed and reported.
  - Gates (b) and (c) are unaffected (shuf and synthetic).
- *Reported:* U, M, rank and p_upper for real vol at every lag, plain and seed-adjusted, and per feature at Δ = 12 (exploratory, D-63). Whether p at Δ = 12 meets Holm within the H1–H5 family, and the H1 interval rule, remain the user's decisions.

**D-66. Extended-null result (D-65): real vol drift is significant at the Holm level at Δ ≥ 18, but not at the pre-registered Δ = 12 (p = 0.033).** 41,500 vol fits on perm surrogates 20–119 (0 errors; 11.6 h wall, about 5 h of it with the machine asleep) and 56,200 pairs (`results/surfloor/perm_ext_*`). Pool: real plus surrogates 0–119 (121 members); the smallest attainable p is 1/121 = 0.0083.
- *Condition (a), 120 surrogates, Δ = 12:* median M_s = 0.99 (2.5–97.5%: 0.86–1.17). Passes.
- *Precision (d):* 0.86–1.17, within [0.8, 1.25]. Precise.
- *Real vol, Δ = 12 (H1 lag):*
  - M = 1.30, Ū = 0.65; rank 4 of 121, so p_upper = 0.033. Three surrogates have a larger Ū, and the largest surrogate M is 1.29.
  - With 21 members (D-64) it ranked first. The extended null resolves it to 0.033, which does not reach 0.05/6 ≈ 0.0083.
  - The seed-adjusted version is the same (M = 1.30, rank 4).
- *Other lags:*
  - Δ = 18, 24, 36: M = 1.39, 1.46, 2.03; every one ranks 1 of 121 (p = 0.0083).
  - Δ = 6: M = 0.95 (rank 57).
  - Δ = 1–3: M = 0.83–0.88, ranks 111–121. Real windows close in time are more alike than surrogate windows: the conservative reference of D-64.
- *Per feature, Δ = 12 (exploratory, D-63 caveat):*
  - `hour`: M = 2.31, rank 1 (p = 0.0083), above every surrogate (max 1.95).
  - `pos_range_168h`: 1.70, rank 3 (p = 0.025).
  - `xret_4h`: 1.59, rank 4 (p = 0.033).
  - `rv_level_pct`: 1.34, rank 7 (p = 0.058).
  - Every other feature ranks 23 or below.
- *Reading:* vol drift beyond the stationary 252-h block surrogate grows steadily with lag. It is clear from 18 months on. At 12 months it is borderline: nominally significant (p = 0.033), with point estimate M = 1.30 just above the H1 threshold of 1.25.
- *Status:* as frozen, H1-vol is tested at Δ = 12. With Holm over six hypotheses it is not significant, unless the family or the lag is changed, which would be a post-hoc deviation. The confirmatory reading of H1–H5 is the user's decision. dir stays exploratory (D-64).

**D-67. Pre-specified (before either is computed): the H1-dir signal condition under the surrogate floor, and the surrogate block-length sensitivity check.** The user approved both after D-66.
- *(1) H1-dir signal condition* (PLAN §2: H1-dir is interpreted only if direction shapes carry more signal than the shuffled control; otherwise "vacuous"):
  - *SNR:* SNR_D,j(τ) = A²_D,j(τ) / σ²_sur,j(τ) (D-57).
    - A² is the mean over the 5 seed-only fits on the window's own X_ref and cells, as in the slice (`window_features.parquet` for real dir and real shuf; recomputed identically for the perm surrogates).
    - σ²_sur,j(τ) = ½ · the mean of g_s,j over the perm surrogates of the same target and the Δ = 12 pairs that contain τ. For a surrogate member, s itself is left out.
  - *Summary:* S_D = median over all (τ, j) of SNR_D,j(τ).
  - *Pool (22, all noise-only under the null):* real dir, real shuf and shuf on perm surrogates 0–19.
  - *Decision:*
    - dir carries signal if S_real-dir is the largest of the 22 (one-sided p = 1/22 ≈ 0.045).
    - Otherwise H1-dir is reported as vacuous.
    - This rank test replaces "CI excludes 0" (D-58: the bootstrap CI under-covers). It is coarser than the one-sided 2.5% a two-sided CI implies, which is stated with the result.
  - *Reported:* the ratio S_real-dir / median of the 21 noise members; per feature, the median SNR over τ for real dir against the noise members' maximum; the share of (τ, j) with SNR > 4; real shuf's rank among the 21 noise members (a sanity check).
- *(2) Block-length sensitivity (D-57, "later"):*
  - The perm generator (D-60) with mean block 720 h and 2,160 h; surrogates 0–8 each, targets dir and vol, 5 seed-only fits per window, all 83 windows (14,940 fits).
  - Seed: `stable_seed(prereg seed, symbol, "perm_surrogate_mb", mean_block, i)`. Separate caches (`data/cache/fits_perm_mb720`, `…_mb2160`).
  - Statistic: D-62 pooled rank, with pool real plus the 9 surrogates (10 members, smallest p = 0.1) at every lag; calibration = median of the 9 surrogate M_s.
  - Reported against the 252-h results (D-64/D-66). Not gating, and no inference is drawn from p alone at this resolution.
  - Longer blocks keep more slow variation inside the surrogate, so M should move towards 1 as the block grows. The claim of D-57 ("drift beyond dependence up to about 10 days") is stated for the block length at which drift is still detected.
- *Code:* `src/ebmregime/surfloor_snr.py`, `src/ebmregime/surfloor_block.py`; `surfloor_perm.py` unchanged.

**D-68. Results of D-67: H1-dir is not vacuous; the vol drift at Δ = 12–24 depends on the surrogate block length.** Both checks run as pre-specified in D-67 (`results/surfloor/snr_*`, `block_*`). Block run: 14,940 fits (0 errors), 1 h 40 min wall.
- *(1) H1-dir signal condition:*
  - S_real-dir = 0.47; it ranks 1 of 22 noise-only members (noise median 0.16, max 0.28; ratio to the median 2.9). One-sided p = 1/22 ≈ 0.045, coarser than the 2.5% a two-sided CI implies (stated in D-67). By the D-67 rule dir carries signal, so H1-dir is interpretable (and stays exploratory, D-64).
  - Per feature: 11 of 16 have a real-dir median SNR above every noise member. The largest are `ret_1h` (2.2) and `pos_range_24h` (1.33).
  - Share of (τ, j) with SNR > 4: real dir 11.7%, real shuf 7.2%.
  - Sanity check: real shuf ranks 8 of the 21 noise members.
  - *Scale caveat:* σ²_sur is half the mean of a right-skewed g, so it runs high and every member's absolute SNR is depressed (real vol: S = 2.48). The plan's SNR > 4 threshold is therefore not comparable at face value; the pooled rank is unaffected, since every member shares the same floor.
- *(2) Block-length sensitivity (pool real + 9 surrogates, smallest p = 0.1; not gating):*

  | Mean block | vol Δ = 12 | vol Δ = 18 | vol Δ = 24 | vol Δ = 36 | Calibration median M_s, vol Δ = 12 |
  |---|---|---|---|---|---|
  | 252 h (surrogates 0–8, matched pool) | 1.31 (1) | 1.50 (1) | 1.57 (1) | 2.18 (1) | 0.98 |
  | 720 h | 1.15 (2) | 1.25 (1) | 1.36 (1) | 1.86 (1) | 1.01 |
  | 2,160 h | 0.98 (9) | 1.07 (6) | 1.01 (4) | 1.41 (1) | 1.00 |

  Entries are M_real (rank of 10). The 252-h row is recomputed from the D-61/D-64 pairs with surrogates 0–8 only, so the pool matches; it was not in D-67 and is reported for comparison.
  - Calibration holds at every block length (median M_s 0.91–1.06 across lags and targets). The surrogate spread widens with the block (vol Δ = 12: 0.85–1.16 at 720 h, 0.69–1.20 at 2,160 h), because fewer, longer blocks keep each surrogate closer to the real ordering.
  - dir: no drift at any block length (M 0.79–1.14, ranks 4–10), as at 252 h.
  - vol at Δ = 1–6 ranks last or near last at every block length, as at 252 h (D-64).
- *Reading:*
  - Drift at Δ = 12 is detected beyond dependence up to about 10 days (252 h) and weakly at about 30 days (720 h: M = 1.15, below the H1 threshold of 1.25). It is explained by dependence at about 90 days (2,160 h).
  - At Δ = 36 drift survives every block length tried (M = 1.41 at 2,160 h, rank 1).
  - So the 12–24-month vol drift of D-64/D-66 is consistent with slow, months-long variation in the volatility relationship that a 2,160-h block surrogate preserves. Whether that counts as "regime change" or as long memory is a matter of definition the data at hand cannot settle. The D-57 claim is stated as: vol drifts beyond a stationary surrogate with dependence up to about 10 days (Δ ≥ 12) and up to about 90 days (Δ = 36 only).
  - The 2,160-h surrogate has few blocks per symbol, so its power is lower; this reading is not inference from p (smallest p = 0.1, D-67).
- *Status:* H1-dir is non-vacuous (exploratory). H1-vol at Δ = 12 is sensitive to the null's block length. The confirmatory reading of H1–H5, and which block length (if any) defines the H1 null, are the user's decisions.

**D-69 (2026-12-12). The H1 null stays the pre-registered 252-h block (user decision after D-68).**
- *Decision:* H1 is tested against the stationary perm surrogate with mean block 252 h (§9.3 as frozen, generator D-60, statistic D-62). The 720-h and 2,160-h results (D-68) do not replace it. They are reported next to H1 as a limit on the claim.
- *Reason:* choosing a block length after seeing what each one gives would be a post-hoc choice of null; 252 h was fixed before any real result.
- *Wording of the claim:* drift beyond stationary dependence up to about 10 days (252 h). At Δ = 12 it is not beyond dependence up to about 90 days (2,160 h); at Δ = 36 it is (D-68).
- *Still open (user):* the confirmatory reading of H1–H5 (H1-dir exploratory?) and the number of perm surrogates per symbol and target for Tier 1.

**D-70 (2026-12-12). DEVIATION (user decision after D-68): H1-dir leaves the confirmatory family and is reported as exploratory.**
- *Reason:* dir failed the D-62 precision condition (d) at D-63, before any real dir result was computed (surrogate M 2.5–97.5%: 0.62–1.53, outside [0.8, 1.25]). Under the frozen H1 rule it could then only end "inconclusive", so it cannot inform the family.
- *Disclosure:* the move is decided after real dir results were seen (D-64: no drift; D-68: signal condition met). Those results are reported unchanged, as exploratory.
- *Primary family (amends §2 and §9.6):* H1-vol, H2, H3, H4, H5 under Holm at FWER 0.05. The smallest Holm threshold becomes 0.05/5 = 0.01; the 121-member pool (smallest p = 1/121 ≈ 0.0083) can still reach it. On the BTC slice, H1-vol at Δ = 12 (p = 0.033, D-66) still does not.
- *H1-dir, exploratory:* the D-67 signal condition and the D-62 pooled rank are reported under BH-FDR q = 0.10 with the other exploratory results.
- *Tier 1 consequence:* dir surrogates serve calibration and the H1-dir exploratory rank only, so they need not reach the Holm level. The surrogate count per symbol and target stays open (user).

**D-71 (2026-12-12). Tier 1 surrogate budget (user decision after D-70; amends arm B of §11.2 and "3 surrogates per symbol" of §9.3).**
- *Arm B:* perm surrogates (D-60, mean block 252 h, D-69) for BTC and ETH, as in §11.2. Per symbol: 120 for vol (indices 0–119) and 20 for dir (indices 0–19). 5 seed-only fits per window, as in D-61 and D-65.
- *Pool:* D-62 pooled rank with real plus 120 surrogates for vol (smallest p = 1/121 ≈ 0.0083, below the Holm threshold of 0.01, D-70) and real plus 20 for dir (exploratory, D-70).
- *Reuse:* BTC is already complete (vol 0–119 by D-60/D-65, dir 0–19 by D-60), cached under unchanged keys. New fits are for ETH only: 140 × 83 windows × 5 = 58,100, about 9 h wall at the measured rates.
- *Cost:* arm B now dominates Tier 1 (about 9 h against the 1.35 h of §11.2), so Tier 1 runs over two nights. This is covered by the D-62/D-65 change of null, not by the §11.3 reductions; arm A is untouched.

**D-72 (2026-12-12). Pre-specified (before any Tier 1 fit is run and before any ETH, XRP or SOL drift result exists): the Tier 1 confirmatory statistics for H1-vol, H2, H3 and H5, and the Holm mechanics of the D-70 family.** The user approved this entry, with the recommended option in each item, before it was logged.

*Common to all items:* G, g_j, S, u, r, Ū and M are as in D-57 and D-62 (pair X_ref, 50 cells, the 5 seed-only fits per window, G = Σ_j g_j). Surrogates are the D-60 perm surrogates with mean block 252 h (D-69), counts per D-71. Pairs never mix symbols: every per-pair quantity compares members at the same symbol and the same (τ_a, τ_b).

**(1) H1-vol across symbols.**
- *Confirmatory statistic: one pooled rank over BTC and ETH jointly.* Member 0 is the real data; member i (i = 1..120) is BTC perm surrogate i−1 together with ETH perm surrogate i−1. The pairs are the Δ = 12 pairs of both symbols (71 + 71 = 142). For each pair, u and r of every member are computed against the other 120 members at that pair (D-62). Ū = mean of u over the 142 pairs, M = median of r over the 142 pairs; 121 members, p_upper = #{E : Ū_E ≥ Ū_real} / 121 (smallest 1/121 ≈ 0.0083).
- *Disclosed limitation:* surrogate i of BTC and of ETH are generated independently, while the real BTC and ETH series are correlated. If the two halves of the real member's Ū are positively dependent, its Ū is more dispersed than a surrogate member's, which makes the test mildly anti-conservative. BTC alone and ETH alone, each in its own 121-member pool, are reported next to the pooled result.
- *XRP and SOL (exploratory, no p-value):* per pair, r(p) = G_real(p) / median of the 240 BTC and ETH vol-surrogate G at the same (τ_a, τ_b); M = median over the symbol's Δ = 12 pairs (XRP 71, SOL 44). This reference is another symbol's null, not an exchangeable one, so no rank p is formed.
- *Decision rule (replaces "95% CI lower bound above 1.25", which D-62 left without an interval):* the rank test inverted at the H1 margins. For a factor c > 0, p_upper(c) and p_lower(c) are the D-62 pooled-rank p of the real member after dividing every real G by c (pool: real/c plus the 120 surrogates, all members re-ranked), counted from the top and from the bottom. This tests "real drift = c × the surrogate's" under a scale-shift model; it is the test whose inversion gives a confidence interval for the drift factor.
  - **drift**: p_upper(1.25) ≤ α_H1 (the analogue of "CI lower bound above 1.25");
  - **stable up to retraining noise**: p_lower(1.25) ≤ α_H1 and p_upper(0.8) ≤ α_H1 (the analogue of "CI inside [0.8, 1.25]"); reported as "detectable but practically negligible drift" if also p_upper(1) ≤ α_H1 or p_lower(1) ≤ α_H1;
  - **inconclusive** otherwise.
  - α_H1 is H1-vol's Holm level (item 5). H1-vol's p in the Holm family is p_upper(1.25). p_upper(1) (drift beyond the null at all) is always reported.
- *Not chosen:* Holm p = p_upper(1) with "drift" additionally requiring the point estimate M > 1.25. On the known BTC numbers (D-66: M = 1.30, rank 4 of 121) both rules give "inconclusive" at the Holm level; nothing for ETH or the pooled statistic is known.

**(2) H3, regime concentration (Δ = 1).**
- *Target:* vol (confirmatory). PLAN §2 does not name H3's target; H1-dir is exploratory (D-70) and dir is not precise (D-63). The dir version, with its 20 surrogates, is exploratory.
- *Per-t drift measure:* for the pair (τ_{t−1}, τ_t), r_t = G_real(t) / median over the symbol's 120 vol surrogates of G_s(t) (the D-62 ratio at Δ = 1). BTC and ETH use their own surrogates. XRP and SOL use the median of the 240 BTC and ETH vol-surrogate G at the same pair. Under a stationary surrogate the median reference is nearly constant over t, so its level is absorbed by the intercept and the symbol effects; the real-window similarity at Δ = 1 (M ≈ 0.85, D-64/D-66) shifts the level only.
- *Model (frozen):* log r_t = a + b·C_t + c·log σ_τt + symbol FE + ε, pooled over all four symbols. C_t = |π_high(added month) − π_high(dropped month)| under `r1_vol_2y` (`regimes.regime_change_covariates`); σ_τ = the trailing 30-day vol s of R1 on the day before τ (the day whose state applies at τ). Rows with C_t or σ_τ undefined are dropped (XRP and SOL's first windows, D-48).
- *Test (unchanged):* b > 0 with Holm-adjusted one-sided p < α_H3, p from the pre-registered stationary bootstrap over t (same calendar blocks for all symbols; block from `optimal_block_length`, floored at max(3, Δ) = 3; 9,999 draws), p = (1 + #{b* ≤ 0}) / 10,000. "Not concentrated": the 95% bootstrap CI on b contains 0 and its upper bound is below 0.25·SD(log r) per unit C. Otherwise inconclusive.
- *Reported, not gating:* the BTC + ETH regression alone (the symbols with their own floor); the 2× block sensitivity; and a surrogate-slope check (each BTC and ETH vol surrogate's own log r_s(t), referenced to the other surrogates, regressed on the real C_t and σ_τ; b_real ranked among the 120 b_s). The check is descriptive because real and surrogate r are not exchangeable at Δ = 1 (real ranks 111–121, D-66).

**(3) H2, seed share: it changes.**
- D-57's scope already replaced the half-sample floor in the seed share (D-54: half-sample σ²_tot is inflated about 2.8×). Under the surrogate floor, per Δ = 12 pair p of BTC or ETH: share(p) = S_real(p) / mean over the 120 vol surrogates of G_s(p), with S_real(p) = Σ_j (σ²_seed,a,j + σ²_seed,b,j) from the real seed fits on the pair's X_ref. Under stationarity E[G_s] = σ²_tot,a + σ²_tot,b, so this is σ²_seed / σ²_tot with the surrogate as the floor. The mean, not the median, is used because a variance share needs the expectation; for vol the two differ by about 2% (D-61). The median version is reported.
- *Statistic:* median of share(p) over the 142 pairs. *Decision (frozen bands):* 95% CI upper bound below 0.25 → a single default fit is algorithmically reliable; lower bound above 0.5 → retraining noise alone matters; otherwise report the estimate. CI: the pre-registered stationary bootstrap over pairs (same blocks for both symbols), with the D-58 under-coverage disclosed. H2's Holm p = (1 + #{m* ≥ 0.25}) / 10,000; the "matters" branch uses the same level with #{m* ≤ 0.5}.
- XRP and SOL have no surrogate floor and are not part of H2; their half-sample seed share (D-54's statistic) is reported descriptively with the D-54 caveat.
- D-62 does not otherwise affect H2: the seed fits and S are unchanged.

**(4) H5, EBM-specificity: a surrogate floor for the baselines too.**
- *Does D-57 force it?* For XGB, yes: it is early-stopped boosting on the same validation tail, the mechanism D-54 found behind the half-sample floor's failure, and no G0 check exists for it. For the linear models the half-sample floor is valid in theory (a smooth estimator), but H5 compares log drift ratios paired by t, and a surrogate-referenced EBM ratio against a half-sample-referenced LR ratio would compare different floors (the PLAN §2 pitfall). So all three models use the same reference.
- *Statistic:* per Δ = 12 pair of BTC and ETH, r_m(p) = G_m,real(p) / median over the model's surrogate fits of G_m,s(p), for m ∈ {EBM, XGB, LR}. G for XGB uses the 5 seed fits per window (SHAP shapes on the pair's cells, PLAN §6.1); for LR (deterministic) the single full-window fit. d_m(p) = log r_EBM(p) − log r_m(p); statistic: median of d_m over the 142 pairs, for m = XGB and m = LR.
- *Decision (frozen):* 95% CI excluding 0 → model-specific; CI inside ±log 1.25 → drift is a property of the data. CI and two-sided p: the pre-registered stationary bootstrap over pairs (same blocks for both symbols), D-58 caveat disclosed. H5's Holm p = min(1, 2·min(p_XGB, p_LR)) (Bonferroni over its two comparisons). Each model's SNR under its own surrogate floor (D-57 definition) is reported next to it, as PLAN §2 requires.
- *Surrogate fits needed:* perm surrogates 0–19 of BTC and ETH (the same panels as EBM's), vol only. XGB: the 5 seed-only fits per window, SHAP on the Δ = 12 pairs only: 20 × 2 × 83 × 5 = 16,600 fits. LR: one full-window fit per window: 3,320 fits. A rank test is not used, so 20 surrogates suffice for a median reference (as for dir, D-71).
- *Cost (from the timing fits, D-73):* about 6 s per XGB surrogate fit (fit plus SHAP on its Δ = 12 pairs) → about 100k CPU-s ≈ 2 h wall at 14 effective cores; LR under 2 minutes. This adds about 2 h to Tier 1 (a stage of its own in the launch chain).
- *XRP and SOL:* exploratory, with each model's r referenced to the median of the 40 BTC and ETH surrogate G of the same model at the same pair.
- *Not chosen:* each model's own half-sample floor as frozen, with H5 reported as exploratory.

**(5) Holm mechanics for the D-70 family (H1-vol, H2, H3, H4, H5; FWER 0.05).**
- Each hypothesis contributes one p: H1-vol p_upper(1.25) (item 1); H2 p for "share < 0.25" (item 3); H3 the one-sided bootstrap p for b > 0 (item 2); H4 as pre-registered (§9.5, computed at M5); H5 min(1, 2·min(p_XGB, p_LR)) (item 4).
- Step-down: sort the five p ascending; the k-th smallest is rejected if it and every smaller one satisfy p_(i) ≤ 0.05 / (5 − i + 1). A hypothesis's level α_H is the threshold of its rank; its other decision branches (equivalence, "not concentrated", "matters") are decided at the same α_H.
- H4 is computed at M5. Until then the Tier 1 report gives each p with the Bonferroni bound 0.05/5 = 0.01, which implies Holm rejection whatever H4 gives; final Holm decisions are made when H4 exists.

*Code:* `src/ebmregime/tier1/analysis.py` (outside every fit-code hash).
*Hash:* sha256 `395760fc6b7b381cfa072a86fdf1dc89b51791bd48f84c385cf41ba9d6a42236` of this entry's text from "**D-72" through the *Code* line (UTF-8, LF), computed 2026-12-12T15:51Z when logged, before any Tier 1 analysis.

**D-73 (2026-12-12). Note (engineering; no decision rule changes): baseline implementation choices and the re-timed Tier 1 cost (updates the §11.2 table, which stays as written in PLAN).**
- *Code and cache:* `src/ebmregime/baselines/` (`common.py`, `linear.py`, `xgb.py`, `jobs.py`), outside `FIT_CODE_FILES`. Own cache root `data/cache/fits_baseline` and own code hash per model (the bytes of the panel, split, perm-surrogate and cell code, the model's module, and the sklearn / numpy / xgboost / shap versions); it does not include `fit_code_hash`, so the EBM and perm caches are untouched (both hashes pinned in `tests/test_cache_invariants.py`).
- *Rows:* the EBM window rows (`train_rows`, same purge); half-samples are the frozen `half_sample` draws with the EBM replicate's `sample_seed`, so baseline and EBM replicate r see the same rows.
- *Linear (logistic for dir and shuf, ridge for vol; `prereg.models.linear`):* fitted on all the window's training rows; there is no validation tail because nothing is early-stopped or tuned (C = 1 and α = 1 are fixed). Continuous features standardised for the fit and coefficients mapped back to raw units; hour and dow one-hot; a level unseen in training contributes 0. Full-window fits store their re-centred shapes on the pair X_ref cells (the EBM X_ref, cells and pooled-density centring).
- *HAR:* OLS of the vol target on `rv_ratio_4h`, `rv_ratio_24h`, `rv_level_pct` (the daily/weekly/level analogue in the scale-free feature set); vol, full window, real data only; skill and QLIKE only, no shapes.
- *XGB (`prereg.models.xgb`):* early stopping on the same time-ordered tail as EBM (`xgb_split` for the full window; the half-sample's own `val_start`), booster cut to `best_iteration + 1` trees and that cut model predicted and explained; hour and dow as integer codes; climatology for skill = mean y over the rows passed to the fit (as EBM's `y_train_mean`).
- *TreeSHAP:* interventional, raw margin. Background 100 and evaluation 2,000 rows of the pair X_ref, drawn with seeds from the pair, so every fit of both windows is explained on the same rows; one extra evaluation row is added for any cell the 2,000 miss, so every cell's mean is defined. Shapes are the per-cell means re-centred under the X_ref cell weights (the EBM cells). The additivity error (Σ SHAP + E = raw margin) is stored per pair; measured ≤ 1.6e-6.
- *Pairs whose shapes a fit stores:* lags 1 and 12 on real data (`shap.lags_months`), 12 only on perm surrogates (the H5 floor, D-72 item 4).
- *Timing (9 of the 20 allowed fits, one thread each):* linear 0.02–1.5 s per fit (plus about 0.1 s per pair shape); HAR 0.01 s; XGB dir 3.1 s, shuf 0.8 s, vol 13.9 s (full window, 234 trees, 4 pairs; SHAP 13.6 s of it), vol half-sample 7.3 s; XGB vol on a perm surrogate (2 pairs at Δ = 12, panel generation included) 5.7 s.
- *Tier 1 cost (wall-hours at about 14 effective cores, D-54):*

  | Stage | Fits | Wall-h |
  |---|---|---|
  | B. ETH perm surrogates (vol 0–119, dir 0–19; D-71); BTC cached | 58,100 | ≈ 9 |
  | A. EBM primary, 4 symbols; BTC cached (3,735) | 9,990 to run | ≈ 0.75 |
  | D. Linear + HAR, real | 10,370 | ≈ 0.35 |
  | D. Linear, perm surrogates 0–19, BTC + ETH, vol (D-72) | 3,320 | ≈ 0.15 |
  | C. XGB + SHAP, real | 13,725 | ≈ 1.35 |
  | C. XGB + SHAP, perm surrogates 0–19, BTC + ETH, vol (D-72) | 16,600 | ≈ 1.9 |
  | Pairs (EBM real all symbols, ETH perm; about 54 pairs/s) | — | ≈ 0.5 |
  | **Total** | | **≈ 14 h** |

  Arm B dominates (D-71). Tier 1 runs over two nights.

**D-74 (2026-12-13). Tier 1 confirmatory results (D-72): H2 is rejected (a single default fit is reliable); H1-vol, H3 and H5 are inconclusive. Real vol drift at Δ = 12 is beyond the null in the BTC + ETH pool (p_upper(1) = 0.0083) but not shown above the 1.25 margin.** Chain `scripts/tier1_chain.sh` at commit `cebfd4d`, 2026-12-12 17:13 to 2026-12-13 06:25 (13 h 12 min, 16 workers). Fits, all with 0 errors: ETH perm vol 49,800 and dir 8,300; arm A 9,990 new (13,725 jobs); arm D 10,370 real and 3,320 surrogate; arm C 13,725 real and 16,600 surrogate. Pairs: EBM real 6,096, EBM ETH perm 78,680, XGB and linear 8,928 real and 45,440 surrogate rows each. Analysis `python -m ebmregime.tier1.analysis report` → `results/tier1/analysis.json` (35 s, 9,999 bootstrap draws). Levels are the interim Bonferroni 0.01 (D-72 item 5); H4 comes at M5.

- *H1-vol (pooled BTC + ETH rank, Δ = 12, 142 pairs, 121 members):*
  - M = 1.29, Ū = 0.655, rank 1 of 121.
  - p_upper(1) = 0.0083 (drift beyond the stationary null); p_upper(1.25) = 0.537 (Holm p), p_lower(1.25) = 0.471; p_upper(0.8) = 0.0083.
  - **Decision: inconclusive.** Neither "drift" (p_upper(1.25) ≤ α) nor "stable" (p_lower(1.25) ≤ α) holds.
  - BTC alone: M = 1.295, rank 4, p_upper(1) = 0.033, p_upper(1.25) = 0.455 (reproduces D-66). ETH alone: M = 1.279, rank 2, p_upper(1) = 0.017, p_upper(1.25) = 0.512.
  - Exploratory, against the BTC + ETH surrogate reference: XRP M = 1.17 (71 pairs), SOL M = 0.98 (44 pairs).
- *H2 (seed share, 142 pairs):* median share = 0.0154, 95% CI [0.0127, 0.0184] (block 12); median-reference version 0.0161. BTC 0.0144, ETH 0.0165. p = 0.0001. **Decision: rejected; a single default fit is algorithmically reliable.** Seed noise is about 1.5% of the surrogate drift floor.
- *H3 (regime concentration, Δ = 1, vol, 291 rows: BTC 82, ETH 82, XRP 77, SOL 50):*
  - b = −0.38, 95% CI [−0.66, −0.12] (block 3); c (log σ) = 0.21. One-sided p for b > 0 = 0.998.
  - **Decision: inconclusive.** Not concentrated would need the CI to contain 0. The CI is below 0: drift at Δ = 1 is lower, not higher, when the regime mix changes more.
  - Dropped rows are only each symbol's leading windows with C or σ undefined (D-48): BTC and ETH 2019-12, XRP 2019-12 to 2020-05, SOL 2022-03 to 2022-08.
  - Reported, not gating: 2× block (6): CI [−0.64, −0.14], p = 0.9996. BTC + ETH only: b = −0.44, CI [−0.76, −0.11]. Surrogate-slope check: b_real ranks 120 of 121 (surrogate median −0.01, 2.5–97.5% −0.28 to 0.33), so the negative slope is not a property of the stationary null.
  - Disclosure: a BTC-only smoke run (b = −0.56) was seen after D-72 was logged and before this run.
- *H5 (EBM-specificity, Δ = 12, 142 pairs, 20 surrogates per baseline):*
  - XGB: median d = −0.073, 95% CI [−0.149, 0.015], p = 0.169; equivalence (CI inside ±log 1.25 = ±0.223) p = 0.0001: drift is a property of the data.
  - LR: median d = −0.148, 95% CI [−0.320, 0.060], p = 0.277; equivalence p = 0.228: inconclusive.
  - H5 p = min(1, 2 × 0.169) = 0.337. **Decision: inconclusive** (not model-specific; equivalence shown for XGB, not for LR).
  - SNR under each model's own surrogate floor: EBM 2.55, XGB 2.56, LR 2.92.
- *Family (without H4):* interim Bonferroni at 0.01 rejects H2 only. Holm over the four available p (H2 0.0001, H5 0.337, H1-vol 0.537, H3 0.998) gives the same. H2's rejection holds whatever H4 gives.
- *Reading:* retraining noise is negligible. Vol explanations drift about 1.3× more than a stationary series over 12 months, in both BTC and ETH, but the data cannot tell whether this exceeds the 1.25 practical margin. Drift is not concentrated at regime changes; at Δ = 1 it runs the other way. The drift is about as large for XGB, so it is not specific to the EBM.
- *Caveats:* D-58 bootstrap under-coverage applies to the H2, H3 and H5 intervals. The pooled H1 rank is mildly anti-conservative (D-72 item 1).

**D-75 (2026-12-13). Pre-specified (before any skill, PSI, prediction-drift or H4 quantity is computed): H4, the early-warning test (PLAN §9.5), under the D-57/D-62 floor and the D-72 Holm mechanics.** The user approved this entry, with the recommended option in each item, before it was logged.

*Scope:* vol target (confirmatory); dir with the same rules is exploratory. EBM primary, h = 8, all four symbols (as H3, D-72 item 2), fixed effects for symbol. A row is t = (τ_{t−1}, τ_t), consecutive retrains of one symbol.

**(1) Skill (frozen definitions, `statistics.skill`).**
- Skill_t: R²_OOS on the test month [τ_t, τ_{t+1}) of the mean of M_t's 5 seed-only full-window fits, against the training climatology (mean of the 5 fits' `y_train_mean`).
- Skill^avail_{t−1}: the same for M_{t−1} on the rows of its test month [τ_{t−1}, τ_t) whose label is observed by τ_t: ts + (h + 1) hours ≤ τ_t (the D-46 purge rule).
- ΔSkill_t = Skill_t − Skill^avail_{t−1}.
- Per-fit skill is reported, not used.

**(2) The drift D_t.**
- D_t = log G_real(τ_{t−1}, τ_t), the D-57 pair statistic at Δ = 1 from the 5 seed-only fits of each window, with no floor in the ratio.
  - It is strictly causal: both windows, their fits and the pair X_ref end at τ_t, as §9.5 requires.
  - A floor that does not change with t only shifts the level, and the symbol effects absorb that. H3's surrogate ratio r_t (D-72 item 2) differs from G_real only by log median surrogate G(t), which is built from the full sample, including rows after τ_t.
  - log r_t is reported as a sensitivity.

**(3) Controls (PLAN §9.5 regression).**
- Skill^avail_{t−1}, as in item 1.
- C_t and log σ_τt: exactly H3's covariates (`tier1.analysis.covariates`).
- PSI_t:
  - the added month [τ_{t−1}, τ_t) against M_{t−1}'s training window (the 12 months before τ_{t−1}), the data the model had learned on.
    - For each continuous feature: 10 bins at the reference window's deciles.
    - hour and dow: one bin per level.
    - Empty-bin shares floored at 1e-4.
    - PSI_j = Σ (q − p) · ln(q / p); PSI_t = the mean over the 16 features.
    - Only rows with valid features; the target mask is not applied, since PSI is about inputs.
- D^pred_t:
  - D^pred_t = log d²_pred(τ_{t−1}, τ_t), with d²_pred = mean over the 5 × 5 cross pairs of seed-only fits of the mean over the pair X_ref of (η_{t−1} − η_t)², where η is the full additive predictor (the computation of `runner.compare.pair_task`). It has no floor, for the same reason as item 2.

**(4) Tests.**
1. *Descriptive CCF:* r(k) = corr(D̃_t, ΔS̃_{t+k}) for k = −3..3, pooled over symbols after demeaning both series within symbol, with stationary-bootstrap 95% CIs. Leads beyond a symbol's last window are dropped.
2. *Placebo shift:*
   - Statistic T = max over k ∈ {0, 1, 2} of −r(k). The sign follows the decay direction of "b < 0"; the frozen text writes "max of r(k)" without a sign.
   - 999 draws. In each draw, every symbol's D series is shifted circularly by its own offset, drawn uniformly from the integers in [6, n_s − 6] months, where n_s is that symbol's row count.
   - p_placebo = #{draws with T* ≥ T} / 999, as frozen.
   - A block permutation of t (blocks of the H4 block length) is reported as the second placebo.
3. *Primary regression,* lead k = 0:
   - ΔSkill_t = a_s + b·D_t + c·Skill^avail_{t−1} + d·C_t + e·log σ_τt + f·PSI_t + g·D^pred_t + ε.
   - OLS with a dummy per symbol.
   - Bootstrap: the calendar stationary bootstrap of H3, with the same calendar blocks for all symbols. The block comes from `optimal_block_length` on the residuals, floored at max(3, 1) = 3. 9,999 draws.
   - One-sided p_b = (1 + #{b* ≥ 0}) / 10,000.
   - Newey–West, with lag = block, is reported as a sensitivity, as is the 2× block.
4. *Placebo explanations* (reported, not gating): the regression of test 3 with D_t built from the real shuffled-target fits in place of the vol D_t. Its b must not be significantly negative.

**(5) Decision and Holm (D-72 item 5).**
- *H4's Holm p:* p_H4 = max(p_b, p_placebo). "Early warning" needs both, and the maximum of the two p's is a valid p for their intersection.
- **early warning:** b < 0 and p_H4 ≤ α_H4.
- **no useful early warning:** the (1 − 2α_H4) bootstrap CI of the partial correlation of D_t with ΔSkill_t given the controls lies inside (−0.2, 0.2).
  - Partial r = t_b / √(t_b² + df) from the OLS of test 3; it is bootstrapped with the same draws.
  - When α_H4 = 0.05, this is the frozen "90% CI upper bound on |partial r| below 0.2"; at a smaller Holm level it is stricter, as D-72 item 5 decides every branch at α_H.
- **inconclusive** otherwise.
- With H4, the final Holm decisions over H1-vol, H2, H3, H4 and H5 are made and logged with this result.

**(6) Rows.** t needs Skill_t, Skill^avail_{t−1}, D_t, D^pred_t, PSI_t, C_t and σ_τt. The rows dropped are the first window of each symbol and those where C or σ is undefined (as H3). The last window of each symbol is kept, because its test month is inside the data (last_tau 2026-10-01).

*Code:* `src/ebmregime/tier1/h4.py` (outside every fit-code hash). Prediction distances and skill are computed from cached fits; no new fit.

*Hash:* sha256 `5859633fb8a0393f6b2bc759ac3af24268efb7e835781e9a3f03c0469ed70f66` of this entry's text from "**D-75" through the *Code* line (UTF-8, LF), computed 2026-12-13T08:19Z when logged, before any H4 quantity was computed.

**D-76 (2026-12-13). H4 result (D-75) and the final Holm decisions of the confirmatory family: no useful early warning; H2 is the only rejection.** `python -m ebmregime.tier1.h4 report` → `results/tier1/h4.json` (from cached Tier 1 fits; no new fit). Inputs: skill for 610 windows (vol, dir), d²_pred for 602 consecutive pairs, PSI for 301.
- *Rows:* 291 (BTC 82, ETH 82, XRP 77, SOL 50), the same rows as H3. Median test-month vol skill per symbol 0.32–0.38 (R²_OOS).
- *Primary regression (vol, k = 0):*
  - b (D_t) = 0.002, 95% CI [−0.083, 0.062], one-sided p_b = 0.50. Newey–West t = 0.07 (lag 3); 2× block: CI [−0.085, 0.058].
  - Partial r = 0.004, (1 − 2α_H4) = 95% CI [−0.137, 0.118], inside (−0.2, 0.2).
  - Controls: Skill^avail_{t−1} −0.75 (skill mean-reverts), C 0.02, log σ −0.07, PSI −0.05, D^pred ≈ 0.
- *Placebo shift:* T = max over k ∈ {0, 1, 2} of −r(k) = 0.027; null median 0.056, 95th percentile 0.125; p_placebo = 0.78. Block-permutation placebo: p = 0.78.
- *CCF r(k), k = −3..3:* −0.01, −0.05, 0.06, −0.00, −0.01, −0.03, 0.12; every 95% CI contains 0.
- *Holm p:* p_H4 = max(0.50, 0.78) = 0.78.
- *Final Holm (D-72 item 5), FWER 0.05:*

  | Rank | Hypothesis | p | Level | Reject |
  |---|---|---|---|---|
  | 1 | H2 | 0.0001 | 0.010 | yes |
  | 2 | H5 | 0.337 | 0.0125 | no (the step-down stops) |
  | 3 | H1-vol | 0.537 | 0.0167 | no |
  | 4 | H4 | 0.783 | 0.025 | no |
  | 5 | H3 | 0.998 | 0.05 | no |

- *Decisions at the final levels:*
  - **H2: rejected; a single default fit is algorithmically reliable** (D-74).
  - **H4: no useful early warning** (partial-r CI at 95% inside ±0.2).
  - **H1-vol: inconclusive.** At 0.0167, neither p_upper(1.25) = 0.537 nor p_lower(1.25) = 0.471 qualifies (D-74 unchanged).
  - **H5: inconclusive.** At 0.0125, XGB equivalence holds (p = 0.0001) and LR equivalence does not (p = 0.228) (D-74 unchanged).
  - **H3: inconclusive.** At 0.05, p = 0.998, and the CI [−0.66, −0.12] excludes 0, so "not concentrated" does not hold either (D-74 unchanged).
- *Reported, not gating:*
  - D_t = H3's log r_t: b = −0.015, CI [−0.101, 0.047].
  - Placebo explanations (shuffled-target D_t): b = 0.003, CI [−0.002, 0.008], p = 0.86. Not negative, as required.
  - dir (exploratory): b ≈ 0, partial r −0.009, CI [−0.098, 0.076].
- *Reading:* explanation drift between consecutive retrains carries no information about the next month's change in skill, beyond the controls and on its own (CCF). The effect is bounded: |partial r| < 0.14 at 95%.

**D-77 (2026-12-13). Pre-specified (before any Tier 2 fit): how the Tier 2 arms (PLAN §11.2, E–J) are referenced under the surrogate floor (D-57, D-62), their statistics, and their BH family.** The user approved this entry, with the recommended option in item 1, before it was logged.

*Why this is needed:* the frozen Tier 2 statistics are drift ratios with the half-sample floor, which D-57 replaced. Perm surrogates exist only for h = 8, 1h bars and 12-month windows (BTC and ETH, D-71). Arms E, G and I change exactly those settings, so they have no floor yet. Arms F, H and J do not need one, as items 2 and 3 explain.

**(1) Arms that report drift against a null (E: h = 24; G: 15m bars; I: 6- and 24-month windows).**
- *A descriptive 9-surrogate reference, vol only, as the D-67 block-length check.*
  - Surrogates 0–8 of the D-60 perm generator, mean block 252 h (D-69).
  - E uses the existing BTC and ETH perm panels. The generator already purges every target column at its own horizon, so the h = 24 labels are clean.
  - G needs a 15m perm panel of BTC: the same generator on the 15m panel, mean block 252 h = 1,008 bars, labels purged at h = 32 bars. Seed `stable_seed(prereg seed, "BTCUSDT", "perm_surrogate_15m", i)`.
  - I reuses the BTC perm panels with the arm's window length.
  - Statistic: the D-62 pooled rank with pool real plus 9 (smallest p = 0.1), at every prereg lag. Δ = 12 is the headline for E and G; for I it is Δ = 12 and the first zero-overlap lag (6 for 6-month windows, 24 for 24-month ones).
  - Reported: M, Ū and rank of 10, next to the matched 10-member value at h = 8, 1h, 12 months (D-68: BTC vol at Δ = 12 has M = 1.31; ETH is computed the same way from its surrogates 0–8).
  - No p-value from these pools enters the BH family. With about 8 tests at q = 0.10, the smallest p must be at most about 0.0125, which a pool of 10 (or 21) cannot reach.
  - Cost: E 7,470 fits ≈ 1.3 h; G 3,735 fits at 4× ≈ 2.6 h; I 6,930 fits ≈ 1.4 h. **Total ≈ 5.3 h.**

**(2) Arms compared with the primary on the same windows (H: naive defaults; J: `outer_bags` = 1).**
- No surrogate is needed. The question is how much more an explanation moves under the arm's protocol than under the primary, on the same data.
- *Statistic:* for each Δ = 12 pair of the arm, Q(p) = G_arm(p) / G_primary(p), both computed on the primary's pair X_ref and cells, so the rows are identical. Reported: the median of log Q, with a calendar stationary-bootstrap 95% CI and two-sided p (block floored at max(3, Δ)). Also the ratio of the summed seed floors S, and the paired difference in test-month skill.
- H (BTC, 3-month step, R_s = 5, dir and vol): Δ = 12 is 4 steps. The leakage effect is also reported as the median ratio of `best_iteration` (naive against primary). Pairs selected by the naive defaults do not affect the main effects (verified bit-identical, §6.3).
- J (BTC, `outer_bags` = 1, R = 5 + 10, dir and vol): "what bagging buys" is the seed-floor ratio and log Q.
- Expanding windows (J, BTC): an illustration only (§7). G between consecutive windows over time is plotted, with no test.

**(3) Arm F (interactions = 5; BTC, ETH; dir and vol; R = 5 + 5).**
- Pair-selection stability as frozen in §6.3: Jaccard of the selected sets against its random-selection null (K²/P ≈ 0.21 pairs, J ≈ 0.02), selection frequency π, stable pairs π > 0.6, Jaccard of stable sets and the Pearson correlation of π between windows.
- The null is random selection, not a stationary surrogate, so no floor is needed.
- Test: the median between-window Jaccard of the selected sets at Δ = 12, against the random-selection null by a one-sided calendar-bootstrap p.

**(4) BH family (q = 0.10).** One p per arm and target:
- H log Q (dir, vol);
- J log Q (dir, vol);
- F Jaccard against random selection (BTC and ETH pooled; dir, vol).
- Six p's. E, G and I are descriptive (item 1). Everything else Tier 2 reports (per feature, per symbol) is descriptive.

**(5) Unchanged:** the frozen arm definitions and replicate counts (§7, §11.2), shuffled target in every Tier 2 arm, and the §11.3 reduction order if Tier 2 overruns 2× its estimate.

*Code:* `src/ebmregime/tier2/` (outside every fit-code hash; protocol changes via job functions, as `surfloor_block`).

*Hash:* sha256 `f1e9c0ea6151121607d4710879abc2438bae5ba8a27756380648dff5eef00824` of this entry's text from "**D-77" through the *Code* line (UTF-8, LF), computed 2026-12-13T08:29Z when logged, before any Tier 2 fit.

**D-78 (2026-12-13). Note (engineering; no decision rule changes): the Tier 2 build under D-77, and its re-timed cost.**
- *Code and cache:* `src/ebmregime/tier2/` (`panel15m.py`, `fit.py`, `pairs.py`, `analysis.py`, `run.py`), outside `FIT_CODE_FILES`; launch chain `scripts/tier2_chain.sh`.
  - Arm E (h = 24) runs through the unchanged runner (frozen cache) and the unchanged perm path. The perm generator already purges every target column at its own horizon.
  - The other arms run through `tier2.fit.run_tier2_job`, with `Job.arm` naming the arm, their own cache root `data/cache/fits_tier2` and their own code hash (`fit_code_hash` + `tier2/fit.py` + `tier2/panel15m.py`). Both pinned hashes are unchanged.
- *Arm definitions, as frozen in §7, §10 and §11.2:*
  - F: `interactions = 5`, BTC and ETH, dir and vol, R = 5 + 5 (the first 5 half-samples), same bags. The export stores the main effects and the selected pairs.
  - G: BTC 15m bars, dir and vol, R = 5 + 10.
    - The panel is built as four hourly panels at offsets 0, 15, 30 and 45 minutes, each run through the unchanged feature and target builders, then interleaved. Features keep their clock-time definitions; the label covers the next 8 hours (32 bars) and is known at ts + 9 h, so the time-based purge, bags and test months apply unchanged. Offset 0 reproduces the 1h panel exactly (pinned by a test).
    - An offset bar is volume-suspect or price-conflicted if either archive hour it overlaps is.
    - Surrogates: mean block 1,008 rows (252 h); labels purged 36 rows (9 h) before every block end.
  - H: BTC, interpret 0.7.8 pure defaults (random validation split, default pairs: 48 for the classifier, 80 for the regressor), interpret's own default outer bags (random, not time-ordered). Rows are the window's train rows (labels observed by τ). Every 3rd retrain of the primary schedule (28 windows), R_s = 5, dir and vol.
  - I: BTC, dir and vol, R = 5 + 10.
    - 6-month windows on the primary schedule (83).
    - 24-month windows from 2020-12-01 (71), the first τ with 24 months of valid features.
  - J: BTC, dir and vol. `outer_bags` = 1 with R = 5 + 10. Expanding windows (all rows from the panel start up to τ) with R_s = 5.
  - *Shuffled target:* only arm E carries it (§10: "3 targets"); the frozen lines of the other arms name dir and vol. The "shuffled target in every Tier 2 arm" of D-77 item 5 is corrected to this.
- *Pairs:*
  - E, G and I: the D-57 pair statistic on each arm's own panel and windows. The X_ref seed carries the arm and horizon.
  - H and J: the primary's Tier 1 pair X_ref at the same (τ_a, τ_b). A smoke pair reproduces the Tier 1 primary G exactly (0.0305).
  - F: the selected sets of all 10 fits per window.
- *Timing* (one seed fit per arm and target, one thread): F 6.9 s dir, 14.2 s vol; G 3.4 / 6.5 s; I (6 months) 1.6 / 4.2 s; J `outer_bags` = 1 0.2 / 0.3 s; expanding (shortest history) 2.4 / 5.7 s. **H: 675 s dir, 1,699 s vol** (mean best_iteration about 56,000 and 76,000: leaky random validation lets early stopping run long, which is the effect the arm measures).
- *Cost (wall-hours at about 14 effective cores):*

  | Stage | Fits | Wall-h |
  |---|---|---|
  | E real (all symbols, h = 24) | 13,725 | ≈ 1.1 |
  | F interactions | 3,320 | ≈ 0.6 |
  | G 15m | 2,490 | ≈ 0.2 |
  | H naive | 280 | **≈ 6.6** |
  | I windows | 4,620 | ≈ 0.5 |
  | J (`outer_bags` = 1, expanding) | 3,320 | ≈ 0.3 |
  | Real arms total | 27,755 | **≈ 9.3** |
  | Surrogates (D-77: E, G, I; vol 0–8) | 18,135 | ≈ 2.6 |
  | Pairs | — | ≈ 0.3 |
  | **Total** | 45,890 | **≈ 12.2** |

  - *Against the §9.7 fallback 5:* the frozen Tier 2 estimate is 4.7 h, about 5.6 h rescaled for real data (D-54). Twice that is 11.3 h. The real Tier 2 arms (≈ 9.3 h) stay below it, so no §11.3 reduction is triggered. The D-77 surrogates come from the change of null, accounted as in D-73.
  - The chain runs H last, so every other arm finishes in about 5.5 h.

**D-79 (2026-12-14). Tier 2 results under D-77 (exploratory; no confirmatory decision changes).**
- *Run:* `scripts/tier2_chain.sh` from 2026-12-13 10:11 to 2026-12-14 01:15. 45,890 fits, 0 errors. The naive arm H took 9.0 h, against 6.6 h estimated in D-78. Code is the uncommitted Tier 2 build on top of 45ac41d; cache keys carry the code hash. Statistics: `python -m ebmregime.tier2.run analysis` → `results/tier2/analysis.json` (9,999 bootstrap reps).
- *Item 1 (descriptive, vol).* Pooled M of real data against 9 perm surrogates, with rank in the pool of 10. At Δ = 12, rank 1 means p_upper = 0.1, which is the floor of a 10-member pool.

  | Arm | Δ = 1 | Δ = 6 | Δ = 12 | Δ = 24 |
  |---|---|---|---|---|
  | Matched h = 8, 1h, 12-month windows (Tier 1), BTC | 0.85 (10) | 0.98 (5) | **1.31 (1)** | 1.57 (1) |
  | Same, ETH | 0.83 (9) | 1.03 (4) | **1.23 (1)** | 1.46 (1) |
  | E, h = 24, BTC | 0.95 (9) | 0.98 (4) | **1.30 (1)** | 1.41 (1) |
  | E, h = 24, ETH | 0.85 (8) | 1.09 (4) | **1.05 (3)** | 1.13 (3) |
  | G, 15m bars, BTC | 0.78 (10) | 0.97 (6) | **1.35 (1)** | 1.55 (1) |
  | I, 6-month windows, BTC | 0.91 (9) | 0.99 (6) | **1.30 (1)** | 1.41 (1) |
  | I, 24-month windows, BTC | 0.95 (9) | 1.29 (1) | **1.92 (1)** | **2.41 (1)** (first zero-overlap lag) |

  The surrogate calibration medians are 0.92–1.05 in every cell. The BTC excess at Δ ≥ 12 holds across horizon, bar size and window length. It is largest with 24-month windows, where the seed and sampling noise relative to drift is smallest. For ETH at h = 24 it shrinks into the surrogate range.
- *Item 2 (H, J).* Q = G_arm / G_primary on the primary's pair X_ref at Δ = 12, median with 95% CI:
  - **H naive, dir:** Q = 50.7 [37.4, 92.8], p = 0.0002. Seed-floor ratio 8.9. Skill −0.365 against the primary's 0.004 (difference −0.369). best_iteration ratio 16.7.
  - **H naive, vol:** Q = 1.91 [1.78, 2.47], p = 0.0002. Seed-floor ratio 0.77. Skill 0.139 against 0.359 (−0.271). best_iteration ratio 7.9.
  - **J outer_bags = 1, dir:** Q = 1.27 [1.23, 1.36], p = 0.0002. Seed-floor ratio 11.5. Skill unchanged (−0.0004).
  - **J outer_bags = 1, vol:** Q = 1.12 [1.09, 1.15], p = 0.0002. Seed-floor ratio 13.4. Skill unchanged (−0.0003).
  - Expanding windows: lag-1 G series stored (illustration only).
- *Item 3 (F, interactions = 5).* Median between-window Jaccard at Δ = 12 against the random null 0.0235:
  - dir: 0.119 [0.103, 0.144], p = 0.0001. Within-window 0.336; π correlation 0.34; median 2 stable pairs (π > 0.6); Jaccard of the stable sets 0.
  - vol: 0.216 [0.153, 0.266], p = 0.0001. Within-window 0.437; π correlation 0.56; median 3 stable pairs; Jaccard of the stable sets 0.25.
- *Item 4: BH at q = 0.10.* All six rejected (H dir/vol, J dir/vol, F dir/vol; the largest p is 0.0002 ≤ 0.017).
- *Reading:*
  1. Naive defaults give drift that is mostly artefact, about 51× the primary for dir and 1.9× for vol, along with clearly worse skill. The leaky random validation runs early stopping 8–17× longer.
  2. A single bag inflates seed noise 11–13× and between-window G by 12–27% at no skill gain. The primary's 14 time-ordered bags are justified.
  3. Selected interaction pairs recur across windows well above chance but well below within-window agreement. Only 2–3 pairs per window are stable.
  4. The Tier 1 BTC vol drift signal is not an artefact of horizon, bar size or window length.
- *Caveat:* arm H's fits contain 48 (dir) or 80 (vol) pair terms, and arm F's contain 5. G compares main-effect shapes only, as frozen, so part of an arm's structure sits in terms the comparison does not see.

**D-80 (2026-12-15). DEVIATION from D-27 and PLAN §2: H1-vol, H2, H3, H4 and H5 stay confirmatory under the amended pre-registration, with every deviation disclosed in `docs/DEVIATIONS.md`.**
- *Decision (user, 2026-12-15, answering the question D-55, D-57, D-62 and the D-63/D-64 status line deferred):* "Yes, keep confirmatory".
- *What it overrides:* D-27 and PLAN §2 say a hypothesis touched by a deviation "becomes exploratory". Applied literally to D-55 to D-75, no hypothesis would stay confirmatory. Instead, the five hypotheses are reported as confirmatory under the amended pre-registration. The paper labels them that way and points to `docs/DEVIATIONS.md` for every change to the frozen design.
- *Timing, stated plainly:*
  - This decision is made after every confirmatory result is known (D-74, D-76).
  - The amended rules themselves were fixed earlier, each logged with sha256 and UTC time before its own computation: D-62 before any real dir or vol drift result; D-72 before the Tier 1 chain; D-75 before any H4 quantity.
- *Unchanged:* H1-dir stays exploratory (D-70), and Tier 2 stays exploratory (D-77).
- *Disclosed with this entry (lead):*
  - **Cost overruns.** The D-78 cost estimate for the real Tier 2 arms (≈ 9.3 h) was wrong: they took 12.05 h by `results/tier2/chain.log`, above the 11.3 h bound of PLAN §9.7 fallback 5. Tier 1 took 13 h 12 min against ≈ 3.6 h (D-71). In both cases the §11.3 reductions were not applied, because the overrun was known only after the run; applying them now would only discard finished results. Both are listed in `docs/DEVIATIONS.md`.
  - **The D-78 target-scope note** (shuffled target only in arm E) rests on a reading of §10 and §11.2 that the frozen text does not settle for arms G, I and J, so it is also listed there.
