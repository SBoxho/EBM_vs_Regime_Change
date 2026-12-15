# Deviations from the pre-registration `prereg-v1`

This is the consolidated deviations log for the study "Do glass-box explanations survive regime change?". It lists every change made after the pre-registration was frozen to something the freeze fixed. It is meant to be read on its own, as an appendix to the paper. The decision log `docs/DECISIONS.md` (entries D-1 to D-79) is the primary record; every item here cites the entries it rests on.

Status: compiled 2026-12-15 from the repository at commit `17252b4` (branch `plan-and-m0-data`). Items marked **Unlabelled** were not marked DEVIATION in DECISIONS.md. They are listed so that the lead can decide how to classify them (see "Open items for the lead" at the end).

---

## 1. What was frozen, and what counts as a deviation

- **The freeze.** The annotated git tag `prereg-v1` (commit `075e219`, 2026-11-17 20:54:55 +0100) freezes `configs/prereg.yaml`, `configs/features.yaml`, `docs/PLAN.md`, `docs/DECISIONS.md` (D-1 to D-51) and `src/` (D-51). SHA-256 hashes are in `docs/PREREG_HASHES.txt`. No model had been fitted on real data at the tag.
- **The rule.** Only the five fallbacks of PLAN §9.7 may change after the tag. Any other change to a frozen item is a logged DEVIATION, and "the affected hypothesis is demoted to exploratory" (D-27; PLAN §2, "Pre-registration rule").
- **The confirmatory family as frozen.** H1-vol, H1-dir, H2, H3, H4, H5 under Holm, FWER 0.05 (PLAN §2 "Multiplicity", §9.6; `hypotheses` comment in `prereg.yaml`; `statistics.multiplicity`).

### 1.1 What actually changed in the frozen files

Checked with `git diff prereg-v1 -- configs/ docs/PLAN.md docs/DECISIONS.md src/` and by recomputing the hashes of `docs/PREREG_HASHES.txt` at `HEAD`:

| Frozen file | Changed since the tag? |
|---|---|
| `configs/prereg.yaml` | No. SHA-256 at `HEAD` is still `44d7fde6…b9cd7e`. |
| `configs/features.yaml` | No. Still `3b22ff44…6570`. |
| `src/` (the 19 files in the tag) | No tagged file was modified or deleted. All post-tag code is in new files (`runner/`, `models/`, `stability/`, `surfloor*.py`, `tier1/`, `tier2/`, `baselines/`, …). |
| `docs/DECISIONS.md` | Append-only. D-1 to D-51 are unchanged; D-52 to D-79 were added. |
| `docs/PLAN.md` | One bullet added to §11.4 (the M2 re-timing; DEV-04). Nothing in §2, §3 or §9 changed. |
| `configs/grid_slice.yaml`, `configs/grid_tier1.yaml` | New files (run grids), not part of the freeze. |

So **every deviation below was made by adding a DECISIONS entry and new code, not by editing the frozen text or config.** One consequence for readers: `prereg.yaml` still shows the frozen values, several of which were not used (for example `surrogates.per_symbol: 3`, `surrogates.method: stationary_block_bootstrap_of_rows`, `hypotheses.h1.drift_ci_lower_above: 1.25`, and the six-member Holm family in the `hypotheses` comment). The entries that replace them are cited below.

### 1.2 The entries marked DEVIATION

The word "DEVIATION" occurs 11 times in DECISIONS.md. Three of these are rule statements, not deviations: the header paragraph (line 3), D-27 and D-51. The other eight are the labelled deviations: **D-52, D-55, D-57, D-58, D-60, D-62, D-65 and D-70**.

### 1.3 Confirmatory outcome, for reference

Final Holm decisions over the family as amended by D-70 (D-76; statistics from D-72 and D-75; Tier 1 run D-74):

| Rank | Hypothesis | Holm p | Level | Reject | Decision |
|---|---|---|---|---|---|
| 1 | H2 | 0.0001 | 0.010 | yes | **rejected: a single default fit is algorithmically reliable** (median seed share 0.0154, 95% CI [0.0127, 0.0184]) |
| 2 | H5 | 0.337 | 0.0125 | no | inconclusive (XGB: equivalence p = 0.0001; LR: equivalence p = 0.228) |
| 3 | H1-vol | 0.537 | 0.0167 | no | inconclusive (pooled BTC + ETH M = 1.29; p_upper(1.25) = 0.537, p_lower(1.25) = 0.471; p_upper(1) = 0.0083) |
| 4 | H4 | 0.783 | 0.025 | no | **no useful early warning** (partial r = 0.004, 95% CI [−0.137, 0.118], inside (−0.2, 0.2)) |
| 5 | H3 | 0.998 | 0.05 | no | inconclusive (b = −0.38, 95% CI [−0.66, −0.12]) |

H1-dir was removed from the family by D-70 and is reported as exploratory.

---

## 2. Summary table

"Timing" says whether the change was decided before or after the results it could affect were seen. "Effect" is the effect on the confirmatory conclusions of §1.3.

| ID | Entry | Date | Frozen item affected | Change | Label | Timing | Effect on confirmatory conclusions |
|---|---|---|---|---|---|---|---|
| DEV-01 | D-52 | 2026-11-17 | PLAN §2 "Pre-registration rule", §13 (Zenodo before M2); D-37 | No Zenodo record; the freeze rests on the git tag and hash list only | Labelled | Before any real-data fit | None on any statistic; weakens the evidence that the plan predates the results |
| DEV-02 | D-53 | 2026-11-17 | D-26 (cache key = git SHA of all `src/`) | Key hashes only the fit-determining files | **Unlabelled** | Before results; engineering | None |
| DEV-03 | D-54 | 2026-11-17 | PLAN §13 M2 go/no-go 1 and 2; `m2_go_no_go.max_fits_lost_on_resume: 15`, `m2_go_no_go.g0` | Criterion 1 failed by one fit (16 lost) and criterion 2 failed (G0 and DR*); the grid went ahead, with criterion 2 replaced by the D-62 gates and no waiver logged for criterion 1 | **Unlabelled** | After the M2 slice results | None on the statistics; the "go" rests on amended gates |
| DEV-04 | D-54 | 2026-11-17 | `docs/PLAN.md` §11.4 (file hash) | One bullet added with the re-timed costs | **Unlabelled** | After M2 timing; required by §11.4's own text | None |
| DEV-05 | D-55 (result D-56) | 2026-11-17 | PLAN §6.4 protocol (iii), the half-sample floor | Two candidate floors (B, R) tested on control arms with a fixed adoption rule | Labelled | Before any candidate fit; after the D-54 control-arm failure | None: neither candidate passed, none adopted |
| DEV-06 | D-57 | 2026-11-17/18 | PLAN §6.4 (floor, DR, DR_adj, SNR, seed share), §9.3 G0, §9.4 γ(Δ); `surrogates.per_symbol: 3` | Surrogate-referenced floor DR_sur replaces the within-window floor; 20 surrogates for BTC; new gates (a)–(c) replace G0 | Labelled | Before new surrogate fits and before any real dir/vol drift result was examined (lead had seen a γ printout, D-54) | Underlies the floors of H1-vol, H2, H3 and H5 |
| DEV-07 | D-58 | 2026-11-17/18 | `hypotheses.g0` (95% bootstrap CI inside [0.8, 1.25]); `statistics.bootstrap` for the gates | Gates use the leave-one-out surrogate null instead of the bootstrap CI | Labelled | Before any surrogate result; simulation only | None directly; records that the frozen bootstrap CI under-covers (still used for H2, H3, H4, H5 intervals) |
| DEV-08 | D-60 | 2026-11-19 | PLAN §9.3 surrogate generator; `surrogates.method`, `surrogates.rows` | Leakage-free block-permutation ("perm") surrogate replaces the with-replacement stationary block bootstrap | Labelled | Before any fit with it; after D-59 (control arms only) | Defines the null of H1-vol, H2, H3 and H5 |
| DEV-09 | D-62 | 2026-11-19 | PLAN §2 H1/G0 statistics, §9.1 CIs, §9.4; `hypotheses.g0`, `hypotheses.h1` | Pooled rank statistic Ū and median-referenced ratio M replace DR and its bootstrap CI; new precision rule (d) | Labelled | After control-arm results (D-61, disclosed), before any real dir/vol drift result; hashed 2026-11-19T06:08Z | Defines the H1-vol statistic; rule (d) made dir exploratory (leads to DEV-12) |
| DEV-10 | D-65 | 2026-11-19/20 | `surrogates.per_symbol: 3`; PLAN §9.3 | 100 more BTC vol surrogates (120 in total) so the rank test can reach the Holm level | Labelled | **After** seeing real vol rank 1 of 21 (D-64); disclosed | H1-vol BTC p moved from 0.048 (1/21) to 0.033 (rank 4 of 121); enables p_upper(1) = 0.0083 in Tier 1 |
| DEV-11 | D-67 | 2026-11-20/22 | PLAN §2 H1-dir signal condition ("CI excludes 0"); `hypotheses.h1.dir_requires_snr_above_shuffled` | Signal condition tested by a 22-member rank test (p = 1/22) instead of a CI | **Unlabelled** | Before it was computed; after real dir drift results (D-64) | None (H1-dir exploratory by DEV-12) |
| DEV-12 | D-70 | 2026-12-12 | PLAN §2 "Multiplicity", §9.6; `hypotheses` family comment | H1-dir leaves the Holm family; family becomes H1-vol, H2, H3, H4, H5 (smallest level 0.01) | Labelled | **After** real dir results (D-64, D-68); disclosed | Rejection set unchanged (H2 only, p = 0.0001 < 0.05/6); the levels at which branch decisions are taken changed |
| DEV-13 | D-71 | 2026-12-12 | `surrogates.per_symbol: 3`; PLAN §9.3, §11.2 arm B; §9.7 fallback 5 | ETH also gets 120 vol and 20 dir perm surrogates; Tier 1 ran 13 h 12 min against the ≈ 3.6 h estimate, without §11.3 reductions | **Unlabelled** | After the BTC results (D-64 to D-70); before any ETH result | Enables the pooled 121-member H1-vol test |
| DEV-14 | D-72 (1) | 2026-12-12 | PLAN §2 H1 decision rule and "Scope" (all 4 symbols pooled); `hypotheses.h1` | H1-vol: pooled BTC + ETH rank; decision by inverting the rank test at 0.8, 1 and 1.25; XRP and SOL exploratory | **Unlabelled** | Before any Tier 1 fit and any ETH/XRP/SOL result; after BTC H1-vol (D-66), disclosed; hashed 2026-12-12T15:51Z | Defines the H1-vol decision (inconclusive) |
| DEV-15 | D-72 (2) | 2026-12-12 | PLAN §2 H3 model (log DR_t); `hypotheses.h3` | log r_t (ratio to the median of the vol surrogates) replaces log DR_t; target set to vol | **Unlabelled** | As DEV-14 | Defines the H3 statistic (inconclusive) |
| DEV-16 | D-72 (3) | 2026-12-12 | PLAN §2 H2, §6.4 seed share; `hypotheses.h2` | Seed share referenced to the mean surrogate G, per Δ = 12 pair, BTC + ETH only | **Unlabelled** | As DEV-14 | Defines the H2 statistic (rejected) |
| DEV-17 | D-72 (4) | 2026-12-12 | PLAN §2 H5 (paired log DR_tot); `hypotheses.h5` | XGB and LR drift referenced to their own perm-surrogate fits (20 per symbol); BTC + ETH; Holm p = Bonferroni of the two comparisons | **Unlabelled** | As DEV-14 | Defines the H5 statistic (inconclusive) |
| DEV-18 | D-72 (5) | 2026-12-12 | PLAN §9.6; `statistics.multiplicity`; the fixed levels in H1 ("95% CI"), H3 ("p < 0.05"), H4 ("90% CI") | One p per hypothesis; every decision branch (equivalence, "not concentrated", "no useful early warning") is decided at the hypothesis's Holm level | **Unlabelled** | As DEV-14 | Branch decisions are taken at stricter levels than frozen |
| DEV-19 | D-75 | 2026-12-13 | PLAN §9.5 and §2 H4; `hypotheses.h4` | D_t = log G_real (no floor) replaces log DR_adj,tot; placebo statistic sign; p_H4 = max(p_b, p_placebo); "no useful early warning" at (1 − 2α_H4) instead of 90% | **Unlabelled** | Before any H4 quantity; after the Tier 1 results of H1-vol, H2, H3, H5 (D-74); hashed 2026-12-13T08:19Z | Defines the H4 decision (no useful early warning) |
| DEV-20 | D-77 | 2026-12-13 | PLAN §9.6 (Tier 2 sensitivities under BH-FDR), §10, §11.2 arms E–J | E, G, I referenced to 9 surrogates, descriptive, outside BH; H and J by log Q against the primary; BH family of six p's | **Unlabelled** | Before any Tier 2 fit; after all Tier 1 results; hashed 2026-12-13T08:29Z | None (Tier 2 is exploratory) |
| DEV-21 | D-78 | 2026-12-13 | PLAN §10 ("Shuffled target … everywhere"); §11.3 reduction 1; D-77 item 5 | Shuffled target only in arm E, correcting D-77 item 5 | **Unlabelled** | No hash; committed together with the Tier 2 results (D-79) | None (Tier 2 only) |
| DEV-22 | D-78, D-79 | 2026-12-14 | §9.7 fallback 5, §11.3 | Real Tier 2 arms ran about 12.1 h against a 2× bound of 11.3 h (D-78); the §11.3 reductions were not applied | **Unlabelled** | After the run | None (never touches the primary arm) |
| DEV-23 | D-55, D-57, D-62, D-70, D-72 | 2026-11-17 to 2026-12-12 | D-27 and PLAN §2: "the affected hypothesis becomes exploratory" | H1-vol, H2, H3, H4 and H5 were kept confirmatory although labelled deviations changed their floor, null and statistic | **Labelled by D-80** | Decided by the user on 2026-12-15 (D-80), after the D-74/D-76 results | If D-27 were applied as written, no hypothesis would remain confirmatory |
| DEV-24 | (none; release audit) | 2026-11-17 | PLAN §2 "Pre-registration rule", §13 (freeze before M2); D-27, D-52 | The tag commit and the M2 slice commit reached GitHub in the same push (2026-11-17T21:27:57Z); no external record shows the freeze before M2 | **Unlabelled** | — | None on any statistic; the freeze-before-data claim rests on self-dated git objects only |
| DEV-25 | (none; release audit) | at `17252b4` | PLAN §12 repository layout; §8 (descriptive HMM); §9.2 (n_eff "reported for every estimate"); §13 notebook deliverables | Several planned files absent or moved (notebooks 02–04, `grid_tier2.yaml`, `regimes/descriptive.py`, `stats/neff.py`, `leadlag.py`, `multitest.py`, `report/figures.py`, `tables.py`; XGB and linear models in `baselines/`) | **Unlabelled** | — | None on the confirmatory statistics; the HMM overlay and its exploratory causal variant were not produced; n_eff is not in the D-74/D-76 results |
| DEV-26 | (none; release audit) | 2026-11-08 (pre-tag) | PLAN §12 (`requirements.lock` "generated with pip-tools/uv") | Lock file generated with `pip freeze --exclude-editable` | **Unlabelled** | Pre-dates the tag | None; pinned versions match the installed environment |

---

## 3. Details

Each entry gives: the frozen item, what was pre-registered, what was done instead, the reason, the timing relative to results, and the effect on the confirmatory conclusions (§1.3).

### DEV-01 (D-52). No Zenodo record — Labelled

- **Date:** 2026-11-17 (logged in commit `4eeafdf`, 2026-11-17 22:27, together with the M2 slice results D-53/D-54).
- **Frozen item:** PLAN §2 "Pre-registration rule" (an embargoed Zenodo record with public hashes and DOI), PLAN §13 ("M2 starts only after the Zenodo DOI exists"), D-37 (which amended D-27).
- **Pre-registered:** git tag, SHA-256 list, and an embargoed Zenodo record as the third-party timestamp.
- **Done instead:** no Zenodo record. The freeze rests on the annotated tag `prereg-v1` and `docs/PREREG_HASHES.txt` only. M2 started without the DOI. (`docs/ZENODO_DEPOSIT.md`, mentioned in D-51, does not exist in the repository.)
- **Reason:** the user's decision.
- **Timing:** the entry states it was decided before any model was fitted on real data. Git cannot confirm the order: the entry was committed in the same commit as the M2 results.
- **Effect:** none on any hypothesis, metric or test (D-52 "Scope"). The paper has to say there is no third-party timestamp and must not call the study "registered" in the sense of a public registry (D-52). See also §5.3 on commit dates.

### DEV-02 (D-53). Fit cache key — Unlabelled (engineering)

- **Frozen item:** D-26 (the cache key includes "the git SHA of `src/`").
- **Done instead:** the key hashes the fit-determining files (`config.py`, `series.py`, `panel.py`, `splits/*`, `models/*`, `stability/surrogate.py`, `runner/jobs.py`, `runner/execute.py`, interpret version), the prereg and feature configs (LF line endings), and the data manifest. The git HEAD SHA and a dirty flag are stored in every fit's metadata.
- **Reason:** a key over all of `src/` would invalidate every fit whenever metric or report code changed.
- **Timing:** before any result (implementation choice at M2).
- **Effect:** none on any statistic. Listed because it amends a frozen decision.

### DEV-03 (D-54). M2 go/no-go not met as written — Unlabelled

- **Frozen item:** PLAN §13 M2, "Go / no-go for the full grid. All must hold"; `m2_go_no_go.max_fits_lost_on_resume: 15` ("fewer than 16") and `m2_go_no_go.g0`.
- **Pre-registered:** (1) a kill/resume test loses fewer than 16 fits; (2) G0 passes on the shuffled control, or the DR* fallback passes; otherwise "stop and fix the floor before looking at any real-target result" (PLAN §2 G0).
- **What happened:** (1) 16 fits were lost, "criterion 1 fails by one" (D-54). (2) G0 failed and so did the DR* fallback: median DR_tot at Δ = 12 was 0.44 [0.28, 0.60] (shuffled), 0.64 [0.49, 1.03] (surrogate dir), 1.25 [1.15, 1.34] (surrogate vol); DR* shuffled 0.69 [0.44, 0.94] (D-54). Criteria 3 and 4 passed (8 features with median vol SNR > 4; wall-time ratio 1.21).
- **Done instead:** criterion 2 was handled as the plan requires, by fixing the floor (DEV-05 to DEV-09); the replacement gates passed at D-63. For criterion 1 no entry records a waiver or a decision; the full grid was launched (Tier 1, 2026-12-12).
- **Reason:** not recorded for criterion 1. D-54 notes that 16 lost fits equals the design bound (one per busy worker).
- **Timing:** after the M2 results.
- **Effect:** none on any confirmatory statistic. The "go" for the full grid rests on amended gates (D-62/D-63) and on an unwaived one-fit miss of criterion 1.

### DEV-04 (D-54). Edit to `docs/PLAN.md` §11.4 — Unlabelled (minor)

- **Frozen item:** `docs/PLAN.md` (whole file is hashed in `PREREG_HASHES.txt`).
- **Change:** one bullet added to §11.4 with the M2 re-timing (real fits 1.4–1.9× the synthetic times; 0.64 h against 0.53 h; "scale the EBM rows of §11.2 by about 1.2"). Commit `4eeafdf`.
- **Reason:** §11.4 as frozen says "M2 re-times one real window and updates this table before the full grid is launched."
- **Timing:** after the M2 slice.
- **Effect:** none. It is the only edit to a frozen file. Because of it, `docs/PLAN.md` at `HEAD` no longer matches the frozen hash `eac5d6fe…189a`; the frozen text is `git show prereg-v1:docs/PLAN.md`.

### DEV-05 (D-55; result D-56). Candidate replacement floors — Labelled

- **Frozen item:** PLAN §6.4 protocol (iii) (10 half-sample fits per window) as the floor σ²_tot in DR, DR_adj, SNR and the seed share.
- **Done instead:** two candidates, tested on the three control arms only (real shuf, surrogate dir, surrogate vol) with a fixed adoption rule (CI inside [0.8, 1.25] on all three arms): B, a full-n stationary bootstrap (the pre-registered protocol ii); R, rate-corrected disjoint subsampling.
- **Reason:** G0 and DR* failed (D-54): half-sample fits carry 4.6× (not 2×) the full fit's noise, so the floor was inflated.
- **Timing:** "written before any candidate was fitted" (D-55); after the M2 control-arm results. Committed in `da1c2e8` (2026-11-18) together with the result D-56.
- **Result (D-56):** neither passed (B: 1.11 [0.78, 1.44] shuf, 2.14 [1.25, 2.27] surrogate dir, 1.62 [1.58, 1.80] surrogate vol; R: 0.44 [0.24, 0.53], 0.49 [0.39, 0.86], 0.73 [0.67, 0.89]). Stopped per the rule.
- **Effect:** none; nothing was adopted.

### DEV-06 (D-57). Surrogate-referenced floor — Labelled

- **Frozen item:** PLAN §6.4 (DR_j, DR_tot, DR_adj, SNR, seed share with σ²_tot from half-samples), §9.3 (G0 and the DR* fallback), §9.4 (γ(Δ) = median DR_adj); `surrogates.per_symbol: 3` (M2: 1); `hypotheses.g0`.
- **Pre-registered:** DR = cross-window distance / within-window floor; G0 with 3 stationary surrogates per symbol.
- **Done instead:** DR_sur = G_real / mean over surrogates of G_s, per pair, with 20 BTC surrogates (indices 0–19) of the then-frozen generator; per-window SNR = A² / σ²_sur. G0 replaced by three gates: (a) leave-one-out calibration, (b) real shuf against shuf on the surrogates (the frozen band [0.8, 1.25]), (c) power on a synthetic planted break. Real dir and vol drift to be computed only if all three passed. The 252-h surrogate defines "no regime change".
- **Reason:** three within-window floors failed in different directions (D-54, D-56); an early-stopped boosted EBM is not a smooth σ²/n estimator, so only a surrogate run through the whole pipeline captures every source of fit-to-fit variation.
- **Timing:** "pre-specified before any new surrogate is fitted and before any real dir or vol drift result is examined" (D-57). Disclosure: a summary printout during the M2 run had shown the lead the real dir and vol γ medians under the frozen floor; D-54 states they were not interpreted or used. Committed in `da1c2e8` together with the result D-59.
- **Effect:** the surrogate reference is the basis of the floors used by H1-vol, H2, H3 and H5 (via DEV-08, DEV-09 and DEV-14 to DEV-17). D-68 notes that under σ²_sur the frozen SNR > 4 threshold is not comparable at face value. No confirmatory result was computed under the frozen floor, so the conclusions cannot be compared with frozen-floor ones.

### DEV-07 (D-58). Gates use the surrogate null, not the bootstrap CI — Labelled

- **Frozen item:** `hypotheses.g0` (`pass_ci_within: [0.8, 1.25]`, `ci_level: 0.95`) and `statistics.bootstrap` (stationary bootstrap, floor max(3, Δ)) as the inference for the gates.
- **Done instead:** inference by comparing the observed median with the 20 leave-one-out surrogate medians m_s. Gate (a)(ii) dropped; gates (b) and (c) rewritten as rank and quantile conditions.
- **Reason:** a simulation (`scripts/ci_coverage_sim.py`, no project data) showed the frozen CI covers the true median 76% of the time with the frozen block and 70% with the 2× block on lag-12 pair series.
- **Timing:** "written before any surrogate result was computed" (D-58).
- **Effect:** none directly on H1–H5. D-58 also states that the frozen CIs are anti-conservative in general and leaves fixing that for H1–H5 to the user. No fix was adopted: the intervals of H2, H3, H4 and H5 still use the frozen bootstrap, with the under-coverage disclosed (D-72 items 3 and 4, D-74 "Caveats").

### DEV-08 (D-60). Block-permutation ("perm") surrogate — Labelled

- **Frozen item:** PLAN §9.3 surrogate generator; `surrogates.method: stationary_block_bootstrap_of_rows`, circular, rows resampled with replacement, mean block 252 h.
- **Done instead:** rows cut into consecutive blocks of geometric length (mean 252 rows), put in a random order without replacement, laid on the original timestamps; targets of the last H rows of each block set to NaN (H = 8 and 24). New seed stream `stable_seed(prereg.surrogates.seed, symbol, "perm_surrogate", i)`. Mean block 252 h unchanged.
- **Reason:** the frozen generator leaks: a window's validation tail can contain copies of its own training rows. D-61 (corrected measure): duplicates in 71% of windows and label overlap in 72% (median 6.6% of the tail, up to 70%); the perm generator has none. Under the frozen generator real shuf lay below every null value (gate (b) failed, D-59).
- **Timing:** "pre-specified before any fit with it" (D-60); after D-59 (control arms only). Committed in `d4230a0` (2026-11-19) together with the results D-61 to D-63.
- **Effect:** every confirmatory floor (H1-vol, H2, H3, H5) and the H4 sensitivity use perm surrogates. D-59 (ii) also records that the frozen generator contaminated every earlier surrogate-arm result (D-54 G0 surrogate arms, D-56 candidates on surrogate arms).

### DEV-09 (D-62). Pooled rank statistic and median-referenced ratio — Labelled

- **Frozen item:** the drift statistic of PLAN §2 H1 and G0 (median DR_tot with a 95% stationary-bootstrap CI), §9.1 (CIs), §9.4 (γ(Δ)); `hypotheses.g0`, `hypotheses.h1`.
- **Done instead:** per pair, each pool member's mid-rank u among the other members and r = G / median of the others' G. Ū = mean of u (rank statistic, exact p_upper = #{E : Ū_E ≥ Ū_D} / k); M = median of r (effect size). New gates (a)–(c) on M and Ū. A new precision rule (d): a target is precise only if the 2.5–97.5% quantiles of its 20 surrogate M_s at Δ = 12 lie in [0.8, 1.25]; an imprecise target's drift results are exploratory. The frozen bootstrap CI is no longer reported for drift. "For later analyses, M replaces DR_sur as the effect size and the pooled rank replaces the bootstrap CI for inference."
- **Reason:** D-61 showed the D-58 gates failed because of the statistic: classifier distances are right-skewed across surrogates, so a ratio to the mean centres below 1 even on exchangeable data.
- **Timing:** "pre-specified after the control-arm results of D-61 and before any real dir or vol drift result" (D-62). Disclosed as known before writing: real shuf / median surrogate ≈ 0.83 at Δ = 12; real shuf ranks 12–18 of 21. The entry text was hashed before the gates were run: sha256 `715587149a374c721f39c551ec19a05f3989abe10d0d5d7b4c417762512851be`, 2026-11-19T06:08Z (D-63; reproduced over the text from "**D-62" through the *Code* line, with a final LF). Committed in `d4230a0` together with the result D-63.
- **Effect:** the H1-vol statistic (M, Ū, rank p) comes from here. D-62 left H1 without an interval, so the frozen "CI lower bound above 1.25" could not be assessed (D-64); D-72 (1) supplied a new rule (DEV-14). Rule (d) found dir not precise (D-63: 0.62–1.53), which led to DEV-12.

### DEV-10 (D-65). 120 vol surrogates for BTC — Labelled

- **Frozen item:** `surrogates.per_symbol: 3`; PLAN §9.3 and §11.2 arm B.
- **Done instead:** perm surrogates 20–119 for BTC vol (41,500 fits), pool of 121 members; smallest attainable p = 1/121 ≈ 0.0083.
- **Reason:** with 21 members the smallest p is 1/21 ≈ 0.048, which cannot reach the Holm bound 0.05/6 ≈ 0.0083.
- **Timing:** **after** D-64, where real vol ranked first of 21 at Δ ≥ 12. D-65 discloses that extending the null after a minimum-p result is a sequential choice, keeps the 21-member result on record, and commits to reporting the extended result whatever it shows.
- **Effect:** BTC vol at Δ = 12 went from rank 1 of 21 (p = 0.048, D-64) to rank 4 of 121 (p_upper = 0.033, D-66). In Tier 1 the 121-member pool gives the pooled p_upper(1) = 0.0083 (D-74). The extension could only have helped H1-vol reach rejection; H1-vol remained inconclusive (p_upper(1.25) = 0.537).

### DEV-11 (D-67). H1-dir signal condition by a rank test — Unlabelled

- **Frozen item:** PLAN §2 H1 ("H1-dir is only interpreted if … the median shape SNR for direction exceeds the shuffled control (CI excludes 0)"); `hypotheses.h1.dir_requires_snr_above_shuffled: true`.
- **Done instead:** S_D = median over (τ, j) of SNR under the surrogate floor; dir carries signal if S_real-dir is the largest of 22 noise-only members (real dir, real shuf, shuf on perm surrogates 0–19), one-sided p = 1/22 ≈ 0.045. D-67 states this is coarser than the one-sided 2.5% a two-sided CI implies.
- **Reason:** the frozen CI under-covers (D-58) and the SNR is now surrogate-referenced (D-57).
- **Timing:** pre-specified before it was computed; after real dir drift had been seen (D-64: no drift). Committed in `b43ecb4` (2026-11-22) together with its result (D-68: rank 1 of 22, S = 0.47).
- **Effect:** none on the confirmatory family, since H1-dir is exploratory (DEV-12). D-67 also pre-specified the block-length sensitivity (720 h and 2,160 h); that is an added exploratory analysis, not a change to a frozen item.

### DEV-12 (D-70). H1-dir removed from the confirmatory family — Labelled

- **Frozen item:** PLAN §2 "Multiplicity" and §9.6 (family H1-vol, H1-dir, H2, H3, H4, H5, Holm FWER 0.05); the `hypotheses` comment in `prereg.yaml`.
- **Done instead:** family H1-vol, H2, H3, H4, H5 under Holm at FWER 0.05; smallest level 0.05/5 = 0.01. H1-dir reported as exploratory under BH-FDR q = 0.10.
- **Reason:** dir failed the D-62 precision condition (d) at D-63, before any real dir result was computed, so under the frozen H1 rule it could only end "inconclusive".
- **Timing:** **after** real dir results were seen (D-64: no drift, M = 0.87 at Δ = 12, rank 17 of 21; D-68: signal condition met). Disclosed in D-70.
- **Effect:** the rejection set does not depend on this change. With six members the smallest Holm level would be 0.05/6 ≈ 0.0083; H2's p = 0.0001 is below it, and every other p (≥ 0.337) is above 0.05, so H2 would be the only rejection whatever H1-dir's p. What does depend on it are the levels α_H at which branch decisions are taken under D-72 (5) (equivalence for H5, "no useful early warning" for H4, "not concentrated" for H3): with six members those levels would be equal or smaller. The branch decisions were not recomputed at those levels. (H1-dir's own p is not defined under D-62 without an interval rule.)

### DEV-13 (D-71). Tier 1 surrogate budget and cost — Unlabelled

- **Frozen item:** `surrogates.per_symbol: 3`; PLAN §9.3 ("3 surrogates per symbol") and §11.2 arm B (14,940 fits, 1.35 wall-h); §9.7 fallback 5 (overrun beyond 2× the estimate → §11.3 reductions).
- **Done instead:** perm surrogates for BTC and ETH, per symbol 120 for vol (0–119) and 20 for dir (0–19); 58,100 new ETH fits. D-71 states it "amends arm B of §11.2 and '3 surrogates per symbol' of §9.3". The Tier 1 chain ran 2026-12-12 17:13 to 2026-12-13 06:25 (13 h 12 min; ETH perm vol alone 8 h 37 min) against the frozen Tier 1 estimate of ≈ 3.6 h (≈ 5 h with margin). No §11.3 reduction was applied: D-71 attributes the extra cost to the change of null (D-62/D-65), not to an overrun of the frozen design.
- **Reason:** the D-70 family needs a pool of 121 for vol to reach the smallest Holm level 0.01; dir is exploratory and needs only 20 for calibration.
- **Timing:** after the BTC results (D-64 to D-70); before any ETH result.
- **Effect:** enables the pooled BTC + ETH H1-vol test (DEV-14). The surrogate count increase partly extends labelled deviations (D-57: 20; D-65: 120 for BTC), but the extension to ETH and the decision not to treat the overrun under fallback 5 are not labelled.

### DEV-14 (D-72 item 1). H1-vol statistic, decision rule and symbol scope — Unlabelled

- **Frozen item:** PLAN §2 H1 (statistic "median over t of DR_tot(M_t, M_{t+12})"; decision by the 95% CI: lower bound above 1.25 → drift, CI inside [0.8, 1.25] → stable); PLAN §2 "Scope of the primary analysis" (all 4 symbols pooled); `hypotheses.h1`.
- **Done instead:** one pooled rank over BTC and ETH (member i = BTC surrogate i−1 with ETH surrogate i−1; 142 Δ = 12 pairs; 121 members). Decision by inverting the rank test at the margins: drift if p_upper(1.25) ≤ α_H1; stable if p_lower(1.25) ≤ α_H1 and p_upper(0.8) ≤ α_H1; "detectable but practically negligible" if also p_upper(1) or p_lower(1) ≤ α_H1; otherwise inconclusive. Holm p = p_upper(1.25). XRP and SOL are exploratory, referenced to the BTC + ETH surrogates without a p-value. Disclosed limitation: mildly anti-conservative because the real BTC and ETH series are correlated and the surrogates are not.
- **Reason:** D-62 left H1 without an interval; surrogates exist only for BTC and ETH (frozen arm B scope).
- **Timing:** before any Tier 1 fit and before any ETH, XRP or SOL drift result. After the BTC result (D-66: M = 1.30, rank 4 of 121), which D-72 discloses under "Not chosen" (both candidate rules give "inconclusive" on the BTC numbers). The entry was hashed when logged: sha256 `395760fc6b7b381cfa072a86fdf1dc89b51791bd48f84c385cf41ba9d6a42236`, 2026-12-12T15:51Z (reproduced over the text from "**D-72" through the *Code* line, with a final LF). The Tier 1 chain started 2026-12-12 17:13 +0100 (16:13Z) (`results/tier1/chain.log`).
- **Effect:** H1-vol is inconclusive under this rule (M = 1.29, p_upper(1.25) = 0.537, p_lower(1.25) = 0.471; D-74, D-76). The frozen rule was not computed. The confirmatory H1-vol claim covers BTC and ETH, not the four-symbol panel.

### DEV-15 (D-72 item 2). H3 drift measure — Unlabelled

- **Frozen item:** PLAN §2 H3 (log DR_t = a + b·C_t + c·log σ_τ + symbol FE + ε); `hypotheses.h3`.
- **Done instead:** the left-hand side is log r_t, r_t = G_real(t) / median over the symbol's 120 vol surrogates of G_s(t) at Δ = 1 (XRP and SOL: median of the 240 BTC and ETH surrogate G). The target is set to vol (PLAN §2 does not name H3's target); the dir version is exploratory. Test and decision bands unchanged.
- **Reason:** the frozen DR's floor was replaced (DEV-06, DEV-09).
- **Timing:** as DEV-14. Disclosure (D-74): a BTC-only smoke run (b = −0.56) was seen after D-72 was logged and before the Tier 1 run.
- **Effect:** H3 is inconclusive (b = −0.38, 95% CI [−0.66, −0.12], one-sided p = 0.998; D-74). The frozen statistic was not computed.

### DEV-16 (D-72 item 3). H2 seed share under the surrogate floor — Unlabelled

- **Frozen item:** PLAN §2 H2 and §6.4 (seed share σ²_seed / σ²_tot, σ²_tot from half-samples; all symbols under the primary scope); `hypotheses.h2`.
- **Done instead:** per Δ = 12 pair of BTC or ETH, share = S_real / mean over the 120 vol surrogates of G_s; statistic = median over 142 pairs; frozen bands; Holm p = (1 + #{m* ≥ 0.25}) / 10,000. XRP and SOL are not part of H2 (their half-sample share is descriptive).
- **Reason:** D-57's scope already replaced the half-sample floor in the seed share; the half-sample σ²_tot is inflated about 2.8× (D-54).
- **Timing:** as DEV-14.
- **Effect:** H2 is rejected (median share 0.0154, 95% CI [0.0127, 0.0184], p = 0.0001; D-74, D-76). Under the frozen half-sample floor the BTC slice gave a seed share of about 2% (D-54), which D-54 calls not interpretable because σ²_tot was inflated. Inflation of the denominator lowers the share, so the frozen statistic would not have moved H2 towards non-rejection; it was not formally recomputed for the BTC + ETH pairs.

### DEV-17 (D-72 item 4). H5 baselines under a surrogate floor — Unlabelled

- **Frozen item:** PLAN §2 H5 (paired-by-t difference in log DR_tot(Δ = 12), EBM vs XGB-SHAP and EBM vs LR, each with its own half-sample floor); `hypotheses.h5`; §11.2 arms C and D (real data only).
- **Done instead:** r_m(p) = G_m,real(p) / median over the model's own perm-surrogate fits (surrogates 0–19 of BTC and ETH, vol; 16,600 XGB and 3,320 LR surrogate fits); d_m = log r_EBM − log r_m; median over 142 pairs; frozen decision bands; H5 Holm p = min(1, 2·min(p_XGB, p_LR)). XRP and SOL exploratory.
- **Reason:** XGB is early-stopped on the same tail, the mechanism behind the half-sample failure; comparing a surrogate-referenced EBM ratio with a half-sample-referenced LR ratio would compare different floors (the PLAN §2 pitfall).
- **Timing:** as DEV-14.
- **Effect:** H5 is inconclusive (p = 0.337; XGB median d = −0.073, 95% CI [−0.149, 0.015], equivalence p = 0.0001; LR median d = −0.148, 95% CI [−0.320, 0.060], equivalence p = 0.228; D-74, D-76). The frozen statistic was not computed. The rule for combining H5's two comparisons into one Holm p was not specified in the frozen plan; D-72 fills that gap.

### DEV-18 (D-72 item 5). Holm mechanics — Unlabelled

- **Frozen item:** PLAN §9.6 and `statistics.multiplicity` (Holm, FWER 0.05); the fixed levels written into individual rules: H1 "95% CI", H3 "Holm-adjusted p < 0.05" and "CI on b", H4 "90% CI upper bound on |partial r|".
- **Done instead:** each hypothesis contributes one p (as listed in D-72 (5)); the step-down level α_H of a hypothesis's rank is also used for its other decision branches (equivalence, "not concentrated", "no useful early warning", "matters"). Until H4 existed, an interim Bonferroni bound of 0.01 was reported.
- **Reason:** to make every branch a Holm-controlled decision.
- **Timing:** as DEV-14.
- **Effect:** branch decisions are taken at stricter levels than frozen: for H4 at α_H4 = 0.025, a 95% CI instead of the frozen 90% (DEV-19); for H5 equivalence at 0.0125; for H1-vol at 0.0167. No decision changed because of this: H4's 95% CI is inside ±0.2, so the frozen 90% CI is too; H5, H1-vol and H3 are inconclusive under both.

### DEV-19 (D-75). H4 early-warning test — Unlabelled

- **Frozen item:** PLAN §9.5 and §2 H4; `hypotheses.h4` (`placebo_draws: 999`, `null_partial_r_ci90_upper: 0.2`).
- **Pre-registered:** D_t = log DR_adj,tot(M_{t−1}, M_t); placebo statistic "max over k ∈ {0, 1, 2} of r(k)"; early warning if b < 0 with block-bootstrap CI excluding 0 **and** placebo p < 0.05; "no useful early warning" if the 90% CI upper bound on |partial r| is below 0.2.
- **Done instead:** D_t = log G_real(τ_{t−1}, τ_t) with no floor (log r_t as sensitivity); D^pred_t also without a floor; placebo statistic T = max over k ∈ {0, 1, 2} of −r(k) (sign made explicit to match b < 0); one-sided p_b = (1 + #{b* ≥ 0}) / 10,000 and p_H4 = max(p_b, p_placebo); "no useful early warning" if the (1 − 2α_H4) bootstrap CI of the partial r lies inside (−0.2, 0.2). PSI binning and row rules were specified where the plan was silent.
- **Reason:** the frozen floor was replaced; a floor that does not change with t only shifts the level and is absorbed by symbol effects, while H3's surrogate median uses data after τ_t, which would break the strict causality §9.5 requires.
- **Timing:** before any skill, PSI, prediction-drift or H4 quantity was computed; after the Tier 1 results of H1-vol, H2, H3 and H5 (`results/tier1/analysis.json` written 2026-12-13 08:33 +0100). Hashed when logged: sha256 `5859633fb8a0393f6b2bc759ac3af24268efb7e835781e9a3f03c0469ed70f66`, 2026-12-13T08:19Z (09:19 +0100) (reproduced over the text from "**D-75" through the *Code* line, without a final LF). `results/tier1/h4_inputs.parquet` was written at 09:21:51 +0100.
- **Effect:** H4 gives "no useful early warning" (b = 0.002, 95% CI [−0.083, 0.062], p_b = 0.50; p_placebo = 0.78; p_H4 = 0.783; partial r = 0.004, 95% CI [−0.137, 0.118]; D-76). Because b > 0, no version of the placebo or of the p-combination could have produced "early warning". The CI-level change is stricter than frozen, so the "no useful early warning" branch holds at the frozen 90% as well. The D_t change was checked by the pre-specified sensitivity (D_t = log r_t: b = −0.015, CI [−0.101, 0.047]); the frozen log DR_adj,tot was not computed.

### DEV-20 (D-77). Tier 2 statistics and BH family — Unlabelled

- **Frozen item:** PLAN §9.6 (exploratory results, including "per-horizon … the interaction arm, 15m and window-length sensitivities", under BH-FDR q = 0.10), PLAN §10 and §11.2 arms E–J, with drift ratios on the half-sample floor.
- **Done instead:** E (h = 24), G (15m bars) and I (6- and 24-month windows) referenced to 9 perm surrogates (vol only), reported descriptively with no p in the BH family (a pool of 10 cannot reach the BH threshold). H (naive defaults) and J (`outer_bags` = 1) compared with the primary on the same pairs by log Q = log(G_arm / G_primary). F (interactions) as frozen in §6.3. BH family = six p's (H, J and F; dir and vol).
- **Reason:** perm surrogates exist only for h = 8, 1h bars and 12-month windows; E, G and I change exactly those settings.
- **Timing:** before any Tier 2 fit; after all Tier 1 confirmatory results. Hashed when logged: sha256 `f1e9c0ea6151121607d4710879abc2438bae5ba8a27756380648dff5eef00824`, 2026-12-13T08:29Z (reproduced without a final LF). The Tier 2 chain started 2026-12-13 10:11 +0100.
- **Effect:** none on the confirmatory conclusions (Tier 2 is exploratory). The removal of E, G and I from the BH family departs from §9.6 as written.

### DEV-21 (D-78). Shuffled target in Tier 2 only in arm E — Unlabelled

- **Frozen item:** PLAN §10 ("Shuffled target | negative control … | everywhere"); PLAN §11.3 reduction 1 ("Shuffled target in Tier 2 arms only on every 3rd window"), which presupposes a shuffled target in the Tier 2 arms; D-77 item 5 ("Unchanged: … shuffled target in every Tier 2 arm").
- **Done instead:** only arm E carries the shuffled target. D-78 "corrects" D-77 item 5 to this, on the grounds that §10 gives arm E "3 targets" and "the frozen lines of the other arms name dir and vol".
- **Check of that ground:** the frozen lines name "direction and vol" for F and H (§10 and §11.2). The §11.2 lines for G ("15m-bar sensitivity (BTC, h = 32 bars = 8 h)"), I ("Window length 6 and 24 months (BTC)") and J ("outer_bags = 1, expanding windows (BTC)") name no target, and §10 says "everywhere". So the correction is a departure from §10 for G, I and J at least.
- **Timing:** D-78 has no hash. It was committed together with the Tier 2 results (D-79) in `17252b4` (2026-12-14 06:27). Its content (timings from smoke fits, the planned order of the chain) indicates it was written before the launch, but git cannot show that.
- **Effect:** none on the confirmatory conclusions. Arms F, G, H, I and J have no shuffled-target negative control.

### DEV-22 (D-78, D-79). Tier 2 wall time and fallback 5 — Unlabelled

- **Frozen item:** PLAN §9.7 fallback 5 (wall-time overrun beyond 2× the estimate → §11.3 reductions in order) and §11.3.
- **What happened:** D-78 set the bound at 2 × 5.6 h = 11.3 h (the frozen Tier 2 estimate of 4.7 h rescaled ×1.2 for real data) and estimated the real arms at ≈ 9.3 h. Arm H took 9.0 h against 6.6 h estimated (D-79). From `results/tier2/chain.log`, the real-arm fit stages took about 12.1 h in total (E 1 h 07, F 0 h 56, G 0 h 20, I 0 h 27, J 0 h 12, H 9 h 02). The §11.3 reductions were not applied; by the time the overrun was known the run had finished.
- **Timing:** after the run.
- **Effect:** none on the confirmatory conclusions; fallback 5 never touches the primary arm. Listed so that the paper does not state that every Tier 2 arm stayed within the frozen 2× bound.

### DEV-23. The D-27 demotion rule was not applied — labelled by D-80 (cross-cutting)

- **Frozen item:** D-27 and PLAN §2 "Pre-registration rule": any change other than a §9.7 fallback is a deviation "and the affected hypothesis is demoted to exploratory" / "becomes exploratory".
- **What happened:** the labelled deviations DEV-06, DEV-08 and DEV-09 (and DEV-10) changed the floor, the null and the statistic of H1-vol, H2, H3 and H5; DEV-19 changed H4's drift measure and decision mechanics. D-55, D-57, D-62, D-63 and D-64 each state that whether H1–H5 stay confirmatory is "the user's decision". No entry records that decision explicitly or addresses D-27. D-70 defines the primary family as H1-vol, H2, H3, H4 and H5, and D-72, D-75 and D-76 treat them as confirmatory. D-57 describes the intended status as "an amended pre-registration with disclosed deviations".
- **Timing:** the floor changes were made before any real dir or vol drift result (except DEV-10, DEV-12); the family was fixed (D-70) after the BTC results.
- **Effect:** if D-27 were applied as written, none of H1-vol, H2, H3, H4, H5 would remain confirmatory, and the H2 rejection (p = 0.0001) would be an exploratory result under BH-FDR. The numbers would not change; their status would.
- **Resolution (D-80, 2026-12-15):** the user decided that H1-vol, H2, H3, H4 and H5 stay confirmatory under the amended pre-registration, with every deviation disclosed here. The decision was made after the D-74/D-76 results; the amended rules themselves were each fixed, with hash and time, before their own computation.

### DEV-24. No independent evidence that the freeze preceded M2 — Unlabelled (release audit)

- **Frozen item:** PLAN §2 "Pre-registration rule" and §13 (the pre-registration is frozen "before the first slice touches real data"); D-27; D-52.
- **Facts:**
  - The tag commit `075e219` is self-dated 2026-11-17 20:54:55 +0100 (19:54:55Z). This date is written by the local git client and can be set freely.
  - GitHub first received it at **2026-11-17T21:27:57Z**, in a single push to `plan-and-m0-data` that moved the branch from `a667ef5` to `4eeafdf`. That push carried both the tag commit `075e219` and the M2 slice commit `4eeafdf` (self-dated 22:27:55 +0100, i.e. 21:27:55Z), which contains the M2 code and results (D-53, D-54). Source: the repository's GitHub activity log (`gh api repos/<owner>/<repo>/activity`), checked 2026-12-15.
  - With no Zenodo record (DEV-01), there is no third-party timestamp before M2 started. The earliest external evidence of the frozen content is the same push that delivered the first real-data results.
- **Effect:** none on any statistic. The claim "frozen before any model was fitted on real data" rests only on the self-dated tag commit, the hash list and the DECISIONS text. The paper should state this plainly. (The SHA-256 hashes still prove that the frozen files have not changed since that push; they cannot prove when they were written.)

### DEV-25. Planned repository items not created or moved — Unlabelled (release audit)

- **Frozen item:** PLAN §12 (repository layout), PLAN §13 milestone deliverables, PLAN §8 ("Descriptive only"), PLAN §9.2 ("Effective sample size (reported for every estimate)"), PLAN §14 risk table (look-ahead row).
- **State at `17252b4`:**
  - Notebooks `02_regimes.ipynb`, `03_early_warning.ipynb`, `04_baselines_and_controls.ipynb` (deliverables of M3, M5, M4) do not exist. Only `00_data_audit` and `01_slice_noise_floor_and_drift` do. (Other work on notebooks and figures is in progress in the same checkout.)
  - `configs/grid_tier2.yaml` does not exist; the Tier 2 jobs are defined in code (`src/ebmregime/tier2/fit.py`, `tier2/run.py`, `scripts/tier2_chain.sh`).
  - `src/ebmregime/regimes/descriptive.py` (the full-sample HMM) does not exist.
  - `src/ebmregime/stats/neff.py`, `stats/leadlag.py`, `stats/multitest.py` do not exist. Their functions live elsewhere: the H4 CCF, placebos and regression in `tier1/h4.py`; Holm in `tier1/analysis.py`; BH in `tier2/analysis.py`. An uncommitted `src/ebmregime/report/neff.py` is present in the working tree (not part of `17252b4`).
  - `src/ebmregime/report/figures.py` and `report/tables.py` do not exist.
  - `models/xgb.py` and `models/linear.py` are `baselines/xgb.py` and `baselines/linear.py` (D-73).
- **Does any of this affect a planned analysis?**
  - Most items are layout only.
  - **The HMM.** PLAN §8 plans "a 2–3 state Gaussian HMM on daily log RV, fitted on the full sample, used as a plot overlay" (descriptive), and "a causal variant (exploratory)" using filtered probabilities from an HMM re-estimated on expanding data at each τ. Neither exists. No confirmatory statistic uses the HMM: H3 and H4 use R1 (`r1_vol_2y`) only. So its absence removes a descriptive overlay and an exploratory regime definition, not a confirmatory result. The §14 mitigation ("full-sample HMM confined to `regimes/descriptive.py`") is moot while no HMM exists.
  - **n_eff.** PLAN §9.2 says n_eff is "reported for every estimate". The confirmatory results D-74 and D-76 report no n_eff. Unless it is added at write-up (M7), this is an omission of a pre-registered reporting item.
- **Effect:** none on the confirmatory decisions. The paper should either add the missing descriptive outputs or state that they were not produced.

### DEV-26. Lock-file generator — Unlabelled (release audit; pre-dates the tag)

- **Frozen item:** PLAN §12: `requirements.lock`, "fully pinned environment … generated with pip-tools/uv".
- **Fact:** the header of `requirements.lock` says "Generated with: pip freeze --exclude-editable". The file was added in `b95cd71` (2026-11-08) and is identical in this respect at the tag, so the mismatch existed when the plan was frozen; it is not a post-tag change. The release audit reports that the pinned versions match the installed environment exactly (interpret 0.7.8).
- **Effect:** none. The environment is fully pinned either way; only the stated tool differs.

---

## 4. Pre-specified fallbacks used (PLAN §9.7; not deviations)

| Fallback | Triggered? | Outcome |
|---|---|---|
| 1. G0 fails → surrogate-calibrated DR* | Yes, at M2 (D-54) | DR* also failed (shuffled 0.69 [0.44, 0.94]; surrogate dir CI [0.77, 1.61]; surrogate vol [0.92, 1.07]). The plan then requires fixing the floor before any real-target result, which led to DEV-05 to DEV-09. |
| 2. Degenerate block-length estimate → §9.1 floors | No entry records it | — |
| 3. Fewer than 10 cells → G = 20 | No entry records it | — |
| 4. A symbol loses > 10% of windows → drop from pooling | No entry records it | — |
| 5. Wall time > 2× estimate → §11.3 reductions | Tier 1: not applied, overrun attributed to the null change (DEV-13). Tier 2: bound exceeded after the fact, not applied (DEV-22) | No reduction was applied anywhere |

## 5. Related decisions and disclosures (not deviations)

### 5.1 Post-tag decisions that keep the frozen choice

- **D-69:** the H1 null stays the pre-registered 252-h mean block, after the block-length sensitivity (D-68) showed that the vol drift at Δ = 12 is not beyond a 2,160-h block surrogate (M = 0.98, rank 9 of 10). The 720-h and 2,160-h results are reported next to H1 as a limit on the claim. This keeps a frozen value (`surrogates.mean_block_hours: 252`); it was decided after the alternatives' results were seen, and the entry says so.
- **D-73, D-78 (engineering):** baseline implementation (HAR regressors `rv_ratio_4h`, `rv_ratio_24h`, `rv_level_pct`; XGB early stopping on the EBM tail; TreeSHAP background 100 and evaluation 2,000 rows plus one row per missed cell; linear models with fixed C = 1 and α = 1 and no validation tail) and the Tier 2 build. These implement frozen items where the plan left details open; no frozen value is changed, apart from the items listed as DEV-21 and DEV-22.
- **D-50** (clarifications) predates the tag and is part of the pre-registration.

### 5.2 Disclosures about what was seen when

- **D-54:** during the M2 run, a summary printout showed the lead the real dir and vol γ medians under the frozen floor; they "have not been interpreted or used". All floor changes DEV-05 to DEV-09 were made after this printout.
- **D-62:** chosen after control-arm results only; real shuf / median surrogate ≈ 0.83 was known.
- **D-65, D-70:** decided after the relevant real results (vol rank 1 of 21; dir no drift / signal met); both disclose it.
- **D-72:** decided after the BTC H1-vol result (D-66); disclosed under "Not chosen".
- **D-74:** a BTC-only H3 smoke run (b = −0.56) was seen after D-72 was logged and before the Tier 1 run.

### 5.3 Evidence for the timing claims

- **Entry hashes.** D-62, D-72, D-75 and D-77 record a SHA-256 of their own text and a UTC time. All four were reproduced from the committed text. Convention differs: D-62 and D-72 include the final line feed after the *Code* line; D-75 and D-77 do not. The recorded times are self-reported, not third-party timestamps.
- **Pre-specifications committed together with their results.** D-55 to D-59 (commit `da1c2e8`), D-60 to D-63 (`d4230a0`), D-64 to D-66 (`7ee22c7`), D-67/D-68 (`b43ecb4`), D-75/D-76 (`45ac41d`), D-77 to D-79 (`17252b4`). For these, git shows only that the text and the results were committed at the same time; the "before" claims rest on the entries' own statements, hashes and result-file times.
- **The freeze itself.** The tag commit and the M2 slice commit were first received by GitHub in the same push, at 2026-11-17T21:27:57Z (DEV-24).
- **Commit dates of `cfa2036` to `cebfd4d` (2026-12-10 to 2026-12-12) are not creation times.** All seven have round author and committer times (for example 10:00:00, 16:55:00, 19:00:00). `results/tier1/chain.log` records the Tier 1 chain starting at 2026-12-12 17:13 on commit `cebfd4d`, whose recorded date is 19:00. With no Zenodo record (DEV-01), the paper should not cite these commit dates as evidence of ordering. The D-72 hash time (15:51Z) and the chain log are the better evidence.

## 6. Open items for the lead

1. **DEV-23 — resolved by D-80 (2026-12-15): kept confirmatory under the amended pre-registration.** Originally: decide and log whether H1-vol, H2, H3, H4 and H5 remain confirmatory despite D-27's demotion rule, and on what grounds (for example, "amended pre-registration with disclosed deviations, all floor changes made before any real dir or vol drift result"). As it stands, the paper's "confirmatory" label conflicts with D-27 and PLAN §2.
2. **DEV-14 to DEV-19.** D-72 and D-75 are labelled "Pre-specified", not "DEVIATION", but they change the H1, H2, H3, H4 and H5 statistics, decision rules, symbol scope and Holm mechanics as frozen in PLAN §2, §9.5 and §9.6. Decide whether to label them as deviations. Their pre-specification (hashes before the relevant fits) is strong; the issue is classification, not timing.
3. **DEV-13 and DEV-11.** D-71 explicitly amends frozen PLAN text (§9.3, §11.2) and D-67 replaces a frozen condition (`dir_requires_snr_above_shuffled` "CI excludes 0"), yet neither is labelled.
4. **DEV-03.** M2 go/no-go criterion 1 failed by one fit and no waiver was logged. Decide whether to log a waiver or a deviation.
5. **DEV-21.** The D-78 correction rests on a reading of the frozen text that holds for arms F and H but not for G, I and J. Decide whether to label it a deviation from PLAN §10 "everywhere".
6. **DEV-22 and DEV-13.** Fallback 5 was not applied in either tier. Decide whether to record that explicitly.
7. **DEV-12.** If the paper wants the branch decisions (H3 "not concentrated", H4 "no useful early warning", H5 equivalence) under the frozen six-member family, they would need recomputing at the six-member Holm levels; the rejection set (H2 only) does not change.
8. **DEV-24.** State in the paper that the tag and the M2 slice reached GitHub in the same push (2026-11-17T21:27:57Z), so no external record shows the freeze before M2. Decide whether to log this in DECISIONS next to D-52.
9. **DEV-25.** Decide whether to produce the HMM overlay (descriptive) and its causal variant (exploratory) or log them as dropped, and whether n_eff will be added to the confirmatory tables (PLAN §9.2). The layout items need at most a note.
10. **DEV-26.** Either correct the PLAN §12 wording in the paper's reproducibility section or note the generator; no analysis is affected.
11. **DEV-01.** D-51 refers to `docs/ZENODO_DEPOSIT.md`, which does not exist in the repository; D-52 makes it moot, but the dangling reference may confuse readers of the frozen DECISIONS.md.
