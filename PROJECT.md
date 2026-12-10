# Tachyon: Project Reference

Team Tachyon (Danny Toy, Pranav Konijeti, Larry Shan) · CSCI 4622 Machine Learning final project

This is the full reference for what we built, the decisions behind it, the results, and what is still open. For setup and run commands, see [README.md](README.md). The public write-up is the [GitHub Pages site](docs/index.html).

---

## 1. Summary

**The question:** using only what is observable at one market snapshot (option quotes, Greeks, volatility, rates, dividends), can ML predict which call/put pairs on 10 US ETFs will violate American put-call parity at the next snapshot by more than trading costs?

**Headline results** (held-out 2025–2026 test set, mispriced macro F0.5):

| | Macro F0.5 |
|---|---|
| Persistence baseline ("mispriced today → mispriced tomorrow") | **0.1625** |
| Random Forest (best ML model) | 0.1260 |
| Decision Tree | 0.1241 |
| Logistic Regression | 0.0815 |
| HistGradientBoosting | 0.0788 |

- **No ML model beats the persistence baseline overall.** This is the main finding.
- **Random Forest is more precise than the baseline on Call Overvalued** (30.0% vs. 24.5%) but catches far fewer of those cases (6.9% vs. 23.7% recall).
- **Nonlinear models beat the linear one:** Random Forest scores +54.6% over Logistic Regression.
- **Stretch goal 1** (broad vs. sector ETFs) is done. Broad ETFs (SPY, DIA) show *more* violations than sector ETFs, the opposite of what we expected, which we attribute mostly to close-time and spread effects.

---

## 2. Problem Setup

### 2.1 Universe and period
- **ETFs (10):** broad market `SPY`, `DIA`; sector `XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLU`, `XLV`, `XLY`
- **Period:** 2019-01-01 to 2026-12-31
- **Unit of observation:** one call/put **pair** (same ETF, strike, expiration) at one snapshot date `t`

### 2.2 Prediction target
One-step-ahead classification: given features at snapshot `t`, predict the pair's parity label at the **next** snapshot `t+1`.

- Each prediction uses only actual data at or before `t`. Predictions are never fed back in as inputs (not recursive).
- `t → t+1` gaps longer than **7 calendar days** are dropped.

### 2.3 Parity bounds (American options)
```
Lower bound = Spot − PV(dividends with t < ex_date ≤ expiration) − Strike
Upper bound = Spot − Strike × exp(−r × DTE / 365)
```
- `Spot` = ETF daily close; `r` = Treasury yield at the maturity closest to the option's days to expiration (DTE)
- Dividend PV is discounted continuously at that rate. Dividends paid after the 2025-12-05 2-for-1 splits are scaled back to pre-split share units for contracts observed before the split.

### 2.4 Labels
Uses the mid-price gap `Call_mid − Put_mid`, which must clear the bound by more than the trading cost:
```
cost = (call half-spread + put half-spread) + max($0.02, 0.05% × Spot)
```
| Label | Class | Condition |
|---|---|---|
| 0 | Fair | Within bounds, or outside by less than `cost` |
| 1 | Call Overvalued | `Call_mid − Put_mid > Upper + cost` (equivalently `call_bid − put_ask > Upper + buffer`) |
| 2 | Call Undervalued | `Call_mid − Put_mid < Lower − cost` (equivalently `call_ask − put_bid < Lower − buffer`) |

The $0.02 / 5 bps buffer covers ETF spread and close-time drift. If both conditions fire (only possible if the bounds invert), the larger excess wins.

### 2.5 Metric
**Mispriced macro F0.5:** F0.5 computed separately for Call Overvalued and Call Undervalued, then averaged. Fair is excluded.

- F0.5 weights **precision twice as heavily as recall**, because a false alarm means paying the spread on a trade that isn't there.
- Plain accuracy is useless: 94.5–99.4% of pairs are Fair, so predicting Fair everywhere scores about 95% while catching nothing.
- Mispriced micro F0.5, which pools the two classes, is also computed but isn't the headline metric.

### 2.6 Baseline
**Persistence baseline:** `prediction(t+1) = label(t)`. No training. It uses only the pair's current label and ignores every other input. Each test row gets its own current label, so the prediction changes from row to row.

---

## 3. Data

### 3.1 Sources
Three public DoltHub databases from `post-no-preference`, filtered to the 10 ETFs and 2019+ (exact export queries are in [data/raw/README.md](data/raw/README.md)):

| Database | Tables used |
|---|---|
| `options` | `option_chain` (bid/ask, Greeks, IV per contract), `volatility_history` |
| `stocks` | `ohlcv`, `dividend`, `split` |
| `rates` | `us_treasury` (yield curve by tenor) |

The raw data is not in the repo (`data/` is gitignored). To rerun anything, download it or get the processed dataset from a teammate.

### 3.2 Pipeline counts
| Stage | Rows |
|---|---|
| Raw US option chain | 124.1M |
| Filtered option quotes (10 ETFs) | 1,772,429 |
| Matched call/put pairs | 634,460 |
| Consecutive `t → t+1` transitions | 327,595 |

### 3.3 Filters
- 5–365 days to expiration at `t`
- Call and put bids ≥ $0.01; asks > 0
- Crossed quotes (bid > ask) dropped
- `t → t+1` gap ≤ 7 calendar days
- Transitions that straddle a train/validation/test boundary are dropped (see 4.1)

### 3.4 Data bugs found and fixed
- **Saturday-dated snapshots:** early-2019 option snapshots were dated on Saturdays, when there is no stock close. Exact date joins silently dropped about 105 days per ETF. Fixed with a backward join to the latest trading day.
- **2-for-1 splits:** `XLB`, `XLE`, `XLK`, `XLU`, `XLY` split 2-for-1 on 2025-12-05. Dividend PVs for pre-split contracts are split-adjusted.

### 3.5 Normalization (iteration 1 → 2)
SPY rose from about $270 (2019) to about $740 (2026). In iteration 1, raw dollar features put 2025–2026 inputs outside the 2019–2023 training range. Iteration 2 converts all numeric inputs to spot-relative ratios or basis points, which raised Random Forest from 0.0938 to 0.1260 macro F0.5. Raw prices and strikes are excluded from the model inputs.

---

## 4. Modeling

### 4.1 Splits (chronological)
| Split | Dates | Transitions | Mispriced rate |
|---|---|---|---|
| Train | 2019–2023 | 109,248 | 0.99% |
| Validation | 2024 | 41,266 | 0.62% |
| Test | 2025–2026 | 176,205 | 5.47% |

- A transition belongs to a split only if **both** `t` and `t+1` fall inside it. This stops, for example, a late-December 2023 row with a January 2024 outcome from leaking into training. The remaining 876 transitions straddle a boundary and are dropped.
- Test composition: 166,560 Fair, 5,763 Call Overvalued, 3,882 Call Undervalued.
- **The mispricing rate jumps roughly 9× from validation to test.** That shift underlies most of the results discussion.

### 4.2 Inputs
40 numeric features plus the ETF ticker (one-hot encoded). All use only data at or before `t`:

| Group | Features |
|---|---|
| Contract and rates | `dte`, `moneyness`, `log_moneyness`, `risk_free_rate`, `dividend_yield_proxy` |
| Quotes and liquidity | `call_mid_pct`, `put_mid_pct`, `call_rel_spread`, `put_rel_spread`, `pair_half_spread_bps` |
| Greeks and IV | `call_vol`, `put_vol`, `iv_skew`, `call_delta`, `put_delta`, `call_gamma_scaled`, `put_gamma_scaled`, `call_theta_pct`, `put_theta_pct`, `call_vega_pct`, `put_vega_pct` |
| Volatility and ETF dynamics | `hv_current`, `iv_current`, `iv_hv_ratio`, `iv_rank_1y`, `log_etf_volume`, `etf_intraday_range`, `etf_ret_1d`, `etf_ret_5d`, `etf_realized_vol_5d` |
| Current parity state | `curr_over_bps`, `curr_under_bps`, `curr_over_to_spread`, `curr_under_to_spread`, `curr_is_over`, `curr_is_under` |
| Change since previous snapshot | `delta_over_bps_1snap`, `delta_under_bps_1snap`, `delta_pair_spread_bps_1snap`, `prev_is_mispriced` |

- Missing values are filled with the training median.
- Features are standardized for Logistic Regression only.
- The models see `curr_is_over` and `curr_is_under`, so they have everything the persistence baseline has, plus more.

### 4.3 Models
scikit-learn, random seed 42. Logistic Regression replaced KNN at Milestone 3.

| Model | Settings |
|---|---|
| Logistic Regression | `max_iter=1000` |
| Decision Tree | `max_depth=10`, `min_samples_leaf=50` |
| HistGradientBoosting | 300 iterations, learning rate 0.05, 31 max leaf nodes, `min_samples_leaf=50`, L2 1.0 |
| Random Forest | 250 trees, `max_depth=16`, `min_samples_leaf=20` |

**Class weighting** is a config switch (`models.class_weighting`). It is currently `false`.
- **Weighted run:** `balanced` for Logistic Regression and Decision Tree; weights 1 / 8 / 12 (Fair / Overvalued / Undervalued) for HistGradientBoosting.
- **Random Forest is never weighted** in either run.

### 4.4 Cutoff tuning
Models output three class probabilities. Two cutoffs, `τ_over` and `τ_under`, turn those into predictions:
- **Call Overvalued** if `P(over) ≥ τ_over` and `P(over) ≥ P(under)`
- **Call Undervalued** if `P(under) ≥ τ_under` and `P(under) > P(over)`
- **Fair** otherwise

The cutoffs are tuned on 2024 by trying every combination from 0.02 to 0.90 in steps of 0.02 (2,025 pairs) and keeping the one with the best mispriced macro F0.5.
- Each combination must produce at least 15 validation predictions per mispriced class. If none does, that minimum is dropped.
- The tuned cutoffs are then applied unchanged to the test set.

---

## 5. Results

### 5.1 Main table (test set, 2025–2026)
| Model | Weighted macro F0.5 | Unweighted macro F0.5 | Overvalued P / R (F0.5) | Undervalued P / R (F0.5) | Cutoffs (τ_over, τ_under) |
|---|---|---|---|---|---|
| Persistence baseline | 0.1625 | 0.1625 | 24.5% / 23.7% (0.243) | 8.4% / 7.3% (0.082) | — |
| Random Forest | 0.1260 | 0.1260 | 30.0% / 6.9% (0.179) | 7.1% / 7.8% (0.073) | (0.16, 0.02) |
| Decision Tree | 0.0972 | 0.1241 | 17.3% / 11.2% (0.156) | 9.4% / 8.6% (0.092) | (0.04, 0.02) |
| Logistic Regression | 0.0916 | 0.0815 | 23.6% / 5.8% (0.146) | 2.3% / 0.8% (0.017) | (0.12, 0.02) |
| HistGradientBoosting | 0.0716 | 0.0788 | 22.3% / 6.5% (0.150) | 11.3% / 0.2% (0.007) | (0.04, 0.02) |

P / R and cutoffs are from the unweighted run, which is the current configuration. The persistence baseline and Random Forest are identical in both columns because neither uses class weights.

### 5.2 Flags per model (test set, unweighted)
| Model | Pairs flagged as mispriced | Correct | Hit rate |
|---|---|---|---|
| Persistence baseline | 8,944 | 1,651 | 18.5% |
| HistGradientBoosting | 1,733 | 381 | 22.0% |
| Decision Tree | 7,277 | 980 | 13.5% |
| Logistic Regression | 2,797 | 366 | 13.1% |
| Random Forest | 5,579 | 700 | 12.5% |

Confusion matrices (rows = actual at `t+1`, columns = predicted; order Fair, Over, Under):
```
Persistence    [[159756, 3882, 2922], [4244, 1368, 151], [3261, 338, 283]]
Random Forest  [[161899,  867, 3794], [5205,  396, 162], [3522,  56, 304]]
Decision Tree  [[160596, 2945, 3019], [4942,  648, 173], [3390, 160, 332]]
Logistic Reg.  [[164232, 1000, 1328], [5410,  334,  19], [3766,  84,  32]]
HistGB         [[165283, 1231,   46], [5387,  375,   1], [3802,  74,   6]]
```
Because the baseline predicts the label at `t`, its rows also show where next-step mispricings come from. **74% of test Overvalued cases and 84% of Undervalued cases were Fair one snapshot earlier**, so most mispricings are new, not continuing.

### 5.3 Experiment: turning off class weighting
Up-weighting the rare classes pushed models to over-predict mispricings: more recall, less precision, which works against F0.5. Turning weighting off leaves the imbalance to the cutoffs.

| Model | Weighted → Unweighted | Change |
|---|---|---|
| Decision Tree | 0.0972 → 0.1241 | +27.7% |
| HistGradientBoosting | 0.0716 → 0.0788 | +10.1% |
| Logistic Regression | 0.0916 → 0.0815 | −11.0% |
| Random Forest | 0.1260 → 0.1260 | unchanged (never weighted) |

- **Decision Tree** cut false alarms on Fair pairs from 14,905 to 5,964. Its Call Undervalued F0.5 (0.0923) is the highest of any method, narrowly ahead of the baseline (0.0818).
- **Logistic Regression's** Undervalued recall collapsed to 0.8%.
- We kept the unweighted configuration.

### 5.4 Validation vs. test
| Model | 2024 validation | 2025–2026 test |
|---|---|---|
| Logistic Regression | 0.1961 | 0.0815 |
| HistGradientBoosting | 0.1928 | 0.0788 |
| Random Forest | 0.1464 | 0.1260 |
| Decision Tree | 0.1020 | 0.1241 |

The rankings flip. Picking by validation, the standard practice, would have chosen Logistic Regression. Random Forest is called the best model because of its test score.

### 5.5 Without tuned cutoffs
Predicting each pair's most probable class instead, the models almost never flag a mispricing:

| Model | Macro F0.5 without cutoffs |
|---|---|
| Random Forest | 0.0013 |
| Logistic Regression | 0.0144 |
| HistGradientBoosting | 0.0267 |
| Decision Tree | 0.0667 |

### 5.6 Feature importance (Random Forest)
The top drivers are:
- the current distance to the parity bounds, in bps and in multiples of the bid-ask spread
- ETF volume
- 5-day realized volatility
- bid-ask spread width

---

## 6. Stretch Goal 1: Broad vs. Sector ETFs

**Hypothesis:** lower-volume sector ETFs would show more violations, because fewer arbitrageurs police them.

| Window | Tier | Pairs | Violation rate | Overvalued | Undervalued |
|---|---|---|---|---|---|
| All (2019–2026) | Broad (SPY, DIA) | 59,637 | 6.60% | 4.63% | 1.98% |
| | Sector (XLB–XLY) | 267,958 | 2.64% | 1.47% | 1.17% |
| Train (2019–2023) | Broad | 19,795 | 4.21% | 2.88% | 1.33% |
| | Sector | 89,453 | 0.28% | 0.14% | 0.15% |
| Validation (2024) | Broad | 7,475 | 3.10% | 2.86% | 0.24% |
| | Sector | 33,791 | 0.07% | 0.01% | 0.06% |
| Test (2025–2026) | Broad | 32,188 | 8.87% | 6.09% | 2.79% |
| | Sector | 144,017 | 4.71% | 2.64% | 2.07% |

Per ETF over the whole period: SPY 9.04%, DIA 4.95%, sector ETFs 0.95–4.11%.

**The result is the opposite of the hypothesis: broad ETFs have about 2.5× the violation rate.** Our explanation:
1. **Close-time mismatch:** SPY and DIA options close at 4:15 PM ET, but the stock close we use is recorded at 4:00 PM. Small post-close moves create apparent violations.
2. **Narrow spreads:** heavy market-maker competition keeps SPY and DIA spreads narrow, so those small drifts clear the cost hurdle. The same drift wouldn't clear the wider sector spreads.

Sector violations were nearly absent in 2019–2024 (0.07–0.28%), then jumped to 4.71% in 2025–2026. That adds to the distribution shift the models faced.

Run with `python scripts/run_pipeline.py analyze`. The output goes to `reports/liquidity_tier_summary.csv`.

---

## 7. Interpretation

- **Nonlinear models beat the linear one.** Random Forest beats Logistic Regression by 54.6% and raises Overvalued precision from 23.6% to 30.0%. This is consistent with Bali et al. (2023).
- **ML is more precise but has not beaten persistence.** Random Forest's Overvalued flags are right more often than the baseline's (30.0% vs. 24.5%), but it catches only 6.9% of Overvalued cases against 23.7%.
- **The likely reason is distribution shift.** Models were trained when 0.99% of pairs were mispriced, tuned when 0.62% were, and tested when 5.47% were. The calm 2024 validation year is a likely contributing factor.
- **This is not a trading strategy.** At 30% precision, 70% of flags are false alarms, and paying the spread on them would lose money. Many SPY and DIA flags also come from the 4:00 vs. 4:15 PM close-time mismatch rather than real arbitrage.

---

## 8. Limitations

1. **Validation and test rankings disagree** (section 5.4). Random Forest is called the best model on test results.
2. **The cutoff search range may have been too narrow.** Every model's `τ_under` landed on the 0.02 minimum, so the range may have limited Undervalued recall.
3. **The ML results depend on cutoff tuning** (section 5.5).
4. **There is one test period and no confidence intervals.** Small margins, such as Decision Tree's Undervalued lead over the baseline (332 vs. 283 correct flags), may not hold in another period.

---

## 9. Open Items

### Next steps (also listed on the webpage)
- **Synchronized quotes:** match options to 4:00 PM underlying prices, or use intraday snapshots, to remove the SPY/DIA close-time artifact.
- **Rolling-window retraining:** replace the fixed 2019–2023 / 2024 split with rolling 12–24-month recalibration, so cutoffs keep up with regime changes.
- **Stretch goal 2 (volatility stress):** do violations cluster in high-IV periods? The function `summarize_by_volatility_regime` in `src/tachyon/evaluation/analysis.py` is written but not hooked into the pipeline.
- **Stretch goal 3 (backtest):** would trading on the flags make money? `backtest_flagged_signals` is written but not hooked in. It is also simplified: a TODO notes it leaves out carry, margin and execution costs.

### Loose ends
- **The raw row count differs between documents.** The webpage says 124.1M raw option rows; `README.md`, `data/raw/README.md` and `ingest.py` say about 118.9M. One of them should be corrected.
- **`reports/liquidity_tier_summary.csv` isn't committed,** because `reports/` is gitignored except the main results file. The webpage footer cites it.
- **Model artifacts (`models/`) and data aren't in the repo.** Only whoever ran the pipeline has them.

---

## 10. Running and Configuration

Stages (`python scripts/run_pipeline.py <stage>`):

| Stage | Does | Writes |
|---|---|---|
| `ingest` | DuckDB filter of raw DoltHub exports | `data/interim/*.parquet` |
| `pair` | Call/put matching, ETF prices, dividend PV, Treasury rate | `data/interim/paired_contracts.parquet` |
| `features` | Features at `t`, labels at `t+1` | `data/processed/ml_dataset.parquet` |
| `train` | Fit models on train, tune cutoffs on 2024 | `models/*.joblib`, `models/*_val_summary.json` |
| `evaluate` | Score baseline and models on test | `reports/test_evaluation_summary.json` |
| `analyze` | Stretch goal 1 | `reports/liquidity_tier_summary.csv` |
| `all` | Everything above, in order | |

Charts are regenerated with `scripts/generate_figures.py`, which writes to both `reports/figures/` and `docs/assets/`.

**Overwrites:** no stage overwrites an existing file. If an output already exists, it's moved to an `archive/` folder next to it, named with the old file's timestamp. Archives aren't committed. Delete them when they're no longer needed: archived interim Parquet files can be large.

**Key config switches** (`configs/config.yaml`):

| Setting | Current value | Meaning |
|---|---|---|
| `models.class_weighting` | `false` | `true` reproduces the original weighted run |
| `evaluation.f_beta` | `0.5` | |
| Cutoff grid (`min_threshold` / `max_threshold` / `threshold_grid_step`) | 0.02 / 0.90 / 0.02 | |
| `evaluation.min_val_preds_per_class` | 15 | |
| Split dates (`dates.splits`) | | |
| Filters (`filtering`) | | |
| Label buffers (`labeling`) | $0.02 / 5 bps | |

Tests: `pytest` (7 tests: parity bounds and labels, cutoff tuning, split leakage, bps buffer and gap filter, stretch goal 1, class-weighting switch, overwrite protection).

---

## 11. References

- **Kamara, A. & Miller, T. W. (1995).** Daily and Intradaily Tests of European Put-Call Parity. *Journal of Financial and Quantitative Analysis*, 30(4), 519–539. Testing European options removes early exercise. Violations shrink, and those that remain reflect liquidity risk. This is why we use American bounds plus a spread filter.
- **Bali, T. G., Beckmeyer, H., Mörke, M. & Weigert, F. (2023).** Option Return Predictability with Machine Learning and Big Data. *Review of Financial Studies*, 36(9), 3548–3602. Nonlinear ML models improve out-of-sample prediction of option returns over linear ones.
