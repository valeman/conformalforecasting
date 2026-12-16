# Benchmarks (2,811 Streaming Datasets, UCFB v1.1 Dual-Horizon, M5 & 29-Dataset Panel)

All benchmarks below were conducted under strict causal evaluation with **zero data leakage**, **zero dropped failures**, and **formal paired statistical testing** (Diebold–Mariano tests with Benjamini–Hochberg FDR correction, 90% Hansen Model Confidence Sets, Friedman–Nemenyi critical differences, and paired Wilcoxon signed-rank tests).

---

## 1. Large-Scale 2,811-Dataset Streaming Benchmark (84 Methods) & Zero-BOOM 158-Dataset Core (89 Methods)

Across **2,983 non-held datasets** evaluated under the strictly causal batch-10 streaming protocol, all six `ConformalAuto*` models completed with **0 failed series, 0 NaNs, 0 infinite bounds, and 0 refusals**. To prevent any single repository from dominating aggregate scores, **Set A** (2,811 common datasets, 84 methods) weights five collections equally at 20% each (BOOM 2,659, LOTSA 57, TIME 48, classic `fpp` 25, `fev`/GiftEval/Chronos 22), while **Set V1** (158 common datasets, 89 methods) removes BOOM entirely and weights the four remaining collections equally at 25% each:

| Method | Set A Rel. WIS (2,811 ds, 95% CI) | Set A CRPS | Set A MASE | Set A Win % | Set A Cov95 / Cov90 | Set V1 Rel. WIS (158 Zero-BOOM ds) | Set V1 Win % | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ConformalAutoETS** | **0.560** (0.514–0.609) | **0.561** | **0.568** | **91.8%** | 93.2% / 88.8% | **0.630** (0.571–0.687) | 92.8% | **0** |
| **ConformalAutoForecast** | **0.580** (0.533–0.630) | 0.581 | 0.587 | **91.8%** | 94.3% / 90.1% | **0.630** (0.574–0.685) | **93.5%** | **0** |
| **ConformalAutoARIMA** | **0.593** (0.546–0.643) | 0.594 | 0.599 | 90.3% | **94.4% / 90.3%** | 0.647 (0.588–0.702) | 91.5% | **0** |
| **ConformalAutoTheta** | **0.614** (0.567–0.666) | 0.615 | 0.625 | 87.2% | 94.7% / 90.6% | 0.672 (0.610–0.730) | 88.7% | **0** |
| **ConformalAutoMFLES** | **0.618** (0.568–0.670) | 0.618 | 0.628 | 87.5% | 94.3% / 90.4% | 0.674 (0.613–0.733) | 88.2% | **0** |
| **ConformalAutoTBATS** | **0.641** (0.587–0.699) | 0.642 | 0.654 | 82.4% | 94.4% / 90.1% | 0.712 (0.645–0.781) | 81.7% | **0** |
| CSP_auto_plus2 | 0.642 (0.593–0.698) | 0.643 | 0.639 | 85.6% | 94.0% / 89.8% | 0.705 (0.643–0.767) | 85.8% | 0 |
| RCI | 0.773 (0.724–0.821) | 0.774 | 0.790 | 77.9% | 90.8% / 84.7% | 0.779 (0.719–0.833) | 79.8% | 0 |
| AgACI_EnbPI | 0.776 (0.726–0.825) | 0.777 | 0.787 | 79.3% | 92.7% / 87.7% | 0.776 (0.718–0.829) | 81.5% | 0 |
| BCACI_clip | 0.780 (0.736–0.824) | 0.759 | 0.838 | 71.9% | 93.2% / 88.7% | 0.818 (0.766–0.863) | 72.9% | 0 |
| DtACI | 0.810 (0.767–0.851) | 0.809 | 0.838 | 75.5% | 91.5% / 86.7% | 0.817 (0.766–0.862) | 77.9% | 0 |
| Laplace_skaters | 0.943 (0.838–1.082) | 0.947 | 0.835 | 59.3% | 95.0% / 91.5% | 1.038 (0.917–1.188) | 57.6% | 0 |
| SplitConformal *(baseline)* | 1.000 | 1.000 | 1.000 | 52.4% | 89.9% / 84.1% | 1.000 | 55.4% | 0 |

---

## 2. UCFB v1.1 Dual-Horizon Benchmark ([conformalbenchmark.org](https://conformalbenchmark.org))

Evaluated live on **UCFB v1.1** across both **Track A** (336 one-step online units across 7 equal-weight domain pillars; 128-unit sealed lockbox; 18 methods) and **Track B** (242 multi-step batch views / 2,534 windows; 88-view / 847-window lockbox; 13 methods):

### Track A — One-Step Online (Rel. WIS vs SplitConformal)

| Method | All (336u, 95% CI) | Lockbox (128u) | DM t | BH-FDR p | MCS p | Cov95 / Cov90 | Faults | Med. Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ConformalAutoForecast** | **0.6349** (0.5715–0.6976) | **0.6156** | −9.29 | 3.75e-17 | **1.000** | **95.1% / 90.5%** | **0** | 0.261 |
| **ConformalAutoARIMA** | **0.6404** (0.5756–0.7049) | **0.6265** | −9.01 | 1.41e-16 | 0.727 | **95.2% / 90.5%** | **0** | 0.264 |
| **ConformalAutoETS** | **0.6550** (0.5920–0.7179) | **0.6368** | −8.52 | 3.37e-15 | 0.727 | 93.8% / 89.3% | **0** | **0.191** |
| CSP_Ultra | 0.6627 (0.5847–0.7509) | 0.6871 | −8.40 | 5.79e-15 | 0.727 | 96.2% / 92.3% | 1 | 4.339 |
| ConformalAutoMFLES | 0.6674 (0.5993–0.7345) | 0.6430 | −8.10 | 3.06e-14 | 0.178 | 95.1% / 90.6% | **0** | 0.240 |
| ConformalAutoTheta | 0.6724 (0.6055–0.7395) | 0.6403 | −7.79 | 1.97e-13 | 0.153 | 95.3% / 90.7% | **0** | 0.220 |
| CSP_Plus | 0.6858 (0.6201–0.7524) | 0.6667 | −7.85 | 1.42e-13 | 0.153 | 97.1% / 94.9% | 0 | 0.801 |
| ConformalAutoTBATS | 0.7032 (0.6356–0.7710) | 0.6843 | −6.75 | 1.05e-10 | 0.007 | 95.2% / 90.6% | **0** | 0.216 |
| BCACI_clip | 0.8297 (0.7880–0.8703) | 0.8015 | −6.67 | 1.57e-10 | 0.000 | 94.6% / 89.7% | 0 | 0.492 |
| Laplace_skaters | 0.9161 (0.8343–1.0105) | 0.9197 | −2.56 | 1.14e-02 | 0.000 | 95.0% / 91.1% | 0 | 9.228 |

### Track B — Multi-Step Batch Rollouts (Rel. CRPS & MSIS vs Laplace_0.17.0)

| Method | Rel. CRPS (242v, 95% CI) | Lockbox CRPS (88v) | Rel. MSIS (All) | DM t | MCS p | Cov95 (All / LB) | Faults | Med. Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CEP_C4_d92c2fa | **0.5965** (0.5338–0.6621) | **0.5462** | **0.5845** | −9.59 | **1.000** | 91.8% / 93.5% | 0 | 0.096 |
| **ConformalAutoETS** | **0.6483** (0.5811–0.7192) | **0.6055** | 0.7086 | −7.98 | 0.108 | **93.0% / 95.2%** | **0** | 0.278 |
| **ConformalAutoARIMA** | **0.6617** (0.5906–0.7360) | 0.6272 | 0.6475 | −7.35 | 0.108 | 89.6% / 92.1% | **0** | **0.032** |
| **ConformalAutoForecast** | 0.6693 (0.6044–0.7381) | 0.6123 | **0.6266** | −7.87 | 0.108 | 90.9% / 93.7% | **0** | 0.133 |
| **ConformalAutoTBATS** | 0.6719 (0.6065–0.7408) | **0.6036** | 0.6272 | −7.72 | 0.108 | 88.7% / 92.3% | **0** | 0.040 |
| CSP_Ultra_v110 | 0.6875 (0.6231–0.7557) | 0.6386 | 0.6721 | −7.54 | 0.108 | 89.6% / 92.9% | 0 | 0.290 |
| Laplace_0.17.0 *(baseline)* | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.000 | 95.6% / 95.8% | 0 | 2.591 |

---

## 3. Sealed 29-Dataset Multi-Domain Held-Out Panel (312 Untouched Series)

After locking all model configurations on a separate 261-series development panel, all 5 `ConformalAuto*` models and all 6 official `statsforecast 2.1.1` ancestors were evaluated once blind on **312 completely untouched held-out test series** drawn from **29 real-world public datasets** (Monash Forecasting Archive + ETT/LTSF spanning 9 domains and 7 frequencies from half-hourly to yearly; 15 s/series budget; **0.00% quantile crossings** across all models):

![Sealed 29-Dataset Friedman-Nemenyi Podium and Coverage](img/sealed_29ds_podium.png)

| Model | Completed | Fail % | Med MASE | Med sPL9 | Med sWIS | Cov80 / Cov90 / Cov95 | Mean ms | Friedman sWIS Midrank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ConformalAutoForecast** | **312 / 312** | **0.0%** | **0.7524** | **0.1350** | **0.3336** | 84.0% / **91.1%** / **93.7%** | **245.8** | **#1 (3.445)** |
| **ConformalAutoARIMA** | **312 / 312** | **0.0%** | 0.7642 | 0.1377 | 0.3395 | 82.6% / **90.7%** / **93.2%** | **59.5** | **#2 (3.611)** |
| **ConformalAutoTBATS** | **312 / 312** | **0.0%** | 0.7560 | 0.1354 | 0.3340 | 78.1% / **88.2%** / 91.9% | **54.7** | **#3 (3.870)** |
| `sf.AutoETS` | 308 / 312 | 1.3% | 0.8028 | 0.1381 | 0.3453 | 80.9% / 87.2% / 90.4% | 3,079.5 | #4 (4.401) |
| ConformalAutoTheta | **312 / 312** | **0.0%** | 0.8445 | 0.1440 | 0.3576 | 79.2% / 87.3% / 90.9% | **36.6** | #5 (4.492) |
| `sf.AutoTheta` | 311 / 312 | 0.3% | 0.8393 | 0.1475 | 0.3681 | 79.1% / 84.6% / 88.0% | 1,087.2 | #6 (4.710) |
| ConformalAutoMFLES | **312 / 312** | **0.0%** | 0.8277 | 0.1584 | 0.3933 | 77.9% / 86.5% / 90.1% | **85.8** | #7 (5.137) |
| `sf.SeasonalNaive` | 312 / 312 | 0.0% | 1.0525 | 0.1689 | 0.4224 | 77.7% / 85.1% / 89.1% | 11.1 | #8 (6.336) |
| `sf.AutoARIMA`\* | 145 / 312 | **53.5%** | 0.7773\* | 0.1323\* | 0.3295\* | 75.7% / 81.2% / 86.4%\* | 5,636.2 | — |
| `sf.AutoMFLES`\* | 112 / 312 | **64.1%** | 1.0051\* | 0.1577\* | 0.3826\* | 71.4% / 77.1% / 79.4%\* | 3,463.1 | — |
| `sf.AutoTBATS`\* | 92 / 312 | **70.5%** | 0.7594\* | 0.1249\* | 0.3124\* | 77.2% / 83.4% / 87.3%\* | 8,669.8 | — |

*\*Survivorship-biased subset (excludes the 53.5%–70.5% harder series where these baselines failed or timed out under the 15 s/series budget).*

### Exact Non-Parametric Statistical Significance ($N = 307$ Common Series)

- **Friedman–Nemenyi Podium Sweep ($\mathrm{CD}_{0.05} = 0.599$):**
  - **sWIS** ($\chi^2 = 318.36, p = 7.24 \times 10^{-65}$): **#1 `ConformalAutoForecast` (3.445)** and **#2 `ConformalAutoARIMA` (3.611)** BOTH beat **#4 `sf.AutoETS` (4.401)** by more than the Nemenyi critical difference ($0.956 > 0.599$ and $0.790 > 0.599$), with **#3 `ConformalAutoTBATS` (3.870)** completing a 1–2–3 sweep.
  - **sPL9** ($\chi^2 = 307.94, p = 1.22 \times 10^{-62}$): Identical 1–2–3 sweep (**3.454**, **3.660**, **3.879** vs. `sf.AutoETS` 4.368).
  - **MASE** ($\chi^2 = 159.60, p = 3.90 \times 10^{-31}$): Identical 1–2–3 sweep (**3.647**, **3.959**, **4.173** vs. `sf.AutoETS` 4.233).
- **Strict Paired Wilcoxon Head-to-Head Tests:**
  - `ConformalAutoForecast` vs. `sf.AutoETS` ($N = 308$): **20 / 29 datasets won**, **61.0% sWIS win rate** ($p = 5.53 \times 10^{-5}$), **55.8% MASE win rate** ($p = 1.43 \times 10^{-2}$), **12.5× faster** (`245.8 ms` vs. `3,079.5 ms`), Cov90 **91.0% vs. 87.2%**. Excluding all 16 flat/zero-sWIS series ($N = 292$), `ConformalAutoForecast` still achieves `gm_sWIS = 0.9084` (`-9.2%`, $p = 1.84 \times 10^{-3}$, 58.9% win rate) and 55.1% MASE win rate ($p = 3.58 \times 10^{-2}$).
  - `ConformalAutoARIMA` vs. `sf.AutoETS` ($N = 308$): **22 / 29 datasets won**, `gm_sWIS = 0.8026` (`-19.7%`, $p = 1.53 \times 10^{-3}$), **52× faster** (`59.5 ms` vs. `3,079.5 ms`), Cov90 **90.5% vs. 87.2%**.
  - `ConformalAutoForecast` vs. `sf.AutoTheta` ($N = 311$): **22 / 29 datasets**, 62.7% sWIS win ($p = 3.45 \times 10^{-10}$), 64.0% MASE win ($p = 6.29 \times 10^{-9}$).
  - `ConformalAutoTheta` vs. `sf.AutoTheta` ($N = 311$): `gm_sWIS = 0.8888` (`-11.1%`, $p = 6.16 \times 10^{-4}$), **30× faster** (`36.6 ms` vs. `1,087.2 ms`).
  - `ConformalAutoForecast` vs. `sf.SeasonalNaive` ($N = 312$): **28 / 29 datasets**, 82.7% sWIS win ($p = 3.32 \times 10^{-28}$).

---

## 4. Complete Official M5 Competition (All 42,840 Series, L1–L12, H = 28, 9 Quantiles)

Evaluated across **all 42,840 official Walmart M5 series** (1.20 million test forecasts, zero NaNs, 0.00% crossings) against all 24 official M5 organizers' baselines and the Kaggle Top-50 ML winners:

| Model | 6-Core Time | Covariates | Accuracy WRMSSE | Uncertainty WSPL | Beats Kaggle Top-50 (L10 / L11 / L12) | Gap Closed to Rank-50 (Acc / Unc) |
|---|---:|---|---:|---:|---:|---:|
| Official M5 `ARIMA_bu` / `ARIMA` | — | None | 0.9075 | 0.2046 | — | — |
| Official M5 `ES_bu` / `ETS` (#1 Org.) | — | None | 0.6710 | 0.2059 | — | 0.0% / 0.0% |
| Official M5 `ESX` / `ARIMAX` | — | Exog | 0.6791 / 0.6906 | — | — | — |
| **ConformalAutoARIMA** | **71.4 s** | None | **0.6698** | 0.1979 | **24 / 28 / 39** | 1.3% / 29.7% |
| **ConformalAutoTheta** | 130.5 s | None | 0.6723 | 0.1975 | 21 / 13 / 10 | — / 31.2% |
| **ConformalAutoMFLES** | 327.6 s | None | **0.6688** | 0.1973 | 14 / 8 / 8 | 2.3% / 32.0% |
| **ConformalAutoETS** | 340.9 s | None | **0.6681** | 0.1963 | 21 / 19 / 12 | 3.1% / 35.7% |
| **ConformalAutoTBATS** | 106.7 s | None | 0.6887 | **0.1957** | 19 / 13 / 9 | — / 37.9% |
| **ConformalAutoForecast + Calendar X** | **298.4 s** | **Cal. X** | **0.6123** | **0.1905** | **20 / 25 / 27** | **61.8% / 55.1%** |
| *Kaggle Rank-50 ML Winner (ref.)* | *Hours+* | *ML + All X* | *0.5760* | *0.1790* | *ref.* | *100% / 100%* |

Across all 42,840 M5 series, the Friedman test rejects equal performance on both SPL ($\chi^2 = 32,766.5, p < 10^{-300}$) and RMSSE ($\chi^2 = 9,109.9, p < 10^{-300}$, $\mathrm{CD}_{0.05} = 0.0364$), with `ConformalAutoForecast + X` beating `ConformalAutoETS` on **65.07%** of all series on SPL ($p < 10^{-300}$) and ranking **#1 on RMSSE**.

---

## 5. Complete Intermittent Demand Suite (6-for-6 Sweep Over `statsforecast`)

Evaluated on **1,000 stratified official M5 Level-12 Walmart SKUs** ($H = 28$, 9 quantiles) vs. `statsforecast 2.1.1` + `ConformalIntervals`:

| Intermittent Model | Runtime / series | WRMSSE (Ours / SF) | WSPL (Ours / SF) | WSPL Gain | Cov95 (Ours / SF) |
|---|---:|---:|---:|---:|---:|
| `ConformalCrostonClassic` | 0.59 ms | **0.9841** / 0.9976 | **0.3014** / 0.3846 | **-21.6%** | **95.4%** / 69.9% |
| `ConformalCrostonOptimized` | 0.65 ms | **0.9860** / 1.0029 | **0.3117** / 0.3833 | **-18.7%** | **94.7%** / 70.8% |
| `ConformalCrostonSBA` | 0.59 ms | **0.9760** / 0.9896 | **0.3024** / 0.3780 | **-20.0%** | **94.9%** / 70.1% |
| `ConformalTSB` | 0.64 ms | **0.9865** / 0.9943 | **0.3039** / 0.3897 | **-22.0%** | **95.0%** / 70.5% |
| `ConformalADIDA` | 0.61 ms | **0.9865** / 0.9965 | **0.3017** / 0.3891 | **-22.5%** | **95.0%** / 69.9% |
| `ConformalIMAPA` | 0.63 ms | **0.9822** / 0.9975 | **0.3004** / 0.3879 | **-22.6%** | **95.1%** / 70.0% |
| **`ConformalAutoIntermittent`** | 10.39 ms | **0.9779** | **0.3023** | — | **94.1%** |

---

## 6. Hyperparameter Sensitivity Grids (29 Public Datasets)

Sweeping recency decay $\rho$, GEB tail blending, and the active-window Conformal Hurdle threshold across the 261-series development panel confirms flat, non-fragile performance:

- **Recency Decay $\rho \in [0.970, 1.000]$** (783 series-model evals/row): `gmSPL9` varies narrowly within `0.1417–0.1447`, `Cov90 = 89.5%–89.9%`, `q995 = 98.5%`.
- **GEB Tail Blend $\in [0, 16]$** (783 evals/row): `gmSPL9 = 0.1427–0.1440`, `Cov90 = 89.7%–90.1%`, `q995 = 98.5%`.
- **Conformal Hurdle `zero_frac` Threshold $\in [0.05, 0.25]$** (50 active-zero non-negative series): flat across a 5× range (`gmSPL9 = 0.1000–0.1011`, `Cov95 = 94.1%–94.7%`), vs. `0.9949` and `86.8%` when disabled (`1.01`).
