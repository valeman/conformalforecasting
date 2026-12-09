# Mathematical Foundations

`conformalforecasting` replaces fragile parametric Gaussian intervals ($\hat{y}_{n+k} \pm z_{1-\alpha/2}\hat{\sigma}\sqrt{k}$) with strictly causal, distribution-free conformal prediction tailored for non-stationary, seasonal, heavy-tailed, and intermittent time series.

## 1. Horizon-Specific Volatility-Standardized Nonconformity Scores

For each candidate model $j$ and forecast horizon $k \in \{1, \dots, H\}$, we collect strictly causal historical $k$-step-ahead signed nonconformity scores at every origin $t$:

$$z_{t,k}^{(j)} = \frac{y_{t+k} - \hat{y}_{t+k \mid t}^{(j)}}{\hat{s}_t^{(j)}}$$

where $\hat{s}_t^{(j)}$ is a causal local-volatility scale estimate bounded below by a strictly causal scale floor $\hat{s}_{\min,t} = \max(0.25\,\mathrm{MAD}_t, 10^{-3}\,\bar{y}_{>0,t}, 10^{-4})$ so prolonged zero-streaks never cause division-by-zero quantile blowups, while smooth high-level series retain sharp adaptive spread.

## 2. Recency-Center + GEB-Stabilized Conformal Tails

Exponential recency weighting ($v_i(\rho) \propto \rho^{M-i}$, $\rho = 0.993$) tracks local distribution shift rapidly, but shrinks the effective sample size to $\mathrm{ESS}(\rho) \approx \frac{1+\rho}{1-\rho}$—which can starve extreme tails ($\tau \in \{0.005, 0.995\}$). We resolve this trade-off with a quantile-dependent convex blend:

$$\hat{q}_{k,\tau}^{\mathrm{GEB}} = (1 - w_{\mathrm{unw}}(\tau))\,\hat{Q}_\tau\!\big(\{z_{i,k}\}, v(\rho)\big) + w_{\mathrm{unw}}(\tau)\,\hat{Q}_\tau\!\big(\{z_{i,k}\}, \tfrac{1}{M}\big)$$

where $w_{\mathrm{unw}}(\tau) \in [0, 0.95]$ increases smoothly toward $0.95$ in the extreme tails and equals $0$ at the center, paired with exact Vovk–Romano finite-sample quantile adjustment $\tilde{\tau} = \min\!\big(0.999, \tau \frac{M+1}{M}\big)$ for upper tails when $M < 120$.

## 3. Nonexchangeable Finite-Sample Coverage Bound

Let $Z = (Z_1, \dots, Z_M, Z_{M+1})$ denote the historical and test $k$-step nonconformity scores, and let $\tilde{w}_i^*(\tau) = \tilde{w}_i(\tau)/(1 + \sum_{j=1}^M \tilde{w}_j(\tau))$ denote the normalized GEB-blended weights. By Theorem 2 of Barber, Candès, Ramdas, and Tibshirani (2023),

$$\mathbb{P}\!\big(Y_{n+k} \in [\hat{q}_{n+k,\alpha/2},\; \hat{q}_{n+k,1-\alpha/2}]\big) \;\ge\; 1 - \alpha - \sum_{i=1}^M \Big[\tilde{w}_i^*(\tfrac{\alpha}{2}) + \tilde{w}_i^*(1-\tfrac{\alpha}{2})\Big] d_{\mathrm{TV}}\!\big(Z, Z^{(i)}\big),$$

where $Z^{(i)}$ swaps $Z_i$ and $Z_{M+1}$. Center quantiles ($\omega \approx 1$) concentrate weight on recent origins where $d_{\mathrm{TV}}(Z, Z^{(i)})$ is smallest under gradual drift, while extreme tails retain $O(M)$ effective sample size.

## 4. Guaranteed Non-Crossing Quantiles & Scale Invariance

- **Monotone Rearrangement:** Every quantile fan and multi-level interval applies monotone sorting across quantile levels (Chernozhukov, Fernández-Val, & Galichon, 2010), guaranteeing **0.00% quantile crossings** at every horizon $k = 1, \dots, H$.
- **Exact Scale Invariance:** Input series with extreme magnitudes ($|y|_{\max} > 10^5$ or $< 10^{-2}$) are rescaled to $O(1)$ before fitting and restored exactly on output, preserving numerical stability from $10^{-6}$ to $10^{20}$.
- **Robust Multi-Family Aggregation:** `ConformalAutoForecast` combines five orthogonal conformal families (`AutoTBATS`, `AutoMFLES`, `AutoTheta`, `AutoARIMA`, and compiled analytical `FastETS`) via a **55% weighted mean + 45% median** quantile blend so no single outlier model can distort ensemble interval width.

## 5. Conformal Hurdle Routing for Intermittent Demand

Non-negative series exhibiting active-window intermittency (ignoring pre-launch leading zeros) are routed to a **Conformal Hurdle** distribution:

$$Q_\tau(Y_{n+k}) = \begin{cases} 0 & \text{if } \tau \le 1 - \hat{p}_{n+k}, \\ \hat{z}_{n+k} \cdot \hat{u}_{\mathrm{GEB}}\!\left(\dfrac{\tau - (1 - \hat{p}_{n+k})}{\hat{p}_{n+k}}\right) & \text{otherwise,} \end{cases}$$

shrinking sparse positive demand ratios toward an empirical-Bayes prior with obsolescence-aware TSB probability decay on extended trailing zero runs.

## References

- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). *Conformal prediction beyond exchangeability.* The Annals of Statistics, 51(2), 816–845.
- Chernozhukov, V., Fernández-Val, I., & Galichon, A. (2010). *Quantile and probability curves without crossing.* Econometrica, 78(3), 1093–1125.
- Manokhin, V., Nurmatov, B., Sreenivas, A., & Liang, Y. (2026). *A large-scale empirical study of conformal prediction for time-series forecasting (66 configurations across 50,143 series).* Zenodo, [doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782).
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer.
