# Exercise 08: Quantifying neural information transmission (solutions and discussion)

This document explains the solutions in [Exercise_08.ipynb](./Exercise_08.ipynb).
All figures are taken from the executed notebook and are stored in [Exercise_08_figures/](./Exercise_08_figures/).
To reproduce them, run the notebook top to bottom (Restart & Run All), because later cells reuse
`entropy` and `mutual_information` from Exercise 1.

**Key definitions** (all in bits, i.e. `log2`):

| Quantity | Formula | Meaning |
|---|---|---|
| Entropy | $H(X) = -\sum_x p(x)\log_2 p(x)$ | Average uncertainty / surprise about $X$ |
| Joint entropy | $H(X,Y) = -\sum_{x,y} p(x,y)\log_2 p(x,y)$ | Uncertainty about the pair |
| Mutual information | $I(X;Y) = \sum_{x,y} p(x,y)\log_2\frac{p(x,y)}{p(x)p(y)} = H(X)+H(Y)-H(X,Y)$ | Reduction in uncertainty about one variable by knowing the other |

Bounds: $0 \le H(X) \le \log_2 N$ for $N$ outcomes, and $0 \le I(X;Y) \le \min(H(X), H(Y))$.

---

## Exercise 1: Entropy and mutual information of discrete distributions

### 1.1 Entropy function

**Implementation.** `entropy(p)` converts the input to an array and checks that the probabilities are
non-negative and sum to 1. It then drops zero entries (convention $0\log 0 = 0$, which avoids `nan`) and returns
$-\sum p\log_2 p$. It was verified against `scipy.stats.entropy(p, base=2)`.

![Entropy of different distributions](./Exercise_08_figures/ex1_1_fig1.png)

All distributions are over $N = 16$ outcomes, so the maximum possible entropy is $\log_2 16 = 4$ bits.

| Distribution | H (bits) | Explanation |
|---|---|---|
| Uniform | 4.00 | All outcomes equally likely, so uncertainty is maximal ($\log_2 N$). |
| Deterministic | 0.00 | One outcome has probability 1, so there is no uncertainty. (The plot title shows `-0.00` because of floating-point negative zero; the value is 0.) |
| Two equal peaks | 1.00 | Equivalent to a fair coin: two outcomes with p = ½. The 14 empty outcomes contribute nothing. |
| Gaussian σ = 1 | 2.05 | Narrow: mass concentrated on ~4–5 values. |
| Gaussian σ = 3 | 3.57 | Wider spread, so higher entropy. For a discretized Gaussian $H \approx \tfrac12\log_2(2\pi e\sigma^2)$, so H grows by 1 bit each time σ doubles (until truncation at the edges limits it). |
| Exponential λ = 0.4 | 2.76 | Probability decays by a factor $e^{-0.4}\approx 0.67$ per step; most mass is on the first few values. Larger λ gives faster decay and lower H. |
| Binomial-like | 3.00 | $C(15,x)$, a bell curve with σ ≈ 1.94, so H ≈ ½·log₂(2πe·3.75) ≈ 3 bits, between the two Gaussians. |
| Random | 3.55 | Every outcome has some probability, none dominates, so H is close to (but below) 4 bits. |

**Take-home.** Entropy measures how evenly probability is spread, not the shape itself. $2^H$ can be read as the
"effective number of equally likely outcomes" (e.g. Exponential: $2^{2.76}\approx 6.8$ outcomes).

### 1.2 Mutual information function

**Implementation.** `mutual_information(pxy)` takes a 2D joint probability matrix and computes the marginals
$p(x)$ (row sums) and $p(y)$ (column sums). It then sums $p(x,y)\log_2\frac{p(x,y)}{p(x)p(y)}$ over non-zero cells.
Checks: the result equals $H(X)+H(Y)-H(X,Y)$ and is symmetric ($I(X;Y)=I(Y;X)$).

![MI of joint distributions](./Exercise_08_figures/ex1_2_fig1.png)

8×8 joint distributions; maximum possible MI is $\log_2 8 = 3$ bits.

| Joint distribution | I (bits) | Why |
|---|---|---|
| Independent (uniform) | 0 | $p(x,y)=p(x)p(y)$, so knowing x tells nothing about y. |
| Independent (non-uniform) | 0 | Still a product of marginals. Non-uniform marginals reduce H(X), H(Y), but MI stays 0. |
| Identity y = x | 3 | y is a one-to-one function of x and marginals are uniform, giving the **maximum**. |
| Permutation y = π(x) | 3 | Same as identity: MI does not care *how* values are mapped, only that the mapping is one-to-one. |
| y = x mod 2 | 1 | y is fully determined by x, but has only 2 values: $I = H(Y) = 1$ bit. Many-to-one mappings lose information. |
| Noisy channel ε = 0.5 | 0.78 | Half the time y is a random copy, so the dependence is partial. |
| Gaussian ρ = 0.9 | ≈ 0.95 | Strong but noisy linear dependence, spread over neighbouring bins. |
| Random histogram | ≈ 0.26 | Weak accidental structure only. |

![MI parameter sweeps](./Exercise_08_figures/ex1_2_fig2.png)

* **Left (bivariate Gaussian).** MI depends only on |ρ| (sign of correlation does not matter) and is 0 at ρ = 0.
  The histogram estimate follows the continuous formula $-\tfrac12\log_2(1-\rho^2)$ for moderate ρ but saturates for
  |ρ| → 1. The continuous formula diverges, whereas 8 bins can carry at most 3 bits, so discretization loses information.
* **Middle (noisy channel).** MI decreases monotonically from 3 bits (ε = 0, perfect copy) to 0 (ε = 1, output
  independent of input). The curve is convex: a little noise already costs a lot.
* **Right (sampling bias).** For truly independent variables, the histogram MI estimated from n samples is
  **positive**, and it follows the theoretical bias $(N-1)^2/(2n\ln 2)$, decreasing as 1/n. Finite data therefore
  always creates spurious "information".

**When is MI maximized?** When y is a deterministic, one-to-one function of x and both marginals are uniform:
$I = \log_2 N$. MI is reduced by noise (y not fully determined by x), many-to-one mappings (fewer output states),
and non-uniform marginals (lower H(X)). MI is zero if and only if x and y are independent.

### 1.3 Estimates from finite samples

**Setup.** The known distribution is a discretized correlated Gaussian (8×8, ρ = 0.8), with true values
H(X) = H(Y) = 2.71, H(X,Y) = 4.78 and I = 0.64 bits. For each sample size n (10 to 100 000), n pairs (x, y) were drawn
(`rng.multinomial`), histogrammed, renormalized and plugged into the functions. This was repeated 200 times per n.

![Estimates vs sample size](./Exercise_08_figures/ex1_3_fig1.png)

| n | MI bias (simulated) | MI bias (Miller–Madow prediction) |
|---|---|---|
| 10 | +0.75 | +3.53 |
| 100 | +0.20 | +0.35 |
| 1 000 | +0.023 | +0.035 |
| 10 000 | +0.0032 | +0.0035 |

**Observations.**

1. **Entropies are underestimated** for small n. Unobserved bins get probability 0, so the estimated distribution is
   more peaked than the true one. The first-order (Miller–Madow) bias is $-(K-1)/(2n\ln 2)$ for K bins.
2. **H(X,Y) is underestimated much more** than H(X), H(Y), because it has 64 bins instead of 8 (and can never exceed $\log_2 n$).
3. **MI is overestimated**, because $\hat I = \hat H(X)+\hat H(Y)-\hat H(X,Y)$ and the joint term is biased most. The predicted
   bias is $+(N_x-1)(N_y-1)/(2n\ln 2)$.
4. **Convergence.** Bias decreases as 1/n and the trial-to-trial spread as $1/\sqrt n$ (log-log panel). Estimates are reliable when n ≫ number of bins
   (here ≳ 10³–10⁴ samples).
5. **The prediction overshoots for small n** (n ≲ 200). The Miller–Madow formula is an asymptotic expansion that is only valid
   for n ≫ K, and it assumes all 64 bins are reachable. Here 16 bins have $p < 10^{-4}$, so the effective number of bins is smaller.

**Relevance.** In experiments n is limited and response spaces are large (e.g. $2^L$ spike words in Exercise 4),
so naive "plug-in" estimates of entropy are biased down and MI is biased up. Bias corrections (Miller–Madow,
shuffle subtraction, extrapolation in 1/n) are necessary.

---

## Exercise 2: The Gaussian channel

**Model.** The stimulus $s \sim \mathcal N(0,\sigma_s^2)$ is transmitted with additive noise:
$r = s + \eta$, with $\eta \sim \mathcal N(0,\sigma_{eff}^2)$ independent of s. Then

$$I(s;r) = h(r) - h(r|s) = \tfrac12\log_2\!\big(2\pi e(\sigma_s^2+\sigma_{eff}^2)\big) - \tfrac12\log_2\!\big(2\pi e\,\sigma_{eff}^2\big) = \tfrac12\log_2\!\Big(1+\frac{\sigma_s^2}{\sigma_{eff}^2}\Big)$$

so the information depends only on the **signal-to-noise ratio** $\mathrm{SNR} = \sigma_s^2/\sigma_{eff}^2$.
In the notebook, `gaussian_channel` simulates (s, r) samples and `gaussian_channel_info` gives the formula above.
`info_from_samples` estimates I from simulated data using the sample correlation c
($I = -\tfrac12\log_2(1-c^2)$, exact for jointly Gaussian variables), which validates the simulation.

### Example inputs and outputs

![Traces](./Exercise_08_figures/ex2_fig1.png)

Rows increase stimulus power (0.25, 1, 4), columns increase noise (0.1, 1, 4). Blue is input s, orange is output r.

* Top-left to bottom-left (low noise): the output tracks the input closely; I grows with σ²_s (0.90 → 2.68 bits).
* Left to right (more noise): the output is dominated by noise; I drops (e.g. middle row 1.73 → 0.50 → 0.16 bits).
* **Diagonal panels have equal SNR and therefore equal information** (e.g. σ²_s = 1/σ²_eff = 1 and σ²_s = 4/σ²_eff = 4 both
  give 0.50 bits; σ²_s = 0.25/1 and 1/4 both give 0.16 bits). Scaling signal and noise together changes nothing.

![Joint distributions](./Exercise_08_figures/ex2_fig2.png)

Scatter plots of (s, r) for σ²_s = 1: as noise grows the cloud widens around the line r = s, the correlation drops,
and so does I. The simulated estimates (1.67, 0.49, 0.14 bits) match the theory (1.73, 0.50, 0.16 bits) within sampling error.

### Information as a function of noise and stimulus power

![Information maps](./Exercise_08_figures/ex2_fig3.png)

1. **Heat map.** The contours of equal information are straight diagonal lines in log-log coordinates, i.e. lines of
   constant SNR. Information increases toward high power and low noise (bottom right).
2. **I vs stimulus power** (lines: formula, dots: simulation with 20 000 samples, in perfect agreement).
   At low SNR, I grows almost linearly in σ²_s: $I \approx \frac{\sigma_s^2}{2\ln2\,\sigma_{eff}^2}$.
   At high SNR it grows only **logarithmically**: each extra bit requires multiplying the power by ~4.
3. **I vs noise.** Symmetric behaviour: information decays logarithmically with noise and vanishes when noise ≫ signal.
4. **Efficiency (bits per unit power).** $I/\sigma_s^2$ is maximal at low SNR (dotted asymptote $1/(2\ln2\,\sigma_{eff}^2)$)
   and falls steadily as power increases.

Power cost of each bit at fixed noise (printed in the notebook):

| I (bits) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Required SNR = $2^{2I}-1$ | 3 | 15 | 63 | 255 |

### Conclusions (noise, energy, information)

* Information is set by the SNR, not by the signal or noise alone. Reducing noise is exactly as good as increasing signal power.
* **Diminishing returns.** Because $I \propto \log(1+\mathrm{SNR})$, doubling the transmitted information requires an
  *exponential* increase in energy. Going from 1 to 4 bits costs 85× more power.
* **Energy efficiency is highest at low SNR.** A neuron (the "sender") that must pay metabolically for signal power
  transmits the most bits per unit energy by operating at low SNR. This is consistent with the idea that neurons use
  noisy, low-rate signals and/or distribute information across many parallel channels (many weak channels are cheaper than one strong channel).
* Noise sets a hard limit: for a given energy budget, the only way to transmit more is to lower the effective noise
  (e.g. averaging over synapses, pooling over neurons, longer integration times).

---

## Exercise 3: Spike counts vs spike timing

**Problem.** S = 8 equiprobable stimuli ($H(S)=\log_2 8 = 3$ bits) are encoded in binary spike words of length k, without noise.

**Key fact.** Without noise, each stimulus produces one specific word, so $H(R|S) = 0$ and
$I(S;R) = H(R) - H(R|S) = H(R)$. If the code is one-to-one (decodable), $H(R) = H(S) = 3$ bits.

![Codes](./Exercise_08_figures/ex3_fig1.png)

**Timing code (left).** Information is in the *pattern* of spikes. k bins give $2^k$ distinct patterns, so
$2^k \ge 8 \Rightarrow k = 3$. Stimulus $s_i$ is mapped to the binary representation of i (000 … 111).

**Count code (middle).** Information is only in the *number* of spikes. k bins allow 0…k spikes, i.e. k + 1 symbols,
so $k + 1 \ge 8 \Rightarrow k = 7$. Stimulus $s_i$ is mapped to i spikes (where they occur does not matter).

| Code | Word length k | H(words) | I(S;R) | Bits per bin | Mean spikes per word |
|---|---|---|---|---|---|
| Timing | 3 | 3 bits | 3 bits | 1.00 | 1.5 |
| Count | 7 | 3 bits | 3 bits | 0.43 | 3.5 |

**Right panel (capacity vs word length).** With k bins, a timing code can carry at most $\log_2 2^k = k$ bits
(linear growth), while a count code carries at most $\log_2(k+1)$ bits (logarithmic growth). They are equal only for k = 1.

**Discussion.**

* Both codes can transmit all 3 bits, and the entropy of the resulting spike words is 3 bits in both cases, because with zero noise
  all response entropy is information.
* The timing code is far more efficient: shorter words (faster transmission), more bits per bin, and fewer spikes (less energy).
* The count code needs long windows and many spikes, but it is robust to timing jitter. With noisy spike times the
  timing code would lose information ($H(R|S) > 0$), and the count code would not. Real neurons trade off between these regimes.
* Note: if the count code placed its spikes randomly within the word, the entropy of the *patterns* would exceed 3 bits,
  but the extra entropy would be noise ($H(R|S) > 0$) and the information would still be 3 bits.

---

## Exercise 4 (extra): Entropy rate of the H1 neuron (Strong et al. method)

**Data.** `H1data.mat`: binary spike train `rho` (fly H1 neuron, white-noise motion stimulus), 600 000 bins of
Δτ = 2 ms (20 min), 53 601 spikes, mean rate 44.7 Hz.

**Method.**

1. Cut the spike train into words of L bins (sliding windows, so overlapping words are used, as in Strong et al.).
   Each word is mapped to an integer (vectorized equivalent of the provided `bool2int`, checked with an `assert`), and
   `np.unique(..., return_counts=True)` gives the histogram of observed words only.
2. Compute the plug-in word entropy H(L) and the entropy rate estimate $H(L)/(L\,\Delta\tau)$ in bits/s.
3. Plot the rate vs **1/L**. For words that are long enough to capture correlations but still well sampled, the rate is
   approximately linear in 1/L. Fit a line with `np.polyfit` over L = 5–15 and take the **intercept** (1/L → 0, i.e. infinitely
   long words) as the entropy rate.

![H1 entropy rate](./Exercise_08_figures/ex4_fig1.png)

**Panel (a): word distribution (L = 8).** Only 173 of the 256 possible words occur. The all-silent word dominates
(p ≈ 0.6), and probabilities fall over several orders of magnitude. Refractoriness makes words with spikes in adjacent bins
rare or impossible, so the response space is effectively much smaller than $2^L$.

**Panel (b): word entropy H(L).** H(L) grows with L but stays below the independent-bins line $L\cdot H(p_{spike})$:
spikes are correlated in time (refractoriness, bursting, stimulus-induced correlations), so successive bins are partly
predictable and contribute less than one independent Bernoulli bin each. For large L the curve bends further. Part of this
is genuine correlation, part is **undersampling** (the number of possible words explodes while the data size is fixed).

**Panel (c): Strong extrapolation.**

* L = 1 gives 217 bits/s, the entropy rate if bins were independent (Bernoulli with p = 0.089).
* For L = 5–15 the points lie on a straight line in 1/L: rate ≈ 176.5 + 154.8/L.
* For L ≳ 20 (1/L ≲ 0.05) the points drop below the line. This is the sampling-bias regime from Exercise 1.3: too few samples
  per word, so entropy is underestimated. These points are excluded from the fit.
* **Result: entropy rate ≈ 176 bits/s** ≈ 0.35 bits per 2-ms bin ≈ 3.95 bits per spike.

**Panel (d): sampling check.** The same analysis on the first ½, ¼ and 1/10 of the data:

| Data used | Extrapolated rate (bits/s) |
|---|---|
| 100 % | 176.5 |
| 50 % | 179.6 |
| 25 % | 180.9 |
| 10 % | 184.1 |

Robustness to the fit range: L = 6–12 gives 176.4, 8–16 gives 174.7, and 10–20 gives 172.1 bits/s.

* With less data the downward bend appears at smaller L (earlier undersampling), which confirms that the large-L drop is a sampling artifact.
* The vertical offset between curves at small L is mostly due to non-stationarity: the firing rate is higher at the
  beginning of the recording (48.7 Hz in the first 10 %, 47.0 Hz in the first 25 %, 44.7 Hz overall), which raises H already at L = 1.
* Overall the estimate is stable at **≈ 172–184 bits/s**, so the conclusion does not depend strongly on the choice of fit range or data size.

**Interpretation.**

* Entropy rate is the *total* variability of the spike train (the capacity it could use), about 20 % below the
  independent-bin value because of temporal correlations.
* Entropy is not information: $I = H(R) - H(R|S)$. To get the information rate, one must also estimate the **noise entropy** from
  repeated presentations of the same stimulus (Strong et al. found that roughly half of the H1 entropy is information
    at fine time resolution). This dataset contains a single continuous recording, so only the total entropy is estimated here.
* The entropy rate depends on Δτ: finer time resolution reveals more spike-timing variability, i.e. potentially more information
  in spike timing (compare Exercise 3).
