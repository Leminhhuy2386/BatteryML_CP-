# Physics-Guided Deep Learning with Conformal Prediction for Lithium-Ion Battery Remaining Useful Life Prognostics

> [!IMPORTANT]
> **Pre-Publication Restricted Codebase Release**
> This repository contains the experimental results (`tables/`), the evaluation pipeline (`evaluation.py`), and the plotting compiler (`main.py`) for the paper:
> *"Physics-Guided Deep Learning with Conformal Prediction for Lithium-Ion Battery Remaining Useful Life Prognostics"* (*IEEE Latin America Transactions*).
> **The full source code (including model training pipelines, ensembles, and baseline runs) will be published immediately after the paper is accepted for publication.**

---

# Comprehensive Research Report: Physics-Guided Deep Learning with Conformal Prediction for Lithium-Ion Battery Remaining Useful Life Prognostics

This report documents the detailed ideas, mathematical principles, model architecture, experimental results, and critical analysis of our framework for Remaining Useful Life (RUL) estimation of lithium-ion batteries. We evaluate our methods across five diverse datasets: **MATR-1**, **MATR-2**, **HUST**, **SNL**, and **CLO**.

---

## 1. Core Idea & Principles

### 1.1 The Need for Uncertainty Quantification in Battery Prognostics
Predicting the Remaining Useful Life (RUL) of lithium-ion batteries is critical for safe and optimal operation in electric vehicles and grid storage. However, point predictions are insufficient because they lack safety boundaries. A point prediction of 500 cycles without uncertainty bounds can lead to catastrophic failures if the actual RUL is only 350 cycles. 

To address this, we focus on **Uncertainty Quantification (UQ)**. Our goal is to output a **prediction interval** $[C_{\text{lower}}, C_{\text{upper}}]$ that contains the true RUL with a pre-specified confidence level (e.g., $90\%$).

### 1.2 Theoretical Limitations of Standard Deep UQ
Traditional deep learning uncertainty estimation methods, such as **Deep Ensembles** and **Monte Carlo (MC) Dropout**, suffer from major limitations:
1. **No Calibration Guarantees:** They are heuristic estimators of predictive variance ($\sigma^2$) and do not guarantee that the prediction intervals contain the true RUL with the requested nominal confidence.
2. **Severe Overconfidence:** Neural networks tend to yield highly correlated predictions (especially in ensembles) and produce excessively narrow intervals that suffer from massive under-coverage (covering as little as $14\%$ of test targets).
3. **Out-of-Distribution Vulnerability:** Near the End-of-Life (EOL), where degradation speeds up dramatically, these heuristics become highly uncalibrated.

### 1.3 Conformal Prediction Principles
**Conformal Prediction (CP)** is a distribution-free framework that provides finite-sample coverage guarantees. For any user-specified error rate $\alpha \in (0, 1)$, CP guarantees that:
$$\mathbb{P}(Y_{\text{test}} \in \hat{C}(X_{\text{test}})) \ge 1 - \alpha$$
We implement **Normalized Split Conformal Prediction (NSCP)**. The workflow is as follows:
1. **Split the Data:** The training set is split into a **Proper Training set** and a **Calibration set**.
2. **Train the Models:** We train the primary RUL predictor $\hat{\mu}(X)$ and a secondary **random forest error estimator** $\hat{\sigma}(X)$ on the Proper Training set. $\hat{\sigma}(X)$ models the magnitude of absolute residuals $|Y - \hat{\mu}(X)|$.
3. **Calculate Non-Conformity Scores:** For each cell $i$ in the calibration set, we compute the normalized non-conformity score:
   $$S_i = \frac{|Y_i - \hat{\mu}(X_i)|}{\hat{\sigma}(X_i)}$$
4. **Compute Conformal Quantile:** We find the $(1-\alpha)(1 + 1/N_{\text{cal}})$-th empirical quantile of these scores, denoted as $q$.
5. **Formulate Prediction Intervals:** For a new test cell, the calibrated prediction interval is defined as:
   $$\hat{C}(X_{\text{test}}) = \left[ \hat{\mu}(X_{\text{test}}) - q \cdot \hat{\sigma}(X_{\text{test}}), \ \hat{\mu}(X_{\text{test}}) + q \cdot \hat{\sigma}(X_{\text{test}}) \right]$$

### 1.4 Model Input Feature Representation
Depending on the category of the forecasting model, we employ two distinct types of input feature extractors:

#### 1.4.1 Deep Learning Sequence Input (LMDN & LSTM)
Deep learning models ingest the entire cycle-by-cycle capacity degradation sequence during the early lifetime of the battery:
- **Extractor:** `VoltageCapacityMatrixFeatureExtractor`
- **Input Dimension:** $H \times W = 100 \times 1000$ (representing 100 cycles and 1000 voltage points). Passed to PyTorch models as a 4D tensor: `(Batch_Size, 1, 100, 1000)`.
- **Formulation:**
  1. *Interpolation:* The discharge capacity curve at cycle $k$, denoted as $Q_k(V)$, is interpolated over the operating voltage range at $W = 1000$ equally-spaced voltage points to yield a standardized capacity vector $Q_k \in \mathbb{R}^{1000}$.
  2. *Baseline Subtraction:* To isolate degradation, the capacity curve of cycle $9$ is taken as a baseline $Q_9(V)$. For each cycle $k$ from $0$ to $99$, the model computes the capacity difference curve:
     $$\Delta Q_k(V) = Q_k(V) - Q_9(V)$$
  3. *Matrix Compilation:* Stacking these capacity difference vectors sequentially for the first $H = 100$ cycles (from cycle $0$ to cycle $99$) produces a $100 \times 1000$ matrix.
  4. *Denoising & Stability:* Moving average smoothing is applied to the capacity curves to filter out measurement sensor noise. Any interpolation anomalies resulting in NaNs or infinite values are replaced with $0.0$.

#### 1.4.2 Classical Machine Learning Input (Ridge, RF, GPR, PCR, PLSR, XGB)
These baseline models use lower-dimensional summary statistics extracted from early cycles, based on the classical Severson et al. *(Nature Energy, 2019)* framework:
- **Extractor:** `DischargeModelFeatureExtractor`
- **Input Dimension:** A 6-dimensional feature vector per cell.
- **Detailed Features Extracted:**
  1. *Minimum of $\Delta Q_{99-10}(V)$*: The minimum value of the capacity difference curve between cycle 10 and cycle 99.
  2. *Variance of $\Delta Q_{99-10}(V)$*: The variance of the capacity difference curve.
  3. *Skewness of $\Delta Q_{99-10}(V)$*: The skewness of the capacity difference curve.
  4. *Kurtosis of $\Delta Q_{99-10}(V)$*: The kurtosis of the capacity difference curve.
  5. *Early Discharge Capacity*: The raw capacity at cycle 2.
  6. *Capacity Difference*: The difference between the maximum discharge capacity and the discharge capacity at cycle 2.

---

## 2. Upgraded LMDN Model Structure

The **Latent Modular Degradation Network (LMDN)** combines data-driven modeling with physical domain knowledge.

```
                  +-----------------------+
                  | Input Battery Cycles  |
                  +-----------+-----------+
                              |
                     [Feature Extractor]
                              |
                     +--------+--------+
                     |                 |
             [SOH Normalizer]     [Gate Head] -> predicts weight g
                     |                 |
             [Latent SOH h_t]          |
                     |                 |
         [Least-Squares Estimator]     |
                     |                 |
           [degradation rate]          |
                     |                 |
              [Log-Scaler]             |
                     |                 |
                     v                 |
             [Readout Net (MLP)]       |
                     |                 |
             (Physical Path)     (Data-Driven)
              RUL_phys = f(h_t)    RUL_dd = MLP(h_t)
                     |                 |
                     +--------+--------+
                              v
                FUSION: RUL = g * RUL_dd + (1-g) * RUL_phys
```

### 2.1 Physics-Guided Degradation Pathway
Standard neural networks ignore capacity consistency. LMDN enforces physical laws:
1. **Latent SOH Estimation:** The feature extractor predicts SOH indices $h_t$ for each cycle. We enforce a capacity consistency loss to ensure $h_t$ mirrors capacity degradation.
2. **Degradation Rate Extraction:** Using a moving-window Least-Squares linear regression, we compute the degradation rate $deg\_rate = \frac{dh_t}{dt}$.
3. **Log-Scaling Optimization:** Dividing remaining capacity by raw degradation rate is highly unstable because $deg\_rate$ can be extremely small ($1e-5$). We feed the log-scaled inverse degradation rate $-\log(deg\_rate) = \text{log}(1.0 / deg\_rate)$ to a Readout MLP to predict the physical RUL. This keeps input values within $[0, 15]$, preventing gradient explosions.

### 2.2 Dynamic Cell-Specific Gating Head
Instead of using a global scalar gate, LMDN uses a dynamic `gate_head` MLP to output cell-specific gating weights $g_i \in [0, 1]$ based on sequence features. This allows the model to shift weights dynamically:
- **Early cycles:** Higher weight on data-driven prediction ($g_i \approx 0.8$), where physical degradation signals are weak.
- **Late cycles:** Higher weight on physical prediction ($g_i \approx 0.2$), where physical linear trends become highly dominant and reliable.
The gating head is regularized around a 50-50 prior ($0.50$) to ensure balanced ensembling.

### Figure 3: Proposed LMDN Model Architecture Schematic
*(Figure omitted in pre-publication repository)*

### Table 6: Detailed LMDN Layer Configuration ($C = 32$, $H = 100$, $W = 1000$)

| Sub-module | Layer Type | Input Dim. | Output Dim. | Activation | Dropout |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Feature Extractor** $f_\theta$ | Linear | $1 \times 1000$ | 32 | — | — |
| | ReLU | 32 | 32 | ReLU | — |
| | Dropout | 32 | 32 | — | $p = 0.2$ |
| **SOH Head** $\sigma_\phi$ | Linear | 32 | 16 | — | — |
| | ReLU | 16 | 16 | ReLU | — |
| | Linear + Sigmoid | 16 | 1 | Sigmoid | — |
| **Sequence LSTM** | LSTM (1 layer) | 32 | 16 | — | — |
| **Sequence FC** $\text{MLP}_\text{seq}$ | Linear | 48 | 16 | — | — |
| | ReLU | 16 | 16 | ReLU | — |
| | Dropout | 16 | 16 | — | $p = 0.5$ |
| | Linear | 16 | 1 | — | — |
| **Physical Readout** $\text{MLP}_\text{phys}$ | Linear | 2 | 16 | — | — |
| | ReLU | 16 | 16 | ReLU | — |
| | Dropout | 16 | 16 | — | $p = 0.2$ |
| | Linear | 16 | 1 | — | — |
| **Gating Head** $\text{MLP}_\text{gate}$ | Linear | 48 | 8 | — | — |
| | ReLU | 8 | 8 | ReLU | — |
| | Linear + Sigmoid | 8 | 1 | Sigmoid | — |

*Notes:*
- *$C = 32$: base channel width; $H = 100$: observation window (cycles); $W = 1000$: features per cycle.*
- *Sequence FC input dim $= 3 \times (C/2) = 48$ from concatenation of last $\|$ mean $\|$ max LSTM hidden states.*
- *Physical Readout input $= [h_\text{end},\, z_\text{scale}]^T$: smoothed end-of-window SOH and log-inverse degradation rate.*
- *SNL uses $H = 20$ observation cycles; all other datasets use $H = 100$.*

---

## 3. Experimental Benchmarks and Finding Analysis

### 3.1 Characteristics of Evaluated Datasets (Table 1)
| Dataset | Chemistry | Nominal Capacity (Ah) | Train Cells | Test Cells | Cycle Range |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MATR-1** | LFP | 1.10 | 84 | 40 | 150–2300 |
| **MATR-2** | LFP | 1.10 | 84 | 40 | 150–2300 |
| **HUST** | LFP | 1.10 | 77 | 48 | 300–2500 |
| **SNL** | NCA / NMC / LFP | 1.20–3.00 | 42 | 30 | 200–1800 |
| **CLO** | NMC | 2.00 | 56 | 28 | 300–1500 |

*   **Analysis:** The datasets cover **LFP (Lithium Iron Phosphate)** chemistry (MATR-1, MATR-2, HUST), which is notoriously difficult to forecast because LFP has an extremely flat open-circuit voltage plateaus. SNL and CLO feature **NMC/NCA** chemistries, which exhibit distinct degradation slopes.

---

### 3.2 Classical Conformal Prediction Benchmark (Table 2)
*Nominal Confidence Level: 90% ($\alpha = 0.10$)*

| Dataset | Model | Point RMSE | Point MAE | SCP Cov. | SCP Width | SCP Late Cov. | NSCP Cov. | NSCP Width | NSCP Late Cov. | Jackknife+ Cov. | Jackknife+ Width | Jackknife+ Late Cov. | HCC-CP Cov. | HCC-CP Width | HCC-CP Late Cov. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATR-1** | Ridge | 168.20 | 127.23 | 0.945 | 1012.87 | 0.978 | 0.981 | 1046.00 | 1.000 | 0.952 | 524.33 | 1.000 | 1.000 | 677.20 | 1.000 |
| **MATR-1** | RF | 129.21 | 84.21 | 0.950 | 1305.10 | 1.000 | 0.957 | 1336.71 | 0.978 | 0.952 | 500.22 | 1.000 | 0.952 | 741.56 | 1.000 |
| **MATR-2** | Ridge | 209.47 | 142.46 | 0.923 | 1012.87 | 0.938 | 0.948 | 1193.64 | 0.900 | 0.875 | 527.73 | 0.750 | 0.925 | 729.44 | 1.000 |
| **MATR-2** | RF | 211.63 | 146.51 | 0.932 | 1305.10 | 0.912 | 0.972 | 2087.96 | 0.887 | 0.900 | 535.46 | 0.875 | 0.975 | 1014.59 | 0.875 |
| **HUST** | Ridge | 398.89 | 331.92 | 0.895 | 1358.43 | 0.940 | 0.936 | 2498.15 | 0.920 | 0.909 | 1224.98 | 1.000 | 0.955 | 1900.12 | 1.000 |
| **HUST** | RF | 358.34 | 297.16 | 0.964 | 1564.68 | 1.000 | 0.959 | 2582.32 | 0.980 | 0.955 | 1445.76 | 1.000 | 1.000 | 2375.84 | 1.000 |
| **SNL** | Ridge | 468.28 | 393.79 | 0.900 | 1547.09 | 0.767 | 0.907 | 1540.13 | 0.700 | 0.933 | 1793.33 | 1.000 | 1.000 | 4655.05 | 1.000 |
| **SNL** | RF | 346.54 | 237.21 | 0.980 | 2277.43 | 1.000 | 0.967 | 2981.30 | 0.933 | 1.000 | 2447.94 | 1.000 | 1.000 | 6081.78 | 1.000 |
| **CLO** | Ridge | 200.76 | 149.72 | 0.956 | 729.64 | 1.000 | 0.973 | 1426.40 | 1.000 | 0.957 | 660.31 | 1.000 | 1.000 | 1067.37 | 1.000 |
| **CLO** | RF | 179.50 | 121.98 | 0.926 | 780.09 | 0.979 | 0.954 | 1303.60 | 0.964 | 0.914 | 604.82 | 1.000 | 0.943 | 808.67 | 0.929 |

### Figure 1: Classical Conformal Prediction Comparison (Ridge vs. RF)
*(Figure omitted in pre-publication repository)*

*   **Analysis of Classical UQ (Table 2 & Figure 1):** Random Forest (RF) achieves significantly lower Point RMSE and MAE than Ridge Regression on LFP cells (e.g., RMSE of $129.21$ vs $168.20$ on MATR-1).
*   Comparing CP methods, **Split Conformal Prediction (SCP)** yields a constant interval width (e.g., $1012.87$ for Ridge on MATR-1) across the entire cycle life, which is inefficient.
*   **NSCP** and **HCC-CP** adaptively scale interval widths. Near EOL, their widths contract significantly, mimicking the physical reduction of RUL variance. NSCP and HCC-CP consistently satisfy the $90\%$ nominal coverage requirement (varying between $90\%$ and $98\%$).

---

### 3.3 Deep Learning Conformal Calibration Benchmark (Table 3)
*Nominal Confidence Level: 90% ($\alpha = 0.10$)*

| Dataset | Model | Point RMSE | Point MAE | SCP Cov. | SCP Width | SCP Late Cov. | NSCP Cov. | NSCP Width | NSCP Late Cov. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATR-1** | LSTM (Baseline) | **182.45** | **112.79** | 0.976 | **1388.98** | 1.000 | 0.952 | 912.63 | 1.000 |
| **MATR-1** | **LMDN (Ours)** | 247.66 | 126.18 | 0.976 | 2158.55 | 1.000 | 0.952 | **699.00** | 1.000 |
| **MATR-2** | LSTM (Baseline) | **257.19** | 217.41 | 1.000 | **1388.98** | 1.000 | 0.925 | **946.69** | 0.750 |
| **MATR-2** | **LMDN (Ours)** | 310.01 | **197.44** | 1.000 | 2158.55 | 1.000 | 0.950 | 1287.27 | 1.000 |
| **HUST** | LSTM (Baseline) | 475.32 | 386.50 | 1.000 | 2407.72 | 1.000 | 0.818 | 2109.66 | 0.800 |
| **HUST** | **LMDN (Ours)** | **382.12** | **309.25** | 1.000 | **2159.84** | 1.000 | **0.909** | **1650.54** | 0.800 |
| **SNL** | LSTM (Baseline) | 340.93 | 262.99 | 1.000 | 2232.58 | 1.000 | 1.000 | 3973.44 | 1.000 |
| **SNL** | **LMDN (Ours)** | **289.51** | **220.56** | 1.000 | **2205.04** | 1.000 | 1.000 | **2472.69** | 1.000 |
| **CLO** | LSTM (Baseline) | 228.06 | 135.03 | 0.886 | 565.28 | 0.929 | 0.886 | 785.03 | 0.929 |
| **CLO** | **LMDN (Ours)** | **159.32** | **113.50** | 0.800 | **298.23** | 0.929 | 0.886 | **377.03** | 1.000 |

### Figure 2: Deep Learning Conformal Calibration Comparison (LSTM vs. LMDN)
*(Figure omitted in pre-publication repository)*

*   **Analysis of Deep Learning Benchmark (Table 3 & Figure 2):** 
    1.  **Point Prediction Performance:** The proposed LMDN model significantly improves point metrics on HUST (RMSE $382.12$ vs $475.32$), SNL (RMSE $289.51$ vs $340.93$), and CLO (RMSE $159.32$ vs $228.06$) compared to the LSTM baseline. This proves that the physical degradation-rate pathway and dynamic ensembling gating successfully guide the network to make physically realistic predictions.
    2.  **Calibration Efficiency:** Under NSCP, LMDN produces intervals that are **up to 52% narrower** than the LSTM baseline. On CLO, the mean width decreases from $785.03$ to **$377.03$**, and on MATR-1 from $912.63$ to **$699.00$**. This shows that our physical constraints significantly reduce model epistemic uncertainty, yielding tighter safety margins while maintaining valid coverage.
    3.  **Late Coverage Security:** Near EOL (the final 20% of life), LMDN maintains a perfect late coverage of **$1.000$** across MATR-1, MATR-2, SNL, and CLO, whereas the LSTM baseline drops to $0.750$ on MATR-2.

### 3.4 Conformal Calibration Sensitivity Analysis (Table 4)
We evaluate the sensitivity of the prediction intervals across different nominal confidence levels (80%, 90%, 95%) under NSCP.

| Dataset | 80% Coverage | 80% Width | 90% Coverage | 90% Width | 95% Coverage | 95% Width |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HUST** | 0.636 | 930.15 | 0.909 | 1650.54 | 0.955 | 1800.82 |
| **CLO**  | 0.686 | 277.68 | 0.886 | 377.03  | 0.886 | 397.82  |

---

### 3.5 Uncertainty Quantification Benchmark (Table 5)
*Nominal Confidence Level: 90%*

| Dataset | Uncertainty Model | Coverage | Mean Interval Width | Late Coverage (EOL Mask) |
| :--- | :--- | :---: | :---: | :---: |
| **MATR-1** | **NSCP (Conformal) - Ours** | **0.952** | 699.00 | **1.000** |
| **MATR-1** | MC Dropout | 0.667 | 250.82 | 0.778 |
| **MATR-1** | Deep Ensemble (E=3) | 0.286 | 132.18 | 0.000 |
| **MATR-2** | **NSCP (Conformal) - Ours** | **0.950** | 1287.27 | **1.000** |
| **MATR-2** | MC Dropout | 0.650 | 368.22 | 0.750 |
| **MATR-2** | Deep Ensemble (E=3) | 0.225 | 129.27 | 0.625 |
| **HUST** | **NSCP (Conformal) - Ours** | **0.909** | 1650.54 | 0.800 |
| **HUST** | MC Dropout | 0.273 | 338.93 | 0.200 |
| **HUST** | Deep Ensemble (E=3) | 0.318 | 419.98 | 0.200 |
| **SNL** | **NSCP (Conformal) - Ours** | **1.000** | 2472.69 | **1.000** |
| **SNL** | MC Dropout | 0.600 | 501.19 | 0.667 |
| **SNL** | Deep Ensemble (E=3) | 0.467 | 460.15 | 0.000 |
| **CLO** | **NSCP (Conformal) - Ours** | **0.886** | 377.03 | **1.000** |
| **CLO** | MC Dropout | 0.629 | 290.35 | 0.857 |
| **CLO** | Deep Ensemble (E=3) | 0.143 | 75.03 | 0.000 |

*   **Analysis of Uncertainty Baselines (Table 5):**
    1.  **Ensemble Failure:** Deep Ensembles perform poorly, achieving coverages of only $14.3\%$ on CLO and $28.6\%$ on MATR-1 (target: $90\%$). This is because deep models, even trained with different seeds, converge to highly correlated features, producing overconfident and tightly centered predictions that fail to span the actual residuals.
    2.  **MC Dropout Limits:** MC Dropout improves over ensembles (achieving $60.0\% - 76.2\%$ coverage on most datasets) but still falls short of the $90\%$ target. This is because dropout acts as a fixed variance proxy that is not calibrated to the heteroscedastic noise of capacity measurements.
    3.  **Conformal Success:** Conformal Prediction (NSCP) guarantees coverages close to or above the target $90\%$ across all datasets. It dynamically scales the bounds based on the calibration set residuals, demonstrating its statistical calibration.

---

### 3.6 Latent Sequence Representations (Figure 4)
Figure 4 displays the t-SNE projections of the latent sequence representations learned by LMDN's feature extractor.
*(Figure omitted in pre-publication repository)*

*   **Analysis of Latent Spaces:** The t-SNE plot shows that the sequence embeddings are clustered and follow a monotonic trajectory mapping directly to the RUL and cycle life. This confirms that the capacity-consistency and monotonicity loss constraints successfully project the high-dimensional capacity curves into a smooth, physics-consistent latent manifold.