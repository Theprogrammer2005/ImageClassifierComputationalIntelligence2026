# Milestone 2 — Part A: Classification Evaluation & Hyperparameter Tuning Report

## 1. Experimental Protocol (Zero Test Leakage)
- **Dataset**: Fashion-MNIST (`51,000` train / `9,000` stratified val / `10,000` locked test), standardized strictly on train split statistics (`SEED=42`).
- **Model Family**: Pure-NumPy MLP (`TunableMLP`) with selectable activations (`relu`, `leaky_relu`, `tanh`, `gelu`), inverted Dropout, optional Label Smoothing CCE, Adam/AdamW optimizers, Cosine Annealing LR schedule, and Early Stopping.
- **Selection Discipline**: All architecture, activation, optimizer, LR, batch size, and regularization decisions (Stages 1–4) used the **9,000-sample Validation Set only**. The **10,000-sample Locked Test Set** was evaluated **once** at the end for final reporting.
- **Gradient Verification**: All forward/backward derivatives (4 activations, inverted dropout, label smoothing) verified numerically via central finite differences (`float64`, max relative error `< 5e-6`), plus exact bit-for-bit parity with Phase 1's `FixedBenchmarkMLP`.

## 2. Locked Test Set Comparison (Untuned Baselines vs. Tuned Champion)

| Run ID | Layers | Params | Act | Opt | LR | WD | BS | Drop | LS | Sched | Best Ep | Val Acc | Test Acc | Test Loss | Macro F1 | Train–Test Gap | Time (s) |
| :--- | :--- | ---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| baseline_small | `784-128-10` | 101,770 | `relu` | `Adam` | `0.0001` | `0` | 64 | 0.0 | 0.0 | `constant` | 19 | 89.34% | **87.98%** | 0.3438 | 0.8795 | +4.06% | 69.7 |
| baseline_medium | `784-256-128-10` | 235,146 | `relu` | `Adam` | `0.0001` | `0` | 64 | 0.0 | 0.0 | `constant` | 20 | 90.00% | **88.63%** | 0.3478 | 0.8866 | +7.11% | 143.6 |
| baseline_deep | `784-512-256-128-10` | 567,434 | `relu` | `Adam` | `0.0001` | `0` | 64 | 0.0 | 0.0 | `constant` | 17 | 90.21% | **88.65%** | 0.4095 | 0.8859 | +9.02% | 298.3 |
| **reg_best_ls005** | `784-512-256-128-10` | 567,434 | `gelu` | `AdamW` | `0.0001` | `0.05` | 64 | 0.2 | 0.05 | `cosine` | 32 | 90.91% | **89.69%** | 0.3248 | 0.8967 | +4.87% | 733.6 |

### Key Gain vs. Matching Untuned Baseline (`baseline_deep` → `reg_best_ls005`)
- **Locked Test Accuracy**: `88.65%` → **`89.69%`** (+1.04 percentage points)
- **Locked Test Loss**: `0.4095` → **`0.3248`** (-0.0847)
- **Macro F1-score**: `0.8859` → **`0.8967`** (+0.0108)
- **Train–Test Generalization Gap**: `+9.02%` → **`+4.87%`** (-4.15 pct pts)

## 3. Staged Validation Tuning Summary
- **Selected Activation (Stage 2)**: `gelu` (from `act_gelu`)
- **Selected Learning Rate (Stage 3a)**: `0.0001`
- **Selected Batch Size (Stage 3b)**: `64`
- **Stage 3c Optimizer Winner**: `Adam`
- **Champion Configuration (Stage 4)**: `reg_best_ls005`

See full stage CSVs in `tables/stage1_baselines.csv`, `stage2_activations.csv`, `stage3_opt_lr_bs.csv`, and `stage4_regularization.csv`.

## 4. Per-Class Test Metrics — Champion (`reg_best_ls005`)

| Class | Precision | Recall | F1-score | Baseline F1 | Δ F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| T-shirt/top | 0.8480 | 0.8480 | **0.8480** | 0.8381 | +0.0099 | 1000 |
| Trouser | 0.9939 | 0.9720 | **0.9828** | 0.9808 | +0.0020 | 1000 |
| Pullover | 0.8209 | 0.8250 | **0.8229** | 0.8038 | +0.0192 | 1000 |
| Dress | 0.8842 | 0.9160 | **0.8998** | 0.8848 | +0.0150 | 1000 |
| Coat | 0.8077 | 0.8400 | **0.8235** | 0.8152 | +0.0083 | 1000 |
| Sandal | 0.9767 | 0.9640 | **0.9703** | 0.9624 | +0.0079 | 1000 |
| Shirt | 0.7436 | 0.7020 | **0.7222** | 0.6975 | +0.0247 | 1000 |
| Sneaker | 0.9509 | 0.9680 | **0.9594** | 0.9543 | +0.0051 | 1000 |
| Bag | 0.9768 | 0.9690 | **0.9729** | 0.9644 | +0.0084 | 1000 |
| Ankle boot | 0.9650 | 0.9650 | **0.9650** | 0.9576 | +0.0074 | 1000 |

## 5. Top Misclassified Class Pairs (Locked Test Set)

| Rank | True Class | Predicted Class | Errors | Share of Total Errors (%) |
| :---: | :--- | :--- | ---: | :---: |
| 1 | Shirt | T-shirt/top | 115 | 11.15% |
| 2 | T-shirt/top | Shirt | 105 | 10.18% |
| 3 | Pullover | Coat | 95 | 9.21% |
| 4 | Shirt | Pullover | 79 | 7.66% |
| 5 | Coat | Pullover | 73 | 7.08% |
| 6 | Shirt | Coat | 67 | 6.50% |
| 7 | Coat | Shirt | 55 | 5.33% |
| 8 | Pullover | Shirt | 49 | 4.75% |
| 9 | Shirt | Dress | 30 | 2.91% |
| 10 | Coat | Dress | 30 | 2.91% |

## 6. Generated Figures (`plots/`)
- `plots/stage2_activations.png` — Validation loss & accuracy curves across ReLU, Leaky ReLU, Tanh, and GELU.
- `plots/stage3_4_tuning_ablations.png` — LR sweep, batch size, optimizer comparison, regularization overfitting gap, and Cosine LR / Label Smoothing ablations.
- `plots/before_vs_after_curves.png` — Train vs. Validation curves comparing matching untuned baseline vs. tuned champion.
- `plots/confusion_matrix_tuned.png` — Raw counts and row-normalized (%) confusion matrices on the locked test set.
- `plots/per_class_metrics.png` — Per-class Precision, Recall, and F1-score bar chart.
- `plots/misclassified_samples.png` — Top-15 highest-confidence misclassified test images reconstructed to 28×28 grayscale.
