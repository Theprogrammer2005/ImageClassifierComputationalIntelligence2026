# Milestone 2 — Part B.2 (Person 4): Variational Autoencoder (VAE)

## 1. Architecture & Probabilistic Formulation
- **Framework & Integration**: Pure-NumPy implementation (`vae_model.py`) adhering to the repository's `params` / `grads` contract and reusing `optimizers.implementations.AdamStrategy` and the locked `processed_data/fashion-mnist_splits.npz` partitions (`51,000` train / `9,000` val / `10,000` locked test, inverted to `[0, 1]` pixel space).
- **Encoder**: `784 → 256 (ReLU) → 128 (ReLU)` branching into parallel linear heads for posterior mean $\mu \in \mathbb{R}^K$ and log-variance $\log \sigma^2 \in \mathbb{R}^K$ (He Normal hidden init; Xavier Normal head init).
- **Reparameterization Trick**: $z = \mu + \exp(0.5 \log \sigma^2) \odot \varepsilon$, where $\varepsilon \sim \mathcal{N}(0, I)$, enabling analytical gradient flow through stochastic latent sampling (verified via `float64` central finite differences to `1.67e-7` max relative error in `test_vae_gradients.py`).
- **Decoder**: Symmetric `K → 128 (ReLU) → 256 (ReLU) → 784 (Sigmoid)` reconstructing $\hat{x} \in (0, 1)^{784}$.
- **ELBO Objective**:
  $$\mathcal{L}_{\text{VAE}}(x) = \underbrace{-\sum_{j=1}^{784}\left[x_j \log \hat{x}_j + (1-x_j)\log(1-\hat{x}_j)\right]}_{\mathcal{L}_{\text{recon}} \text{ (pixel-summed BCE)}} + \beta \underbrace{\left(-\frac{1}{2}\sum_{k=1}^{K}\left(1 + \log \sigma_k^2 - \mu_k^2 - \sigma_k^2\right)\right)}_{\mathcal{L}_{\text{KL}}}$$
- **Matched Standard AE Baseline**: Identical `784 → 256 → 128 → K → 128 → 256 → 784` deterministic architecture (`StandardAutoencoder`) trained under the exact same seed, mini-batch sequence, optimizer, and BCE reconstruction loss without variance/KL regularization.

## 2. Hyperparameters

| Hyperparameter | Value |
| :--- | :--- |
| Dataset Splits | Fashion-MNIST (`51,000` train / `9,000` val / `10,000` locked test, `[0, 1]` pixels) |
| Backbone Hidden Dims | Encoder `(256, 128)` / Decoder `(128, 256)`, ReLU activations |
| Latent Dimensions Swept ($K$) | `[2, 8, 16, 64]` |
| Optimizer & Schedule | `AdamStrategy` (`lr = 0.0015` → `0.00015` cosine decay, $\beta_1=0.9, \beta_2=0.999$) |
| Batch Size / Epochs / $\beta$ | `256` / `25` epochs / $\beta = 1$ (`SEED = 42`) |

## 3. Locked Test Set Results (`10,000` Samples)

| Model | Latent Dim ($K$) | Params | Best Ep | Total Loss (ELBO) ↓ | Recon BCE ↓ | KL Loss | Pixel MSE ↓ | PSNR (dB) ↑ | Active Units | Latent Std | Prior NN-MSE ↓ |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AE** | `2` | 469,010 | 25 | 251.08 | 251.08 | — | 0.0263 | 15.80 | 2/2 | 2.40 | 0.0114 |
| **VAE** | `2` | 469,268 | 24 | 258.87 | 252.43 | 6.44 | 0.0264 | 15.79 | 2/2 | 1.13 | 0.0112 |
| **AE** | `8` | 470,552 | 25 | 223.02 | 223.02 | — | 0.0139 | 18.57 | 8/8 | 1.75 | 0.0427 |
| **VAE** | `8` | 471,584 | 25 | 241.47 | 227.59 | 13.88 | 0.0142 | 18.48 | 8/8 | 0.99 | 0.0203 |
| **AE** | `16` | 472,608 | 25 | 217.26 | 217.26 | — | 0.0112 | 19.49 | 16/16 | 1.43 | 0.0496 |
| **VAE** | `16` | 474,672 | 25 | 241.95 | 226.95 | 15.00 | 0.0137 | 18.65 | 10/16 | 0.63 | 0.0204 |
| **AE** | `64` | 484,944 | 25 | 212.03 | 212.03 | — | 0.0088 | 20.57 | 64/64 | 1.05 | 0.0425 |
| **VAE** | `64` | 493,200 | 25 | 242.20 | 229.54 | 12.66 | 0.0152 | 18.17 | 7/64 | 0.14 | 0.0175 |

## 4. Key Findings

### A. Latent Dimension Trade-offs (`z ∈ {2, 8, 16, 64}`)
- **Tight Bottleneck (`z = 2`)**: High compression forces all 10 garment categories onto a 2D plane (`Recon BCE = 252.43`, `MSE = 0.0264`, `KL = 6.44`), yielding smooth class-averaged prototypes while enabling direct 2D manifold visualization (`plots/latent_space_2d_and_manifold.png`).
- **Balanced Sweet Spot (`z = 8`)**: Achieves the best overall test ELBO (`241.47` nats; `PSNR = 18.48 dB`) with `8/8` active latent dimensions and crisp, diverse prior samples (`Prior NN-MSE = 0.0203`).
- **High Capacity & Posterior Collapse (`z = 64`)**: While nominal capacity quadruples from 16 to 64, only **`7/64`** latent dimensions remain active (`Var(μ_k) > 0.01`). Excess dimensions collapse onto the unit Gaussian prior ($\mu_k \approx 0, \sigma_k \approx 1, \text{KL}_k \approx 0$), keeping total KL bounded (`12.66` nats) and preventing overfitting (`Recon BCE = 226.95`).

### B. Variational Autoencoder (VAE) vs. Standard Autoencoder (AE)
- **Reconstruction Sharpness**: Without KL pressure or sampling noise, `Standard AE (z=16)` attains slightly lower reconstruction error (`Recon BCE = 217.26`, `PSNR = 19.49 dB`) than `VAE (z=16)` (`Recon BCE = 226.95`, `PSNR = 18.65 dB`), which exhibits mild stochastic smoothing around fine textures.
- **Generative Prior Sampling ($z \sim \mathcal{N}(0, I)$)**: Standard AE spreads latent codes to an unregularized scale (`Latent Std = 1.43` vs. VAE's `0.63`) with low-density holes between classes. Consequently, decoding $z \sim \mathcal{N}(0, I)$ through Standard AE produces fragmented off-manifold artifacts (`Prior NN-MSE = 0.0496`), whereas VAE consistently synthesizes realistic, diverse Fashion-MNIST garments (`Prior NN-MSE = 0.0204`; see `plots/ae_vs_vae_prior_sampling.png`).
- **Latent Continuity & Interpolation**: Linearly interpolating between distinct garment classes (`plots/ae_vs_vae_interpolation.png`) transitions smoothly through plausible intermediate silhouettes in VAE, whereas Standard AE midpoints pass through unpopulated regions with ghosted superpositions.

## 5. Deliverables Index (`results/vae/`)
- `vae_model.py` — Pure-NumPy `VariationalAutoencoder` & matched `StandardAutoencoder` + `[0, 1]` split loader.
- `run_experiments.py` — End-to-end training, test evaluation, prior sampling, and figure/report generator.
- `test_vae_gradients.py` — Analytical vs. numerical finite-difference gradient verification.
- `tables/experiment_summary.csv` & `.json` — Locked test metrics across all models and latent dimensions.
- `logs/` — Per-epoch training/validation CSV & JSON telemetry for every VAE and AE run.
- `plots/training_loss_curves.png` — Total ELBO, Reconstruction BCE, and KL-Divergence learning curves.
- `plots/latent_dim_tradeoffs.png` — Loss decomposition, active latent units, PSNR, and prior realism across $K$.
- `plots/generated_samples_by_latent_dim.png` — Side-by-side generated samples $z \sim \mathcal{N}(0, I)$ for $K \in \{2, 8, 16, 64\}$.
- `plots/vae_z16_generated_grid.png` — 64-sample generated image grid from `VAE (z=16)`.
- `plots/ae_vs_vae_reconstructions.png` — 10-class test reconstructions comparing AE vs. VAE.
- `plots/ae_vs_vae_prior_sampling.png` — Direct AE vs. VAE generation from identical $z \sim \mathcal{N}(0, I)$ vectors.
- `plots/latent_space_2d_and_manifold.png` — 2D AE vs. VAE latent scatter + decoded `15×15` VAE manifold.
- `plots/ae_vs_vae_interpolation.png` — Cross-class latent space interpolations (AE vs. VAE).
