# VAE-MLP-MNIST

A Multilayer Perceptron (MLP) Variational Autoencoder implemented from scratch in PyTorch, trained on MNIST. Includes a training/validation loop, FID-based quantitative evaluation, and visualizations of reconstructions and latent-space sampling. Serves as the baseline comparison against the convolutional VAE variant.

## Architecture

- **Encoder**: A single fully-connected layer (784 → 400) followed by separate linear heads producing the mean (μ) and log-variance (log σ²) of a 20-dimensional latent Gaussian distribution.
- **Decoder**: A fully-connected layer (20 → 400) followed by a final linear layer (400 → 784) with sigmoid activation, producing flattened pixel values in [0, 1].
- **Reparameterization trick**: z = μ + σ ⊙ ε, ε ~ N(0, I).
- **Loss (ELBO)**: Binary cross-entropy reconstruction loss + closed-form KL divergence regularizing the latent space toward N(0, I).
- Unlike the CNN-VAE, this model operates entirely on flattened 784-dimensional vectors and has no spatial/convolutional structure.

## Results

| Metric | Value |
|---|---|
| Final FID Score | **39.37** |
| Training epochs | 100 |
| Train / Val split | 80% / 20% (48,000 / 12,000 images) |
| Test set | 10,000 images (held out, used only for final FID) |
| Hardware | NVIDIA RTX 2080 |
| Optimizer | Adam, lr 1e-3, batch size 128 |
| Latent dimension | 20 |

For comparison, a CNN-based VAE under identical conditions achieved FID 21.31 (see [vae-cnn-mnist](https://github.com/RaniaMostafa0/VAE-CNN-MNIST)), and a DDPM achieved FID 5.48 (see [ddpm-mnist](https://github.com/RaniaMostafa0/ddpm-mnist)). The MLP's lack of spatial inductive bias (convolutions) results in the weakest reconstructions and samples of the three.

### Reconstructions
![Reconstructions](results/mlp_reconstructions.png)

### Generated Samples
![Generated](results/mlp_generated.png)

Samples drawn from the prior z ~ N(0, I) show more pronounced blurriness than the CNN-VAE, consistent with the MLP's reduced capacity to model spatial structure.

### Training Curve
![Loss](results/mlp_training_loss.png)

## Project Structure

- `model.py` — Encoder, Decoder, MLPVAE classes
- `train.py` — Training/validation loop
- `fid_score.py` — FID score computation
- `evaluate.py` — Visualizations (reconstructions, samples, loss curve)
- `results/` — Generated plots and metrics
- `best_mlp_vae_weights.pth` — Best checkpoint (lowest val loss)
- `final_mlp_vae_weights.pth` — Final epoch checkpoint
- `mlp_losses.json` — Per-epoch train/val loss history
- `requirements.txt` — Python dependencies

## Setup

```bash
# Clone the repository
git clone https://github.com/RaniaMostafa0/vae-mlp-mnist.git
cd vae-mlp-mnist

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install PyTorch with CUDA support (adjust cu121 to match your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

## Reproducing Results

```bash
# 1. Train the model (MNIST downloads automatically, 100 epochs)
python train.py
# Saves: best_mlp_vae_weights.pth, final_mlp_vae_weights.pth, mlp_losses.json

# 2. Compute FID score against the held-out test set
python fid_score.py
# Saves: results/mlp_fid_score.json
# Expected: FID ≈ 39.37

# 3. Generate visualizations (reconstructions, samples, loss curve)
python evaluate.py
# Saves: results/mlp_reconstructions.png, results/mlp_generated.png, results/mlp_training_loss.png
```

## Notes

- MNIST is downloaded automatically via `torchvision.datasets.MNIST` and excluded from version control (`.gitignore`).
- This repository is part of a broader comparative study of generative models on MNIST (MLP-VAE, CNN-VAE, and DDPM).
