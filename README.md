# 🎨 Conditional Diffusion Model with Classifier-Free Guidance (CFG)

> Built from scratch on CIFAR-10. No diffusers library. No shortcuts.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=flat-square&logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76b900?style=flat-square&logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## What Is This?

This is a fully hand-coded **DDPM (Denoising Diffusion Probabilistic Model)** with **Classifier-Free Guidance**, trained on CIFAR-10. I built every component from scratch to deeply understand how modern image generation actually works - no black-box diffusers pipeline.

You can generate images of any CIFAR-10 class (airplane, dog, ship, truck...) by conditioning the model at inference time, with a tunable guidance scale to control how strongly it follows the label.

---

## ✨ Key Features

- **DDPM noise scheduler** - linear beta schedule, 1000 timesteps
- **Conditional U-Net** - timestep + class label jointly injected into every block
- **Classifier-Free Guidance (CFG)** - 10% null-label dropout during training; dual forward pass at inference
- **EMA (Exponential Moving Average)** - smoothed model weights for stable, high-quality samples
- **Mixed precision training** - `torch.amp` + fused Adam for speed
- **Gradient clipping** - training stability at `max_norm=1.0`
- **Self-Attention bottleneck** - global context in the lowest-resolution feature map

---

## 🧠 How It Works

### The Core Idea

Diffusion models learn by doing the opposite of destruction. During training, we *add* Gaussian noise to images step by step until they become pure static. Then we train a neural network to *reverse* this process - to predict and remove the noise one step at a time.

```
Clean image  →→→  add noise T times  →→→  Pure noise
Pure noise   →→→  remove noise T times (learned)  →→→  Generated image
```

### The Forward Process (Training)

At any timestep `t`, we can jump directly to the noisy version of an image in one shot:

```
x_t = √ᾱₜ · x₀  +  √(1 − ᾱₜ) · ε,    ε ~ N(0, I)
```

Where `ᾱₜ` is the cumulative product of all alphas up to step `t`. At `t=0` the image is clean; at `t=1000` it's pure noise.

### The Network - Conditional U-Net

The U-Net takes `(noisy_image, timestep, class_label)` and predicts the noise `ε`.

```
Conditioning:
  t_emb  = SinusoidalEmbedding(t)  →  MLP  →  dim 1024
  c_emb  = nn.Embedding(11, 1024)[label]     (11 = 10 classes + 1 null)
  cond   = t_emb + c_emb

Architecture:
  Input (3×32×32)
    ↓  Down1: Block(3→256)  + MaxPool
    ↓  Down2: Block(256→512) + MaxPool
    ↓  Bottleneck: Block → SelfAttention → Block
    ↑  Up1: ConvTranspose + concat(skip2) → Block(768→256)
    ↑  Up2: ConvTranspose + concat(skip1) → Block(512→256)
    ↓  Output Conv(256→3)
```

Each `Block` injects the combined conditioning vector via a learned linear projection added to the feature map.

### Classifier-Free Guidance (CFG)

**During training:** 10% of the time, the class label is replaced with a special "null" token (index 10). This teaches the model to generate images both with and without class guidance - using the same network.

**During inference:** The model runs *twice* per step:

```python
noise_cond   = model(x_t, t, class_label)   # "draw a dog"
noise_uncond = model(x_t, t, null_label)    # "draw anything"

guided_noise = noise_uncond + scale * (noise_cond - noise_uncond)
```

The `scale` parameter (guidance scale) controls the strength:
- `scale = 1.0` → equivalent to pure conditional
- `scale = 3.0` → strong class fidelity (recommended)
- `scale > 7.0` → oversaturated, low diversity

### The Reverse Step

At each denoising step, we use the guided noise prediction to move from `x_t` to `x_{t-1}`:

```
x_{t-1} = (1/√αₜ) · (x_t  −  ((1−αₜ)/√(1−ᾱₜ)) · ε̂)  +  √βₜ · z

where z ~ N(0, I)  for t > 0,  else z = 0
```

The random noise `z` is added at every step except the last - this prevents the samples from collapsing to blurry averages.

### EMA - Why the Saved Model Is Not the Training Model

The training model's weights bounce around with every batch update. The EMA model keeps a slow-moving weighted average:

```
θ_ema  ←  0.995 · θ_ema  +  0.005 · θ_train
```

This gives much cleaner, more stable generated images. All checkpoints save the EMA model, not the training model.

---

## Setup & Usage

### Requirements

```bash
pip install torch torchvision tqdm matplotlib
```

### Train

```bash
python train.py
# Checkpoints saved to ./checkpoints/best_ema_diffusion.pth
# CIFAR-10 data auto-downloaded to ./data/
```

Key hyperparameters (top of `train.py`):

| Parameter | Value | Notes |
|-----------|-------|-------|
| `BATCH_SIZE` | 512 | Reduce if OOM |
| `TIMESTEPS` | 1000 | Standard DDPM |
| `LR` | 2e-4 | Adam, fused |
| `EMA_BETA` | 0.995 | Smoothing factor |
| `base_ch` | 256 | U-Net base channels |
| `EPOCHS` | 20 | ~6–8h on a single GPU |

### Generate

```python
# CIFAR-10 class indices:
# 0=Airplane  1=Automobile  2=Bird  3=Cat  4=Deer
# 5=Dog  6=Frog  7=Horse  8=Ship  9=Truck

generated = sample_images_cfg(
    ema_model,
    scheduler,
    class_label=5,       # Dog
    guidance_scale=3.0,  # Try 1.0–7.0
    num_images=16
)
```

---

## 📁 Project Structure

```
diffusion-cfg/
├── train.py           # Full training loop with CFG dropout
├── modules.py         # ConditionalUNet, SelfAttention, Block
├── scheduler.py       # DDPM noise scheduler
├── generate.py        # infrence 
├── checkpoints/
│   └── best_ema_diffusion.pth
├── data/              # Auto-downloaded CIFAR-10
└── README.md
```

---

## 📊 Results

Generated samples at `guidance_scale=3.0` after 20 epochs:

> ![alt text](image.png)

Tips for best results:
- Guidance scale `2.5–4.0` gives the best quality/diversity tradeoff
- EMA model always produces better samples than the raw training model
- Classes like `Ship` and `Automobile` tend to generate most clearly (strong low-frequency structure)
- Classes like `Bird` and `Cat` are harder (high-frequency detail)

---

## 📚 References & Further Reading

- [Denoising Diffusion Probabilistic Models - Ho et al. 2020](https://arxiv.org/abs/2006.11239)
- [Classifier-Free Diffusion Guidance - Ho & Salimans 2022](https://arxiv.org/abs/2207.12598)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)

---

## 🙋 About

Built by **Vansh** - self-taught ML hobbyist. Follow my work at [vanshcodeworks.com](https://vanshcodeworks.com).

If this helped you understand diffusion models, a ⭐ on the repo goes a long way!

---

*MIT License - use freely, learn deeply.*