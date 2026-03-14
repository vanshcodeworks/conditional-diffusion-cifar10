# Conditional Diffusion Model for CIFAR-10

A PyTorch implementation of a Denoising Diffusion Probabilistic Model (DDPM) featuring Classifier-Free Guidance (CFG). This model is built from scratch and trained conditionally on the CIFAR-10 dataset to generate specific classes of images on demand.

Built by Vansh Goyal - [vanshcodeworks.com](https://vanshcodeworks.com)

## Architecture Details
* **Base Model:** U-Net Architecture
* **Conditioning:** Timestep embeddings fused with Class Label embeddings
* **Guidance:** Classifier-Free Guidance (10% drop rate during training)
* **Optimization:** Group Normalization, Scaled Dot-Product Attention, and Exponential Moving Average (EMA) weight tracking.

## Installation
```bash
git clone [https://github.com/vanshcodeworks/conditional-diffusion-cifar10.git](https://github.com/vanshcodeworks/conditional-diffusion-cifar10.git)
cd conditional-diffusion-cifar10
pip install -r requirements.txt