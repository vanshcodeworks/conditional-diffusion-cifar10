import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from modules import ConditionalUNet
from scheduler import DDPM_Scheduler

def sample_images_cfg(model_to_use, scheduler, class_label, guidance_scale=3.0, num_images=16, img_size=32, channels=3, device="cuda"):
    print(f"Sampling class '{class_label}' with CFG Scale {guidance_scale}...")
    with torch.no_grad():
        x = torch.randn((num_images, channels, img_size, img_size)).to(device)
        cond_labels = torch.full((num_images,), class_label, device=device, dtype=torch.long)
        uncond_labels = torch.full((num_images,), 10, device=device, dtype=torch.long) 

        for t in tqdm(reversed(range(scheduler.timesteps)), total=scheduler.timesteps, desc="Denoising"):
            t_batch = torch.full((num_images,), t, device=device, dtype=torch.long)

            noise_cond = model_to_use(x, t_batch, cond_labels)
            noise_uncond = model_to_use(x, t_batch, uncond_labels)
            predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

            alpha_t = scheduler.alphas[t]
            alpha_t_bar = scheduler.alphas_cumprod[t]
            beta_t = scheduler.betas[t]

            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)

            x = (1 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_t_bar)) * predicted_noise
            ) + torch.sqrt(beta_t) * noise

        return (x.clamp(-1, 1) + 1) / 2

def main():
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = ConditionalUNet().to(DEVICE)
    try:
        model.load_state_dict(torch.load("checkpoints/best_ema_diffusion.pth", map_location=DEVICE))
        print("Model weights loaded successfully.")
    except FileNotFoundError:
        print("Error: Could not find checkpoints/best_ema_diffusion.pth. Run train.py first.")
        return
        
    model.eval()
    scheduler = DDPM_Scheduler(device=DEVICE)

    # Config
    TARGET_CLASS = 5 # here change it for other classes rn 5  class is Dog
    GUIDANCE_SCALE = 3.0 

    generated_images = sample_images_cfg(model, scheduler, class_label=TARGET_CLASS, guidance_scale=GUIDANCE_SCALE, device=DEVICE)


    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle(f"Generated CIFAR-10 Class: {TARGET_CLASS}", fontsize=16)
    for i, ax in enumerate(axes.flatten()):
        img = generated_images[i].cpu().permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()