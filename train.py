import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import copy
import os

# Import from our custom modules
from modules import ConditionalUNet
from scheduler import DDPM_Scheduler

# Configuration
torch.backends.cudnn.benchmark = True
BATCH_SIZE = 512
TIMESTEPS = 1000
LR = 2e-4
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMA_BETA = 0.995

def update_ema(ema_model, model, beta):
    with torch.no_grad():
        for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(beta).add_(model_param.data, alpha=1 - beta)
        for ema_buffer, model_buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(model_buffer)

def main():
    print(f"Starting Conditional Training on {DEVICE}...")
    os.makedirs("checkpoints", exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, pin_memory=True, num_workers=2, prefetch_factor=2)

    model = ConditionalUNet().to(DEVICE)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
    scheduler = DDPM_Scheduler(timesteps=TIMESTEPS, device=DEVICE)
    scaler = torch.amp.GradScaler('cuda')
    loss_fn = nn.MSELoss()

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        epoch_loss = 0.0

        for batch_idx, (images, labels) in enumerate(progress_bar):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # CFG Drop Logic
            prob = torch.rand(labels.shape[0], device=DEVICE)
            null_labels = torch.where(prob < 0.1, torch.full_like(labels, 10), labels)

            t = torch.randint(0, TIMESTEPS, (images.shape[0],), device=DEVICE).long()
            noisy_images, actual_noise = scheduler.add_noise(images, t)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                predicted_noise = model(noisy_images, t, null_labels)
                loss = loss_fn(predicted_noise, actual_noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            update_ema(ema_model, model, EMA_BETA)
            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = epoch_loss / len(dataloader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(ema_model.state_dict(), "checkpoints/best_ema_diffusion.pth")
            print(f"\n=> New best model saved with loss {best_loss:.5f}")

if __name__ == "__main__":
    main()