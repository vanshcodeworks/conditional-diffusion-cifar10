import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, time):
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=time.device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)

class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, C, H, W = x.shape
        q = self.query(x).view(batch_size, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(batch_size, -1, H * W)
        v = self.value(x).view(batch_size, -1, H * W)

        scale = 1.0 / math.sqrt(self.channels // 8)
        attention = torch.bmm(q, k) * scale
        attention = F.softmax(attention, dim=-1)

        out = torch.bmm(v, attention.permute(0, 2, 1)).view(batch_size, C, H, W)
        return self.gamma * out + x

class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(32, out_ch)
        self.gn2 = nn.GroupNorm(32, out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, t_cond):
        h = self.relu(self.gn1(self.conv1(x)))
        h = h + self.time_mlp(t_cond)[:, :, None, None]
        return self.relu(self.gn2(self.conv2(h)))

class ConditionalUNet(nn.Module):
    def __init__(self, img_channels=3, base_ch=256, num_classes=10):
        super().__init__()
        time_emb_dim = base_ch * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_ch),
            nn.Linear(base_ch, time_emb_dim), nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.label_emb = nn.Embedding(num_classes + 1, time_emb_dim)

        self.down1 = Block(img_channels, base_ch, time_emb_dim)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = Block(base_ch, base_ch*2, time_emb_dim)
        self.pool2 = nn.MaxPool2d(2)
        self.bot1 = Block(base_ch*2, base_ch*2, time_emb_dim)
        self.attn1 = SelfAttention(base_ch*2)
        self.bot2 = Block(base_ch*2, base_ch*2, time_emb_dim)
        self.up1 = nn.ConvTranspose2d(base_ch*2, base_ch, 2, 2)
        self.up_block1 = Block(base_ch*3, base_ch, time_emb_dim)
        self.up2 = nn.ConvTranspose2d(base_ch, base_ch, 2, 2)
        self.up_block2 = Block(base_ch*2, base_ch, time_emb_dim)
        self.outc = nn.Conv2d(base_ch, img_channels, 1)

    def forward(self, x, t, labels):
        t_emb = self.time_mlp(t)
        c_emb = self.label_emb(labels)
        cond_emb = t_emb + c_emb

        x1 = self.down1(x, cond_emb)
        x2 = self.down2(self.pool1(x1), cond_emb)
        b = self.bot2(self.attn1(self.bot1(self.pool2(x2), cond_emb)), cond_emb)
        u1 = self.up_block1(torch.cat([self.up1(b), x2], dim=1), cond_emb)
        return self.outc(self.up_block2(torch.cat([self.up2(u1), x1], dim=1), cond_emb))