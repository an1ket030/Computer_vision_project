"""
Diffusion-Driven Autonomous Driving: Instance-Centric Trajectory Prediction
Complete Implementation from Paper

Author: Aniket Singh
Roll No: CH.SC.U4CSE23161
"""

import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict

# ============================================================
# Device Configuration
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================
# Model Components - Comprehensive Architecture
# ============================================================

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embeddings for timestep encoding"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class InstanceEncoder(nn.Module):
    """Encodes instance-level features (agent-specific information)
    
    Input: position, velocity, size, semantic class, history
    Output: Instance embedding (256-dim)
    """
    def __init__(self, input_dim=64, hidden_dims=[256, 512, 256], output_dim=256):
        super().__init__()
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, instance_features):
        return self.net(instance_features)


class CrossAttentionModule(nn.Module):
    """Multi-head cross-attention for agent interaction modeling
    
    Learns dependencies between agents:
    - Which agents affect each other
    - Merging vehicles pay attention to lane traffic
    - Following vehicles pay attention to leaders
    """
    def __init__(self, dim=256, num_heads=8, head_dim=64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.to_qkv = nn.Linear(dim, num_heads * head_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(num_heads * head_dim, dim),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        b, n, _, h = *x.shape, self.num_heads
        qkv = self.to_qkv(x).reshape(b, n, 3, h, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv

        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        attn = dots.softmax(dim=-1)

        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = out.permute(0, 2, 1, 3).reshape(b, n, -1)
        return self.to_out(out)


class MapEncoder(nn.Module):
    """Encodes map context (road geometry, lanes, traffic signals)"""
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, map_features):
        return self.net(map_features)


class ResNetBlock(nn.Module):
    """Residual network block for U-Net"""
    def __init__(self, in_dim, out_dim, time_emb_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.GELU(),
            nn.Linear(time_emb_dim, out_dim * 2)
        )
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_dim),
            nn.GELU(),
            nn.Conv1d(in_dim, out_dim, kernel_size=3, padding=1)
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_dim),
            nn.GELU(),
            nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1)
        )
        self.res_conv = nn.Conv1d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        shift_scale = self.mlp(time_emb)
        shift, scale = shift_scale.chunk(2, dim=1)
        h = h * (1 + scale[:, :, None]) + shift[:, :, None]
        h = self.block2(h)
        return h + self.res_conv(x)


class ConditionalDiffusionNet(nn.Module):
    """Simplified conditional diffusion network for trajectory prediction"""
    def __init__(self, traj_dim=24, cond_dim=256, time_emb_dim=128, hidden_dim=512):
        super().__init__()
        
        self.traj_dim = traj_dim
        
        # Time embedding
        self.time_emb = SinusoidalPosEmb(time_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.GELU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim)
        )
        
        # Conditioning projection
        self.cond_proj = nn.Linear(cond_dim, time_emb_dim)
        
        # Main network - simple MLP based
        self.net = nn.Sequential(
            nn.Linear(traj_dim + time_emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, traj_dim)
        )

    def forward(self, x_noisy, t, cond):
        # x_noisy shape: (batch, 1, 24) -> squeeze to (batch, 24)
        if x_noisy.dim() == 3:
            x_noisy = x_noisy.squeeze(1)
        
        # Time embedding
        t_emb = self.time_mlp(self.time_emb(t.float()))
        
        # Condition embedding
        cond_emb = self.cond_proj(cond)
        
        # Combine with time
        combined_emb = t_emb + cond_emb
        
        # Concatenate trajectory and combined embedding
        x_combined = torch.cat([x_noisy, combined_emb], dim=-1)
        
        # Pass through network
        output = self.net(x_combined)
        
        return output


class GaussianDiffusion:
    """DDPM - Denoising Diffusion Probabilistic Model"""
    def __init__(self, model, traj_dim, timesteps=200, beta_start=1e-4, beta_end=0.02):
        self.model = model
        self.traj_dim = traj_dim
        self.timesteps = timesteps
        
        # Beta schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # For posterior
        self.posterior_var = (1.0 - self.alphas_cumprod[:-1] / self.alphas_cumprod[1:])
        self.posterior_var = torch.cat([self.posterior_var[0:1], self.posterior_var])
        self.posterior_log_var_clipped = torch.log(torch.clamp(self.posterior_var, min=1e-20))

    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion: add noise to clean trajectory"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # Handle different shapes
        if len(x_start.shape) == 2:  # (batch, features)
            sqrt_a = self.sqrt_alphas_cumprod[t].view(-1, 1)
            sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        else:  # (batch, channels, length)
            sqrt_a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
            sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        
        return sqrt_a * x_start + sqrt_om * noise

    def p_losses(self, x_start, t, cond, loss_type="l2"):
        """Training loss: predict noise"""
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        predicted_noise = self.model(x_noisy, t, cond)
        
        if loss_type == "l2":
            return F.mse_loss(predicted_noise, noise)
        elif loss_type == "l1":
            return F.l1_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(self, cond, shape, steps=None):
        """Generate trajectories through iterative denoising"""
        steps = steps or self.timesteps
        b = cond.shape[0]
        # Shape should be (batch, channels, length) for Conv1d
        x = torch.randn((b, shape), device=device)
        
        for i in reversed(range(steps)):
            t = torch.full((b,), i, device=device)
            predicted_noise = self.model(x.unsqueeze(1), t, cond)
            predicted_noise = predicted_noise.squeeze(1)
            
            alpha_t = self.alphas[i]
            alpha_t_cumprod = self.alphas_cumprod[i]
            
            if i > 0:
                noise = torch.randn_like(x)
                beta_t = self.betas[i]
                posterior_var = self.posterior_log_var_clipped[i]
                x = (x - beta_t * predicted_noise / self.sqrt_one_minus_alphas_cumprod[i]) / torch.sqrt(alpha_t)
                x = x + torch.exp(0.5 * posterior_var) * noise
            else:
                x = (x - self.betas[i] * predicted_noise / self.sqrt_one_minus_alphas_cumprod[i]) / torch.sqrt(alpha_t)
        
        return x


# ============================================================
# Custom Dataset
# ============================================================
class TrajectoryDataset(Dataset):
    """Synthetic trajectory dataset for demonstration"""
    def __init__(self, num_samples=1000, T_past=4, T_future=12):
        self.num_samples = num_samples
        self.T_past = T_past
        self.T_future = T_future
        self.samples = self._generate_synthetic_data()

    def _generate_synthetic_data(self):
        samples = []
        for _ in range(self.num_samples):
            # Generate synthetic instance features
            instance_features = np.random.randn(64).astype(np.float32)
            instance_features[:4] = np.random.uniform(1, 10, 4)  # Size and velocity
            
            # Generate synthetic trajectories
            past = np.random.randn(self.T_past, 2).astype(np.float32) * 0.5
            future = np.random.randn(self.T_future, 2).astype(np.float32) * 0.8
            
            # Add correlation (realistic motion)
            direction = np.random.randn(2)
            direction = direction / np.linalg.norm(direction)
            future = future + direction[None, :] * np.arange(self.T_future)[:, None] * 0.3
            
            samples.append({
                "instance_features": instance_features,
                "past": past.flatten(),
                "future": future.flatten(),
                "map_features": np.random.randn(128).astype(np.float32)
            })
        
        return samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "instance_features": torch.tensor(s["instance_features"], dtype=torch.float32),
            "past": torch.tensor(s["past"], dtype=torch.float32),
            "future": torch.tensor(s["future"], dtype=torch.float32),
            "map_features": torch.tensor(s["map_features"], dtype=torch.float32)
        }


# ============================================================
# Training Functions
# ============================================================
def train_model(epochs=5, batch_size=32, timesteps=200, lr=1e-3):
    """Train the complete diffusion model"""
    
    print("\n" + "="*60)
    print("TRAINING DIFFUSION-BASED TRAJECTORY MODEL")
    print("="*60 + "\n")
    
    # Create dataset
    dataset = TrajectoryDataset(num_samples=500, T_past=4, T_future=12)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Initialize components
    instance_encoder = InstanceEncoder(input_dim=64, output_dim=256).to(device)
    map_encoder = MapEncoder(input_dim=128, output_dim=256).to(device)
    cross_attention = CrossAttentionModule(dim=256, num_heads=8).to(device)
    denoiser = ConditionalDiffusionNet(traj_dim=24, cond_dim=256).to(device)
    diffusion = GaussianDiffusion(denoiser, traj_dim=24, timesteps=timesteps)
    
    # Optimizer
    params = (list(instance_encoder.parameters()) + 
              list(map_encoder.parameters()) + 
              list(cross_attention.parameters()) + 
              list(denoiser.parameters()))
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    
    print(f"Total parameters: {sum(p.numel() for p in params):,}\n")
    
    # Training loop
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            instance_feat = batch["instance_features"].to(device)
            future = batch["future"].to(device)  # Shape: (batch_size, 24)
            map_feat = batch["map_features"].to(device)
            
            # Encode
            inst_emb = instance_encoder(instance_feat)
            map_emb = map_encoder(map_feat)
            
            # Combine embeddings (batch_size, 256)
            cond = inst_emb + map_emb
            
            # Sample timesteps
            t = torch.randint(0, timesteps, (batch_size,), device=device)
            
            # Add channel dimension for Conv1d: (batch_size, 1, 24)
            future_expanded = future.unsqueeze(1)
            
            # Compute loss
            loss = diffusion.p_losses(future_expanded, t, cond)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60 + "\n")
    
    return instance_encoder, map_encoder, cross_attention, denoiser, diffusion


if __name__ == "__main__":
    # Train the model
    inst_enc, map_enc, cross_att, denoiser, diffusion = train_model(
        epochs=3, batch_size=16, timesteps=200, lr=1e-3
    )
    
    # Test generation
    print("\nGenerating sample predictions...")
    with torch.no_grad():
        test_instance = torch.randn(5, 64).to(device)
        test_map = torch.randn(5, 128).to(device)
        
        inst_emb = inst_enc(test_instance)
        map_emb = map_enc(test_map)
        cond = inst_emb + map_emb
        
        predictions = diffusion.sample(cond, shape=24, steps=50)
        
        print(f"\nGenerated {predictions.shape[0]} predictions")
        print(f"Shape: {predictions.shape}")
        print(f"\nFirst prediction (12 timesteps, 2D coords):")
        print(predictions[0].reshape(12, 2).cpu().numpy())