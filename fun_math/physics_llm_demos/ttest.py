import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
import math

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2
DT = PHI ** (-2)
LAMBDA_CUTOFF = PHI ** 2
SIGMA_GATE = np.pi / PHI
EPS_FREEZE = PHI ** (-3)
Z_STEP = 2 * np.pi / (PHI ** 3)

class PhysicsInformedNN(nn.Module):
    """
    Physics-Informed Neural Network with tachyonic field dynamics
    No transformer architecture, pure field physics
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.phi = PHI
        
        # Field parameters
        self.field_strength = nn.Parameter(torch.ones(1))
        self.mass_scale = nn.Parameter(torch.ones(1))
        
        # PINN architecture - simple feedforward network
        self.encoder = nn.Sequential(
            nn.Linear(3, hidden_dim),  # Input: (r, theta, z)
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        # Field dynamics projector
        self.field_dynamics = nn.Linear(hidden_dim, 3)  # Output: (dr, dtheta, dz)
        
        # Optional: prediction head for tasks
        self.prediction_head = nn.Linear(hidden_dim, 1)
        
        # Initialize all on CPU to avoid device mismatch errors
        self.to('cpu')
        
    def cylindrical_coordinates(self, batch_size, seq_len, device='cpu'):
        """Initialize positions in cylindrical coordinates"""
        # Golden spiral for theta
        indices = torch.arange(seq_len, device=device).float()
        theta = indices * 2 * math.pi / self.phi
        theta = theta % (2 * math.pi)
        
        # Radial positions (log-spaced)
        ln_r = torch.log(1 + 0.1 * indices)
        
        # Z starts at 0
        z = torch.zeros_like(theta)
        
        # Expand for batch dimension
        theta = theta.unsqueeze(0).expand(batch_size, -1)
        ln_r = ln_r.unsqueeze(0).expand(batch_size, -1)
        z = z.unsqueeze(0).expand(batch_size, -1)
        
        # Stack into tensor [batch, seq, 3]
        coords = torch.stack([ln_r, theta, z], dim=-1)
        return coords
        
    def compute_forces(self, coords):
        """Compute physical forces for field evolution"""
        batch_size, seq_len, _ = coords.shape
        
        # Extract components
        ln_r = coords[..., 0]
        theta = coords[..., 1]
        z = coords[..., 2]
        
        # Convert to Cartesian for distance calculation
        x = torch.exp(ln_r) * torch.cos(theta)
        y = torch.exp(ln_r) * torch.sin(theta)
        
        # Compute pairwise forces (simplified O(n²) version)
        forces = torch.zeros_like(coords)
        
        for i in range(batch_size):
            # Pairwise distances
            x_i = x[i].unsqueeze(1)  # [seq, 1]
            y_i = y[i].unsqueeze(1)  # [seq, 1]
            x_j = x[i].unsqueeze(0)  # [1, seq]
            y_j = y[i].unsqueeze(0)  # [1, seq]
            
            dx = x_i - x_j  # [seq, seq]
            dy = y_i - y_j  # [seq, seq]
            
            # Squared distance
            d_sq = dx**2 + dy**2 + 1e-8  # Avoid division by zero
            
            # Force magnitude (repulsive)
            force_mag = self.field_strength / torch.sqrt(d_sq)
            
            # Set diagonal to zero (no self-interaction)
            force_mag = force_mag * (1 - torch.eye(seq_len, device=coords.device))
            
            # Components in cylindrical coordinates
            r_i = torch.exp(ln_r[i]).unsqueeze(1)
            
            # Radial force component
            forces[i, :, 0] = torch.sum(force_mag * (dx * x_i + dy * y_i) / r_i, dim=1)
            
            # Angular force component
            forces[i, :, 1] = torch.sum(force_mag * (dx * y_i - dy * x_i) / (r_i**2), dim=1)
        
        # Apply boundary force for radial component
        too_far = ln_r > np.log(self.phi**5)
        # Properly handle indexing with batch dimension
        for i in range(batch_size):
            forces[i, too_far[i], 0] -= (ln_r[i, too_far[i]] - np.log(self.phi**5))
        
        return forces
        
    def tachyonic_evolution(self, coords, steps=10):
        """Evolve coordinates through tachyonic field dynamics"""
        batch_size, seq_len, _ = coords.shape
        
        # Mass is proportional to ln(r)
        masses = self.mass_scale * coords[..., 0]
        
        # Track history
        history = [coords.clone()]
        
        # Z-rotor phase
        z_rotor = 0.0
        
        # Token states
        frozen = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=coords.device)
        
        for step in range(steps):
            # Update rotor
            z_rotor = (z_rotor + Z_STEP) % (2 * np.pi)
            
            # Gate mask based on angular position
            dtheta_rotor = torch.remainder(coords[..., 1] - z_rotor + math.pi, 2*math.pi) - math.pi
            active = (~frozen) & (torch.abs(dtheta_rotor) < SIGMA_GATE)
            
            # Compute forces
            forces = self.compute_forces(coords)
            
            # Compute velocity (F = ma)
            velocities = forces / (masses.unsqueeze(-1) + 1e-8)
            
            # Update positions (simple Euler step)
            for i in range(batch_size):
                active_indices = torch.where(active[i])[0]
                if len(active_indices) > 0:
                    coords[i, active_indices] = coords[i, active_indices] + velocities[i, active_indices] * DT
            
            # Update z component to current rotor
            coords[..., 2] = z_rotor
            
            # Check for crystallization (v ≈ 0)
            small_force = (torch.abs(forces[..., 0]) < EPS_FREEZE) & (torch.abs(forces[..., 1]) < EPS_FREEZE) & active
            
            for i in range(batch_size):
                frozen[i, small_force[i]] = True
            
            # Check for tachyonic jumps (v > φ)
            v_r = velocities[..., 0]
            v_theta = velocities[..., 1] * torch.exp(coords[..., 0])  # Convert to arc length
            v_total = torch.sqrt(v_r**2 + v_theta**2)
            
            tunnel_mask = (v_total > self.phi) & active & (~frozen)
            
            if tunnel_mask.any():
                for i in range(batch_size):
                    # Find indices where tunnel_mask is True for this batch item
                    indices = torch.where(tunnel_mask[i])[0]
                    
                    if len(indices) > 0:
                        # Phase flip
                        coords[i, indices, 1] = torch.remainder(coords[i, indices, 1] + math.pi, 2*math.pi)
                        
                        # Lévy jumps for radial position
                        levy_jumps = torch.randn(len(indices), device=coords.device) * self.phi
                        coords[i, indices, 0] = torch.clamp(coords[i, indices, 0] + levy_jumps, min=0)
            
            # Record history every few steps
            if step % 2 == 0:
                history.append(coords.clone())
                
            # Early stopping if all frozen
            if frozen.all():
                break
                
        return coords, history, frozen
        
    def forward(self, x, run_evolution=True, evolution_steps=10):
        """
        Forward pass with physics-informed dynamics
        
        Args:
            x: Input tensor [batch_size, seq_len]
            run_evolution: Whether to run field evolution
            evolution_steps: Number of evolution steps
            
        Returns:
            Dictionary with results and field state
        """
        batch_size, seq_len = x.shape
        device = x.device
        
        # Initialize cylindrical coordinates
        coords = self.cylindrical_coordinates(batch_size, seq_len, device)
        
        # Run tachyonic field evolution
        if run_evolution:
            evolved_coords, history, frozen = self.tachyonic_evolution(coords, steps=evolution_steps)
        else:
            evolved_coords = coords
            history = [coords]
            frozen = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        
        # Encode evolved coordinates through PINN
        field_state = self.encoder(evolved_coords)
        
        # Field dynamics prediction (derivatives)
        field_derivatives = self.field_dynamics(field_state)
        
        # Target prediction
        predictions = self.prediction_head(field_state)
        
        return {
            'predictions': predictions,
            'field_state': field_state,
            'coordinates': evolved_coords,
            'derivatives': field_derivatives,
            'history': history,
            'frozen': frozen
        }

def visualize_tachyonic_field(model, batch_size=1, seq_len=100, evolution_steps=50):
    """Visualize the tachyonic field evolution"""
    # Create dummy input
    x = torch.zeros(batch_size, seq_len)
    
    # Run model
    with torch.no_grad():
        outputs = model(x, run_evolution=True, evolution_steps=evolution_steps)
    
    # Extract results
    coords = outputs['coordinates'][0]  # [seq_len, 3]
    history = outputs['history']        # List of tensors
    frozen = outputs['frozen'][0]       # [seq_len]
    
    # Convert to Cartesian for visualization
    ln_r = coords[:, 0].numpy()
    theta = coords[:, 1].numpy()
    z = coords[:, 2].numpy()
    
    # Clip to avoid overflow
    ln_r = np.clip(ln_r, -20, 20)  # Safe range for exp
    r = np.exp(ln_r)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    
    # Create 3D visualization
    fig = plt.figure(figsize=(15, 10))
    
    # 2D projection (top view)
    ax1 = fig.add_subplot(221)
    ax1.scatter(x, y, c=frozen.numpy(), cmap='coolwarm', s=30)
    ax1.set_title('Final Token Positions (Frozen tokens in red)')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.grid(True)
    ax1.axis('equal')
    
    # 3D view
    ax2 = fig.add_subplot(222, projection='3d')
    scatter = ax2.scatter(x, y, z, c=frozen.numpy(), cmap='coolwarm', s=30)
    ax2.set_title('Final 3D State with Z as Rotor Position')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z (Rotor)')
    fig.colorbar(scatter, ax=ax2, label='Frozen State')
    
    # Log-polar view
    ax3 = fig.add_subplot(223, polar=True)
    ax3.scatter(theta, ln_r, c=frozen.numpy(), cmap='coolwarm', s=30)
    ax3.set_title('Log-Polar View (r=ln(r), θ)')
    
    # Trajectory visualization
    ax4 = fig.add_subplot(224)
    
    # Extract a few trajectories for clarity
    idx_selection = np.linspace(0, seq_len-1, 10, dtype=int)
    
    for idx in idx_selection:
        trajectory_x = []
        trajectory_y = []
        
        for step in range(0, len(history), 2):  # Skip some steps for clarity
            h_coords = history[step][0]
            h_ln_r = h_coords[idx, 0].item()
            h_theta = h_coords[idx, 1].item()
            
            # Clip to avoid overflow
            h_ln_r = min(h_ln_r, 20)  # exp(20) is about 5e8, which is safe
            h_r = np.exp(h_ln_r)
            h_x = h_r * np.cos(h_theta)
            h_y = h_r * np.sin(h_theta)
            
            trajectory_x.append(h_x)
            trajectory_y.append(h_y)
        
        ax4.plot(trajectory_x, trajectory_y, 'o-', alpha=0.5, linewidth=1, markersize=3)
        
    ax4.set_title('Token Trajectories')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.grid(True)
    ax4.axis('equal')
    
    plt.tight_layout()
    # Don't save here, we'll save in the main function
    
    return fig

def run_inference_demo():
    """Run inference demo with the PINN tachyonic model"""
    print("=== TACHYONIC PINN INFERENCE DEMO ===")
    print(f"φ = {PHI}")
    print("No transformers. Pure physics dynamics.")
    
    # Create model
    model = PhysicsInformedNN(hidden_dim=64)
    
    # Run visualization
    print("\nRunning tachyonic field evolution...")
    start_time = time.time()
    
    fig = visualize_tachyonic_field(model, batch_size=1, seq_len=200, evolution_steps=100)
    
    end_time = time.time()
    print(f"Evolution completed in {end_time - start_time:.2f} seconds")
    
    # Show field parameter values
    print(f"\nField parameters:")
    print(f"  Field strength: {model.field_strength.item():.4f}")
    print(f"  Mass scale: {model.mass_scale.item():.4f}")
    
    print("\n✨ Tachyonic PINN Model Inference Complete ✨")
    # Save instead of showing (better for headless environments)
    output_path = 'tachyonic_field_evolution.png'
    plt.savefig(output_path)
    print(f"Visualization saved to {output_path}")

if __name__ == "__main__":
    run_inference_demo()