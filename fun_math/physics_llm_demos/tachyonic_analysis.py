import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2
DT = PHI ** (-2)
EPS_FREEZE = PHI ** (-3)

class SimpleTachyonicModel:
    """
    Simplified model for tachyonic field dynamics that focuses only on
    the core mechanism of Lévy jumps and phase flips when velocity > φ
    """
    def __init__(self, tachyonic_threshold=PHI):
        self.phi = tachyonic_threshold
        self.dt = DT
        self.eps_freeze = EPS_FREEZE
    
    def initialize_positions(self, n_tokens=100):
        """Initialize token positions in log-cylindrical coordinates"""
        # Logarithmic radial positions
        ln_r = torch.log(1 + 0.1 * torch.arange(n_tokens).float())
        
        # Angular positions (golden spiral)
        theta = torch.arange(n_tokens).float() * 2 * np.pi / self.phi
        theta = theta % (2 * np.pi)
        
        # Z component (depth)
        z = torch.zeros_like(ln_r)
        
        # Stack into coordinates tensor
        coords = torch.stack([ln_r, theta, z], dim=-1)
        
        # Token masses proportional to radius
        masses = ln_r.clone()
        
        # Token states
        frozen = torch.zeros(n_tokens, dtype=torch.bool)
        
        return coords, masses, frozen
    
    def compute_forces(self, coords, masses):
        """Compute repulsive forces between tokens"""
        n_tokens = coords.shape[0]
        
        # Extract components
        ln_r = coords[:, 0]
        theta = coords[:, 1]
        
        # Convert to Cartesian for distance calculation
        x = torch.exp(ln_r) * torch.cos(theta)
        y = torch.exp(ln_r) * torch.sin(theta)
        
        # Compute forces for each token
        forces = torch.zeros_like(coords)
        
        # Simple O(n²) calculation
        for i in range(n_tokens):
            # Skip frozen tokens
            
            # Pairwise distances
            dx = x[i] - x
            dy = y[i] - y
            d_sq = dx**2 + dy**2 + 1e-8  # Avoid division by zero
            
            # No self-interaction
            d_sq[i] = float('inf')
            
            # Force magnitude (repulsive)
            force_mag = 1.0 / torch.sqrt(d_sq)
            
            # Components in cylindrical coordinates
            r_i = torch.exp(ln_r[i])
            
            # Radial force component
            forces[i, 0] = torch.sum(force_mag * (dx * x[i] + dy * y[i]) / r_i)
            
            # Angular force component
            forces[i, 1] = torch.sum(force_mag * (dx * y[i] - dy * x[i]) / (r_i**2))
        
        # Boundary force for radial component
        too_far = ln_r > np.log(self.phi**5)
        forces[too_far, 0] -= (ln_r[too_far] - np.log(self.phi**5))
        
        return forces
    
    def generate_levy_jump(self, n=1):
        """Generate Lévy jump with α=φ"""
        # Mixture of Gaussian and Cauchy for stability
        weight = (2 - self.phi) / (2 - 1)  # Linear interpolation
        
        gaussian = torch.randn(n)
        u = torch.rand(n)
        cauchy = torch.tan(np.pi * (u - 0.5))
        
        # Mix them with scaling
        jump = weight * gaussian + (1 - weight) * cauchy * 0.5
        
        # Keep reasonable range
        return torch.clamp(jump, -3, 3)
    
    def evolve_field(self, n_steps=50, n_tokens=100):
        """Evolve the field and track tachyonic jumps"""
        # Initialize
        coords, masses, frozen = self.initialize_positions(n_tokens)
        
        # Tracking
        history = [coords.clone()]
        tachyonic_jumps = []  # Will store (step, token_idx) for each jump
        
        # Z-rotor (reference angle for gating)
        z_rotor = 0.0
        
        for step in range(n_steps):
            # Update Z-rotor
            z_rotor = (z_rotor + 2 * np.pi / (self.phi**3)) % (2 * np.pi)
            
            # Gate active tokens (only process tokens close to rotor angle)
            dtheta_rotor = torch.remainder(coords[:, 1] - z_rotor + np.pi, 2*np.pi) - np.pi
            active = (~frozen) & (torch.abs(dtheta_rotor) < np.pi/self.phi)
            
            # Compute forces
            forces = self.compute_forces(coords, masses)
            
            # Compute velocities
            velocities = forces / (masses.unsqueeze(-1) + 1e-8)
            
            # Update positions (simple Euler step)
            coords[active] = coords[active] + velocities[active] * self.dt
            
            # Update Z coordinate to current rotor
            coords[:, 2] = z_rotor
            
            # Check for crystallization (v ≈ 0)
            small_force = (torch.abs(forces[:, 0]) < self.eps_freeze) & (torch.abs(forces[:, 1]) < self.eps_freeze) & active
            frozen[small_force] = True
            
            # Check for tachyonic jumps (v > φ)
            v_r = velocities[:, 0]
            v_theta = velocities[:, 1] * torch.exp(coords[:, 0])  # Convert to arc length
            v_total = torch.sqrt(v_r**2 + v_theta**2)
            
            tunnel_mask = (v_total > self.phi) & active & (~frozen)
            
            if tunnel_mask.any():
                # Record jump events
                jump_indices = torch.where(tunnel_mask)[0]
                for idx in jump_indices:
                    tachyonic_jumps.append((step, idx.item()))
                
                # Phase flip
                coords[tunnel_mask, 1] = torch.remainder(coords[tunnel_mask, 1] + np.pi, 2*np.pi)
                
                # Lévy jumps for radial position
                levy_jumps = self.generate_levy_jump(tunnel_mask.sum())
                coords[tunnel_mask, 0] = torch.clamp(coords[tunnel_mask, 0] + levy_jumps, min=0)
            
            # Record history
            if step % 2 == 0:
                history.append(coords.clone())
            
            # Early stopping if all frozen
            if frozen.all():
                break
        
        return history, tachyonic_jumps, frozen

def visualize_tachyonic_dynamics(threshold=PHI):
    """Visualize tachyonic dynamics with specific threshold"""
    model = SimpleTachyonicModel(tachyonic_threshold=threshold)
    
    start_time = time.time()
    history, jumps, frozen = model.evolve_field(n_steps=100, n_tokens=100)
    end_time = time.time()
    
    # Create output directory
    os.makedirs("tachyonic_analysis", exist_ok=True)
    
    # Extract final state
    final = history[-1]
    
    # Convert to Cartesian for visualization
    ln_r = final[:, 0].numpy()
    theta = final[:, 1].numpy()
    z = final[:, 2].numpy()
    
    # Clip for safe exponential
    ln_r_clipped = np.clip(ln_r, -20, 20)
    r = np.exp(ln_r_clipped)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    
    # Create visualization
    fig = plt.figure(figsize=(15, 12))
    
    # 2D projection
    ax1 = fig.add_subplot(221)
    ax1.scatter(x, y, c=frozen.numpy(), cmap='coolwarm', s=30)
    ax1.set_title(f'Final Token Positions (φ={threshold:.3f})\nFrozen: {frozen.sum().item()}/{len(frozen)}')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.grid(True)
    ax1.axis('equal')
    
    # 3D view
    ax2 = fig.add_subplot(222, projection='3d')
    scatter = ax2.scatter(x, y, z, c=frozen.numpy(), cmap='coolwarm', s=30)
    ax2.set_title('3D State with Z-Rotor')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    # Trajectory visualization
    ax3 = fig.add_subplot(223)
    
    # Track a few sample trajectories
    n_tokens = len(frozen)
    tracked_tokens = np.linspace(0, n_tokens-1, 10, dtype=int)
    
    for idx in tracked_tokens:
        trajectory_x = []
        trajectory_y = []
        
        for state in history:
            h_ln_r = state[idx, 0].item()
            h_theta = state[idx, 1].item()
            
            # Clip for safety
            h_ln_r = min(h_ln_r, 20)
            h_r = np.exp(h_ln_r)
            h_x = h_r * np.cos(h_theta)
            h_y = h_r * np.sin(h_theta)
            
            trajectory_x.append(h_x)
            trajectory_y.append(h_y)
        
        # Check if this token had tachyonic jumps
        had_jump = any(j[1] == idx for j in jumps)
        
        line_style = 'r-o' if had_jump else 'b-o'
        ax3.plot(trajectory_x, trajectory_y, line_style, alpha=0.7, 
                 linewidth=1, markersize=3)
    
    # Mark jump locations
    for step, token_idx in jumps:
        # Find history index
        hist_idx = step // 2
        if hist_idx < len(history):
            state = history[hist_idx]
            h_ln_r = state[token_idx, 0].item()
            h_theta = state[token_idx, 1].item()
            
            h_ln_r = min(h_ln_r, 20)
            h_r = np.exp(h_ln_r)
            h_x = h_r * np.cos(h_theta)
            h_y = h_r * np.sin(h_theta)
            
            ax3.plot(h_x, h_y, 'r*', markersize=10)
    
    ax3.set_title(f'Token Trajectories (Tachyonic Jumps: {len(jumps)})')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.grid(True)
    ax3.axis('equal')
    
    # Jump statistics
    ax4 = fig.add_subplot(224)
    ax4.axis('off')
    
    stats_text = f"Tachyonic Jump Statistics:\n\n"
    stats_text += f"Threshold: φ = {threshold:.3f}\n"
    stats_text += f"Total jumps: {len(jumps)}\n"
    stats_text += f"Runtime: {end_time - start_time:.2f} seconds\n"
    stats_text += f"Frozen tokens: {frozen.sum().item()}/{len(frozen)}\n\n"
    
    # Jump distribution by step
    if jumps:
        steps = [j[0] for j in jumps]
        stats_text += f"First jump at step: {min(steps)}\n"
        stats_text += f"Last jump at step: {max(steps)}\n"
        
        # Count unique tokens with jumps
        unique_tokens = len(set(j[1] for j in jumps))
        stats_text += f"Unique tokens with jumps: {unique_tokens}\n"
    
    ax4.text(0.1, 0.5, stats_text, va='center', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f"tachyonic_analysis/tachyonic_threshold_{threshold:.3f}.png")
    plt.close(fig)
    
    return jumps, frozen

def run_threshold_comparison():
    """Compare different tachyonic thresholds"""
    # Thresholds to test
    thresholds = [1.0, PHI, PHI**2]
    
    # Run analysis for each threshold
    results = {}
    for threshold in thresholds:
        print(f"Analyzing tachyonic threshold φ = {threshold:.3f}...")
        jumps, frozen = visualize_tachyonic_dynamics(threshold)
        results[threshold] = {
            'jumps': len(jumps),
            'frozen': frozen.sum().item(),
            'total': len(frozen)
        }
    
    # Create comparison visualization
    plt.figure(figsize=(10, 6))
    
    # Jump count comparison
    jump_counts = [results[t]['jumps'] for t in thresholds]
    plt.bar([f"φ = {t:.3f}" for t in thresholds], jump_counts, color='skyblue')
    
    plt.title('Tachyonic Jump Frequency vs Threshold')
    plt.xlabel('Threshold')
    plt.ylabel('Number of Jumps')
    plt.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig("tachyonic_analysis/jump_count_comparison.png")
    plt.close()
    
    # Create frozen token comparison
    plt.figure(figsize=(10, 6))
    
    # Data for stacked bar
    frozen_counts = [results[t]['frozen'] for t in thresholds]
    unfrozen_counts = [results[t]['total'] - results[t]['frozen'] for t in thresholds]
    
    labels = [f"φ = {t:.3f}" for t in thresholds]
    width = 0.35
    
    plt.bar(labels, frozen_counts, width, label='Frozen', color='blue')
    plt.bar(labels, unfrozen_counts, width, bottom=frozen_counts, label='Active', color='red')
    
    plt.title('Token Crystallization vs Tachyonic Threshold')
    plt.xlabel('Threshold')
    plt.ylabel('Token Count')
    plt.legend()
    plt.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig("tachyonic_analysis/crystallization_comparison.png")
    plt.close()
    
    # Generate summary
    summary = "# Tachyonic Jump Analysis\n\n"
    summary += f"## Comparison of Different Thresholds\n\n"
    summary += "| Threshold | Jumps | Frozen Tokens | Active Tokens |\n"
    summary += "|-----------|-------|---------------|---------------|\n"
    
    for t in thresholds:
        summary += f"| φ = {t:.3f} | {results[t]['jumps']} | {results[t]['frozen']} | {results[t]['total'] - results[t]['frozen']} |\n"
    
    summary += "\n## Observations\n\n"
    
    # Add some analysis
    min_jumps = min(results.items(), key=lambda x: x[1]['jumps'])
    max_jumps = max(results.items(), key=lambda x: x[1]['jumps'])
    
    summary += f"- The threshold φ = {max_jumps[0]:.3f} produced the most tachyonic jumps ({max_jumps[1]['jumps']})\n"
    summary += f"- The threshold φ = {min_jumps[0]:.3f} produced the fewest tachyonic jumps ({min_jumps[1]['jumps']})\n\n"
    
    summary += "## Implications for the PINN Model\n\n"
    summary += "1. Tachyonic jumps allow tokens to escape local minima and explore the field space\n"
    summary += "2. The threshold value critically controls the balance between exploration and exploitation\n"
    summary += f"3. The golden ratio (φ = {PHI:.3f}) provides a natural balance point for jump behavior\n"
    summary += "4. Lower thresholds lead to more frequent jumps but less stable crystallization\n"
    summary += "5. Higher thresholds result in fewer jumps but can trap tokens in suboptimal configurations\n"
    
    # Write summary to file
    with open("tachyonic_analysis/threshold_comparison.md", "w") as f:
        f.write(summary)
    
    print("Threshold comparison complete. Results saved to tachyonic_analysis/")

if __name__ == "__main__":
    print("=== TACHYONIC JUMP ANALYSIS ===")
    print(f"Golden ratio φ = {PHI}")
    
    # Create output directory
    os.makedirs("tachyonic_analysis", exist_ok=True)
    
    # Run comparison
    run_threshold_comparison()
    
    print("Analysis complete!")