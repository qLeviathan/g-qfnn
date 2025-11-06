import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from ttest import PhysicsInformedNN

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2

def generate_levy_samples(alpha, n_samples=10000):
    """Generate Lévy stable distribution samples with different alpha parameters"""
    if alpha == 2.0:
        # Gaussian (special case)
        return torch.randn(n_samples)
    
    elif alpha == 1.0:
        # Cauchy (special case)
        return torch.tan(np.pi * (torch.rand(n_samples) - 0.5))
    
    else:
        # General alpha (approximation via CMS method)
        u = torch.rand(n_samples) * np.pi
        w = torch.rand(n_samples).neg().log_()
        
        levy = (torch.sin(alpha * u) / torch.pow(torch.sin(u), 1.0/alpha) * 
                torch.pow(torch.sin((1-alpha) * u) / w, (1-alpha)/alpha))
        
        # Scale appropriately
        scale = 1.0
        return levy * scale

def analyze_levy_distribution():
    """Analyze different Lévy distributions"""
    alphas = [1.0, PHI, 2.0]
    
    # Create output directory
    os.makedirs("levy_analysis", exist_ok=True)
    
    fig, axs = plt.subplots(2, len(alphas), figsize=(15, 10))
    
    for i, alpha in enumerate(alphas):
        # Generate samples
        samples = generate_levy_samples(alpha).numpy()
        
        # Clip extreme values for better visualization
        samples_clipped = np.clip(samples, -10, 10)
        
        # Linear scale histogram
        axs[0, i].hist(samples_clipped, bins=100, density=True, alpha=0.7)
        axs[0, i].set_title(f'Lévy Distribution (α={alpha:.3f})')
        axs[0, i].set_xlabel('Jump Size')
        axs[0, i].set_ylabel('Density')
        axs[0, i].grid(True)
        
        # Log scale for heavy tails - add small constant to avoid log(0)
        counts, bins = np.histogram(samples_clipped, bins=100)
        # Add small constant to avoid log(0)
        log_counts = np.log10(counts + 1)
        axs[1, i].bar(bins[:-1], log_counts, width=bins[1]-bins[0])
        axs[1, i].set_title(f'Lévy Distribution (log10 counts)')
        axs[1, i].set_xlabel('Jump Size')
        axs[1, i].set_ylabel('Log10 Count')
        axs[1, i].grid(True)
    
    plt.tight_layout()
    plt.savefig("levy_analysis/levy_distribution_comparison.png")
    plt.close(fig)
    
    # Create trajectory examples
    fig, axs = plt.subplots(1, len(alphas), figsize=(15, 5))
    
    for i, alpha in enumerate(alphas):
        # Generate 2D random walk with Lévy jumps
        n_steps = 1000
        x, y = 0, 0
        trajectory_x = [x]
        trajectory_y = [y]
        
        for _ in range(n_steps):
            # Direction is uniform
            angle = 2 * np.pi * torch.rand(1).item()
            
            # Step size follows Lévy
            step = generate_levy_samples(alpha, 1).abs().item()
            
            # Take step
            x += step * np.cos(angle)
            y += step * np.sin(angle)
            
            trajectory_x.append(x)
            trajectory_y.append(y)
        
        # Plot trajectory
        axs[i].plot(trajectory_x, trajectory_y, 'b-', linewidth=0.5, alpha=0.7)
        axs[i].plot(trajectory_x[0], trajectory_y[0], 'go', markersize=5)  # Start
        axs[i].plot(trajectory_x[-1], trajectory_y[-1], 'ro', markersize=5)  # End
        
        axs[i].set_title(f'Lévy Flight (α={alpha:.3f})')
        axs[i].set_xlabel('X')
        axs[i].set_ylabel('Y')
        axs[i].grid(True)
        axs[i].axis('equal')
    
    plt.tight_layout()
    plt.savefig("levy_analysis/levy_flight_examples.png")
    plt.close(fig)
    
    print(f"Lévy analysis saved to levy_analysis/")

def analyze_tachyonic_jumps():
    """Analyze tachyonic jumps in the model"""
    # Create output directory
    os.makedirs("tachyonic_analysis", exist_ok=True)
    
    # Run base model
    print("\nRunning tachyonic jump analysis...")
    model = PhysicsInformedNN(hidden_dim=64)
    
    # Add coordinate_system attribute (it's cylindrical by default in our implementation)
    model.coordinate_system = "cylindrical"
    
    # Test different velocity thresholds
    thresholds = [1.0, PHI, PHI**2]
    jump_counts = []
    
    for threshold in thresholds:
        model.phi = threshold  # Override the tachyonic threshold
        
        # Run simulation
        x = torch.zeros(1, 200)
        
        start_time = time.time()
        with torch.no_grad():
            # Forward pass runs the evolution
            outputs = model(x, run_evolution=True, evolution_steps=100)
            coords = outputs['coordinates'][0]
            history = outputs['history']
            frozen = outputs['frozen'][0]
        end_time = time.time()
        
        # Count jumps (estimate based on discontinuities in trajectories)
        jump_count = 0
        for i in range(len(history)-1):
            if i % 2 == 0 and i+2 < len(history):  # Check every other step
                curr = history[i][0]
                next_step = history[i+2][0]
                
                # Calculate displacement
                # Using cylindrical coordinates (default in our implementation)
                # Convert to Cartesian for proper distance
                curr_r = torch.exp(curr[:, 0].clamp(-20, 20))
                curr_theta = curr[:, 1]
                curr_x = curr_r * torch.cos(curr_theta)
                curr_y = curr_r * torch.sin(curr_theta)
                
                next_r = torch.exp(next_step[:, 0].clamp(-20, 20))
                next_theta = next_step[:, 1]
                next_x = next_r * torch.cos(next_theta)
                next_y = next_r * torch.sin(next_theta)
                
                # Calculate displacement
                displacement = torch.sqrt((next_x - curr_x)**2 + (next_y - curr_y)**2)
                
                # Large displacements indicate jumps
                jumps = (displacement > 1.0)
                jump_count += jumps.sum().item()
        
        jump_counts.append(jump_count)
        
        # Visualize final state
        ln_r = coords[:, 0].numpy()
        theta = coords[:, 1].numpy()
        z = coords[:, 2].numpy()
        
        # Clip to avoid overflow
        ln_r = np.clip(ln_r, -20, 20)
        r = np.exp(ln_r)
        x_vals = r * np.cos(theta)
        y_vals = r * np.sin(theta)
        
        # Create visualization
        fig = plt.figure(figsize=(15, 10))
        
        # 2D projection
        ax1 = fig.add_subplot(221)
        ax1.scatter(x_vals, y_vals, c=frozen.numpy(), cmap='coolwarm', s=30)
        ax1.set_title(f'Threshold φ={threshold:.3f} - Final Positions\nFrozen: {frozen.sum().item()}/{len(frozen)}')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.grid(True)
        ax1.axis('equal')
        
        # 3D view
        ax2 = fig.add_subplot(222, projection='3d')
        scatter = ax2.scatter(x_vals, y_vals, z, c=frozen.numpy(), cmap='coolwarm', s=30)
        ax2.set_title('3D State')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        # Trajectory visualization
        ax3 = fig.add_subplot(223)
        
        # Extract some trajectories 
        seq_len = coords.shape[0]
        idx_selection = np.linspace(0, seq_len-1, 10, dtype=int)
        
        for idx in idx_selection:
            trajectory_x = []
            trajectory_y = []
            
            for h_coords in history:
                h_ln_r = h_coords[0, idx, 0].clamp(-20, 20).item()
                h_theta = h_coords[0, idx, 1].item()
                
                h_r = np.exp(h_ln_r)
                h_x = h_r * np.cos(h_theta)
                h_y = h_r * np.sin(h_theta)
                
                trajectory_x.append(h_x)
                trajectory_y.append(h_y)
            
            ax3.plot(trajectory_x, trajectory_y, 'o-', alpha=0.5, linewidth=1, markersize=3)
            
        ax3.set_title('Token Trajectories')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.grid(True)
        ax3.axis('equal')
        
        # Jump statistics
        ax4 = fig.add_subplot(224)
        ax4.axis('off')
        
        stats_text = f"Tachyonic Jump Statistics:\n\n"
        stats_text += f"Threshold: φ = {threshold:.3f}\n"
        stats_text += f"Estimated jumps: {jump_count}\n"
        stats_text += f"Runtime: {end_time - start_time:.2f} seconds\n"
        stats_text += f"Frozen tokens: {frozen.sum().item()}/{len(frozen)}\n"
        
        ax4.text(0.1, 0.5, stats_text, va='center', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f"tachyonic_analysis/tachyonic_threshold_{threshold:.3f}.png")
        plt.close(fig)
    
    # Create summary bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([f"φ = {t:.3f}" for t in thresholds], jump_counts)
    ax.set_title('Tachyonic Jump Frequency vs Threshold')
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Number of Jumps')
    ax.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig("tachyonic_analysis/jump_count_comparison.png")
    plt.close(fig)
    
    print(f"Tachyonic analysis saved to tachyonic_analysis/")

def run_full_analysis():
    """Run full analysis of Lévy flight and tachyonic jumps"""
    print("=== LÉVY FLIGHT & TACHYONIC JUMP ANALYSIS ===")
    print(f"φ = {PHI}")
    print("Analyzing critical components of the PINN tachyonic design")
    
    # Analyze Lévy distribution
    print("\nAnalyzing Lévy distributions...")
    analyze_levy_distribution()
    
    # Analyze tachyonic jumps
    analyze_tachyonic_jumps()
    
    print("\n✨ Analysis Complete ✨")
    print("Results saved to levy_analysis/ and tachyonic_analysis/")

if __name__ == "__main__":
    run_full_analysis()