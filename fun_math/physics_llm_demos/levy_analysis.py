import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2

def generate_levy_samples(alpha, n_samples=10000):
    """Generate Lévy stable distribution samples with different alpha parameters"""
    samples = torch.zeros(n_samples)
    
    if alpha == 2.0:
        # Gaussian (special case)
        samples = torch.randn(n_samples)
    
    elif alpha == 1.0:
        # Cauchy (special case)
        u = torch.rand(n_samples)
        samples = torch.tan(np.pi * (u - 0.5))
    
    else:
        # General alpha (approximation via CMS method)
        # We'll generate in batches to handle potential numerical issues
        batch_size = 1000
        valid_samples = 0
        
        while valid_samples < n_samples:
            # Generate a batch
            u = torch.rand(batch_size) * np.pi
            w = torch.rand(batch_size).neg().log_()
            
            # Compute Lévy samples using the CMS method
            sin_alpha_u = torch.sin(alpha * u)
            sin_u_pow = torch.sin(u).pow(1.0/alpha)
            sin_1_alpha_u = torch.sin((1-alpha) * u)
            w_pow = w.pow((1-alpha)/alpha)
            
            # Compute the Lévy samples
            batch_samples = (sin_alpha_u / sin_u_pow) * (sin_1_alpha_u / w_pow)
            
            # Handle numerical issues
            valid_mask = ~torch.isnan(batch_samples) & ~torch.isinf(batch_samples)
            valid_batch = batch_samples[valid_mask]
            
            # Add to our collection of samples
            remaining = n_samples - valid_samples
            to_add = min(remaining, len(valid_batch))
            
            if to_add > 0:
                samples[valid_samples:valid_samples+to_add] = valid_batch[:to_add]
                valid_samples += to_add
                
            if valid_samples >= n_samples:
                break
                
    # Clip extreme values
    samples = torch.clamp(samples, -20, 20)
    return samples

def analyze_levy_distribution():
    """Analyze different Lévy distributions"""
    alphas = [1.0, PHI, 2.0]
    
    # Create output directory
    os.makedirs("levy_analysis", exist_ok=True)
    
    # Create plots - separate for stability
    for i, alpha in enumerate(alphas):
        # Generate samples
        samples = generate_levy_samples(alpha).numpy()
        
        # Remove any remaining NaN or inf (shouldn't be any after our handling)
        samples = samples[~np.isnan(samples) & ~np.isinf(samples)]
        
        # Create figure for this alpha
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Linear scale histogram
        ax1.hist(samples, bins=50, density=True, alpha=0.7)
        ax1.set_title(f'Lévy Distribution (α={alpha:.3f})')
        ax1.set_xlabel('Jump Size')
        ax1.set_ylabel('Density')
        ax1.grid(True)
        
        # Log scale histogram
        counts, bins = np.histogram(samples, bins=50)
        log_counts = np.log10(counts + 1)  # Add 1 to avoid log(0)
        centers = (bins[:-1] + bins[1:]) / 2
        ax2.bar(centers, log_counts, width=(bins[1]-bins[0])*0.8)
        ax2.set_title(f'Lévy Distribution (log10 counts)')
        ax2.set_xlabel('Jump Size')
        ax2.set_ylabel('Log10 Count')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"levy_analysis/levy_distribution_alpha_{alpha:.3f}.png")
        plt.close(fig)
    
    # Generate 2D random walk examples
    fig, axes = plt.subplots(1, len(alphas), figsize=(15, 5))
    
    for i, alpha in enumerate(alphas):
        # Generate 2D random walk with Lévy jumps
        n_steps = 1000
        x, y = 0, 0
        trajectory_x = [x]
        trajectory_y = [y]
        
        for _ in range(n_steps):
            # Direction is uniform
            angle = 2 * np.pi * np.random.rand()
            
            # Step size follows Lévy
            step = abs(generate_levy_samples(alpha, 1).item())
            
            # Cap steps to avoid extreme jumps
            step = min(step, 5.0)
            
            # Take step
            x += step * np.cos(angle)
            y += step * np.sin(angle)
            
            trajectory_x.append(x)
            trajectory_y.append(y)
        
        # Plot trajectory
        axes[i].plot(trajectory_x, trajectory_y, 'b-', linewidth=0.5, alpha=0.7)
        axes[i].plot(trajectory_x[0], trajectory_y[0], 'go', markersize=5)  # Start
        axes[i].plot(trajectory_x[-1], trajectory_y[-1], 'ro', markersize=5)  # End
        
        axes[i].set_title(f'Lévy Flight (α={alpha:.3f})')
        axes[i].set_xlabel('X')
        axes[i].set_ylabel('Y')
        axes[i].grid(True)
        axes[i].axis('equal')
    
    plt.tight_layout()
    plt.savefig("levy_analysis/levy_flight_examples.png")
    plt.close(fig)
    
    # Create a table comparing statistics
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # Gather statistics for each alpha
    stats = []
    for alpha in alphas:
        samples = generate_levy_samples(alpha).numpy()
        samples = samples[~np.isnan(samples) & ~np.isinf(samples)]
        
        # Compute statistics
        mean = np.mean(samples)
        median = np.median(samples)
        std_dev = np.std(samples)
        # Kurtosis measures "tailedness"
        kurtosis = np.mean((samples - mean)**4) / (std_dev**4) if std_dev > 0 else np.nan
        
        stats.append([
            f"{alpha:.3f}",
            f"{mean:.4f}",
            f"{median:.4f}",
            f"{std_dev:.4f}",
            f"{kurtosis:.4f}"
        ])
    
    # Create table
    table = ax.table(
        cellText=stats,
        colLabels=['α', 'Mean', 'Median', 'Std Dev', 'Kurtosis'],
        cellLoc='center',
        loc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.5)
    
    plt.title('Lévy Distribution Statistics Comparison', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig("levy_analysis/levy_statistics_comparison.png")
    plt.close(fig)
    
    print("Lévy distribution analysis completed.")
    print("Results saved to the levy_analysis/ directory.")

if __name__ == "__main__":
    print("=== LÉVY DISTRIBUTION ANALYSIS ===")
    print(f"Golden ratio φ = {PHI}")
    analyze_levy_distribution()
    print("Analysis complete!")