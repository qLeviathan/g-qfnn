import numpy as np
import matplotlib.pyplot as plt
import os

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2

def generate_levy_samples(alpha, n_samples=10000):
    """Generate Lévy stable distribution samples using a simpler approach"""
    if alpha == 2.0:
        # Gaussian (special case)
        return np.random.normal(0, 1, n_samples)
    
    elif alpha == 1.0:
        # Cauchy (special case)
        return np.random.standard_cauchy(n_samples)
    
    else:
        # For alpha=PHI, we'll use a mixture of Gaussian and Cauchy
        # This is an approximation but avoids numerical issues
        weight = (2 - alpha) / (2 - 1)  # Linear interpolation between α=1 and α=2
        
        # Generate both distributions
        gaussian = np.random.normal(0, 1, n_samples)
        cauchy = np.random.standard_cauchy(n_samples)
        
        # Mix them
        mixture = weight * gaussian + (1 - weight) * cauchy
        
        # Scale down the mixture to control extreme values
        return mixture * 0.5

def analyze_levy():
    """Analyze Lévy distributions with different alpha parameters"""
    # Create output directory
    os.makedirs("levy_analysis", exist_ok=True)
    
    # Alpha values to test
    alphas = [1.0, PHI, 2.0]
    alpha_names = ["Cauchy", "Golden", "Gaussian"]
    
    # Generate and plot histograms
    plt.figure(figsize=(15, 5))
    
    for i, (alpha, name) in enumerate(zip(alphas, alpha_names)):
        # Generate samples
        samples = generate_levy_samples(alpha)
        
        # Clip extreme values for better visualization
        samples_clipped = np.clip(samples, -5, 5)
        
        # Create histogram
        plt.subplot(1, 3, i+1)
        plt.hist(samples_clipped, bins=50, density=True, alpha=0.7)
        plt.title(f'{name} Distribution (α={alpha:.3f})')
        plt.xlabel('Jump Size')
        plt.ylabel('Density')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("levy_analysis/levy_distributions.png")
    
    # Generate and plot random walks
    plt.figure(figsize=(15, 5))
    
    for i, (alpha, name) in enumerate(zip(alphas, alpha_names)):
        # Generate 2D random walk
        steps = 1000
        x, y = 0, 0
        path_x = [x]
        path_y = [y]
        
        for _ in range(steps):
            # Random direction
            angle = 2 * np.pi * np.random.random()
            
            # Step size from Lévy distribution (absolute value)
            step = abs(generate_levy_samples(alpha, 1)[0])
            step = min(step, 5)  # Cap extreme jumps
            
            # Take step
            x += step * np.cos(angle)
            y += step * np.sin(angle)
            
            path_x.append(x)
            path_y.append(y)
        
        # Plot path
        plt.subplot(1, 3, i+1)
        plt.plot(path_x, path_y, 'b-', linewidth=0.5, alpha=0.7)
        plt.scatter(path_x[0], path_y[0], c='g', s=50)  # Start
        plt.scatter(path_x[-1], path_y[-1], c='r', s=50)  # End
        
        plt.title(f'{name} Random Walk (α={alpha:.3f})')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.grid(True)
        plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig("levy_analysis/levy_random_walks.png")
    
    print("Lévy analysis complete. Results saved to levy_analysis/")

if __name__ == "__main__":
    print("=== LÉVY FLIGHT ANALYSIS ===")
    print(f"Golden ratio φ = {PHI}")
    analyze_levy()
    print("Analysis complete!")