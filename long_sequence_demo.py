import torch
import numpy as np
import matplotlib.pyplot as plt
from tachyonic_field_theory import TachyonicFieldTheory
import os
import time
import math

def run_long_sequence_demo():
    """
    Demonstrate the tachyonic field's capability to process long sequences
    using log-domain calculations and vectorized einsum operations.
    """
    print("=" * 50)
    print("LONG SEQUENCE TACHYONIC FIELD DEMO")
    print("=" * 50)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(os.getcwd(), "output", "long_sequence")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Run experiments with different sequence patterns
    sequence_length = 512  # Long sequence
    patterns = ["linear", "attention", "hierarchical"]
    
    results = {}
    
    for pattern in patterns:
        print(f"\nRunning {pattern} sequence pattern (length={sequence_length})...")
        
        # Time the initialization and evolution
        start_time = time.time()
        
        # Create model and initialize with sequence pattern
        model = TachyonicFieldTheory(n_tokens=32)  # Initial size doesn't matter
        model.initialize_long_sequence(sequence_length, pattern=pattern)
        
        # Run evolution with log domain and sequence-specific optimizations
        result = model.evolve(
            steps=200, 
            record_interval=5, 
            integrator="heun-euler", 
            use_log_domain=True,
            sequence_mode=True,
            long_sequence=True
        )
        
        elapsed = time.time() - start_time
        print(f"Evolution completed in {elapsed:.2f} seconds")
        
        # Save results
        results[pattern] = {
            "model": model,
            "time": elapsed,
            "energy_history": result["energy_history"],
            "tachyonic_events": len(result["tachyonic_events"])
        }
        
        # Generate visualizations
        print(f"Creating visualizations for {pattern} pattern...")
        
        # Final state visualization
        model.visualize_field(
            step=-1, 
            save_path=os.path.join(output_dir, f"sequence_{pattern}_final.png"),
            show_categories=True
        )
        
        # Energy history
        model.plot_energy_history(
            save_path=os.path.join(output_dir, f"sequence_{pattern}_energy.png")
        )
        
        # Create sequence-specific visualization
        visualize_sequence_pattern(
            model,
            pattern,
            save_path=os.path.join(output_dir, f"sequence_{pattern}_structure.png")
        )
    
    # Compare the different patterns
    compare_sequence_patterns(results, output_dir)
    
    # Run scaling test
    run_sequence_scaling_test(output_dir)
    
    print("\nLong sequence demonstration completed successfully!")

def visualize_sequence_pattern(model, pattern_name, save_path):
    """
    Create a specialized visualization for the sequence pattern.
    
    Args:
        model: Trained TachyonicFieldTheory model
        pattern_name: Name of the sequence pattern
        save_path: Path to save the visualization
    """
    # Get final state
    final_state = model.position_history[-1]
    
    # Create appropriate visualization based on pattern
    plt.figure(figsize=(15, 10))
    
    # Common processing
    ell = final_state['ell']
    theta = final_state['theta']
    
    # Convert to cartesian
    r = np.exp(ell)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    
    if hasattr(model, 'token_categories'):
        colors = model.token_categories
        cmap = 'viridis'
    else:
        colors = final_state['frozen']
        cmap = 'coolwarm'
    
    # Create 3D plot to show the sequence structure
    ax1 = plt.subplot(2, 2, 1, projection='3d')
    scatter = ax1.scatter(x, y, np.zeros_like(x), c=np.arange(len(x)), cmap='viridis', s=30, alpha=0.7)
    ax1.set_title(f"{pattern_name.capitalize()} Pattern - 3D View (colored by position)")
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Add sequential connections
    for i in range(len(x)-1):
        ax1.plot([x[i], x[i+1]], [y[i], y[i+1]], [0, 0], 'k-', alpha=0.2)
    
    # Show log-polar view
    ax2 = plt.subplot(2, 2, 2)
    scatter = ax2.scatter(theta, ell, c=np.arange(len(ell)), cmap='viridis', s=30, alpha=0.7)
    ax2.set_title(f"{pattern_name.capitalize()} Pattern - Log-Polar View")
    ax2.set_xlabel('θ (angle)')
    ax2.set_ylabel('ln(r) (log-radius)')
    ax2.set_xlim(0, 2*math.pi)
    plt.colorbar(scatter, ax=ax2, label='Sequence Position')
    
    # Add sequential connections
    for i in range(len(theta)-1):
        ax2.plot([theta[i], theta[i+1]], [ell[i], ell[i+1]], 'k-', alpha=0.2)
    
    # Heatmap of the Hebbian coupling matrix
    ax3 = plt.subplot(2, 2, 3)
    # Use clipping to avoid overflow in visualization
    heatmap = ax3.imshow(
        torch.exp(model.Hlog.clamp(max=5, min=-5)).cpu().numpy(),
        cmap='inferno',
        aspect='auto'
    )
    ax3.set_title(f"{pattern_name.capitalize()} - Hebbian Coupling Matrix")
    ax3.set_xlabel('Token Index j')
    ax3.set_ylabel('Token Index i')
    plt.colorbar(heatmap, ax=ax3, label='Coupling Strength')
    
    # Add sequence-specific visualization
    ax4 = plt.subplot(2, 2, 4)
    
    if pattern_name == "linear":
        # For linear pattern, show the progression of pitch alignment along sequence
        pitch = model._compute_hebbian_pitch().cpu().numpy()
        theta_np = model.tokens['theta'].cpu().numpy()
        
        # Calculate alignment error
        alignment = np.abs(np.remainder(pitch - theta_np + np.pi, 2*np.pi) - np.pi)
        
        # Plot alignment vs sequence position
        sequence_pos = np.arange(len(alignment))
        ax4.plot(sequence_pos, alignment, 'b-', linewidth=2)
        ax4.set_title("Linear Sequence - Pitch Alignment")
        ax4.set_xlabel("Sequence Position")
        ax4.set_ylabel("Pitch-Angle Alignment Error (radians)")
        ax4.set_ylim(0, np.pi)
        ax4.grid(True)
        
    elif pattern_name == "attention":
        # For attention pattern, show a distance matrix similar to attention weights
        # Compute pairwise distances in log-cylindrical space
        dist_matrix = np.zeros((len(ell), len(ell)))
        
        for i in range(len(ell)):
            for j in range(len(ell)):
                # Log-cylindrical distance
                r_i, r_j = np.exp(ell[i]), np.exp(ell[j])
                theta_i, theta_j = theta[i], theta[j]
                
                # Cartesian distance
                dx = r_i * np.cos(theta_i) - r_j * np.cos(theta_j)
                dy = r_i * np.sin(theta_i) - r_j * np.sin(theta_j)
                dist = np.sqrt(dx*dx + dy*dy)
                
                dist_matrix[i, j] = dist
        
        # Convert to attention-like weights (inverse distance)
        weights = 1.0 / (dist_matrix + 1e-5)
        
        # Normalize by row
        row_sums = weights.sum(axis=1, keepdims=True)
        attention = weights / row_sums
        
        # Plot attention heatmap
        im = ax4.imshow(attention, cmap='viridis', aspect='auto')
        ax4.set_title("Attention Pattern - Proximity Weights")
        ax4.set_xlabel("Target Token")
        ax4.set_ylabel("Source Token")
        plt.colorbar(im, ax=ax4, label='Normalized Proximity')
        
    elif pattern_name == "hierarchical":
        # For hierarchical pattern, visualize the clustering by level
        # Extract hierarchical level information from radial position
        # Handle NaN values and ensure positive levels
        ell_clean = np.nan_to_num(ell, nan=0.5)  # Replace NaN with 0.5
        levels = np.maximum(0, np.floor(ell_clean / 0.5).astype(int))
        
        # Ensure we have at least one level
        if np.any(np.isfinite(levels)):
            max_level = int(np.max(levels))
        else:
            max_level = 0
            
        max_level = max(max_level, 0)  # Ensure non-negative
        
        # Count tokens at each level
        level_counts = np.bincount(levels, minlength=max_level+1)
        
        # Bar chart of tokens per level
        bars = ax4.bar(np.arange(max_level+1), level_counts, color='skyblue')
        ax4.set_title("Hierarchical Pattern - Tokens per Level")
        ax4.set_xlabel("Hierarchical Level")
        ax4.set_ylabel("Number of Tokens")
        ax4.set_xticks(np.arange(max_level+1))
        
        # Add count labels on bars
        for bar, count in zip(bars, level_counts):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{count}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def compare_sequence_patterns(results, output_dir):
    """
    Create comparison visualizations between different sequence patterns.
    
    Args:
        results: Dictionary of results for each pattern
        output_dir: Directory to save visualizations
    """
    # Extract data for comparison
    patterns = list(results.keys())
    times = [results[p]["time"] for p in patterns]
    tachyonic_events = [results[p]["tachyonic_events"] for p in patterns]
    
    # Create comparison figure
    plt.figure(figsize=(14, 10))
    
    # 1. Compare computation time
    plt.subplot(2, 2, 1)
    plt.bar(patterns, times, color='skyblue')
    plt.title("Computation Time Comparison")
    plt.ylabel("Time (seconds)")
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    
    # Add time labels on bars
    for i, v in enumerate(times):
        plt.text(i, v + 0.1, f"{v:.2f}s", ha='center')
    
    # 2. Compare tachyonic events
    plt.subplot(2, 2, 2)
    plt.bar(patterns, tachyonic_events, color='salmon')
    plt.title("Tachyonic Transitions Comparison")
    plt.ylabel("Number of Events")
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    
    # Add count labels on bars
    for i, v in enumerate(tachyonic_events):
        plt.text(i, v + 0.5, str(v), ha='center')
    
    # 3. Compare energy convergence
    plt.subplot(2, 1, 2)
    
    # Get the minimum length of all energy histories
    min_length = min(len(results[p]["energy_history"]) for p in patterns)
    
    for pattern in patterns:
        energy = results[pattern]["energy_history"][:min_length]
        steps = range(len(energy))
        plt.plot(steps, energy, linewidth=2, label=pattern)
    
    plt.title("Energy Convergence Comparison")
    plt.xlabel("Evolution Step")
    plt.ylabel("System Energy")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sequence_pattern_comparison.png"), dpi=300)
    plt.close()

def run_sequence_scaling_test(output_dir):
    """
    Test the scaling performance with increasing sequence length.
    
    Args:
        output_dir: Directory to save results
    """
    print("\nRunning sequence length scaling test...")
    
    # Different sequence lengths to test
    seq_lengths = [64, 128, 256, 512, 1024]
    
    # Track timing results
    standard_times = []
    optimized_times = []
    
    for length in seq_lengths:
        print(f"Testing sequence length: {length}")
        
        # 1. Standard processing (no optimizations)
        model = TachyonicFieldTheory(n_tokens=length)
        
        # Use linear initialization
        t = torch.linspace(0, 4*math.pi, length, device=model.device)
        model.tokens['ell'] = 0.2 + 0.01 * t
        model.tokens['theta'] = t
        model.tokens['mass'] = model.tokens['ell'].clamp(min=1e-5)
        
        start_time = time.time()
        model.evolve(steps=50, record_interval=10, integrator="heun-euler")
        standard_time = time.time() - start_time
        standard_times.append(standard_time)
        
        print(f"  Standard: {standard_time:.2f} seconds")
        
        # 2. Optimized processing (log domain + sequence mode)
        model = TachyonicFieldTheory(n_tokens=32)  # Initial size doesn't matter
        model.initialize_long_sequence(length, pattern="linear")
        
        start_time = time.time()
        model.evolve(
            steps=50, 
            record_interval=10, 
            integrator="heun-euler", 
            use_log_domain=True,
            sequence_mode=True,
            long_sequence=True
        )
        optimized_time = time.time() - start_time
        optimized_times.append(optimized_time)
        
        print(f"  Optimized: {optimized_time:.2f} seconds")
    
    # Create scaling plot
    plt.figure(figsize=(12, 6))
    
    plt.plot(seq_lengths, standard_times, 'b-o', linewidth=2, label="Standard")
    plt.plot(seq_lengths, optimized_times, 'r-o', linewidth=2, label="Optimized (Log Domain + Sequence Mode)")
    
    # Add speedup markers
    for i, (std, opt) in enumerate(zip(standard_times, optimized_times)):
        speedup = std / max(opt, 1e-5)
        plt.text(seq_lengths[i], (std + opt)/2, 
                f"{speedup:.1f}x", ha='center', va='center',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.3'))
    
    plt.title("Sequence Length Scaling Performance")
    plt.xlabel("Sequence Length (tokens)")
    plt.ylabel("Computation Time (seconds)")
    plt.grid(True)
    plt.legend()
    
    plt.savefig(os.path.join(output_dir, "sequence_length_scaling.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run the long sequence demonstration
    run_long_sequence_demo()