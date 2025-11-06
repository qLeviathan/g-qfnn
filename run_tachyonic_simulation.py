import torch
import numpy as np
import matplotlib.pyplot as plt
from tachyonic_field_theory import TachyonicFieldTheory
import os
import time

def main():
    """
    Run more advanced simulations with the Tachyonic Field Theory model
    and produce specialized visualizations.
    """
    print("=" * 50)
    print("TACHYONIC FIELD SIMULATION RUNNER")
    print("=" * 50)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(os.getcwd(), "output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Initialize model with different token configurations
    print("\nSimulation 1: Standard Configuration")
    print("-" * 40)
    sim1 = run_simulation(
        n_tokens=128, 
        steps=300,
        initialization="spiral",
        name="standard"
    )
    
    print("\nSimulation 2: High Density Configuration")
    print("-" * 40)
    sim2 = run_simulation(
        n_tokens=256, 
        steps=300,
        initialization="cluster",
        name="high_density"
    )
    
    print("\nSimulation 3: Golden Ratio Pattern")
    print("-" * 40)
    sim3 = run_simulation(
        n_tokens=89,  # Fibonacci number
        steps=300,
        initialization="fibonacci",
        name="fibonacci"
    )
    
    # Compare the results
    print("\nGenerating Comparison Visualizations...")
    compare_simulations([sim1, sim2, sim3], ["Standard", "High Density", "Fibonacci"])
    
    print("\nAll simulations completed successfully!")
    print("=" * 50)

def initialize_tokens(model, pattern="spiral"):
    """
    Initialize token positions with different patterns.
    
    Args:
        model: TachyonicFieldTheory instance
        pattern: Initialization pattern ('spiral', 'cluster', 'fibonacci', 'random')
    """
    n_tokens = model.n_tokens
    phi = model.phi
    
    if pattern == "spiral":
        # Logarithmic spiral pattern
        t = torch.linspace(0, 4*np.pi, n_tokens, device=model.device)
        model.tokens['ell'] = 0.1 * t
        model.tokens['theta'] = t
        
    elif pattern == "cluster":
        # Clustered initialization with varying density
        centers = [
            (0.5, 0),            # (ell, theta)
            (1.0, 2*np.pi/3),
            (1.5, 4*np.pi/3)
        ]
        tokens_per_cluster = n_tokens // len(centers)
        remaining = n_tokens - tokens_per_cluster * len(centers)
        
        ell_list = []
        theta_list = []
        
        for i, (ell_center, theta_center) in enumerate(centers):
            cluster_size = tokens_per_cluster + (1 if i < remaining else 0)
            
            # Generate points in a Gaussian cluster
            ell = torch.normal(ell_center, 0.2, (cluster_size,), device=model.device).clamp(min=0.1)
            theta = torch.remainder(
                torch.normal(theta_center, 0.5, (cluster_size,), device=model.device),
                2*np.pi
            )
            
            ell_list.append(ell)
            theta_list.append(theta)
            
        model.tokens['ell'] = torch.cat(ell_list)
        model.tokens['theta'] = torch.cat(theta_list)
        
    elif pattern == "fibonacci":
        # Golden ratio (phi) based pattern
        phi = model.phi
        
        # Create Fibonacci spiral
        t = torch.linspace(0, 8*np.pi, n_tokens, device=model.device)
        model.tokens['ell'] = 0.1 * torch.sqrt(t)
        model.tokens['theta'] = 2 * np.pi * phi * t / (2*np.pi)
        
        # Alternate charges in Fibonacci pattern
        fib_sequence = [1, 1]
        while len(fib_sequence) < n_tokens:
            fib_sequence.append(fib_sequence[-1] + fib_sequence[-2])
            
        # Use the parity of Fibonacci numbers for charge
        charges = []
        for i in range(min(n_tokens, len(fib_sequence))):
            charges.append(1 if fib_sequence[i] % 2 == 0 else -1)
            
        # Fill any remaining tokens
        while len(charges) < n_tokens:
            charges.append(1 if np.random.random() > 0.5 else -1)
            
        model.tokens['s'] = torch.tensor(charges[:n_tokens], device=model.device)
        
    else:  # random
        # Random initialization
        model.tokens['ell'] = torch.rand(n_tokens, device=model.device) * 2.0
        model.tokens['theta'] = torch.rand(n_tokens, device=model.device) * 2 * np.pi
    
    # Update mass based on new ell values
    model.tokens['mass'] = torch.ones_like(model.tokens['ell']) * model.tokens['ell'].clamp(min=1e-5)

def run_simulation(n_tokens=128, steps=300, initialization="spiral", name="simulation"):
    """
    Run a single simulation with the specified parameters.
    
    Args:
        n_tokens: Number of tokens
        steps: Number of evolution steps
        initialization: Token initialization pattern
        name: Name prefix for output files
        
    Returns:
        Simulation results dictionary
    """
    print(f"Initializing simulation with {n_tokens} tokens using '{initialization}' pattern...")
    
    # Create the model
    model = TachyonicFieldTheory(n_tokens=n_tokens, field_dim=64)
    
    # Initialize tokens
    initialize_tokens(model, pattern=initialization)
    
    # Run evolution
    print(f"Evolving field for {steps} steps...")
    start_time = time.time()
    history = model.evolve(steps=steps, record_interval=2)
    end_time = time.time()
    
    # Report statistics
    elapsed = end_time - start_time
    print(f"Evolution completed in {elapsed:.2f} seconds ({steps/elapsed:.2f} steps/sec)")
    
    # Count frozen tokens
    frozen_count = model.tokens['frozen'].sum().item()
    print(f"Tokens crystallized: {frozen_count}/{n_tokens} ({100*frozen_count/n_tokens:.1f}%)")
    
    # Count tachyonic events
    print(f"Tachyonic jumps: {len(model.tachyonic_events)}")
    
    # Final energy
    final_energy = model.energy_history[-1] if model.energy_history else float('nan')
    print(f"Final energy: {final_energy:.4f}")
    
    # Create visualizations
    output_base = os.path.join(os.getcwd(), "output", f"tachyonic_{name}")
    
    # Phase space
    model.visualize_field(step=-1, save_path=f"{output_base}_phase_space.png")
    
    # Energy history
    model.plot_energy_history(save_path=f"{output_base}_energy.png")
    
    # Extract simulation results for comparison
    results = {
        'name': name,
        'n_tokens': n_tokens,
        'frozen_ratio': frozen_count / n_tokens,
        'tachyonic_events': len(model.tachyonic_events),
        'energy_history': np.array(model.energy_history),
        'position_history': model.position_history,
        'model': model
    }
    
    return results

def compare_simulations(simulations, labels):
    """
    Create comparison visualizations between different simulations.
    
    Args:
        simulations: List of simulation result dictionaries
        labels: List of labels for each simulation
    """
    output_dir = os.path.join(os.getcwd(), "output")
    
    # 1. Compare energy histories
    plt.figure(figsize=(12, 6))
    
    for sim, label in zip(simulations, labels):
        energy = sim['energy_history']
        steps = np.arange(len(energy))
        plt.plot(steps, energy, label=f"{label} (n={sim['n_tokens']})")
    
    plt.title("Energy Evolution Comparison")
    plt.xlabel("Evolution Step")
    plt.ylabel("System Energy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "tachyonic_energy_comparison.png"), dpi=300)
    plt.close()
    
    # 2. Compare frozen token ratios
    plt.figure(figsize=(10, 6))
    
    frozen_ratios = [sim['frozen_ratio'] for sim in simulations]
    plt.bar(labels, frozen_ratios, color='skyblue')
    
    plt.title("Crystallization Comparison")
    plt.ylabel("Fraction of Frozen Tokens")
    plt.ylim(0, 1.0)
    
    # Add value labels on bars
    for i, v in enumerate(frozen_ratios):
        plt.text(i, v + 0.05, f"{v:.2f}", ha='center')
    
    plt.savefig(os.path.join(output_dir, "tachyonic_crystallization_comparison.png"), dpi=300)
    plt.close()
    
    # 3. Compare tachyonic events
    plt.figure(figsize=(10, 6))
    
    tachyonic_counts = [sim['tachyonic_events'] for sim in simulations]
    plt.bar(labels, tachyonic_counts, color='salmon')
    
    plt.title("Tachyonic Jump Comparison")
    plt.ylabel("Number of Tachyonic Events")
    
    # Add value labels on bars
    for i, v in enumerate(tachyonic_counts):
        plt.text(i, v + 0.5, str(v), ha='center')
    
    plt.savefig(os.path.join(output_dir, "tachyonic_jumps_comparison.png"), dpi=300)
    plt.close()
    
    # 4. Final state comparison (3x3 grid)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    for i, (sim, label) in enumerate(zip(simulations, labels)):
        model = sim['model']
        final_state = model.position_history[-1]
        
        # Log-polar plot (top row)
        ax_top = axes[0, i]
        ax_top.scatter(final_state['theta'], final_state['ell'], 
                       c=final_state['frozen'], cmap='coolwarm', 
                       s=30, alpha=0.7)
        ax_top.set_title(f"{label} - Log-Polar Space")
        ax_top.set_xlabel('θ (angle)')
        ax_top.set_ylabel('ln(r) (log-radius)')
        ax_top.set_xlim(0, 2*np.pi)
        ax_top.grid(True)
        
        # Cartesian plot (bottom row)
        ax_bottom = axes[1, i]
        
        # Safe conversion to Cartesian
        r = np.exp(np.clip(final_state['ell'], -20, 20))
        x = r * np.cos(final_state['theta'])
        y = r * np.sin(final_state['theta'])
        
        # Filter out any NaN or infinite values
        mask = np.isfinite(x) & np.isfinite(y)
        ax_bottom.scatter(x[mask], y[mask], 
                         c=final_state['frozen'][mask], cmap='coolwarm', 
                         s=30, alpha=0.7)
        ax_bottom.set_title(f"{label} - Cartesian Space")
        ax_bottom.set_xlabel('x')
        ax_bottom.set_ylabel('y')
        ax_bottom.set_aspect('equal')
        ax_bottom.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tachyonic_final_state_comparison.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Run simulations
    main()