import torch
import numpy as np
import matplotlib.pyplot as plt
from tachyonic_field_theory import TachyonicFieldTheory
import os
import time

def run_integrator_comparison():
    """
    Compare the different integrators in the tachyonic field model.
    Tests energy conservation, computational efficiency, and numerical stability.
    """
    print("=" * 50)
    print("INTEGRATOR COMPARISON TEST")
    print("=" * 50)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(os.getcwd(), "output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Integration methods to test
    integrators = ["heun-euler", "verlet", "symplectic"]
    
    # Run time comparison
    run_time_comparison(integrators, output_dir)
    
    # Energy conservation comparison
    run_energy_conservation_test(integrators, output_dir)
    
    # Tachyonic transition comparison
    run_tachyonic_transition_test(integrators, output_dir)
    
    # Pitch alignment comparison
    run_pitch_alignment_test(integrators, output_dir)
    
    print("\nAll comparisons completed. Results saved to output directory.")

def run_time_comparison(integrators, output_dir):
    """Run timing comparison for different integrators."""
    print("\nRunning timing comparison...")
    
    n_tokens = 128
    steps = 300
    times = []
    
    for integrator in integrators:
        # Create model
        model = TachyonicFieldTheory(n_tokens=n_tokens)
        
        # Time the evolution
        start_time = time.time()
        model.evolve(steps=steps, record_interval=10, integrator=integrator)
        elapsed = time.time() - start_time
        
        times.append(elapsed)
        print(f"  {integrator}: {elapsed:.3f} seconds ({steps/elapsed:.1f} steps/sec)")
    
    # Plot timing comparison
    plt.figure(figsize=(10, 6))
    plt.bar(integrators, times, color='skyblue')
    plt.title('Execution Time Comparison')
    plt.xlabel('Integrator')
    plt.ylabel('Time (seconds)')
    plt.grid(axis='y')
    
    for i, v in enumerate(times):
        plt.text(i, v + 0.1, f"{v:.2f}s", ha='center')
    
    plt.savefig(os.path.join(output_dir, "integrator_time_comparison.png"), dpi=300)
    plt.close()

def run_energy_conservation_test(integrators, output_dir):
    """Test energy conservation properties of different integrators."""
    print("\nTesting energy conservation...")
    
    n_tokens = 64
    steps = 200
    energy_histories = {}
    
    # Create a challenging initial configuration (closely packed tokens)
    phi = (1 + np.sqrt(5)) / 2
    
    for integrator in integrators:
        # Create model with the same initial conditions
        model = TachyonicFieldTheory(n_tokens=n_tokens)
        
        # Use a spiral configuration
        t = torch.linspace(0, 2*np.pi, n_tokens, device=model.device)
        model.tokens['ell'] = 0.1 * t
        model.tokens['theta'] = phi * t
        model.tokens['mass'] = model.tokens['ell'].clamp(min=1e-5)
        
        # Alternate charges for stronger interactions
        model.tokens['s'] = torch.where(
            torch.arange(n_tokens, device=model.device) % 2 == 0,
            torch.ones(n_tokens, device=model.device),
            -torch.ones(n_tokens, device=model.device)
        )
        
        # Run evolution
        result = model.evolve(steps=steps, record_interval=1, integrator=integrator)
        energy_histories[integrator] = np.array(result['energy_history'])
        
        # Calculate energy statistics
        energy = np.array(result['energy_history'])
        if len(energy) > 5:  # Ensure we have enough data points
            energy_drift = (energy[-1] - energy[5]) / max(abs(energy[5]), 1e-10)
            energy_fluctuation = np.std(energy[5:]) / np.mean(np.abs(energy[5:]))
            print(f"  {integrator}: Drift = {energy_drift:.6f}, Fluctuation = {energy_fluctuation:.6f}")
    
    # Plot energy histories
    plt.figure(figsize=(12, 6))
    
    for integrator, history in energy_histories.items():
        plt.plot(history, label=integrator, linewidth=2)
    
    plt.title('Energy Conservation Comparison')
    plt.xlabel('Evolution Step')
    plt.ylabel('System Energy')
    plt.legend()
    plt.grid(True)
    
    plt.savefig(os.path.join(output_dir, "integrator_energy_comparison.png"), dpi=300)
    plt.close()
    
    # Plot energy fluctuations (absolute changes between steps)
    plt.figure(figsize=(12, 6))
    
    for integrator, history in energy_histories.items():
        fluctuations = np.abs(np.diff(history))
        plt.plot(fluctuations, label=integrator, linewidth=2, alpha=0.7)
    
    plt.title('Energy Fluctuation Comparison')
    plt.xlabel('Evolution Step')
    plt.ylabel('|Energy Change per Step|')
    plt.yscale('log')  # Log scale to see small differences
    plt.legend()
    plt.grid(True)
    
    plt.savefig(os.path.join(output_dir, "integrator_energy_fluctuation.png"), dpi=300)
    plt.close()

def run_tachyonic_transition_test(integrators, output_dir):
    """Test how different integrators handle tachyonic transitions."""
    print("\nTesting tachyonic transition handling...")
    
    n_tokens = 128
    steps = 300
    transition_counts = []
    
    for integrator in integrators:
        # Create model
        model = TachyonicFieldTheory(n_tokens=n_tokens)
        
        # Initialize with random positions but fixed random seed for reproducibility
        torch.manual_seed(42)
        model.tokens['ell'] = torch.rand(n_tokens, device=model.device) * 2.0
        model.tokens['theta'] = torch.rand(n_tokens, device=model.device) * 2 * np.pi
        model.tokens['mass'] = model.tokens['ell'].clamp(min=1e-5)
        
        # Run evolution
        result = model.evolve(steps=steps, record_interval=5, integrator=integrator)
        transition_count = len(result['tachyonic_events'])
        transition_counts.append(transition_count)
        
        print(f"  {integrator}: {transition_count} tachyonic transitions")
    
    # Plot tachyonic transition counts
    plt.figure(figsize=(10, 6))
    plt.bar(integrators, transition_counts, color='salmon')
    plt.title('Tachyonic Transition Count Comparison')
    plt.xlabel('Integrator')
    plt.ylabel('Number of Transitions')
    plt.grid(axis='y')
    
    for i, v in enumerate(transition_counts):
        plt.text(i, v + 0.5, str(v), ha='center')
    
    plt.savefig(os.path.join(output_dir, "integrator_tachyonic_comparison.png"), dpi=300)
    plt.close()

def run_pitch_alignment_test(integrators, output_dir):
    """Test how different integrators affect pitch alignment."""
    print("\nTesting pitch alignment behavior...")
    
    n_tokens = 64
    steps = 200
    
    # Prepare for plotting
    plt.figure(figsize=(14, 5 * len(integrators)))
    
    for i, integrator in enumerate(integrators):
        # Create model
        model = TachyonicFieldTheory(n_tokens=n_tokens)
        
        # Use consistent initialization with fixed seed
        torch.manual_seed(42)
        t = torch.linspace(0, 3*np.pi, n_tokens, device=model.device)
        model.tokens['ell'] = 0.2 * t
        model.tokens['theta'] = t
        model.tokens['mass'] = model.tokens['ell'].clamp(min=1e-5)
        
        # Run evolution
        model.evolve(steps=steps, record_interval=5, integrator=integrator)
        
        # Get final state
        final_state = model.position_history[-1]
        
        # Create visualization in a subplot
        ax1 = plt.subplot(len(integrators), 2, i*2 + 1)
        ax2 = plt.subplot(len(integrators), 2, i*2 + 2)
        
        # Log-polar view
        ax1.scatter(final_state['theta'], final_state['ell'],
                   c=model.token_categories, cmap='viridis',
                   s=50, alpha=0.7)
        ax1.set_title(f'{integrator.capitalize()}: Log-Polar Space')
        ax1.set_xlabel('θ (angle)')
        ax1.set_ylabel('ln(r) (log-radius)')
        ax1.set_xlim(0, 2*np.pi)
        ax1.grid(True)
        
        # Cartesian view
        r = np.exp(final_state['ell'])
        x = r * np.cos(final_state['theta'])
        y = r * np.sin(final_state['theta'])
        
        scatter = ax2.scatter(x, y,
                   c=model.token_categories, cmap='viridis',
                   s=50, alpha=0.7)
        ax2.set_title(f'{integrator.capitalize()}: Cartesian Space')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_aspect('equal')
        ax2.grid(True)
        
        # Add colorbar with category labels
        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label('Token Category')
        cbar.set_ticks([0.5, 1.5, 2.5, 3.5, 4.5])
        cbar.set_ticklabels(['None', 'Well-aligned', 'Moderate', 'Misaligned', 'Frozen'])
        
        # Calculate pitch alignment statistics
        category_counts = np.bincount(model.token_categories.cpu().numpy(), minlength=5)
        alignment_ratio = (category_counts[1] + category_counts[4]) / n_tokens  # Well-aligned + frozen
        
        print(f"  {integrator}: Alignment ratio = {alignment_ratio:.4f}")
        
        # Add alignment statistics to plot
        ax2.text(0.05, 0.95, 
                f"Well-aligned: {category_counts[1]}\nModerate: {category_counts[2]}\n"
                f"Misaligned: {category_counts[3]}\nFrozen: {category_counts[4]}",
                transform=ax2.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "integrator_pitch_alignment.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run the integrator comparison
    run_integrator_comparison()