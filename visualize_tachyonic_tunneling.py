import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import time
from tachyonic_gpu import TachyonicGPU

# Constants
PHI = (1 + np.sqrt(5)) / 2  # Golden ratio ≈ 1.618033988749895

def run_tunneling_visualization(n_tokens=256, steps=300, save_dir="output"):
    """
    Run tachyonic field evolution and generate visualizations focused on tunneling.
    
    Args:
        n_tokens: Number of tokens to evolve
        steps: Number of evolution steps
        save_dir: Directory to save visualizations
    """
    print("\n===== TACHYONIC TUNNELING VISUALIZATION =====")
    print(f"Using device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # Create output directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Create model with alternate initialization to promote crystallization
    model = TachyonicGPU(n_tokens=n_tokens)
    
    # Modify initial positions to create a more interesting pattern
    # Use a fixed small random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Modify token charges - create clusters with same charge
    charge_groups = 4
    tokens_per_group = n_tokens // charge_groups
    
    for i in range(charge_groups):
        start_idx = i * tokens_per_group
        end_idx = (i + 1) * tokens_per_group if i < charge_groups - 1 else n_tokens
        
        # Alternate between positive and negative charge groups
        charge = 1.0 if i % 2 == 0 else -1.0
        model.tokens['s'][start_idx:end_idx] = charge
    
    # Run evolution with detailed recording
    print(f"\nEvolving {n_tokens} tokens for {steps} steps...")
    start_time = time.time()
    
    model.evolve(steps=steps, record_interval=1)
    
    elapsed = time.time() - start_time
    print(f"Evolution completed in {elapsed:.2f} seconds ({steps/elapsed:.2f} steps/sec)")
    
    # Generate visualizations
    print("\nCreating visualizations...")
    
    # 1. Basic field visualization
    model.visualize_field(save_path=os.path.join(save_dir, "tachyonic_field_final.png"))
    
    # 2. Tachyonic events visualization
    model.visualize_tachyonic_events(save_path=os.path.join(save_dir, "tachyonic_tunneling_events.png"))
    
    # 3. Additional visualizations that don't rely on levy_jump which might be NaN
    create_tachyonic_timeline(model, os.path.join(save_dir, "tachyonic_events_timeline.png"))
    create_phase_space_trajectory(model, os.path.join(save_dir, "phase_space_trajectory.png"))
    create_levy_jump_distribution(model, os.path.join(save_dir, "tachyonic_tokens_positions.png"))
    
    # Skip 3D visualization and energy dynamics if there are issues
    if len(model.tachyonic_events) > 0 and len(model.energy_history) > 0 and not all(e == 0 for e in model.energy_history):
        create_3d_helical_evolution(model, os.path.join(save_dir, "3d_helical_evolution.png"))
        create_energy_dynamics(model, os.path.join(save_dir, "energy_dynamics.png"))
    
    print(f"\nAll visualizations saved to {save_dir}/")
    print(f"Total tachyonic events: {len(model.tachyonic_events)}")

def create_tachyonic_timeline(model, save_path):
    """Create visualization of tachyonic events over time."""
    if not model.tachyonic_events:
        print("No tachyonic events to visualize.")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Extract data
    steps = np.array([event['step'] for event in model.tachyonic_events])
    indices = np.array([event['index'] for event in model.tachyonic_events])
    
    # Create event count per step
    max_step = max(steps)
    step_counts = np.zeros(max_step + 1)
    for step in steps:
        step_counts[step] += 1
    
    # Plot event counts
    ax.bar(np.arange(len(step_counts)), step_counts, alpha=0.5, color='purple', 
           label='Tachyonic events per step')
    
    # Smooth curve for trend
    from scipy.ndimage import gaussian_filter1d
    smoothed = gaussian_filter1d(step_counts, sigma=3)
    ax.plot(smoothed, color='blue', linewidth=2, label='Smoothed trend')
    
    # Mark significant events (steps with multiple transitions)
    significant_steps = np.where(step_counts > 2)[0]
    if len(significant_steps) > 0:
        ax.scatter(significant_steps, step_counts[significant_steps], 
                   color='red', s=100, marker='*', label='Significant events (>2 transitions)')
    
    # Add energy curve on secondary y-axis
    if model.energy_history:
        ax2 = ax.twinx()
        energy_steps = np.arange(len(model.energy_history))
        ax2.plot(energy_steps, model.energy_history, 'g-', linewidth=1.5, alpha=0.7, label='Energy')
        ax2.set_ylabel('System Energy', color='g')
        ax2.tick_params(axis='y', colors='g')
    
    # Labels and formatting
    ax.set_xlabel('Evolution Step')
    ax.set_ylabel('Number of Tachyonic Events')
    ax.set_title('Tachyonic Tunneling Timeline')
    ax.legend(loc='upper left')
    if model.energy_history:
        ax2.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Tachyonic timeline visualization saved to {save_path}")

def create_phase_space_trajectory(model, save_path):
    """Visualize token trajectories in phase space with tunneling events."""
    if not model.position_history:
        print("No position history recorded.")
        return
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Select a subset of tachyonic events to track
    if not model.tachyonic_events:
        print("No tachyonic events to visualize.")
        tachyonic_indices = []
    else:
        tachyonic_counts = {}
        for event in model.tachyonic_events:
            idx = event['index']
            tachyonic_counts[idx] = tachyonic_counts.get(idx, 0) + 1
        
        # Get indices with multiple tachyonic events (more interesting)
        multi_tachyonic = [idx for idx, count in tachyonic_counts.items() if count > 1]
        
        # If we don't have enough multi-tachyonic tokens, include some single-tachyonic ones
        if len(multi_tachyonic) < 5:
            single_tachyonic = [idx for idx, count in tachyonic_counts.items() if count == 1]
            tachyonic_indices = multi_tachyonic + single_tachyonic[:5-len(multi_tachyonic)]
        else:
            # Just use the first 5 multi-tachyonic tokens
            tachyonic_indices = multi_tachyonic[:5]
    
    # Extract trajectories
    x_trajectories = {}
    y_trajectories = {}
    
    # Track both tachyonic and non-tachyonic tokens
    all_indices = list(tachyonic_indices)
    
    # Add some non-tachyonic tokens for comparison
    non_tachyonic = []
    for i in range(model.n_tokens):
        if i not in tachyonic_indices and len(non_tachyonic) < 3:
            non_tachyonic.append(i)
    
    all_indices.extend(non_tachyonic)
    
    # Build trajectories for selected tokens
    for idx in all_indices:
        x_trajectories[idx] = []
        y_trajectories[idx] = []
        
        for step, state in enumerate(model.position_history):
            ell = state['ell'][idx].item()
            theta = state['theta'][idx].item()
            
            # Convert to Cartesian
            r = np.exp(np.clip(ell, -20, 20))
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            
            x_trajectories[idx].append(x)
            y_trajectories[idx].append(y)
    
    # Plot trajectories
    for i, idx in enumerate(all_indices):
        # Use different color for tachyonic vs non-tachyonic
        if idx in tachyonic_indices:
            color = plt.cm.tab10(i % 10)
            linestyle = '-'
            linewidth = 2
            label = f"Token {idx} (tachyonic)"
            alpha = 0.8
        else:
            color = 'gray'
            linestyle = '--'
            linewidth = 1
            label = f"Token {idx} (non-tachyonic)"
            alpha = 0.5
        
        ax.plot(x_trajectories[idx], y_trajectories[idx], 
               color=color, linestyle=linestyle, linewidth=linewidth, 
               alpha=alpha, label=label)
        
        # Mark starting point
        ax.scatter(x_trajectories[idx][0], y_trajectories[idx][0], 
                  color=color, s=100, marker='o')
        
        # Mark ending point
        ax.scatter(x_trajectories[idx][-1], y_trajectories[idx][-1], 
                  color=color, s=100, marker='*')
    
    # Mark tachyonic events along trajectories
    for event in model.tachyonic_events:
        if event['index'] in tachyonic_indices:
            idx = event['index']
            step = event['step']
            if step < len(x_trajectories[idx]):
                ax.scatter(x_trajectories[idx][step], y_trajectories[idx][step], 
                          color='red', s=150, marker='x', alpha=0.8, linewidths=2)
    
    # Add φ-based circles
    theta_circle = np.linspace(0, 2*np.pi, 100)
    for i in range(1, 6):
        r = PHI**i
        x_circle = r * np.cos(theta_circle)
        y_circle = r * np.sin(theta_circle)
        ax.plot(x_circle, y_circle, 'k--', alpha=0.3, linewidth=1)
        ax.text(r, 0, f"φ^{i}", fontsize=8, alpha=0.6)
    
    # Formatting
    ax.set_xlabel('X = r·cos(θ)')
    ax.set_ylabel('Y = r·sin(θ)')
    ax.set_title('Token Trajectories with Tachyonic Tunneling Events')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Phase space trajectory visualization saved to {save_path}")

def create_levy_jump_distribution(model, save_path):
    """Visualize the distribution of Lévy jumps."""
    if not model.tachyonic_events:
        print("No tachyonic events to visualize.")
        return
    
    # Create a simple figure to show tunneling events by position
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot the final positions of all tokens
    final_state = model.position_history[-1]
    ell_final = final_state['ell'].cpu().numpy()
    theta_final = final_state['theta'].cpu().numpy()
    
    # Convert to Cartesian
    r_final = np.exp(np.clip(ell_final, -20, 20))
    x_final = r_final * np.cos(theta_final)
    y_final = r_final * np.sin(theta_final)
    
    # Plot all tokens
    mask_final = np.isfinite(x_final) & np.isfinite(y_final)
    ax.scatter(x_final[mask_final], y_final[mask_final], 
              c='lightgray', s=30, alpha=0.3, label='All tokens')
    
    # Plot tachyonic event tokens
    tachyonic_indices = list(set([event['index'] for event in model.tachyonic_events]))
    
    # Extract positions of tachyonic tokens
    x_tachy = []
    y_tachy = []
    for idx in tachyonic_indices:
        if idx < len(x_final):
            x_tachy.append(x_final[idx])
            y_tachy.append(y_final[idx])
    
    ax.scatter(x_tachy, y_tachy, c='red', s=80, alpha=0.8, label='Tachyonic tokens')
    
    # Add circles at φ^n radii
    theta_circle = np.linspace(0, 2*np.pi, 100)
    for i in range(1, 6):
        r_circle = PHI**i
        x_circle = r_circle * np.cos(theta_circle)
        y_circle = r_circle * np.sin(theta_circle)
        ax.plot(x_circle, y_circle, 'k--', alpha=0.3, linewidth=1)
        ax.text(r_circle, 0, f"φ^{i}", fontsize=8, alpha=0.6)
    
    # Add title and labels
    ax.set_title(f'Tokens with Tachyonic Events ({len(tachyonic_indices)} tokens)')
    ax.set_xlabel('X = r·cos(θ)')
    ax.set_ylabel('Y = r·sin(θ)')
    ax.set_aspect('equal')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Lévy jump visualization saved to {save_path}")

def create_3d_helical_evolution(model, save_path):
    """Create 3D visualization of helical evolution with tunneling events."""
    if not model.position_history:
        print("No position history recorded.")
        return
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Select tokens with tachyonic events
    if model.tachyonic_events:
        tachyonic_indices = list(set([event['index'] for event in model.tachyonic_events]))
        tachyonic_indices = tachyonic_indices[:5]  # Limit to 5 for clarity
    else:
        tachyonic_indices = []
    
    # Also select a few non-tachyonic tokens for comparison
    non_tachyonic = []
    for i in range(model.n_tokens):
        if i not in tachyonic_indices and len(non_tachyonic) < 3:
            non_tachyonic.append(i)
    
    all_indices = tachyonic_indices + non_tachyonic
    
    # Extract trajectories
    for idx in all_indices:
        # Get position history
        ell = [state['ell'][idx].item() for state in model.position_history]
        theta = [state['theta'][idx].item() for state in model.position_history]
        z = [state['z'][idx].item() for state in model.position_history]
        
        # Convert to Cartesian
        r = np.exp(np.clip(ell, -20, 20))
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        
        # Plot trajectory
        if idx in tachyonic_indices:
            color = plt.cm.tab10(tachyonic_indices.index(idx))
            label = f"Token {idx} (tachyonic)"
            linewidth = 2
            alpha = 0.8
        else:
            color = 'gray'
            label = f"Token {idx} (non-tachyonic)"
            linewidth = 1
            alpha = 0.5
        
        ax.plot(x, y, z, color=color, linewidth=linewidth, alpha=alpha, label=label)
        
        # Mark start and end points
        ax.scatter(x[0], y[0], z[0], color=color, s=50, marker='o')
        ax.scatter(x[-1], y[-1], z[-1], color=color, s=100, marker='*')
        
        # Mark tachyonic events
        for event in model.tachyonic_events:
            if event['index'] == idx and event['step'] < len(ell):
                step = event['step']
                ax.scatter(x[step], y[step], z[step], color='red', s=150, marker='x')
    
    # Add reference helical structure
    t = np.linspace(0, 4*np.pi, 200)
    r_ref = PHI
    x_ref = r_ref * np.cos(t)
    y_ref = r_ref * np.sin(t)
    z_ref = 2*t
    
    ax.plot(x_ref, y_ref, z_ref, 'k--', alpha=0.3, linewidth=1, 
           label='Reference helix (uniform motion)')
    
    # Add φ cylinders at different heights
    theta_circle = np.linspace(0, 2*np.pi, 50)
    z_levels = np.linspace(0, 2*np.pi, 5)
    
    for z_level in z_levels:
        for i in range(1, 4):  # φ, φ², φ³
            r_circle = PHI**i
            x_circle = r_circle * np.cos(theta_circle)
            y_circle = r_circle * np.sin(theta_circle)
            
            ax.plot(x_circle, y_circle, [z_level] * len(theta_circle), 
                   color='gray', alpha=0.2, linewidth=0.5)
    
    # Formatting
    ax.set_xlabel('X = r·cos(θ)')
    ax.set_ylabel('Y = r·sin(θ)')
    ax.set_zlabel('Z (rotor phase)')
    ax.set_title('3D Helical Evolution with Tachyonic Tunneling')
    
    # Add legend
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"3D helical evolution visualization saved to {save_path}")

def create_energy_dynamics(model, save_path):
    """Visualize energy dynamics around tunneling events."""
    if not model.tachyonic_events or not model.energy_history:
        print("Insufficient history for energy dynamics visualization.")
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # 1. Energy history with tachyonic events marked
    steps = np.arange(len(model.energy_history))
    ax1.plot(steps, model.energy_history, 'b-', linewidth=2, label='System Energy')
    
    # Mark tachyonic events
    event_steps = [event['step'] for event in model.tachyonic_events 
                  if event['step'] < len(model.energy_history)]
    
    if event_steps:
        event_energies = [model.energy_history[step] for step in event_steps]
        ax1.scatter(event_steps, event_energies, color='red', s=80, marker='*', 
                   label='Tachyonic Events')
    
    ax1.set_title('Energy Evolution with Tachyonic Events')
    ax1.set_xlabel('Evolution Step')
    ax1.set_ylabel('System Energy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Energy change before/after tachyonic events
    if len(event_steps) > 1:
        # Calculate energy changes
        energy_changes = []
        
        for step in event_steps:
            if step > 0 and step < len(model.energy_history) - 1:
                # Energy before event
                e_before = model.energy_history[step-1]
                
                # Energy after event
                e_after = model.energy_history[step+1]
                
                # Percent change
                change = (e_after - e_before) / (abs(e_before) + 1e-10) * 100
                energy_changes.append(change)
        
        # Plot energy change distribution
        ax2.hist(energy_changes, bins=20, color='green', alpha=0.7)
        ax2.axvline(x=0, color='k', linestyle='--', alpha=0.5)
        ax2.axvline(x=np.mean(energy_changes), color='r', linestyle='-', 
                   label=f'Mean: {np.mean(energy_changes):.2f}%')
        
        ax2.set_title('Energy Change Distribution After Tachyonic Events')
        ax2.set_xlabel('Percent Energy Change (%)')
        ax2.set_ylabel('Frequency')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'Insufficient data for energy change analysis', 
                ha='center', va='center', fontsize=12, transform=ax2.transAxes)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Energy dynamics visualization saved to {save_path}")

if __name__ == "__main__":
    run_tunneling_visualization(n_tokens=256, steps=300)