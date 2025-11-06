#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phi Shell Injector - Focused Test

Injects a phi-twist at ln(r₀) with specific angular depth n
Tracks radial inertia via ln(r) and monitors angular flux
Freezes geometry when echo returns phase-aligned

Creates a highly controlled test environment for studying 
phi-resonance shells and their stability.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import os
from core import TachyonicFieldResonator, FieldConfig, PHI, DT

# Create output directory if it doesn't exist
os.makedirs("outputs/phi_twist", exist_ok=True)

def phi_twist_injection_test():
    """
    Test specific injection of a phi-twist at ln(r₀) with angular depth n=3
    Track the radial inertia and monitor for resonance shells
    """
    print("\n=== Phi-Twist Injection Test ===")
    
    # Create resonator with lower freeze threshold for quicker results
    config = FieldConfig(max_tokens=64, freeze_epsilon=PHI**-2.5)
    resonator = TachyonicFieldResonator(config)
    
    # Choose specific phi shell for injection (n=3)
    shell_n = 3
    base_ell = np.log(PHI**shell_n)
    
    print(f"Target phi-shell: φ^{shell_n} (ln(r) = {base_ell:.4f})")
    
    # Inject tokens at the specific shell with angular coherence
    n_tokens = 24
    for i in range(n_tokens):
        # Angular depth using golden ratio
        theta = i * 2 * np.pi / n_tokens
        
        # Add tokens exactly at the phi-shell
        resonator.add_token(base_ell, theta, 0.0)
    
    print(f"Injected {n_tokens} tokens at phi-shell φ^{shell_n}")
    
    # Track important metrics during evolution
    times = []
    radial_inertia = []  # Measure of radial momentum
    angular_flux = []    # Measure of angular momentum flux
    frozen_count = []    # Number of crystallized tokens
    phase_coherence = [] # Measure of phase alignment
    
    # Record initial state
    resonator.visualize_tokens(filename=f"outputs/phi_twist/phi_twist_initial.png")
    
    # Evolve with detailed tracking
    max_steps = 150
    print(f"Evolving for {max_steps} steps...")
    
    for step in range(max_steps):
        # Perform evolution step
        resonator.step()
        
        # Record time
        times.append(resonator.t)
        
        # Calculate radial inertia (sum of |v_r|)
        r_inertia = 0.0
        for i in range(resonator.n_active):
            if not resonator.froz[i]:
                r_inertia += np.abs(resonator.v[i, 0]) * resonator.mass[i]
        radial_inertia.append(r_inertia)
        
        # Calculate angular flux (sum of angular momentum change)
        a_flux = 0.0
        for i in range(resonator.n_active):
            if not resonator.froz[i]:
                # Clip ell to prevent overflow
                ell_safe = min(resonator.pos[i, 0], 20.0)
                r = np.exp(ell_safe)
                # Angular momentum flux = r²θ̇
                a_flux += resonator.mass[i] * r**2 * resonator.v[i, 1]
        angular_flux.append(a_flux)
        
        # Count frozen tokens
        frozen_count.append(np.sum(resonator.froz[:resonator.n_active]))
        
        # Calculate phase coherence
        cos_sum = 0.0
        sin_sum = 0.0
        for i in range(resonator.n_active):
            theta = resonator.pos[i, 1]
            cos_sum += np.cos(theta)
            sin_sum += np.sin(theta)
        coherence = np.sqrt(cos_sum**2 + sin_sum**2) / resonator.n_active
        phase_coherence.append(coherence)
        
        # Progress reporting
        if (step + 1) % 10 == 0:
            print(f"Step {step+1}/{max_steps}, Frozen: {frozen_count[-1]}, "
                 f"Coherence: {coherence:.4f}")
            
            # Save intermediate state every 50 steps
            if (step + 1) % 50 == 0:
                resonator.visualize_tokens(
                    filename=f"output/phi_twist_step_{step+1}.png")
        
        # Early stopping if all tokens frozen
        if frozen_count[-1] == resonator.n_active:
            print(f"All tokens crystallized at step {step+1}. Stopping early.")
            break
    
    # Record final state
    resonator.visualize_tokens(filename=f"output/phi_twist_final.png")
    
    # Create combined visualization of metrics
    create_combined_metrics_plot(times, radial_inertia, angular_flux, 
                               frozen_count, phase_coherence)
    
    # Create phi-shell distribution analysis
    analyze_phi_shell_distribution(resonator)
    
    return resonator

def create_combined_metrics_plot(times, radial_inertia, angular_flux, 
                               frozen_count, phase_coherence):
    """Create a combined plot of all tracking metrics"""
    fig, axes = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
    
    # Normalize for better visualization
    max_r_inertia = max(np.abs(np.array(radial_inertia))) or 1
    r_inertia_norm = np.array(radial_inertia) / max_r_inertia
    
    max_a_flux = max(np.abs(np.array(angular_flux))) or 1
    a_flux_norm = np.array(angular_flux) / max_a_flux
    
    # Plot radial inertia
    axes[0].plot(times, r_inertia_norm, 'b-', linewidth=2)
    axes[0].set_ylabel('Radial Inertia\n(normalized)')
    axes[0].set_title('Radial Momentum Evolution')
    axes[0].grid(True, alpha=0.3)
    
    # Plot angular flux
    axes[1].plot(times, a_flux_norm, 'r-', linewidth=2)
    axes[1].set_ylabel('Angular Flux\n(normalized)')
    axes[1].set_title('Angular Momentum Flux')
    axes[1].grid(True, alpha=0.3)
    
    # Plot frozen count
    axes[2].plot(times, frozen_count, 'g-', linewidth=2)
    axes[2].set_ylabel('Frozen Token Count')
    axes[2].set_title('Crystallization Progress')
    axes[2].grid(True, alpha=0.3)
    
    # Plot phase coherence
    axes[3].plot(times, phase_coherence, 'm-', linewidth=2)
    axes[3].set_xlabel('Time')
    axes[3].set_ylabel('Phase Coherence')
    axes[3].set_title('Angular Alignment')
    axes[3].grid(True, alpha=0.3)
    
    # Add phi-cycle markers
    for i in range(1, 6):
        cycle_time = i * 2 * np.pi / (PHI * DT)
        if cycle_time <= max(times):
            for ax in axes:
                ax.axvline(x=cycle_time, color='k', linestyle='--', alpha=0.3,
                          label=f'φ-cycle {i}' if i == 1 else None)
    
    # Add legend to top plot
    axes[0].legend()
    
    plt.tight_layout()
    plt.savefig("output/phi_twist_metrics.png", dpi=300, bbox_inches='tight')
    print("Saved combined metrics visualization to output/phi_twist_metrics.png")

def analyze_phi_shell_distribution(resonator):
    """Analyze the final distribution of tokens across phi-shells"""
    # Create histogram of ln(r) values
    ell_values = resonator.pos[:resonator.n_active, 0]
    
    # Convert to phi-units
    phi_units = ell_values / np.log(PHI)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create histogram
    bins = np.linspace(0, 8, 33)  # Fine-grained bins
    n, bins, patches = ax.hist(phi_units, bins=bins, alpha=0.7, 
                             color='skyblue', edgecolor='black')
    
    # Highlight integer phi values
    for i in range(1, 8):
        ax.axvline(x=i, color=f'C{i}', linestyle='--', linewidth=2,
                 label=f'φ^{i}')
    
    # Color the histogram bars based on proximity to integer phi values
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    for i, center in enumerate(bin_centers):
        # Find nearest integer
        nearest_int = round(center)
        # Calculate distance to nearest integer (0-0.5)
        dist = abs(center - nearest_int)
        # Normalize distance (0-1)
        norm_dist = 1 - min(dist * 2, 1.0)
        # Set color intensity based on proximity
        if nearest_int == 0:
            color = (0.5, 0.5, 0.5)  # Gray for zero
        else:
            cmap = cm.get_cmap('viridis')
            color = cmap(nearest_int / 8)
        # Update patch color with alpha based on proximity
        patches[i].set_facecolor((*color[:3], 0.3 + 0.7 * norm_dist))
    
    # Add labels and title
    ax.set_xlabel('ln(r) / ln(φ)')
    ax.set_ylabel('Token Count')
    ax.set_title('Token Distribution Across φ-Shells')
    
    # Add legend
    ax.legend()
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Save figure
    plt.savefig("output/phi_twist_shell_distribution.png", dpi=300, bbox_inches='tight')
    print("Saved phi-shell distribution analysis to output/phi_twist_shell_distribution.png")

    # Also create polar plot showing final token positions
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection': 'polar'})
    
    # Extract token positions
    theta = resonator.pos[:resonator.n_active, 1]
    r = np.exp(resonator.pos[:resonator.n_active, 0])
    
    # Color based on crystallization
    colors = ['blue' if f else 'red' for f in resonator.froz[:resonator.n_active]]
    
    # Create scatter plot
    scatter = ax.scatter(theta, r, c=colors, s=100, alpha=0.7)
    
    # Add phi-shell circles
    for i in range(1, 8):
        r_i = PHI**i
        ax.plot(np.linspace(0, 2*np.pi, 100), [r_i]*100, 
               color=f'C{i}', linestyle='--', alpha=0.5,
               label=f'φ^{i} = {r_i:.3f}')
    
    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
    
    # Set title
    ax.set_title('Final Token Positions in Polar Coordinates')
    
    # Save figure
    plt.savefig("output/phi_twist_polar.png", dpi=300, bbox_inches='tight')
    print("Saved polar visualization to output/phi_twist_polar.png")

if __name__ == "__main__":
    print("=== Phi Shell Injector - Focused Test ===")
    phi_twist_injection_test()
    print("\nTest completed successfully!")