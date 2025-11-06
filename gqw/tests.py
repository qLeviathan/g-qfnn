#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for Tachyonic Field Resonator

Tests phi-twist injection and tracking resonance shell formation
"""

import numpy as np
import matplotlib.pyplot as plt
from core import TachyonicFieldResonator, FieldConfig, PHI
import os

# Create output directory if it doesn't exist
os.makedirs("output", exist_ok=True)

def test_phi_resonance_shells():
    """Test tracking of phi-based resonance shells"""
    print("\n=== Testing phi-based resonance shell tracking ===")
    
    # Create resonator with tracking of 8 phi layers
    config = FieldConfig(max_tokens=128, track_phi_n=8)
    resonator = TachyonicFieldResonator(config)
    
    # Inject tokens at specific phi^n depths
    for n in range(1, 6):
        # Add 10 tokens at each phi^n layer
        for i in range(10):
            # Exact phi^n value for ln(r)
            ell = np.log(PHI**n)
            # Distribute evenly in angle
            theta = i * 2 * np.pi / 10
            # Add token
            resonator.add_token(ell, theta, 0.0)
    
    print(f"Injected {resonator.n_active} tokens at phi^n depths")
    
    # Evolve system
    resonator.evolve(steps=100)
    
    # Check phi_n_counts tracking
    print("\nFinal phi^n layer distribution:")
    for i, phi_n in enumerate(resonator.phi_n_layers[:8]):
        total = resonator.phi_n_counts[i, 0]
        crystallized = resonator.phi_n_counts[i, 1]
        if total > 0:
            print(f"- φ^{i+1} = {phi_n:.3f}: {total} tokens ({crystallized} crystallized)")
    
    # Visualize results
    resonator.visualize_tokens(filename="output/phi_resonance_shells.png")
    resonator.visualize_phase_space_density(filename="output/phi_resonance_density.png")
    
    return resonator

def test_angular_inertia_tracking():
    """Test tracking of angular inertia through log-radial dimension"""
    print("\n=== Testing angular inertia tracking ===")
    
    # Create resonator
    config = FieldConfig(max_tokens=64)
    resonator = TachyonicFieldResonator(config)
    
    # Inject tokens in a pattern designed to track angular momentum
    # Place tokens in a logarithmic spiral
    for i in range(40):
        # Logarithmic spiral: r = a*exp(b*theta)
        b = 1 / (2 * np.pi)  # Spiral tightness
        theta = i * np.pi / 10
        r = np.exp(b * theta)
        ell = np.log(r)
        
        # Add token with varying strength
        strength = 1.0 + 0.5 * np.sin(theta)
        resonator.add_token(ell, theta, 0.0, strength)
    
    print(f"Injected {resonator.n_active} tokens in logarithmic spiral")
    
    # Track angular momentum through evolution
    angular_momentum_history = []
    
    # Custom evolution with tracking
    for step in range(150):
        resonator.step()
        
        # Calculate angular momentum (inertia)
        angular_momentum = 0.0
        for i in range(resonator.n_active):
            # r × v calculation in log-cylindrical coordinates
            r = np.exp(resonator.pos[i, 0])
            v_theta = resonator.v[i, 1]
            
            # L = r × v = r × (r * dθ/dt) = r² * dθ/dt
            angular_momentum += resonator.mass[i] * r**2 * v_theta
        
        angular_momentum_history.append(angular_momentum)
        
        # Print progress
        if (step + 1) % 30 == 0:
            print(f"Step {step+1}/150, Angular momentum: {angular_momentum:.6f}")
    
    # Plot angular momentum history
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(angular_momentum_history)) * resonator.cfg.m0**-2, 
             angular_momentum_history, 'b-', linewidth=2)
    plt.xlabel('Time')
    plt.ylabel('Angular Momentum')
    plt.title('Angular Momentum Evolution')
    plt.grid(True, alpha=0.3)
    plt.savefig("output/angular_momentum_history.png", dpi=300, bbox_inches='tight')
    
    # Visualize final state
    resonator.visualize_tokens(filename="output/angular_inertia_tokens.png")
    
    return resonator, angular_momentum_history

def test_levy_shock_injection():
    """Test Lévy-shock injection with alpha = phi"""
    print("\n=== Testing Lévy-shock injection ===")
    
    # Create resonator
    config = FieldConfig(max_tokens=128)
    resonator = TachyonicFieldResonator(config)
    
    # First add a ring of tokens at a specific depth
    base_ell = np.log(PHI**3)  # Target depth n=3
    n_tokens = 36
    
    for i in range(n_tokens):
        theta = i * 2 * np.pi / n_tokens
        resonator.add_token(base_ell, theta, 0.0)
    
    print(f"Injected {n_tokens} tokens at ℓ = {base_ell:.3f} (φ³)")
    
    # Track Lévy jumps
    levy_jumps = []
    
    # Apply Lévy shocks manually to verify alpha=phi
    for _ in range(1000):
        levy = resonator.stable_levy(alpha=PHI)
        levy_jumps.append(levy)
    
    # Plot distribution of Lévy jumps
    plt.figure(figsize=(10, 6))
    plt.hist(levy_jumps, bins=50, alpha=0.7, density=True)
    plt.xlabel('Lévy Jump Size')
    plt.ylabel('Probability Density')
    plt.title(f'Lévy Distribution with α = φ = {PHI:.6f}')
    plt.grid(True, alpha=0.3)
    plt.savefig("output/levy_jump_distribution.png", dpi=300, bbox_inches='tight')
    
    # Now evolve and track tachyonic events (which trigger Lévy jumps)
    resonator.evolve(steps=200)
    
    # Analyze tachyonic events
    if resonator.tachyonic_events:
        tach_positions = [event['position'] for event in resonator.tachyonic_events]
        tach_ell = [pos[0] for pos in tach_positions]
        tach_theta = [pos[1] for pos in tach_positions]
        tach_phi_ratio = [event['phi_ratio'] for event in resonator.tachyonic_events]
        
        # Plot tachyonic events in phase space
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(tach_ell, tach_theta, c=tach_phi_ratio, 
                             cmap='plasma', s=100, alpha=0.7)
        plt.colorbar(scatter, label='v/φ ratio')
        
        # Add phi^n lines
        for n in range(1, 6):
            ell_n = np.log(PHI**n)
            plt.axvline(x=ell_n, color=f'C{n}', linestyle='--', alpha=0.7,
                       label=f'ln(φ^{n}) = {ell_n:.3f}')
        
        plt.xlabel('ℓ = ln(r)')
        plt.ylabel('θ')
        plt.title('Tachyonic Events in Phase Space')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig("output/tachyonic_events.png", dpi=300, bbox_inches='tight')
    
    # Visualize final state
    resonator.visualize_tokens(filename="output/levy_shock_tokens.png")
    
    return resonator

def test_phase_alignment_freeze():
    """Test freezing when echo returns phase-aligned"""
    print("\n=== Testing phase alignment freezing ===")
    
    # Create resonator with lower freeze threshold for faster testing
    config = FieldConfig(max_tokens=64, freeze_epsilon=PHI**-2)
    resonator = TachyonicFieldResonator(config)
    
    # Add tokens in a pattern that will quickly align in phase
    # Using a few concentric rings with specific phase offsets
    for ring in range(3):
        n_tokens = 12
        ell = np.log(PHI**(ring+1))
        
        for i in range(n_tokens):
            theta = i * 2 * np.pi / n_tokens
            # Add phase offset per ring
            theta = (theta + ring * np.pi/6) % (2 * np.pi)
            resonator.add_token(ell, theta, 0.0)
    
    print(f"Injected {resonator.n_active} tokens in concentric rings")
    
    # Track phase alignment during evolution
    phase_coherence_history = []
    frozen_count_history = []
    
    # Custom evolution with tracking
    for step in range(150):
        resonator.step()
        
        # Calculate phase coherence (measure of alignment)
        coherence = 0.0
        for ring in range(3):
            # Get tokens in this ring
            ring_tokens = []
            for i in range(resonator.n_active):
                ell = resonator.pos[i, 0]
                if abs(ell - np.log(PHI**(ring+1))) < 0.1:
                    ring_tokens.append(i)
            
            if ring_tokens:
                # Calculate average phase vector
                sum_cos = 0.0
                sum_sin = 0.0
                for i in ring_tokens:
                    theta = resonator.pos[i, 1]
                    sum_cos += np.cos(theta)
                    sum_sin += np.sin(theta)
                
                # Normalize
                ring_coherence = np.sqrt(sum_cos**2 + sum_sin**2) / len(ring_tokens)
                coherence += ring_coherence / 3  # Average across rings
        
        phase_coherence_history.append(coherence)
        frozen_count_history.append(np.sum(resonator.froz))
        
        # Print progress
        if (step + 1) % 30 == 0:
            print(f"Step {step+1}/150, Phase coherence: {coherence:.4f}, "
                 f"Frozen tokens: {np.sum(resonator.froz)}")
    
    # Plot phase coherence and frozen count
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12), sharex=True)
    
    time = np.arange(len(phase_coherence_history)) * resonator.cfg.m0**-2
    
    # Phase coherence
    ax1.plot(time, phase_coherence_history, 'b-', linewidth=2)
    ax1.set_ylabel('Phase Coherence')
    ax1.set_title('Phase Alignment Evolution')
    ax1.grid(True, alpha=0.3)
    
    # Frozen count
    ax2.plot(time, frozen_count_history, 'g-', linewidth=2)
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Frozen Token Count')
    ax2.set_title('Crystallization Progress')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("output/phase_alignment_evolution.png", dpi=300, bbox_inches='tight')
    
    # Visualize final state
    resonator.visualize_tokens(filename="output/phase_alignment_tokens.png")
    
    return resonator, phase_coherence_history, frozen_count_history

def main():
    """Run all tests"""
    print("=== Tachyonic Field Resonator Tests ===")
    
    # Run tests
    test_phi_resonance_shells()
    test_angular_inertia_tracking()
    test_levy_shock_injection()
    test_phase_alignment_freeze()
    
    print("\nAll tests completed successfully!")

if __name__ == "__main__":
    main()