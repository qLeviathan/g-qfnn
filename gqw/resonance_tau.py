#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resonance Tau Evolution Analysis

This script analyzes how phi-resonance evolves over τ (tau) cycles,
where each τ represents a full 2π rotation of the field rotor.

It demonstrates how tokens self-organize to phi-resonance shells and
how angular inertia propagates through the log-radial dimension over time.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, gridspec, animation
import os
from core import TachyonicFieldResonator, FieldConfig, PHI, DT
import time
from typing import List, Dict, Tuple, Optional

# Ensure output directory exists
os.makedirs("outputs/resonance_tau", exist_ok=True)

class ResonanceTauAnalyzer:
    """
    Analyzes the evolution of phi-resonance over tau cycles.
    """
    
    def __init__(self, max_tau: int = 5, tokens_per_shell: int = 8, 
                n_shells: int = 5):
        """
        Initialize the analyzer.
        
        Args:
            max_tau: Maximum number of tau cycles to analyze
            tokens_per_shell: Number of tokens to place on each phi-shell
            n_shells: Number of phi-shells to analyze
        """
        self.max_tau = max_tau
        self.tokens_per_shell = tokens_per_shell
        self.n_shells = n_shells
        
        # Configure resonator
        self.config = FieldConfig(
            max_tokens=tokens_per_shell * n_shells,
            freeze_epsilon=PHI**-2.5,  # More sensitive freezing for visualization
            track_phi_n=8
        )
        
        # Create resonator
        self.resonator = TachyonicFieldResonator(self.config)
        
        # Initialize data structures for tracking
        self.tau_history = []
        self.phi_shell_populations = []
        self.phi_shell_crystallized = []
        self.angular_inertia_history = []
        self.radial_inertia_history = []
        self.phase_coherence_history = []
        
        # Steps per tau cycle (2π rotation)
        self.steps_per_tau = int(2 * np.pi / (self.config.m0**-2 * self.resonator.cfg.omega_z))
        
        print(f"Initialized Resonance Tau Analyzer")
        print(f"  Max tau cycles: {max_tau}")
        print(f"  Tokens per shell: {tokens_per_shell}")
        print(f"  Phi shells: {n_shells}")
        print(f"  Steps per tau cycle: {self.steps_per_tau}")
    
    def initialize_shells(self):
        """
        Initialize tokens on phi-shells with controlled angular distribution.
        """
        # Place tokens on each phi-shell
        for n in range(1, self.n_shells + 1):
            # Calculate ln(r) for this phi-shell
            ell = np.log(PHI**n)
            
            print(f"Placing {self.tokens_per_shell} tokens on phi-shell φ^{n} (ℓ = {ell:.4f})")
            
            # Place tokens with evenly distributed angles
            for i in range(self.tokens_per_shell):
                # Base angle
                theta = i * 2 * np.pi / self.tokens_per_shell
                
                # Add slight perturbation for visual separation
                # Higher shells get larger perturbation to create spiral effect
                perturb = 0.1 * (n / self.n_shells) * np.sin(i * PHI)
                theta = (theta + perturb) % (2 * np.pi)
                
                # Add token to resonator
                self.resonator.add_token(ell, theta, 0.0)
        
        print(f"Initialized {self.resonator.n_active} tokens across {self.n_shells} phi-shells")
    
    def evolve_tau_cycles(self):
        """
        Evolve the field for multiple tau cycles, tracking metrics at each tau.
        """
        # Initialize metrics
        current_tau = 0
        total_steps = self.max_tau * self.steps_per_tau
        step_count = 0
        
        # Track initial state (tau = 0)
        self._record_metrics(current_tau)
        
        # Save initial state visualization
        self.resonator.visualize_tokens(
            filename=f"outputs/resonance_tau/tokens_tau{current_tau:.1f}.png")
        
        start_time = time.time()
        
        # Evolve for max_tau cycles
        while current_tau < self.max_tau:
            # Evolve for one step
            self.resonator.step()
            step_count += 1
            
            # Check if we've completed a tau cycle
            current_tau = step_count / self.steps_per_tau
            
            # Record metrics at 0.1 tau intervals
            if current_tau * 10 % 1 < 0.1:  # Every 0.1 tau
                # Record metrics
                self._record_metrics(current_tau)
                
                # Save visualization at half tau and full tau points
                if current_tau * 2 % 1 < 0.1:  # Every 0.5 tau
                    self.resonator.visualize_tokens(
                        filename=f"outputs/resonance_tau/tokens_tau{current_tau:.1f}.png")
            
            # Progress reporting
            if step_count % 10 == 0:
                elapsed = time.time() - start_time
                frozen = np.sum(self.resonator.froz)
                tachyonic = len(self.resonator.tachyonic_events)
                
                print(f"Tau: {current_tau:.2f}/{self.max_tau:.1f} "
                     f"(Step {step_count}/{total_steps}), "
                     f"Elapsed: {elapsed:.1f}s, "
                     f"Frozen: {frozen}, Tachyonic: {tachyonic}")
        
        # Final state visualization
        self.resonator.visualize_tokens(
            filename=f"outputs/resonance_tau/tokens_final.png")
        
        # Analyze and visualize results
        self.analyze_results()
    
    def _record_metrics(self, tau: float):
        """
        Record metrics at current tau value.
        
        Args:
            tau: Current tau cycle value
        """
        # Store tau
        self.tau_history.append(tau)
        
        # Track phi-shell populations
        phi_shells = np.zeros(self.n_shells)
        phi_crystallized = np.zeros(self.n_shells)
        
        # For each token, determine which phi-shell it belongs to
        for i in range(self.resonator.n_active):
            ell = self.resonator.pos[i, 0]
            phi_unit = ell / np.log(PHI)
            
            # Check which phi-shell it's closest to
            nearest_n = int(round(phi_unit))
            
            # Only count if within our tracked shells
            if 1 <= nearest_n <= self.n_shells:
                phi_shells[nearest_n - 1] += 1
                
                if self.resonator.froz[i]:
                    phi_crystallized[nearest_n - 1] += 1
        
        # Store metrics
        self.phi_shell_populations.append(phi_shells.copy())
        self.phi_shell_crystallized.append(phi_crystallized.copy())
        
        # Calculate angular inertia (momentum flux)
        angular_inertia = np.zeros(self.n_shells)
        for i in range(self.resonator.n_active):
            ell = self.resonator.pos[i, 0]
            phi_unit = ell / np.log(PHI)
            nearest_n = int(round(phi_unit))
            
            if 1 <= nearest_n <= self.n_shells and not self.resonator.froz[i]:
                # Safely calculate r to avoid overflow
                r = np.exp(min(ell, 20.0))
                
                # Angular momentum ~ r² * v_theta
                v_theta = self.resonator.v[i, 1]
                angular_inertia[nearest_n - 1] += self.resonator.mass[i] * r**2 * abs(v_theta)
        
        self.angular_inertia_history.append(angular_inertia.copy())
        
        # Calculate radial inertia
        radial_inertia = np.zeros(self.n_shells)
        for i in range(self.resonator.n_active):
            ell = self.resonator.pos[i, 0]
            phi_unit = ell / np.log(PHI)
            nearest_n = int(round(phi_unit))
            
            if 1 <= nearest_n <= self.n_shells and not self.resonator.froz[i]:
                # Radial momentum ~ m * v_r
                v_r = self.resonator.v[i, 0]
                radial_inertia[nearest_n - 1] += self.resonator.mass[i] * abs(v_r)
        
        self.radial_inertia_history.append(radial_inertia.copy())
        
        # Calculate phase coherence per shell
        phase_coherence = np.zeros(self.n_shells)
        for n in range(1, self.n_shells + 1):
            # Find tokens in this shell
            shell_tokens = []
            for i in range(self.resonator.n_active):
                ell = self.resonator.pos[i, 0]
                phi_unit = ell / np.log(PHI)
                
                if abs(phi_unit - n) < 0.2:  # Within 0.2 phi units
                    shell_tokens.append(i)
            
            if shell_tokens:
                # Calculate phase coherence (average complex phase)
                sum_cos = 0.0
                sum_sin = 0.0
                for i in shell_tokens:
                    theta = self.resonator.pos[i, 1]
                    sum_cos += np.cos(theta)
                    sum_sin += np.sin(theta)
                
                # Normalize (magnitude of average complex phase)
                coherence = np.sqrt(sum_cos**2 + sum_sin**2) / len(shell_tokens)
                phase_coherence[n - 1] = coherence
        
        self.phase_coherence_history.append(phase_coherence.copy())
    
    def analyze_results(self):
        """Analyze and visualize results."""
        # Convert lists to arrays for easier manipulation
        tau = np.array(self.tau_history)
        pop = np.array(self.phi_shell_populations)
        cryst = np.array(self.phi_shell_crystallized)
        ang_inertia = np.array(self.angular_inertia_history)
        rad_inertia = np.array(self.radial_inertia_history)
        phase_coh = np.array(self.phase_coherence_history)
        
        # Normalize angular and radial inertia for better visualization
        ang_inertia_norm = np.zeros_like(ang_inertia)
        rad_inertia_norm = np.zeros_like(rad_inertia)
        
        for n in range(self.n_shells):
            if np.max(ang_inertia[:, n]) > 0:
                ang_inertia_norm[:, n] = ang_inertia[:, n] / np.max(ang_inertia[:, n])
            if np.max(rad_inertia[:, n]) > 0:
                rad_inertia_norm[:, n] = rad_inertia[:, n] / np.max(rad_inertia[:, n])
        
        # Create comprehensive visualization
        self._create_tau_evolution_plot(tau, pop, cryst, 
                                       ang_inertia_norm, rad_inertia_norm, phase_coh)
        
        # Create animation of token evolution
        self._create_token_evolution_animation()
        
        # Create phi-shell distribution over tau
        self._create_phi_distribution_plot()
    
    def _create_tau_evolution_plot(self, tau, pop, cryst, 
                                  ang_inertia, rad_inertia, phase_coh):
        """
        Create comprehensive visualization of metrics over tau cycles.
        """
        # Create figure with subplots
        fig = plt.figure(figsize=(15, 20))
        gs = gridspec.GridSpec(6, 1, height_ratios=[1, 1, 1, 1, 1, 1])
        
        # 1. Population per phi-shell
        ax1 = plt.subplot(gs[0])
        for n in range(self.n_shells):
            ax1.plot(tau, pop[:, n], 'o-', label=f'φ^{n+1}', color=f'C{n}')
        
        ax1.set_ylabel('Token Count')
        ax1.set_title('Token Population per φ-Shell')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 2. Crystallized tokens per phi-shell
        ax2 = plt.subplot(gs[1], sharex=ax1)
        for n in range(self.n_shells):
            ax2.plot(tau, cryst[:, n], 'o-', label=f'φ^{n+1}', color=f'C{n}')
        
        ax2.set_ylabel('Crystallized Count')
        ax2.set_title('Crystallized Tokens per φ-Shell')
        ax2.grid(True, alpha=0.3)
        
        # 3. Angular inertia per phi-shell
        ax3 = plt.subplot(gs[2], sharex=ax1)
        for n in range(self.n_shells):
            ax3.plot(tau, ang_inertia[:, n], 'o-', label=f'φ^{n+1}', color=f'C{n}')
        
        ax3.set_ylabel('Angular Inertia (norm)')
        ax3.set_title('Angular Inertia per φ-Shell')
        ax3.grid(True, alpha=0.3)
        
        # 4. Radial inertia per phi-shell
        ax4 = plt.subplot(gs[3], sharex=ax1)
        for n in range(self.n_shells):
            ax4.plot(tau, rad_inertia[:, n], 'o-', label=f'φ^{n+1}', color=f'C{n}')
        
        ax4.set_ylabel('Radial Inertia (norm)')
        ax4.set_title('Radial Inertia per φ-Shell')
        ax4.grid(True, alpha=0.3)
        
        # 5. Phase coherence per phi-shell
        ax5 = plt.subplot(gs[4], sharex=ax1)
        for n in range(self.n_shells):
            ax5.plot(tau, phase_coh[:, n], 'o-', label=f'φ^{n+1}', color=f'C{n}')
        
        ax5.set_ylabel('Phase Coherence')
        ax5.set_title('Phase Coherence per φ-Shell')
        ax5.set_ylim(0, 1)
        ax5.grid(True, alpha=0.3)
        
        # 6. Crystallization percentage per phi-shell
        ax6 = plt.subplot(gs[5], sharex=ax1)
        for n in range(self.n_shells):
            # Avoid division by zero
            cryst_pct = np.zeros_like(tau)
            for i in range(len(tau)):
                if pop[i, n] > 0:
                    cryst_pct[i] = 100 * cryst[i, n] / pop[i, n]
                else:
                    cryst_pct[i] = 0
            
            ax6.plot(tau, cryst_pct, 'o-', label=f'φ^{n+1}', color=f'C{n}')
        
        ax6.set_xlabel('τ (Tau Cycles)')
        ax6.set_ylabel('Crystallized %')
        ax6.set_title('Crystallization Percentage per φ-Shell')
        ax6.set_ylim(0, 100)
        ax6.grid(True, alpha=0.3)
        
        # Add tau cycle markers
        for i in range(1, int(np.ceil(np.max(tau))) + 1):
            for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
                ax.axvline(x=i, color='k', linestyle='--', alpha=0.3)
        
        # Overall title
        plt.suptitle('φ-Resonance Evolution Over τ Cycles', fontsize=16)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        
        # Save figure
        plt.savefig("outputs/resonance_tau/tau_evolution.png", dpi=300, bbox_inches='tight')
        print("Saved tau evolution visualization to outputs/resonance_tau/tau_evolution.png")
    
    def _create_token_evolution_animation(self):
        """Create animation of token evolution over tau cycles."""
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection': 'polar'})
        
        # Get all files for animation
        files = [f for f in os.listdir("outputs/resonance_tau") if f.startswith("tokens_tau") and f.endswith(".png")]
        files.sort(key=lambda x: float(x.split("tau")[1].split(".png")[0]))
        
        if not files:
            print("No token visualization files found for animation")
            return
        
        # Import matplotlib Animation
        try:
            from matplotlib.animation import FuncAnimation
            
            # Function to update figure
            def update(frame):
                # Clear previous content
                ax.clear()
                
                # Get tau value from filename
                tau = float(files[frame].split("tau")[1].split(".png")[0])
                
                # Load current state
                positions = self.resonator.trajectory[int(tau * self.steps_per_tau)]
                
                # Convert to polar coordinates
                r = np.exp(positions[:self.resonator.n_active, 0])
                theta = positions[:self.resonator.n_active, 1]
                
                # Color based on phi-shell
                phi_units = positions[:self.resonator.n_active, 0] / np.log(PHI)
                phi_shells = np.round(phi_units)
                
                # Get crystallized state
                if frame > 0:
                    frozen = self.resonator.froz[:self.resonator.n_active]
                else:
                    frozen = np.zeros(self.resonator.n_active, dtype=bool)
                
                # Plot tokens with different markers for frozen vs active
                for n in range(1, self.n_shells + 1):
                    mask = (np.abs(phi_shells - n) < 0.5)
                    
                    if np.any(mask):
                        # Active tokens
                        active_mask = mask & ~frozen
                        if np.any(active_mask):
                            ax.scatter(theta[active_mask], r[active_mask], 
                                     c=[f'C{int(n-1)}'], s=100, alpha=0.7, label=f'φ^{n}')
                        
                        # Frozen tokens
                        frozen_mask = mask & frozen
                        if np.any(frozen_mask):
                            ax.scatter(theta[frozen_mask], r[frozen_mask], 
                                     c=[f'C{int(n-1)}'], s=100, alpha=0.9, marker='*')
                
                # Add phi-shell circles
                for n in range(1, self.n_shells + 1):
                    r_n = PHI**n
                    ax.plot(np.linspace(0, 2*np.pi, 100), [r_n]*100, 
                           color=f'C{n-1}', linestyle='--', alpha=0.5)
                
                # Add legend for first frame only
                if frame == 0:
                    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
                
                # Add current tau
                ax.set_title(f'Token Evolution at τ = {tau:.1f}')
                
                return ax,
            
            # Create animation
            ani = FuncAnimation(fig, update, frames=len(files), blit=True)
            
            # Save animation
            ani.save("outputs/resonance_tau/token_evolution.mp4", 
                    fps=5, extra_args=['-vcodec', 'libx264'])
            
            print("Saved token evolution animation to outputs/resonance_tau/token_evolution.mp4")
        
        except Exception as e:
            print(f"Could not create animation: {e}")
            print("Consider installing ffmpeg for animation support")
    
    def _create_phi_distribution_plot(self):
        """Create visualization of phi-shell distribution evolution."""
        # Get tau values at regular intervals
        n_plots = min(10, len(self.tau_history))
        indices = np.linspace(0, len(self.tau_history) - 1, n_plots).astype(int)
        tau_points = [self.tau_history[i] for i in indices]
        
        # Create figure
        fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3 * n_plots))
        
        if n_plots == 1:
            axes = [axes]
        
        # For each tau point
        for i, tau_idx in enumerate(indices):
            ax = axes[i]
            tau = self.tau_history[tau_idx]
            
            # Get token positions at this tau
            if tau_idx < len(self.resonator.trajectory):
                positions = self.resonator.trajectory[tau_idx]
                
                # Convert to phi units
                phi_units = positions[:self.resonator.n_active, 0] / np.log(PHI)
                
                # Create histogram
                bins = np.linspace(0, self.n_shells + 1, (self.n_shells + 1) * 5 + 1)
                n, bins, patches = ax.hist(phi_units, bins=bins, alpha=0.7, 
                                         color='skyblue', edgecolor='black')
                
                # Highlight integer phi values
                for n in range(1, self.n_shells + 1):
                    ax.axvline(x=n, color=f'C{n-1}', linestyle='--', linewidth=2,
                             label=f'φ^{n}' if i == 0 else None)
                
                # Add labels
                ax.set_ylabel('Token Count')
                ax.set_title(f'φ-Shell Distribution at τ = {tau:.1f}')
                
                # Add legend for first plot only
                if i == 0:
                    ax.legend()
        
        # Overall labels
        axes[-1].set_xlabel('ln(r) / ln(φ)')
        plt.suptitle('φ-Shell Distribution Evolution Over τ Cycles', fontsize=16)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        
        # Save figure
        plt.savefig("outputs/resonance_tau/phi_distribution_evolution.png", dpi=300, bbox_inches='tight')
        print("Saved phi distribution evolution to outputs/resonance_tau/phi_distribution_evolution.png")

def main():
    """Main function to run the tau evolution analysis."""
    print("=== Resonance Tau Evolution Analysis ===")
    
    # Create analyzer
    analyzer = ResonanceTauAnalyzer(
        max_tau=5,
        tokens_per_shell=8,
        n_shells=5
    )
    
    # Initialize tokens on phi-shells
    analyzer.initialize_shells()
    
    # Evolve and analyze
    analyzer.evolve_tau_cycles()
    
    print("\nAnalysis completed successfully!")

if __name__ == "__main__":
    main()