#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tachyonic Field Resonator
=========================
Relativistic field dynamics for token sequence processing with:
- Golden-ratio based field physics
- Log-cylindrical coordinate system
- Phi-resonance shells for crystallization
- Tachyonic tunneling for superluminal transitions
- Angular inertia tracking in log-radial space
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d import Axes3D
import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any

# Physical constants
PHI = (1 + np.sqrt(5)) / 2  # Golden ratio
EPS = 1e-10  # Small epsilon for numerical stability
DT = PHI**-2  # Default timestep
Z_STEP = 2 * np.pi / PHI**3  # Rotor increment per timestep

@dataclass
class FieldConfig:
    """Configuration parameters for the field dynamics"""
    max_tokens: int = 1024
    m0: float = 1.0  # Base mass scale
    lambda_cutoff: float = PHI**2  # Log-metric cutoff
    k_bound: float = 0.5  # Boundary force strength
    sigma_gate: float = np.pi/PHI  # Rotor gate half-width
    freeze_epsilon: float = PHI**-3  # Force & velocity tolerance for freezing
    levy_alpha: float = PHI  # Lévy index for tunneling
    track_phi_n: int = 8  # Number of φⁿ layers to track
    sigma_theta: float = np.pi/PHI  # Angular coherence scale

class TachyonicFieldResonator:
    """
    Implements relativistic field dynamics for token sequence processing.
    Uses log-cylindrical coordinates (ℓ,θ,z) where ℓ=ln(r).
    """
    
    def __init__(self, config: FieldConfig = None):
        """
        Initialize the field resonator.
        
        Args:
            config: Configuration parameters
        """
        self.cfg = config or FieldConfig()
        
        # State tensors
        n = self.cfg.max_tokens
        self.pos = np.zeros((n, 3))  # (ℓ=ln(r), θ, z)
        self.mass = np.zeros(n)  # m = m0 * ℓ for radial dependency
        self.s = np.ones(n)  # Field strength
        self.froz = np.zeros(n, dtype=bool)  # Crystallization mask
        self.tach = np.zeros(n, dtype=bool)  # Tachyonic state mask
        self.v = np.zeros((n, 2))  # Velocity (v_ℓ, v_θ)
        
        # Hebbian coupling for memory
        self.H = np.zeros((n, n))  # Coupling strength
        
        # Rotor state
        self.z_rotor = 0.0
        
        # Active token count
        self.n_active = 0
        
        # Phi-n layer tracking
        self.phi_n_layers = [PHI**i for i in range(1, self.cfg.track_phi_n + 1)]
        self.phi_n_counts = np.zeros((self.cfg.track_phi_n, 2))  # [tokens in band, crystallized tokens]
        
        # History for visualization
        self.trajectory = []  # Position history
        self.energy_history = []  # System energy history
        self.tachyonic_events = []  # Record of tachyonic transitions
        
        # Current simulation time
        self.t = 0.0
        
        print(f"Initialized Tachyonic Field Resonator")
        print(f"  φ = {PHI:.6f}")
        print(f"  Max tokens: {self.cfg.max_tokens}")
        print(f"  Timestep: {DT:.6f}")
    
    def add_token(self, ell: float, theta: float, z: float = 0.0, 
                 strength: float = 1.0) -> int:
        """
        Add a token at position (ℓ, θ, z) with specified field strength.
        
        Args:
            ell: Log-radius (ℓ = ln(r))
            theta: Angular coordinate (θ)
            z: Vertical/phase coordinate (z)
            strength: Field strength
            
        Returns:
            int: Token index
        """
        if self.n_active >= self.cfg.max_tokens:
            raise RuntimeError("Token capacity reached")
        
        idx = self.n_active
        self.pos[idx] = [ell, theta, z]
        self.mass[idx] = max(self.cfg.m0 * ell, 0.01)  # Ensure mass is positive
        self.s[idx] = strength
        self.n_active += 1
        
        return idx
    
    def inject_tokens_golden_spiral(self, n_tokens: int):
        """
        Inject tokens in a golden spiral pattern.
        
        Args:
            n_tokens: Number of tokens to inject
        """
        for i in range(n_tokens):
            # Golden angle for spiral
            theta = i * 2 * np.pi / PHI
            
            # Lévy distribution for radial depth
            levy_shock = self.stable_levy(alpha=PHI)
            ell = np.log(1 + abs(levy_shock))
            
            # Add token
            self.add_token(ell, theta, 0.0)
    
    def stable_levy(self, alpha: float = PHI, scale: float = 1.0) -> float:
        """
        Generate a stable Lévy distribution sample.
        For alpha=PHI, we use a simplified approach to avoid numerical issues.
        
        Args:
            alpha: Lévy index (default is φ)
            scale: Scale parameter
            
        Returns:
            float: Sample from Lévy distribution
        """
        # For phi, we use a Cauchy distribution with additional shaping
        # This is a good approximation of a Lévy with alpha=phi
        u = np.random.uniform(-0.5, 0.5)
        
        # Use Cauchy (tan transform) as base distribution
        levy = scale * np.tan(np.pi * u)
        
        # Shape it further with phi-based transformation
        sign = 1 if levy >= 0 else -1
        shaped_levy = sign * np.abs(levy)**(1/alpha)
        
        # Apply bounds for numerical stability
        return np.clip(shaped_levy, -10, 10)
    
    def wrap_angle(self, angle: float) -> float:
        """Wrap angle to [-π, π]"""
        return (angle + np.pi) % (2 * np.pi) - np.pi
    
    def compute_distance(self, i: int, j: int) -> float:
        """
        Compute log-cylindrical distance between tokens i and j.
        
        Args:
            i: First token index
            j: Second token index
            
        Returns:
            float: Distance in log-cylindrical space
        """
        # Extract coordinates
        ell_i, theta_i = self.pos[i, 0], self.pos[i, 1]
        ell_j, theta_j = self.pos[j, 0], self.pos[j, 1]
        
        # Compute squared distance with angle wrapping
        delta_ell = ell_i - ell_j
        delta_theta = self.wrap_angle(theta_i - theta_j)
        
        # Log-cylindrical metric
        d_squared = delta_ell**2 + delta_theta**2 + EPS
        
        return np.sqrt(d_squared)
    
    def unit_vector(self, i: int, j: int) -> np.ndarray:
        """
        Compute unit vector from token i to token j in (ℓ, θ) space.
        
        Args:
            i: Source token index
            j: Target token index
            
        Returns:
            np.ndarray: Unit vector [ℓ_component, θ_component]
        """
        # Extract coordinates
        ell_i, theta_i = self.pos[i, 0], self.pos[i, 1]
        ell_j, theta_j = self.pos[j, 0], self.pos[j, 1]
        
        # Components with angle wrapping
        delta_ell = ell_j - ell_i
        delta_theta = self.wrap_angle(theta_j - theta_i)
        
        # Magnitude
        magnitude = np.sqrt(delta_ell**2 + delta_theta**2 + EPS)
        
        # Unit vector
        return np.array([delta_ell, delta_theta]) / magnitude
    
    def compute_repulsion_force(self, i: int) -> np.ndarray:
        """
        Compute repulsive force on token i.
        
        Args:
            i: Token index
            
        Returns:
            np.ndarray: Force vector [ℓ_component, θ_component]
        """
        force = np.zeros(2)  # Only (ℓ, θ) components
        
        # Skip if token is crystallized
        if self.froz[i]:
            return force
        
        for j in range(self.n_active):
            if j != i and not self.froz[j]:
                # Compute distance
                dist = self.compute_distance(i, j)
                
                # Unit vector direction
                direction = self.unit_vector(i, j)
                
                # Calculate repulsive force magnitude with cutoff
                force_magnitude = (
                    self.s[i] * self.s[j] / 
                    (dist**2 * max(self.mass[j], 0.01)) * 
                    np.exp(-dist / self.cfg.lambda_cutoff)
                )
                
                # Add to total force
                force += force_magnitude * direction
        
        return force
    
    def compute_pitch(self, i: int) -> float:
        """
        Compute pitch angle for token i based on Hebbian connections.
        
        Args:
            i: Token index
            
        Returns:
            float: Pitch angle
        """
        # Complex representation for angle averaging
        complex_sum = 0j
        
        for j in range(self.n_active):
            if i != j:
                complex_sum += self.H[i, j] * np.exp(1j * self.pos[j, 1])
        
        # If no connections, return current angle
        if abs(complex_sum) < EPS:
            return self.pos[i, 1]
        
        # Return phase of complex sum
        return np.angle(complex_sum)
    
    def compute_hebbian_force(self, i: int) -> np.ndarray:
        """
        Compute Hebbian force on token i.
        
        Args:
            i: Token index
            
        Returns:
            np.ndarray: Force vector [ℓ_component, θ_component]
        """
        # Get current angle and pitch
        theta_i = self.pos[i, 1]
        pitch = self.compute_pitch(i)
        
        # Angular difference with wrapping
        delta_theta = self.wrap_angle(theta_i - pitch)
        
        # Force parameters
        kappa = 0.5  # Spring constant
        
        # Force is only in θ direction
        force_theta = -kappa * delta_theta
        
        return np.array([0.0, force_theta])
    
    def compute_boundary_force(self, i: int) -> np.ndarray:
        """
        Compute boundary force on token i.
        
        Args:
            i: Token index
            
        Returns:
            np.ndarray: Force vector [ℓ_component, θ_component]
        """
        ell_i = self.pos[i, 0]
        
        # Apply restoring force if beyond max radius
        if ell_i > np.log(PHI**5):
            force_ell = -self.cfg.k_bound * (ell_i - np.log(PHI**5))
            return np.array([force_ell, 0.0])
        
        return np.zeros(2)
    
    def compute_total_force(self, i: int) -> np.ndarray:
        """
        Compute total force on token i.
        
        Args:
            i: Token index
            
        Returns:
            np.ndarray: Total force vector [ℓ_component, θ_component]
        """
        # Skip if token is crystallized
        if self.froz[i]:
            return np.zeros(2)
        
        # Check if token is active based on rotor gate
        theta_i = self.pos[i, 1]
        delta = abs(self.wrap_angle(theta_i - self.z_rotor))
        
        if delta >= self.cfg.sigma_gate:
            return np.zeros(2)
        
        # Compute force components
        force_repulsive = self.compute_repulsion_force(i)
        force_hebbian = self.compute_hebbian_force(i)
        force_boundary = self.compute_boundary_force(i)
        
        # Sum all forces
        total_force = force_repulsive + force_hebbian + force_boundary
        
        return total_force
    
    def compute_forces(self) -> np.ndarray:
        """
        Compute forces for all tokens.
        
        Returns:
            np.ndarray: Forces array [n_tokens, 2]
        """
        forces = np.zeros((self.n_active, 2))
        
        for i in range(self.n_active):
            forces[i] = self.compute_total_force(i)
        
        return forces
    
    def update_positions(self, forces: np.ndarray, dt: float = DT):
        """
        Update token positions based on forces.
        
        Args:
            forces: Forces array [n_tokens, 2]
            dt: Time step
        """
        # Store original positions for velocity calculation
        original_pos = self.pos.copy()
        
        # Update positions based on forces (ℓ, θ components only)
        for i in range(self.n_active):
            if self.froz[i]:
                continue
            
            # Calculate acceleration (F = ma)
            accel_ell = forces[i, 0] / max(self.mass[i], 0.01)
            accel_theta = forces[i, 1] / max(self.mass[i], 0.01)
            
            # Update positions
            self.pos[i, 0] += accel_ell * dt
            self.pos[i, 1] = (self.pos[i, 1] + accel_theta * dt) % (2 * np.pi)
        
        # Update z component with global rotor
        self.pos[:self.n_active, 2] = self.z_rotor
        
        # Update masses based on new ℓ values
        for i in range(self.n_active):
            self.mass[i] = self.cfg.m0 * max(self.pos[i, 0], 0.01)
        
        # Calculate velocities
        for i in range(self.n_active):
            self.v[i, 0] = (self.pos[i, 0] - original_pos[i, 0]) / dt  # v_ℓ
            delta_theta = self.wrap_angle(self.pos[i, 1] - original_pos[i, 1])
            self.v[i, 1] = delta_theta / dt  # v_θ
    
    def check_tachyonic_transitions(self, dt: float = DT):
        """
        Check for tachyonic transitions (superluminal velocities).
        
        Args:
            dt: Time step
        """
        for i in range(self.n_active):
            if self.froz[i]:
                continue
            
            # Convert to physical velocities (log-cylindrical to Cartesian)
            v_ell = self.v[i, 0]
            v_theta = self.v[i, 1]
            
            # Physical radial coordinate (with safety limit)
            ell = self.pos[i, 0]
            # Clip to prevent overflow in exp
            ell_safe = min(ell, 20.0)  # ln(e^20) is very large but safe
            r = np.exp(ell_safe)
            
            # Convert to tangential velocity (arc length)
            v_tangential = v_theta * r
            
            # Total velocity magnitude with safety
            v_ell_safe = np.clip(v_ell, -1e6, 1e6)
            v_tangential_safe = np.clip(v_tangential, -1e6, 1e6)
            v_total = np.sqrt(v_ell_safe**2 + v_tangential_safe**2)
            
            # Check if superluminal (exceeds φ)
            if v_total > PHI and np.isfinite(v_total):
                # Record tachyonic event
                self.tachyonic_events.append({
                    'token': i,
                    'time': self.t,
                    'position': self.pos[i].copy(),
                    'velocity': float(v_total),  # Convert to standard float
                    'phi_ratio': float(v_total / PHI)
                })
                
                # Mark as tachyonic
                self.tach[i] = True
                
                # Phase inversion (rotation by π)
                self.pos[i, 1] = (self.pos[i, 1] + np.pi) % (2 * np.pi)
                
                # Lévy jump in radial direction
                levy_jump = self.stable_levy(alpha=PHI)
                self.pos[i, 0] += levy_jump
                
                # Update mass
                self.mass[i] = self.cfg.m0 * max(self.pos[i, 0], 0.01)
    
    def update_hebbian_matrix(self, dt: float = DT):
        """
        Update Hebbian coupling matrix.
        
        Args:
            dt: Time step
        """
        eta = 0.01  # Learning rate
        gamma = 0.001  # Decay rate
        
        for i in range(self.n_active):
            for j in range(i+1, self.n_active):
                # Skip frozen tokens
                if self.froz[i] and self.froz[j]:
                    continue
                
                # Angular difference
                delta_theta = self.wrap_angle(self.pos[i, 1] - self.pos[j, 1])
                
                # Theta term - angular coherence
                theta_term = np.cos(delta_theta/2)**2 * np.exp(-delta_theta**2 / (2 * self.cfg.sigma_theta**2))
                
                # Phi term - radial dependency
                delta_ell = abs(self.pos[i, 0] - self.pos[j, 0])
                phi_term = np.exp(-delta_ell / self.cfg.lambda_cutoff) * np.exp(-(self.pos[i, 0] + self.pos[j, 0])/2)
                
                # Hebbian update with decay
                dH = eta * theta_term * phi_term - gamma * self.H[i, j]
                
                # Apply update
                self.H[i, j] += dH * dt
                self.H[j, i] = self.H[i, j]  # Symmetric
    
    def check_crystallization(self):
        """Check for tokens that should crystallize (freeze)."""
        for i in range(self.n_active):
            if self.froz[i]:
                continue
            
            # Check if token is active
            theta_i = self.pos[i, 1]
            delta = abs(self.wrap_angle(theta_i - self.z_rotor))
            
            if delta >= self.cfg.sigma_gate:
                continue
            
            # Check if force is below threshold
            force = self.compute_total_force(i)
            force_magnitude = np.linalg.norm(force)
            
            # Check if velocity is below threshold
            velocity_magnitude = np.linalg.norm(self.v[i])
            
            # Both force and velocity must be small
            if force_magnitude < self.cfg.freeze_epsilon and velocity_magnitude < self.cfg.freeze_epsilon:
                # Find nearest φⁿ resonance shell
                ell = self.pos[i, 0]
                # Convert to ln(φ) units
                phi_units = ell / np.log(PHI)
                # Round to nearest integer
                nearest_n = round(phi_units)
                # Snap to φⁿ shell
                self.pos[i, 0] = nearest_n * np.log(PHI)
                # Mark as crystallized
                self.froz[i] = True
                
                print(f"Token {i} crystallized at ℓ = {self.pos[i, 0]:.3f} (φ^{nearest_n})")
    
    def update_phi_n_tracking(self):
        """Update tracking of tokens in φⁿ layers."""
        # Reset counts
        self.phi_n_counts = np.zeros((self.cfg.track_phi_n, 2))
        
        for i in range(self.n_active):
            # Convert to physical radius
            r = np.exp(self.pos[i, 0])
            
            # Check each φⁿ layer
            for j, phi_n in enumerate(self.phi_n_layers):
                # Check if token is within band around φⁿ
                band_width = 0.1 * phi_n
                if abs(r - phi_n) < band_width:
                    # Increment total count
                    self.phi_n_counts[j, 0] += 1
                    
                    # If crystallized, increment crystallized count
                    if self.froz[i]:
                        self.phi_n_counts[j, 1] += 1
    
    def compute_energy(self) -> float:
        """
        Compute total energy of the system.
        
        Returns:
            float: Total system energy
        """
        # Kinetic energy
        KE = 0.0
        for i in range(self.n_active):
            if self.froz[i]:
                continue
            
            # Physical velocity components
            v_ell = self.v[i, 0]
            v_theta = self.v[i, 1]
            r = np.exp(self.pos[i, 0])
            v_tangential = v_theta * r
            
            # K = (1/2) m v²
            KE += 0.5 * self.mass[i] * (v_ell**2 + v_tangential**2)
        
        # Potential energy from repulsion
        PE_rep = 0.0
        for i in range(self.n_active):
            for j in range(i+1, self.n_active):
                if self.froz[i] and self.froz[j]:
                    continue
                
                # Distance between tokens
                dist = self.compute_distance(i, j)
                
                # U ∝ 1/r
                PE_rep += (self.s[i] * self.s[j]) / dist
        
        # Potential energy from Hebbian couplings
        PE_hebb = 0.0
        for i in range(self.n_active):
            if self.froz[i]:
                continue
            
            # Get pitch angle
            pitch = self.compute_pitch(i)
            
            # Angular difference
            delta_theta = self.wrap_angle(self.pos[i, 1] - pitch)
            
            # Harmonic potential
            kappa = 0.5
            PE_hebb += 0.5 * kappa * delta_theta**2
        
        # Total energy
        return KE + PE_rep + PE_hebb
    
    def step(self, dt: float = DT):
        """
        Perform a single timestep of the simulation.
        
        Args:
            dt: Time step
        """
        # Compute forces
        forces = self.compute_forces()
        
        # Update positions
        self.update_positions(forces, dt)
        
        # Check for tachyonic transitions
        self.check_tachyonic_transitions(dt)
        
        # Update Hebbian matrix
        self.update_hebbian_matrix(dt)
        
        # Check for crystallization
        self.check_crystallization()
        
        # Update phi_n tracking
        self.update_phi_n_tracking()
        
        # Advance z-rotor
        self.z_rotor = (self.z_rotor + Z_STEP) % (2 * np.pi)
        
        # Update time
        self.t += dt
        
        # Record history
        self.trajectory.append(self.pos[:self.n_active].copy())
        self.energy_history.append(self.compute_energy())
    
    def evolve(self, steps: int = 100, dt: float = DT):
        """
        Evolve the field for multiple timesteps.
        
        Args:
            steps: Number of timesteps
            dt: Time step
        """
        start_time = time.time()
        
        # Record initial state
        self.trajectory.append(self.pos[:self.n_active].copy())
        self.energy_history.append(self.compute_energy())
        
        for step in range(steps):
            self.step(dt)
            
            # Progress reporting
            if (step + 1) % 10 == 0 or step == steps - 1:
                elapsed = time.time() - start_time
                crystallized = np.sum(self.froz[:self.n_active])
                tachyonic = len(self.tachyonic_events)
                
                print(f"Step {step+1}/{steps} completed in {elapsed:.2f}s. "
                     f"Crystallized: {crystallized}, Tachyonic events: {tachyonic}")
                
                # Save intermediate states for visualization at regular intervals
                if (step + 1) % 50 == 0:
                    self.visualize_tokens(filename=f"outputs/gqw/tokens_step_{step+1}.png")
                
                # Early stopping if all tokens crystallized
                if crystallized == self.n_active:
                    print("All tokens crystallized. Stopping early.")
                    break
    
    def visualize_tokens(self, show_frozen=True, show_tachyonic=True, 
                        show_trajectory=False, filename=None):
        """
        Visualize tokens in phase space.
        
        Args:
            show_frozen: Whether to highlight frozen tokens
            show_tachyonic: Whether to highlight tachyonic tokens
            show_trajectory: Whether to show token trajectories
            filename: If provided, save the visualization to this file
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Convert from log-cylindrical to Cartesian
        r = np.exp(self.pos[:self.n_active, 0])
        theta = self.pos[:self.n_active, 1]
        z = self.pos[:self.n_active, 2]
        
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        
        # Color based on crystallization and tachyonic state
        colors = []
        for i in range(self.n_active):
            if self.froz[i] and show_frozen:
                colors.append('blue')
            elif self.tach[i] and show_tachyonic:
                colors.append('red')
            else:
                colors.append('green')
        
        # Size based on field strength
        sizes = 50 * self.s[:self.n_active]
        
        # Plot tokens
        scatter = ax.scatter(x, y, z, c=colors, s=sizes, alpha=0.7)
        
        # Plot trajectories if requested
        if show_trajectory and len(self.trajectory) > 1:
            for i in range(min(10, self.n_active)):  # Limit to first 10 tokens for clarity
                traj = np.array([pos[i] for pos in self.trajectory])
                r_traj = np.exp(traj[:, 0])
                theta_traj = traj[:, 1]
                z_traj = traj[:, 2]
                
                x_traj = r_traj * np.cos(theta_traj)
                y_traj = r_traj * np.sin(theta_traj)
                
                ax.plot(x_traj, y_traj, z_traj, 'gray', alpha=0.3)
        
        # Plot cylinder at phi^n shells
        theta_circle = np.linspace(0, 2*np.pi, 100)
        z_levels = np.linspace(0, 2*np.pi, 5)
        
        for n in range(1, min(6, self.cfg.track_phi_n + 1)):
            r_shell = PHI**n
            for z_level in z_levels:
                x_shell = r_shell * np.cos(theta_circle)
                y_shell = r_shell * np.sin(theta_circle)
                ax.plot(x_shell, y_shell, [z_level]*len(theta_circle), 
                       f'C{n}', alpha=0.3, linewidth=1,
                       label=f'φ^{n} = {r_shell:.3f}' if z_level == z_levels[0] else None)
        
        # Add labels
        ax.set_xlabel('X = r·cos(θ)')
        ax.set_ylabel('Y = r·sin(θ)')
        ax.set_zlabel('Z (rotor phase)')
        ax.set_title('Tokens in Log-Cylindrical Space')
        
        # Add legend
        ax.legend()
        
        # Save if filename provided
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved visualization to {filename}")
        
        return fig
    
    def create_animation(self, filename=None, max_frames=100):
        """
        Create an animation of token evolution.
        
        Args:
            filename: If provided, save the animation to this file
            max_frames: Maximum number of frames to include
            
        Returns:
            matplotlib.animation.Animation: The animation object
        """
        if len(self.trajectory) < 2:
            print("Not enough trajectory data for animation")
            return None
        
        # Sample frames evenly if too many
        if len(self.trajectory) > max_frames:
            indices = np.linspace(0, len(self.trajectory)-1, max_frames).astype(int)
            trajectory = [self.trajectory[i] for i in indices]
        else:
            trajectory = self.trajectory
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Initial plot setup
        r = np.exp(trajectory[0][:, 0])
        theta = trajectory[0][:, 1]
        z = trajectory[0][:, 2]
        
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        
        # Create scatter plot
        scatter = ax.scatter(x, y, z, c='green', s=50, alpha=0.7)
        
        # Plot phi^n shells
        theta_circle = np.linspace(0, 2*np.pi, 100)
        z_levels = np.linspace(0, 2*np.pi, 3)
        
        for n in range(1, min(6, self.cfg.track_phi_n + 1)):
            r_shell = PHI**n
            for z_level in z_levels:
                x_shell = r_shell * np.cos(theta_circle)
                y_shell = r_shell * np.sin(theta_circle)
                ax.plot(x_shell, y_shell, [z_level]*len(theta_circle), 
                       f'C{n}', alpha=0.2, linewidth=1)
        
        # Labels
        ax.set_xlabel('X = r·cos(θ)')
        ax.set_ylabel('Y = r·sin(θ)')
        ax.set_zlabel('Z (rotor phase)')
        ax.set_title('Token Evolution in Log-Cylindrical Space')
        
        # Set view angle and limits
        ax.view_init(30, 45)
        
        # Timer text
        time_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes)
        
        def update(frame):
            # Update positions
            r = np.exp(trajectory[frame][:, 0])
            theta = trajectory[frame][:, 1]
            z = trajectory[frame][:, 2]
            
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            
            # Update scatter plot
            scatter._offsets3d = (x, y, z)
            
            # Update timer
            time_text.set_text(f'Time: {frame * DT:.2f}')
            
            return scatter, time_text
        
        anim = animation.FuncAnimation(fig, update, frames=len(trajectory), 
                                      interval=50, blit=False)
        
        if filename:
            try:
                # Try with ffmpeg if available
                anim.save(filename, fps=15)
                print(f"Saved animation to {filename}")
            except Exception as e:
                print(f"Could not save animation: {e}")
                print("Consider installing ffmpeg for proper animation support.")
        
        return anim

    def visualize_energy_history(self, filename=None):
        """
        Visualize the energy history of the system.
        
        Args:
            filename: If provided, save the visualization to this file
        """
        if not self.energy_history:
            print("No energy history available")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot energy
        times = np.arange(len(self.energy_history)) * DT
        ax.plot(times, self.energy_history, 'b-', linewidth=2)
        
        # Mark tachyonic events
        if self.tachyonic_events:
            tachyonic_times = [event['time'] for event in self.tachyonic_events]
            tachyonic_energies = []
            
            for t in tachyonic_times:
                idx = int(t / DT)
                if idx < len(self.energy_history):
                    tachyonic_energies.append(self.energy_history[idx])
                else:
                    tachyonic_energies.append(np.nan)
            
            ax.scatter(tachyonic_times, tachyonic_energies, color='red', s=50, 
                      marker='*', label='Tachyonic events')
            ax.legend()
        
        # Add labels
        ax.set_xlabel('Time')
        ax.set_ylabel('Energy')
        ax.set_title('System Energy Over Time')
        ax.grid(True, alpha=0.3)
        
        # Save if filename provided
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved energy history to {filename}")
        
        return fig

    def visualize_phase_space_density(self, resolution=100, filename=None):
        """
        Visualize phase space density in (ℓ, θ) coordinates.
        
        Args:
            resolution: Grid resolution
            filename: If provided, save the visualization to this file
        """
        # Create grid
        ell_min, ell_max = -0.5, max(3.0, np.max(self.pos[:self.n_active, 0]) + 0.5)
        ell_grid = np.linspace(ell_min, ell_max, resolution)
        theta_grid = np.linspace(0, 2*np.pi, resolution)
        
        # Initialize density
        density = np.zeros((resolution, resolution))
        
        # Compute density
        for i in range(self.n_active):
            ell_i, theta_i = self.pos[i, 0], self.pos[i, 1]
            
            # Find nearest grid points
            ell_idx = np.argmin(np.abs(ell_grid - ell_i))
            theta_idx = np.argmin(np.abs(theta_grid - theta_i))
            
            # Add contribution (with Gaussian spreading)
            sigma = 2  # Spread
            for di in range(-sigma*2, sigma*2+1):
                for dj in range(-sigma*2, sigma*2+1):
                    ii = (ell_idx + di) % resolution
                    jj = (theta_idx + dj) % resolution
                    
                    # Gaussian weight
                    weight = np.exp(-(di**2 + dj**2) / (2 * sigma**2))
                    
                    # Add to density
                    density[ii, jj] += weight * self.s[i]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot density
        im = ax.imshow(density.T, origin='lower', aspect='auto', cmap='viridis',
                      extent=[ell_min, ell_max, 0, 2*np.pi])
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Density')
        
        # Mark phi^n lines
        for n in range(1, 6):
            ell_n = np.log(PHI**n)
            if ell_min <= ell_n <= ell_max:
                ax.axvline(x=ell_n, color=f'C{n}', linestyle='--', alpha=0.7,
                          label=f'ln(φ^{n}) = {ell_n:.3f}')
        
        # Add labels
        ax.set_xlabel('ℓ = ln(r)')
        ax.set_ylabel('θ')
        ax.set_title('Phase Space Density')
        
        # Custom y-ticks for θ
        ax.set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
        ax.set_yticklabels(['0', 'π/2', 'π', '3π/2', '2π'])
        
        # Add legend
        ax.legend(loc='upper right')
        
        # Save if filename provided
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved phase space density to {filename}")
        
        return fig

    def visualize_hebbian_matrix(self, filename=None):
        """
        Visualize the Hebbian coupling matrix.
        
        Args:
            filename: If provided, save the visualization to this file
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Plot matrix
        im = ax.imshow(self.H[:self.n_active, :self.n_active], 
                      cmap='viridis', interpolation='nearest')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Coupling Strength')
        
        # Add labels
        ax.set_xlabel('Token Index')
        ax.set_ylabel('Token Index')
        ax.set_title('Hebbian Coupling Matrix')
        
        # Save if filename provided
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved Hebbian matrix to {filename}")
        
        return fig

# Run a simple demo if executed directly
if __name__ == "__main__":
    print("=== Tachyonic Field Resonator Demo ===")
    
    # Create resonator
    config = FieldConfig(max_tokens=128)
    resonator = TachyonicFieldResonator(config)
    
    # Inject tokens
    resonator.inject_tokens_golden_spiral(64)
    print(f"Injected {resonator.n_active} tokens")
    
    # Evolve system
    resonator.evolve(steps=200)
    
    # Create visualizations
    resonator.visualize_tokens(filename="tachyonic_field_tokens.png")
    resonator.visualize_energy_history(filename="tachyonic_field_energy.png")
    resonator.visualize_phase_space_density(filename="tachyonic_field_phase_space.png")
    resonator.visualize_hebbian_matrix(filename="tachyonic_field_hebbian.png")
    
    # Create animation
    resonator.create_animation(filename="tachyonic_field_animation.mp4")
    
    print("Demo completed successfully!")