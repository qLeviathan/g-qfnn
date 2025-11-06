import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Optional, List
import math

class PhiFieldCore:
    """
    Tachyonic Field Evolution Engine with Triple-Parallel dynamics
    and N-Position Relative Tensoring in Log-Cylindrical Space
    """
    def __init__(
        self,
        batch_size: int = 1,
        seq_len: int = 32,
        field_dim: int = 128,
        device: str = "cpu"
    ):
        # Golden ratio and derived constants
        self.phi = (1 + np.sqrt(5)) / 2  # φ ≈ 1.618
        self.phi2 = self.phi ** 2  # φ² ≈ 2.618
        self.phi3 = self.phi ** 3  # φ³ ≈ 4.236
        self.phi_inv3 = self.phi ** (-3)  # φ⁻³ ≈ 0.236
        
        # Critical constants derived from φ
        self.dt = self.phi ** (-2)  # Time step
        self.lambda_cutoff = self.phi2  # Force cutoff scale
        self.z_rotation_rate = 2 * np.pi / self.phi3  # Rotor rate
        
        # Dimensions
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.field_dim = field_dim
        self.device = device
        
        # Create the N-Position Relative Tensor (K)
        self.K = self._build_position_kernel(seq_len)
        
        # Memory crystals for stable attractors
        self.memory_crystals = torch.zeros(100, 3, device=self.device)
        self.crystal_strengths = torch.zeros(100, device=self.device)
        self.n_crystals = 0
        
        # Token state tracking
        self.frozen = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=self.device)
        self.tachyonic_history = []  # Record of superluminal events
        
        # Initialize history tracking
        self.history = {
            'ln_r': [],
            'theta': [],
            'z': [],
            'frozen': [],
            'coherence': []
        }
        
        # Initialize token field coordinates and states
        self.initialize_field()
    
    def _build_position_kernel(self, N: int) -> torch.Tensor:
        """
        Build the N-Position Relative Tensor Kernel:
        K_{ij} = φ^(-|i-j|)
        """
        i_indices = torch.arange(N, device=self.device).unsqueeze(0)
        j_indices = torch.arange(N, device=self.device).unsqueeze(1)
        position_differences = torch.abs(i_indices - j_indices)
        
        # Apply power-law decay based on φ
        K = self.phi ** (-position_differences)
        
        return K
    
    def initialize_field(self):
        """Initialize the log-cylindrical token field"""
        # Log-radius (ln_r)
        self.ln_r = torch.zeros(self.batch_size, self.seq_len, device=self.device)
        
        # Angular phase (θ)
        self.theta = torch.rand(self.batch_size, self.seq_len, device=self.device) * 2 * np.pi
        
        # Rotor phase (z) - starts at 0, evolves cyclically
        self.z = torch.zeros(self.batch_size, self.seq_len, device=self.device)
        
        # Semantic masses
        self.masses = torch.ones(self.batch_size, self.seq_len, device=self.device)
        
        # Token charges (default to all positive = repulsive)
        self.charges = torch.ones(self.batch_size, self.seq_len, device=self.device)
        
        # Hebbian phase memory (pitch)
        self.pitch = torch.zeros(self.batch_size, self.seq_len, device=self.device)
        
        # Force and velocity state
        self.forces = torch.zeros(self.batch_size, self.seq_len, 3, device=self.device)
        self.velocities = torch.zeros(self.batch_size, self.seq_len, 3, device=self.device)
        
        # Current rotor phase
        self.z_rotor = 0.0
        
        # Record initial state
        self._record_state()
    
    def encode_input(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode input tokens into field coordinates using:
        - Golden spiral positions
        - Lévy shock for radial depth
        - Token ID for mass proportionality
        
        Args:
            token_ids: [batch_size, seq_len] input token IDs
            
        Returns:
            ln_r, theta, masses: Field coordinates and properties
        """
        batch_size, seq_len = token_ids.shape
        
        # Compute golden spiral positions for θ
        indices = torch.arange(seq_len, device=token_ids.device).float()
        theta = indices * 2 * math.pi / self.phi
        theta = theta % (2 * math.pi)
        theta = theta.unsqueeze(0).expand(batch_size, -1)
        
        # Generate Lévy shocks for ln_r
        levy_shocks = self.generate_levy_shocks(batch_size, seq_len, alpha=self.phi)
        # Ensure levy_shocks has correct shape [batch_size, seq_len]
        if levy_shocks.dim() > 2:
            levy_shocks = levy_shocks.squeeze()
            
        # Calculate radial position
        expanded_indices = indices.unsqueeze(0).expand(batch_size, -1)
        ln_r = torch.log(1 + 0.1 * expanded_indices + torch.abs(levy_shocks) * 0.5)
        
        # Compute masses proportional to token IDs and radius
        max_id = torch.max(token_ids).item() + 1
        masses = (token_ids.float() / max_id * 0.9 + 0.1) * ln_r
        
        return ln_r, theta, masses
    
    def generate_levy_shocks(self, batch_size: int, seq_len: int, alpha: float = None) -> torch.Tensor:
        """
        Generate shocks from φ-stable Lévy distribution
        
        Args:
            batch_size: Number of sequences
            seq_len: Sequence length
            alpha: Lévy stability parameter (default = φ)
            
        Returns:
            Lévy shocks tensor of shape [batch_size, seq_len]
        """
        if alpha is None:
            alpha = self.phi
            
        # Simpler approximation for stability
        # Mix Gaussian and Cauchy for a stable approximation
        weight = (2 - alpha) / (2 - 1) if alpha < 2 else 0
        
        # Generate components
        gaussian = torch.randn(batch_size, seq_len, device=self.device)
        uniform = torch.rand(batch_size, seq_len, device=self.device)
        cauchy = torch.tan(np.pi * (uniform - 0.5))
        
        # Mix based on weight
        levy = weight * gaussian + (1 - weight) * cauchy * 0.2
        
        # Clip extreme values
        levy = torch.clamp(levy, -3.0, 3.0)
        
        return levy
    
    def inject_tokens(self, token_ids: torch.Tensor):
        """
        Inject new tokens into the field
        
        Args:
            token_ids: [batch_size, seq_len] token IDs to inject
        """
        batch_size, seq_len = token_ids.shape
        
        # Encode tokens into field coordinates
        ln_r_new, theta_new, masses_new = self.encode_input(token_ids)
        
        # Update field state
        self.ln_r = ln_r_new
        self.theta = theta_new
        self.masses = masses_new
        
        # Reset dynamics
        self.frozen = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=self.device)
        self.forces = torch.zeros(batch_size, seq_len, 3, device=self.device)
        self.velocities = torch.zeros(batch_size, seq_len, 3, device=self.device)
        
        # Update history
        self._record_state()
    
    def _compute_repulsive_forces(self) -> torch.Tensor:
        """
        Compute repulsive/attractive forces between tokens modulated by K
        
        Returns:
            forces: [batch_size, seq_len, 3] force vectors
        """
        B, S = self.ln_r.shape
        forces = torch.zeros(B, S, 3, device=self.device)
        
        # Process each batch element (for safety, use actual batch size)
        for b in range(min(B, self.batch_size)):
            # Convert to Cartesian for distance calculation
            x = torch.exp(torch.clamp(self.ln_r[b], max=20)) * torch.cos(self.theta[b])
            y = torch.exp(torch.clamp(self.ln_r[b], max=20)) * torch.sin(self.theta[b])
            
            # Pairwise differences
            dx = x.unsqueeze(0) - x.unsqueeze(1)  # [S, S]
            dy = y.unsqueeze(0) - y.unsqueeze(1)  # [S, S]
            
            # Squared distances
            d_sq = dx**2 + dy**2 + 1e-8  # Avoid division by zero
            
            # Force magnitude modulated by K and lambda cutoff
            # F_ij = K_ij * exp(-d_ij/λ) * q_i * q_j
            charges_i = self.charges[b].unsqueeze(0)  # [1, S]
            charges_j = self.charges[b].unsqueeze(1)  # [S, 1]
            
            # Sign determines attraction (-1) or repulsion (+1)
            sign = torch.sign(charges_i * charges_j)
            
            # Apply N-position relative tensoring using K
            force_mag = sign * self.K * torch.exp(-torch.sqrt(d_sq) / self.lambda_cutoff)
            
            # No self-interaction
            force_mag = force_mag * (1 - torch.eye(S, device=self.device))
            
            # Compute force components in cylindrical coordinates
            # r_i and r_j are in log-space, convert for calculation
            r = torch.exp(torch.clamp(self.ln_r[b], max=20))  # Actual radii
            
            # Radial force component (F_r)
            r_i = r.unsqueeze(0)  # [1, S]
            cos_theta_i = torch.cos(self.theta[b]).unsqueeze(0)  # [1, S]
            sin_theta_i = torch.sin(self.theta[b]).unsqueeze(0)  # [1, S]
            
            # Project Cartesian forces to radial component
            F_r = torch.sum(force_mag * (dx * cos_theta_i + dy * sin_theta_i) / (r_i + 1e-8), dim=1)
            
            # Angular force component (F_theta)
            F_theta = torch.sum(force_mag * (dx * sin_theta_i - dy * cos_theta_i) / (r_i**2 + 1e-8), dim=1)
            
            # Z-component is zero for repulsive forces
            F_z = torch.zeros_like(F_r)
            
            # Assemble force vector
            forces[b, :, 0] = F_r
            forces[b, :, 1] = F_theta
            forces[b, :, 2] = F_z
        
        return forces
    
    def _compute_phase_modulation(self) -> torch.Tensor:
        """
        Compute phase modulation forces from Hebbian pitch
        
        Returns:
            forces: [batch_size, seq_len, 3] phase modulation forces
        """
        B, S = self.ln_r.shape
        forces = torch.zeros(B, S, 3, device=self.device)
        
        # Phase gradient from current angle to pitch
        for b in range(min(B, self.batch_size)):
            # Angular difference with pitch (wrapped to [-π, π])
            dtheta = torch.remainder(self.pitch[b] - self.theta[b] + torch.pi, 2*torch.pi) - torch.pi
            
            # Force is proportional to sin(dtheta)
            phase_force = torch.sin(dtheta)
            
            # Only applied to theta component
            forces[b, :, 1] = phase_force
        
        # Scale phase forces by phi-dependent factor
        kappa = self.phi / (2 * torch.pi)
        forces[:, :, 1] *= kappa
        
        return forces
    
    def _compute_levy_sampling(self, active_mask: torch.Tensor) -> torch.Tensor:
        """
        Generate stochastic Lévy jumps for active tokens
        
        Args:
            active_mask: [batch_size, seq_len] boolean mask of active tokens
            
        Returns:
            jump_forces: [batch_size, seq_len, 3] Lévy jump forces
        """
        B, S = active_mask.shape
        jump_forces = torch.zeros(B, S, 3, device=self.device)
        
        # Apply smaller Lévy jumps to all active tokens
        for b in range(min(B, self.batch_size)):
            active_indices = torch.where(active_mask[b])[0]
            active_tokens = len(active_indices)
            
            if active_tokens > 0:
                # Simple method: Generate random noise scaled by phi
                levy_jumps = torch.randn(active_tokens, device=self.device) * 0.1
                
                # Scale down for stability and apply only to active tokens
                jump_forces[b, active_indices, 0] = levy_jumps  # Radial component only
        
        return jump_forces
    
    def _compute_crystal_influence(self) -> torch.Tensor:
        """
        Compute forces from memory crystals
        
        Returns:
            crystal_forces: [batch_size, seq_len, 3] forces from memory crystals
        """
        B, S = self.ln_r.shape
        crystal_forces = torch.zeros(B, S, 3, device=self.device)
        
        # Skip if no crystals exist
        if self.n_crystals == 0:
            return crystal_forces
        
        # Apply influence from each crystal
        active_crystals = self.memory_crystals[:self.n_crystals]  # [n_crystals, 3]
        crystal_strengths = self.crystal_strengths[:self.n_crystals]  # [n_crystals]
        
        for b in range(B):
            # Current token coordinates
            curr_ln_r = self.ln_r[b]  # [S]
            curr_theta = self.theta[b]  # [S]
            curr_z = self.z[b]  # [S]
            
            # Stack current coordinates
            curr_coords = torch.stack([curr_ln_r, curr_theta, curr_z], dim=1)  # [S, 3]
            
            # Calculate distance to each crystal
            for c in range(self.n_crystals):
                crystal_coord = active_crystals[c]  # [3]
                crystal_strength = crystal_strengths[c]
                
                # Distance in cylindrical coordinates
                d_ln_r = curr_coords[:, 0] - crystal_coord[0]
                d_theta = torch.remainder(curr_coords[:, 1] - crystal_coord[1] + torch.pi, 2*torch.pi) - torch.pi
                d_z = torch.remainder(curr_coords[:, 2] - crystal_coord[2] + torch.pi, 2*torch.pi) - torch.pi
                
                # Weighted distance
                d_sq = d_ln_r**2 + d_theta**2 + 0.5 * d_z**2 + 1e-8
                
                # Attractive force toward crystal
                force_mag = crystal_strength / torch.sqrt(d_sq)
                
                # Force components
                crystal_forces[b, :, 0] -= force_mag * d_ln_r / torch.sqrt(d_sq)
                crystal_forces[b, :, 1] -= force_mag * d_theta / torch.sqrt(d_sq)
                crystal_forces[b, :, 2] -= force_mag * d_z / torch.sqrt(d_sq)
        
        return crystal_forces * 0.2  # Scale crystal forces
    
    def evolve_step(self) -> Dict:
        """
        Execute one complete triple-parallel evolution step:
        1. Repulsive Integration (∇_r)
        2. Phase Modulation (∇_θ)
        3. Lévy Sampling (α=φ)
        
        Returns:
            Dict of updated state information
        """
        # Update Z-rotor phase
        self.z_rotor = (self.z_rotor + self.z_rotation_rate) % (2 * np.pi)
        
        # Gate mask for active tokens (based on proximity to Z-rotor)
        dtheta_rotor = torch.remainder(self.theta - self.z_rotor + torch.pi, 2*torch.pi) - torch.pi
        active = (~self.frozen) & (torch.abs(dtheta_rotor) < np.pi/self.phi)
        
        # TRIPLE-PARALLEL EVOLUTION:
        
        # 1. Repulsive Integration (∇_r)
        repulsive_forces = self._compute_repulsive_forces()
        
        # 2. Phase Modulation (∇_θ)
        phase_forces = self._compute_phase_modulation()
        
        # 3. Lévy Sampling (α=φ)
        levy_forces = self._compute_levy_sampling(active)
        
        # Optional: Add crystal influence
        crystal_forces = self._compute_crystal_influence()
        
        # Combine all forces
        self.forces = repulsive_forces + phase_forces + levy_forces + crystal_forces
        
        # Apply boundary force for radial component
        too_far = self.ln_r > np.log(self.phi**5)
        
        # Apply boundary forces per batch
        for b in range(self.batch_size):
            indices = torch.where(too_far[b])[0]
            if len(indices) > 0:
                self.forces[b, indices, 0] -= (self.ln_r[b, indices] - np.log(self.phi**5))
        
        # Compute velocities (F = ma)
        self.velocities = self.forces / (self.masses.unsqueeze(-1) + 1e-8)
        
        # HEUN-EULER INTEGRATION (Predictor-Corrector)
        
        # Predictor step (Euler)
        ln_r_pred = self.ln_r + self.velocities[..., 0] * self.dt * active
        theta_pred = torch.remainder(self.theta + self.velocities[..., 1] * self.dt * active, 2*torch.pi)
        z_pred = torch.remainder(self.z + self.velocities[..., 2] * self.dt * active, 2*torch.pi)
        
        # Store original state for correction
        ln_r_orig = self.ln_r.clone()
        theta_orig = self.theta.clone()
        z_orig = self.z.clone()
        
        # Temporarily update state for force recalculation
        self.ln_r = ln_r_pred
        self.theta = theta_pred
        self.z = z_pred
        
        # Compute forces at predicted state
        pred_repulsive_forces = self._compute_repulsive_forces()
        pred_phase_forces = self._compute_phase_modulation()
        pred_crystal_forces = self._compute_crystal_influence()
        
        # Combine predicted forces (no Lévy at prediction step)
        pred_forces = pred_repulsive_forces + pred_phase_forces + pred_crystal_forces
        
        # Apply boundary force
        too_far_pred = self.ln_r > np.log(self.phi**5)
        
        # Apply boundary forces per batch
        for b in range(self.batch_size):
            indices = torch.where(too_far_pred[b])[0]
            if len(indices) > 0:
                pred_forces[b, indices, 0] -= (self.ln_r[b, indices] - np.log(self.phi**5))
        
        # Compute predicted velocities
        pred_velocities = pred_forces / (self.masses.unsqueeze(-1) + 1e-8)
        
        # Restore original state
        self.ln_r = ln_r_orig
        self.theta = theta_orig
        self.z = z_orig
        
        # Corrector step (average of original and predicted derivatives)
        avg_velocities = 0.5 * (self.velocities + pred_velocities)
        
        # Final position update with active mask
        self.ln_r = torch.clamp(
            self.ln_r + avg_velocities[..., 0] * self.dt * active,
            min=0.0
        )
        self.theta = torch.remainder(
            self.theta + avg_velocities[..., 1] * self.dt * active,
            2*torch.pi
        )
        self.z = torch.remainder(
            self.z_rotor * torch.ones_like(self.z),  # Synchronize all z to rotor
            2*torch.pi
        )
        
        # TACHYONIC TRANSITION CHECK
        
        # Calculate token velocities in physical space
        v_r = self.velocities[..., 0]
        v_theta = self.velocities[..., 1] * torch.exp(torch.clamp(self.ln_r, max=20))  # Convert to arc length
        
        # Total velocity magnitude
        v = torch.stack([v_r, v_theta], dim=-1)
        v_total = torch.norm(v, dim=-1)
        v_total = torch.nan_to_num(v_total, nan=0.0, posinf=self.phi*10, neginf=0.0)
        
        # Check for superluminal tokens (v > φ)
        tachyonic = (v_total > self.phi) & active & (~self.frozen)
        
        # Apply tachyonic transition rules
        if tachyonic.any():
            # Record tachyonic events
            for b in range(self.batch_size):
                for s in range(self.seq_len):
                    if tachyonic[b, s]:
                        self.tachyonic_history.append((b, s))
            
            # 1. Phase flip: θ → θ + π
            self.theta[tachyonic] = torch.remainder(self.theta[tachyonic] + torch.pi, 2*torch.pi)
            
            # 2. Lévy jump in radius
            for b in range(self.batch_size):
                tachyonic_count = tachyonic[b].sum().item()
                if tachyonic_count > 0:
                    # Generate φ-stable Lévy jumps
                    levy_jumps = self.generate_levy_shocks(1, tachyonic_count, alpha=self.phi).squeeze(0)
                    self.ln_r[b, tachyonic[b]] += levy_jumps
            
            # Ensure ln_r stays positive
            self.ln_r = torch.clamp(self.ln_r, min=0.0)
        
        # CRYSTALLIZATION CHECK
        
        # Check for tokens reaching equilibrium
        small_force = (
            (torch.abs(self.forces[..., 0]) < self.phi_inv3) & 
            (torch.abs(self.forces[..., 1]) < self.phi_inv3) & 
            active
        )
        self.frozen = self.frozen | small_force
        
        # Add newly crystallized tokens to memory
        newly_frozen = small_force & (~self.frozen)
        if newly_frozen.any():
            for b in range(self.batch_size):
                for s in range(self.seq_len):
                    if newly_frozen[b, s] and self.n_crystals < 100:
                        # Store crystallized token
                        self.memory_crystals[self.n_crystals, 0] = self.ln_r[b, s]
                        self.memory_crystals[self.n_crystals, 1] = self.theta[b, s]
                        self.memory_crystals[self.n_crystals, 2] = self.z[b, s]
                        
                        # Crystal strength proportional to mass
                        self.crystal_strengths[self.n_crystals] = self.masses[b, s]
                        
                        self.n_crystals += 1
        
        # Update pitch based on current state (Hebbian update)
        self._update_pitch()
        
        # Record current state
        self._record_state()
        
        # Return state information
        return {
            'active': active,
            'tachyonic': tachyonic,
            'frozen': self.frozen,
            'n_crystals': self.n_crystals
        }
    
    def _update_pitch(self):
        """Update Hebbian pitch memory"""
        # Simple update: pitch moves toward mean theta of active tokens
        B, S = self.theta.shape
        
        for b in range(B):
            # Calculate mean direction of unfrozen tokens
            # Using complex arithmetic to handle circular mean
            unfrozen = ~self.frozen[b]
            if unfrozen.any():
                # Complex representation of angles
                z = torch.exp(1j * self.theta[b, unfrozen])
                mean_z = torch.mean(z)
                
                # Convert back to angle
                mean_theta = torch.angle(mean_z)
                
                # Move pitch toward mean theta
                dtheta = torch.remainder(mean_theta - self.pitch[b] + torch.pi, 2*torch.pi) - torch.pi
                self.pitch[b] += 0.1 * dtheta  # Gradual update
                self.pitch[b] = torch.remainder(self.pitch[b], 2*torch.pi)
    
    def _record_state(self):
        """Record current state for history"""
        self.history['ln_r'].append(self.ln_r.clone().cpu())
        self.history['theta'].append(self.theta.clone().cpu())
        self.history['z'].append(self.z.clone().cpu())
        self.history['frozen'].append(self.frozen.clone().cpu())
        
        # Calculate coherence
        coherence = self._calculate_coherence()
        self.history['coherence'].append(coherence)
    
    def _calculate_coherence(self) -> float:
        """Calculate phase coherence of the system"""
        B, S = self.theta.shape
        coherence = 0.0
        
        for b in range(B):
            # Complex representation of angles
            z = torch.exp(1j * self.theta[b])
            mean_z = torch.mean(z)
            
            # Coherence = magnitude of mean complex direction
            batch_coherence = torch.abs(mean_z).item()
            coherence += batch_coherence
        
        return coherence / B
    
    def evolve(self, steps: int = 100) -> Dict:
        """
        Evolve the field for multiple steps
        
        Args:
            steps: Number of evolution steps
            
        Returns:
            Dict with evolution results
        """
        results = {
            'tachyonic_count': 0,
            'final_frozen': 0,
            'final_coherence': 0.0
        }
        
        for _ in range(steps):
            step_info = self.evolve_step()
            results['tachyonic_count'] += step_info['tachyonic'].sum().item()
            
            # Early stopping if all tokens frozen
            if self.frozen.all():
                break
        
        # Final statistics
        results['final_frozen'] = self.frozen.sum().item()
        results['final_coherence'] = self.history['coherence'][-1]
        results['n_crystals'] = self.n_crystals
        
        return results
    
    def visualize_field(self, save_path: Optional[str] = None):
        """
        Visualize the current field state
        
        Args:
            save_path: Path to save the visualization
        """
        fig = plt.figure(figsize=(15, 10))
        
        # Get latest state
        ln_r = self.ln_r[0].cpu().numpy()  # First batch only
        theta = self.theta[0].cpu().numpy()
        frozen = self.frozen[0].cpu().numpy()
        
        # Convert to Cartesian
        r = np.exp(ln_r)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        
        # Plot in 2D phase space
        ax1 = fig.add_subplot(221)
        scatter = ax1.scatter(x, y, c=frozen, cmap='coolwarm', s=100, alpha=0.8)
        ax1.set_title('Token Phase Space')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.grid(True)
        ax1.set_aspect('equal')
        
        # Add φ-shells
        for i in range(1, 6):
            circle = plt.Circle((0, 0), np.exp(i * np.log(self.phi)), 
                               fill=False, linestyle='--', alpha=0.5)
            ax1.add_patch(circle)
        
        # Plot in log-polar space
        ax2 = fig.add_subplot(222, polar=True)
        c = ax2.scatter(theta, ln_r, c=frozen, cmap='coolwarm', s=100, alpha=0.8)
        ax2.set_title('Log-Polar Space')
        ax2.grid(True)
        
        # Add φ-shells
        for i in range(1, 6):
            ax2.axhline(y=i * np.log(self.phi), color='k', linestyle='--', alpha=0.5)
        
        # Plot coherence history
        ax3 = fig.add_subplot(223)
        coherence = [c for c in self.history['coherence']]
        ax3.plot(coherence, 'r-')
        ax3.set_title('Coherence History')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Coherence')
        ax3.grid(True)
        ax3.set_ylim(0, 1)
        
        # Plot memory crystals
        ax4 = fig.add_subplot(224, polar=True)
        if self.n_crystals > 0:
            crystal_ln_r = self.memory_crystals[:self.n_crystals, 0].cpu().numpy()
            crystal_theta = self.memory_crystals[:self.n_crystals, 1].cpu().numpy()
            crystal_strength = self.crystal_strengths[:self.n_crystals].cpu().numpy()
            
            ax4.scatter(crystal_theta, crystal_ln_r, 
                       c=crystal_strength, cmap='viridis', 
                       s=200, alpha=0.8, marker='*')
            
        ax4.set_title(f'Memory Crystals (n={self.n_crystals})')
        ax4.grid(True)
        
        # Add φ-shells
        for i in range(1, 6):
            ax4.axhline(y=i * np.log(self.phi), color='k', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Visualization saved to {save_path}")
        
        plt.close()
    
    def create_animation(self, save_path: Optional[str] = None):
        """
        Create animation of field evolution
        
        Args:
            save_path: Path to save the animation
        """
        import matplotlib.animation as animation
        
        if save_path is None:
            save_path = "phi_field_evolution.gif"
        
        fig = plt.figure(figsize=(12, 10))
        
        # Phase space plot (top left)
        ax1 = fig.add_subplot(221)
        ax1.set_xlim(-5, 5)
        ax1.set_ylim(-5, 5)
        ax1.set_title('Token Phase Space')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.grid(True)
        ax1.set_aspect('equal')
        
        # Add φ-shells
        for i in range(1, 6):
            circle = plt.Circle((0, 0), np.exp(i * np.log(self.phi)), 
                               fill=False, linestyle='--', alpha=0.5)
            ax1.add_patch(circle)
        
        # Log-polar plot (top right)
        ax2 = fig.add_subplot(222, polar=True)
        ax2.set_title('Log-Polar Space')
        ax2.grid(True)
        
        # Add φ-shells
        for i in range(1, 6):
            ax2.axhline(y=i * np.log(self.phi), color='k', linestyle='--', alpha=0.5)
        
        # Coherence plot (bottom left)
        ax3 = fig.add_subplot(223)
        ax3.set_xlim(0, len(self.history['coherence']))
        ax3.set_ylim(0, 1)
        ax3.set_title('Coherence History')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Coherence')
        ax3.grid(True)
        
        # Memory crystals (bottom right)
        ax4 = fig.add_subplot(224, polar=True)
        ax4.set_title('Memory Crystals')
        ax4.grid(True)
        
        # Add φ-shells
        for i in range(1, 6):
            ax4.axhline(y=i * np.log(self.phi), color='k', linestyle='--', alpha=0.5)
        
        # Initialize scatter plots
        scat1 = ax1.scatter([], [], c=[], cmap='coolwarm', s=100, alpha=0.8)
        scat2 = ax2.scatter([], [], c=[], cmap='coolwarm', s=100, alpha=0.8)
        scat3, = ax3.plot([], [], 'r-')
        scat4 = ax4.scatter([], [], c=[], cmap='viridis', s=200, alpha=0.8, marker='*')
        
        # Step counter
        step_text = ax1.text(0.05, 0.95, "", transform=ax1.transAxes,
                           fontsize=12, verticalalignment='top')
        
        def init():
            scat1.set_offsets(np.zeros((0, 2)))
            scat1.set_array(np.array([]))
            scat2.set_offsets(np.zeros((0, 2)))
            scat2.set_array(np.array([]))
            scat3.set_data([], [])
            scat4.set_offsets(np.zeros((0, 2)))
            scat4.set_array(np.array([]))
            step_text.set_text("")
            return scat1, scat2, scat3, scat4, step_text
        
        def update(frame):
            # Get state for this frame
            ln_r = self.history['ln_r'][frame][0].numpy()  # First batch only
            theta = self.history['theta'][frame][0].numpy()
            frozen = self.history['frozen'][frame][0].numpy()
            
            # Convert to Cartesian
            r = np.exp(ln_r)
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            
            # Update phase space plot
            scat1.set_offsets(np.column_stack([x, y]))
            scat1.set_array(frozen)
            
            # Update log-polar plot
            scat2.set_offsets(np.column_stack([theta, ln_r]))
            scat2.set_array(frozen)
            
            # Update coherence plot
            coherence = [c for c in self.history['coherence'][:frame+1]]
            scat3.set_data(range(len(coherence)), coherence)
            
            # Update memory crystals
            # For each frame, show only crystals formed up to that point
            crystal_count = 0
            for t in range(frame + 1):
                newly_frozen = self.history['frozen'][t][0].numpy() & ~(
                    self.history['frozen'][t-1][0].numpy() if t > 0 
                    else np.zeros_like(self.history['frozen'][0][0].numpy())
                )
                crystal_count += newly_frozen.sum()
            
            if crystal_count > 0 and self.n_crystals > 0:
                crystal_ln_r = self.memory_crystals[:min(crystal_count, self.n_crystals), 0].cpu().numpy()
                crystal_theta = self.memory_crystals[:min(crystal_count, self.n_crystals), 1].cpu().numpy()
                crystal_strength = self.crystal_strengths[:min(crystal_count, self.n_crystals)].cpu().numpy()
                
                scat4.set_offsets(np.column_stack([crystal_theta, crystal_ln_r]))
                scat4.set_array(crystal_strength)
            
            # Update step counter
            step_text.set_text(f"Step: {frame}")
            
            return scat1, scat2, scat3, scat4, step_text
        
        # Create animation
        ani = animation.FuncAnimation(
            fig, update, frames=range(len(self.history['ln_r'])),
            init_func=init, blit=True, interval=100
        )
        
        # Save animation
        ani.save(save_path, writer='pillow', fps=10)
        plt.close()
        
        print(f"Animation saved to {save_path}")
        return save_path

# Example usage
if __name__ == "__main__":
    import os
    
    # Create output directory
    os.makedirs("phi_field_outputs", exist_ok=True)
    
    # Initialize field
    print("Initializing tachyonic field...")
    field = PhiFieldCore(batch_size=1, seq_len=32)
    
    # Create synthetic token IDs (1 to 32)
    token_ids = torch.arange(1, 33).unsqueeze(0)
    
    # Inject tokens
    print("Injecting tokens...")
    field.inject_tokens(token_ids)
    
    # Evolve field
    print("Evolving field...")
    results = field.evolve(steps=100)
    
    # Print results
    print(f"Evolution complete. Results:")
    print(f"- Tachyonic events: {results['tachyonic_count']}")
    print(f"- Frozen tokens: {results['final_frozen']}/32")
    print(f"- Final coherence: {results['final_coherence']:.4f}")
    print(f"- Memory crystals: {results['n_crystals']}")
    
    # Visualize final state
    print("Creating visualization...")
    field.visualize_field(save_path="phi_field_outputs/phi_field_final.png")
    
    # Create animation
    print("Creating animation...")
    field.create_animation(save_path="phi_field_outputs/phi_field_evolution.gif")
    
    print("Done!")