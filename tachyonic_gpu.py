import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Dict, List, Tuple, Optional

# Constants (golden ratio based)
PHI = (1 + np.sqrt(5)) / 2  # Golden ratio ≈ 1.618033988749895
DT = PHI**(-2)              # Default timestep ≈ 0.382
SIGMA_GATE = np.pi / PHI    # Rotor half-width ≈ 1.944
EPS_FREEZE = PHI**(-3)      # Force tolerance ≈ 0.236
Z_STEP = 2*np.pi / (PHI**3) # Rotor increment ≈ 1.49
ALPHA_LEVY = PHI            # Lévy index ≈ 1.618

class TachyonicGPU:
    """
    GPU-accelerated implementation of tachyonic field theory with tachyonic tunneling.
    Uses PyTorch for all operations and ensures all tensors stay on GPU until visualization.
    """
    
    def __init__(self, n_tokens: int = 128, device: str = "cuda"):
        """
        Initialize the tachyonic field with the specified number of tokens.
        
        Args:
            n_tokens: Number of tokens/particles in the field
            device: Computation device ('cpu' or 'cuda')
        """
        # Check if CUDA is available
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available. Falling back to CPU.")
            device = "cpu"
        
        self.device = torch.device(device)
        self.n_tokens = n_tokens
        
        # Initialize token state on GPU
        self.tokens = {
            'ell': torch.zeros(n_tokens, device=self.device),    # ln(r)
            'theta': torch.zeros(n_tokens, device=self.device),  # θ
            'z': torch.zeros(n_tokens, device=self.device),      # z coordinate
            'mass': torch.ones(n_tokens, device=self.device),    # mass (proportional to ell)
            's': torch.ones(n_tokens, device=self.device),       # charge
            'frozen': torch.zeros(n_tokens, dtype=torch.bool, device=self.device)  # crystallization state
        }
        
        # Initialize with a logarithmic spiral pattern
        t = torch.linspace(0, 4*np.pi, n_tokens, device=self.device)
        self.tokens['ell'] = 0.1 * t          # logarithmic growth
        self.tokens['theta'] = t               # spiral angle
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)  # mass proportional to radius
        
        # Alternate signs for charge with torch operations
        indices = torch.arange(n_tokens, device=self.device)
        self.tokens['s'] = torch.where(
            indices % 2 == 0,
            torch.ones(n_tokens, device=self.device),
            -torch.ones(n_tokens, device=self.device)
        )
        
        # Hebbian log-coupling matrix
        self.Hlog = -10.0 * torch.ones((n_tokens, n_tokens), device=self.device)
        
        # Setup trackers
        self.Z_rotor = 0.0
        self.position_history = []
        self.energy_history = []
        self.tachyonic_events = []
        
        # Record initial state
        self._record_state(0)
    
    def _compute_repulsion(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute repulsive forces using einsum for maximum GPU parallelism.
        
        Returns:
            Tuple of (F_ell, F_theta) - radial and angular force components
        """
        # Get positions and charges
        ell = self.tokens['ell']
        theta = self.tokens['theta']
        s = self.tokens['s']
        
        # Convert to Cartesian for force calculations (r * cos(θ), r * sin(θ))
        r = torch.exp(ell)
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        
        # Use einsum for all pairwise differences to maximize GPU utilization
        # x_diff[i,j] = x[i] - x[j]
        x_diff = torch.einsum('i,j->ij', x, torch.ones_like(x)) - torch.einsum('i,j->ji', x, torch.ones_like(x))
        y_diff = torch.einsum('i,j->ij', y, torch.ones_like(y)) - torch.einsum('i,j->ji', y, torch.ones_like(y))
        
        # Compute distances using einsum for better parallelism
        # dist_sq[i,j] = x_diff[i,j]^2 + y_diff[i,j]^2
        dist_sq = torch.einsum('ij,ij->ij', x_diff, x_diff) + torch.einsum('ij,ij->ij', y_diff, y_diff) + 1e-10
        dist = torch.sqrt(dist_sq)
        
        # Compute charge products with einsum
        # s_matrix[i,j] = s[i] * s[j]
        s_matrix = torch.einsum('i,j->ij', s, s)
        
        # Force magnitude (inverse square law)
        force_magnitude = s_matrix / dist_sq.clamp(min=1e-10)
        
        # Zero out diagonal to avoid self-forces
        force_magnitude.fill_diagonal_(0.0)
        
        # Compute force components using einsum for vectorized operations
        fx = torch.einsum('ij,ij->ij', force_magnitude, x_diff / dist.clamp(min=1e-10))
        fy = torch.einsum('ij,ij->ij', force_magnitude, y_diff / dist.clamp(min=1e-10))
        
        # Sum forces from all other tokens - reduction along columns
        fx_total = torch.sum(fx, dim=1)  # [n_tokens]
        fy_total = torch.sum(fy, dim=1)  # [n_tokens]
        
        # Convert Cartesian forces to log-cylindrical using einsum
        # F_r = fx * cos(theta) + fy * sin(theta)
        F_r = torch.einsum('i,i->i', fx_total, torch.cos(theta)) + torch.einsum('i,i->i', fy_total, torch.sin(theta))
        
        # F_theta = r * (fy * cos(theta) - fx * sin(theta))
        F_theta = torch.einsum('i,i->i', r, 
                               torch.einsum('i,i->i', fy_total, torch.cos(theta)) - 
                               torch.einsum('i,i->i', fx_total, torch.sin(theta)))
        
        # F_ell = F_r * r
        F_ell = torch.einsum('i,i->i', F_r, r)
        
        return F_ell, F_theta
    
    def _compute_hebbian_pitch(self) -> torch.Tensor:
        """
        Compute the Hebbian pitch (angular preference) for each token.
        Uses einsum for maximum GPU parallelism.
        
        Returns:
            Angular pitch for each token
        """
        # Convert Hebbian matrix to complex form for vector addition
        H_exp = torch.exp(self.Hlog.clamp(max=10))  # Prevent overflow
        
        # Compute pitch components using einsum for maximum parallelism
        theta = self.tokens['theta']
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        
        # p_x = H_exp @ cos_theta, p_y = H_exp @ sin_theta
        p_x = torch.einsum('ij,j->i', H_exp, cos_theta)
        p_y = torch.einsum('ij,j->i', H_exp, sin_theta)
        
        # Calculate pitch angle
        pitch = torch.atan2(p_y, p_x)
        
        return pitch
    
    def _compute_pitch_force(self, pitch: torch.Tensor) -> torch.Tensor:
        """
        Compute angular force due to Hebbian pitch alignment.
        
        Args:
            pitch: Target pitch angle for each token
        
        Returns:
            Angular force component
        """
        theta = self.tokens['theta']
        
        # Compute angular difference with proper wrap-around
        dtheta_pitch = torch.remainder(pitch - theta + torch.tensor(np.pi, device=self.device), 
                                      2*torch.tensor(np.pi, device=self.device)) - torch.tensor(np.pi, device=self.device)
        
        # Force is proportional to angle difference
        kappa = torch.tensor(PHI, device=self.device)
        F_theta_pitch = -kappa * dtheta_pitch
        
        return F_theta_pitch
    
    def _apply_boundary_force(self, F_ell: torch.Tensor) -> torch.Tensor:
        """
        Apply boundary force to prevent tokens from moving too far.
        
        Args:
            F_ell: Current radial force
            
        Returns:
            Updated radial force
        """
        ell = self.tokens['ell']
        
        # Boundary at φ^5 in log space
        boundary = torch.tensor(np.log(PHI**5), device=self.device)
        too_far = ell > boundary
        
        # Apply inward force
        k_bound = torch.tensor(PHI, device=self.device)
        F_ell = F_ell.clone()  # Avoid in-place modification
        F_ell[too_far] -= k_bound * (ell[too_far] - boundary)
        
        return F_ell
    
    def step(self):
        """
        Perform a single integration step with tachyonic tunneling.
        Uses Heun (predictor-corrector) integration.
        
        Returns:
            Updated token state
        """
        # 1. Rotor update (z-rotational dynamics)
        self.Z_rotor = (self.Z_rotor + Z_STEP) % (2*np.pi)
        Z_rotor_tensor = torch.tensor(self.Z_rotor, device=self.device)
        
        # 2. Gate mask (vectorised)
        pi_tensor = torch.tensor(np.pi, device=self.device)
        dtheta_rotor = torch.remainder(self.tokens['theta'] - Z_rotor_tensor + pi_tensor, 2*pi_tensor) - pi_tensor
        sigma_gate_tensor = torch.tensor(SIGMA_GATE, device=self.device)
        active = (~self.tokens['frozen']) & (dtheta_rotor.abs() < sigma_gate_tensor)
        
        # 3. Compute forces
        F_ell, F_theta = self._compute_repulsion()
        
        # Hebbian force
        pitch = self._compute_hebbian_pitch()
        F_theta_pitch = self._compute_pitch_force(pitch)
        F_theta = F_theta + F_theta_pitch
        
        # Boundary force
        F_ell = self._apply_boundary_force(F_ell)
        
        # 4. Heun-Euler integration
        # Compute velocities
        mass = self.tokens['mass'].clamp(min=1e-5)
        v_ell = F_ell / mass
        v_theta = F_theta / mass
        
        # Predictor step (simple Euler)
        ell_pred = self.tokens['ell'] + v_ell * DT
        theta_pred = torch.remainder(self.tokens['theta'] + v_theta * DT, 2*torch.tensor(np.pi, device=self.device))
        mass_pred = ell_pred.clamp(min=1e-5)
        
        # Save current tokens
        tokens_current = {k: v.clone() for k, v in self.tokens.items()}
        
        # Temporarily update to predicted state
        self.tokens['ell'] = ell_pred
        self.tokens['theta'] = theta_pred
        self.tokens['mass'] = mass_pred
        
        # Compute forces at predicted state
        F_ell_pred, F_theta_pred = self._compute_repulsion()
        pitch_pred = self._compute_hebbian_pitch()
        F_theta_pred = F_theta_pred + self._compute_pitch_force(pitch_pred)
        F_ell_pred = self._apply_boundary_force(F_ell_pred)
        
        # Restore current tokens
        self.tokens = tokens_current
        
        # Compute average slopes for corrector
        v_ell_pred = F_ell_pred / mass_pred
        v_theta_pred = F_theta_pred / mass_pred
        
        v_ell_avg = 0.5 * (v_ell + v_ell_pred)
        v_theta_avg = 0.5 * (v_theta + v_theta_pred)
        
        # Final update with corrector
        self.tokens['ell'] = (self.tokens['ell'] + v_ell_avg * DT).clamp(min=0)
        self.tokens['theta'] = torch.remainder(
            self.tokens['theta'] + v_theta_avg * DT, 
            2*torch.tensor(np.pi, device=self.device)
        )
        self.tokens['z'] = torch.full_like(self.tokens['z'], self.Z_rotor)
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        # 5. Check for crystallization
        eps_freeze_tensor = torch.tensor(EPS_FREEZE, device=self.device)
        small_force = (F_ell.abs() < eps_freeze_tensor) & (F_theta.abs() < eps_freeze_tensor) & active
        self.tokens['frozen'][small_force] = True
        
        # 6. Tachyonic transitions/tunneling
        # Calculate velocity ratio |v_theta|/|v_ell|
        v_ratio = (v_theta.abs() / v_ell.abs().clamp(min=1e-5))
        
        # Identify tachyonic tokens (v_ratio > φ)
        phi_tensor = torch.tensor(PHI, device=self.device)
        tachyonic_mask = (v_ratio > phi_tensor) & active & (~self.tokens['frozen'])
        
        # Apply tachyonic tunneling
        if tachyonic_mask.any():
            # Count tachyonic tokens
            tachyonic_count = tachyonic_mask.sum().item()
            
            # Phase flip (θ → θ + π)
            self.tokens['theta'][tachyonic_mask] = torch.remainder(
                self.tokens['theta'][tachyonic_mask] + torch.tensor(np.pi, device=self.device),
                2*torch.tensor(np.pi, device=self.device)
            )
            
            # Lévy jump in log-radius using Chambers-Mallows-Stuck method
            # Generate on GPU for maximum parallelism
            u = torch.rand(tachyonic_count, device=self.device) * torch.tensor(np.pi, device=self.device)
            w = -torch.log(torch.rand(tachyonic_count, device=self.device))
            
            alpha = torch.tensor(ALPHA_LEVY, device=self.device)
            levy_jumps = (
                torch.sin(alpha * u) / torch.sin(u)**(1/alpha) *
                (torch.sin((1-alpha)*u)/w)**((1-alpha)/alpha)
            ).clamp(-10, 10)  # Prevent extreme jumps
            
            # Apply jumps
            self.tokens['ell'][tachyonic_mask] += levy_jumps
            
            # Update mass after jump
            self.tokens['mass'][tachyonic_mask] = self.tokens['ell'][tachyonic_mask].clamp(min=1e-5)
            
            # Record tachyonic events for visualization
            tachyonic_indices = tachyonic_mask.nonzero().flatten()
            
            for idx in tachyonic_indices:
                idx_cpu = idx.item()  # Get as Python integer
                self.tachyonic_events.append({
                    'step': len(self.position_history),
                    'index': idx_cpu,
                    'ell': self.tokens['ell'][idx_cpu].item(),
                    'theta': self.tokens['theta'][idx_cpu].item(),
                    'levy_jump': levy_jumps[tachyonic_indices == idx].item()
                })
        
        # 7. Update Hebbian matrix
        self._update_hebbian_matrix()
        
        return self.tokens
    
    def _update_hebbian_matrix(self):
        """
        Update the Hebbian log-coupling matrix based on token positions.
        Uses einsum for maximum GPU parallelism.
        """
        # Current positions
        ell = self.tokens['ell']
        theta = self.tokens['theta']
        
        # Compute pairwise angular alignment using einsum
        theta_i = theta.unsqueeze(1)  # [n, 1]
        theta_j = theta.unsqueeze(0)  # [1, n]
        dtheta = theta_i - theta_j
        
        # Ensure dtheta is in [-π, π]
        pi_tensor = torch.tensor(np.pi, device=self.device)
        dtheta = torch.remainder(dtheta + pi_tensor, 2*pi_tensor) - pi_tensor
        
        # Cosine of angle difference
        cos_dtheta = torch.cos(dtheta)
        
        # Radial factor
        ell_i = ell.unsqueeze(1)  # [n, 1]
        ell_j = ell.unsqueeze(0)  # [1, n]
        ell_diff = torch.abs(ell_i - ell_j)
        
        # Phi constant as tensor
        phi_tensor = torch.tensor(PHI, device=self.device)
        
        # Distance factor (stronger connection for tokens at similar radius)
        ell_factor = torch.exp(-ell_diff / phi_tensor)
        
        # Decay existing couplings
        decay_rate = torch.tensor(DT * 0.1, device=self.device)
        self.Hlog = self.Hlog * (1 - decay_rate)
        
        # Active tokens mask
        active = ~self.tokens['frozen']
        active_i = active.unsqueeze(1)  # [n, 1]
        active_j = active.unsqueeze(0)  # [1, n]
        active_matrix = active_i & active_j
        
        # Update rule: stronger coupling when phases align
        update = decay_rate * phi_tensor * cos_dtheta * ell_factor
        
        # Apply active mask
        update = torch.where(active_matrix, update, torch.zeros_like(update))
        
        # No self-coupling
        update.fill_diagonal_(0)
        
        # Apply update
        self.Hlog = self.Hlog + update
    
    def _record_state(self, step: int):
        """
        Record current state for visualization and analysis.
        
        Args:
            step: Current step number
        """
        # Save token positions (keeping on GPU for now)
        position_snapshot = {
            'ell': self.tokens['ell'].clone(),
            'theta': self.tokens['theta'].clone(),
            'z': self.tokens['z'].clone(),
            'frozen': self.tokens['frozen'].clone()
        }
        self.position_history.append(position_snapshot)
        
        # Compute energy
        energy = self._compute_total_energy().item()
        self.energy_history.append(energy)
    
    def _compute_total_energy(self) -> torch.Tensor:
        """
        Compute total energy of the system with safety checks.
        
        Returns:
            Energy value as tensor
        """
        # Convert to Cartesian
        ell = self.tokens['ell']
        theta = self.tokens['theta']
        r = torch.exp(ell.clamp(max=20))  # Prevent overflow
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        
        # Check for invalid values
        if torch.isnan(x).any() or torch.isnan(y).any() or torch.isinf(x).any() or torch.isinf(y).any():
            print("Warning: NaN or Inf values detected in token positions")
            # Return a default value
            return torch.tensor(0.0, device=self.device)
        
        # Pairwise differences
        x_i = x.unsqueeze(1)  # [n, 1]
        x_j = x.unsqueeze(0)  # [1, n]
        y_i = y.unsqueeze(1)  # [n, 1]
        y_j = y.unsqueeze(0)  # [1, n]
        
        # Squared distances
        dist_sq = (x_i - x_j)**2 + (y_i - y_j)**2 + 1e-10
        dist = torch.sqrt(dist_sq)
        
        # Charge matrix
        s_i = self.tokens['s'].unsqueeze(1)  # [n, 1]
        s_j = self.tokens['s'].unsqueeze(0)  # [1, n]
        s_matrix = s_i * s_j
        
        # Zero out diagonal
        mask = torch.ones_like(dist) - torch.eye(self.n_tokens, device=self.device)
        
        try:
            # Repulsive energy (sum of 1/r terms)
            repulsive_energy = torch.sum(mask * s_matrix / dist.clamp(min=1e-10)) / 2
            
            # Hebbian energy (phase alignment)
            pitch = self._compute_hebbian_pitch()
            dtheta = torch.remainder(pitch - theta + torch.tensor(np.pi, device=self.device), 
                                    2*torch.tensor(np.pi, device=self.device)) - torch.tensor(np.pi, device=self.device)
            hebbian_energy = torch.sum(dtheta**2) * torch.tensor(PHI, device=self.device) / 2
            
            # Total energy (with safety check)
            total_energy = repulsive_energy + hebbian_energy
            
            # Check for valid output
            if torch.isnan(total_energy) or torch.isinf(total_energy):
                print("Warning: Energy computation resulted in NaN or Inf")
                return torch.tensor(0.0, device=self.device)
                
            return total_energy
            
        except Exception as e:
            print(f"Error computing energy: {e}")
            return torch.tensor(0.0, device=self.device)
    
    def evolve(self, steps: int = 100, record_interval: int = 1):
        """
        Evolve the tachyonic field for the specified number of steps.
        
        Args:
            steps: Number of evolution steps
            record_interval: Interval at which to record state
            
        Returns:
            Dictionary containing evolution history
        """
        print(f"Evolving tachyonic field for {steps} steps on {self.device}...")
        
        # Progress tracking
        progress_interval = max(1, steps // 10)
        
        for step in range(steps):
            # Perform integration step
            self.step()
            
            # Record state at specified intervals
            if step % record_interval == 0:
                self._record_state(step)
            
            # Show progress
            if step % progress_interval == 0 and step > 0:
                frozen_ratio = self.tokens['frozen'].float().mean().item()
                tachyonic_count = len(self.tachyonic_events)
                print(f"Step {step}/{steps} - {100*frozen_ratio:.1f}% tokens crystallized, {tachyonic_count} tachyonic events")
            
            # Early stopping if all tokens are frozen
            if self.tokens['frozen'].all().item():
                print(f"All tokens crystallized at step {step}. Stopping early.")
                if step % record_interval != 0:
                    self._record_state(step)
                break
        
        # Final step
        if (steps-1) % record_interval != 0:
            self._record_state(steps-1)
        
        print(f"Evolution complete. {len(self.tachyonic_events)} tachyonic events recorded.")
        return {
            'position_history': self.position_history,
            'energy_history': self.energy_history,
            'tachyonic_events': self.tachyonic_events
        }
    
    def visualize_field(self, step: int = -1, save_path: str = None):
        """
        Visualize the tachyonic field at a specific step.
        All tensors are moved to CPU only for visualization.
        
        Args:
            step: Which step to visualize (-1 for final state)
            save_path: Path to save the visualization
        """
        if not self.position_history:
            print("No history recorded. Run evolve() first.")
            return
        
        if step == -1:
            step = len(self.position_history) - 1
        
        # Get state at specified step
        state = self.position_history[step]
        
        # Create figure with subplots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # Move tensors to CPU for visualization
        ell = state['ell'].cpu().numpy()
        theta = state['theta'].cpu().numpy()
        frozen = state['frozen'].cpu().numpy()
        
        # 1. Log-polar view
        scatter1 = ax1.scatter(theta, ell, c=frozen, cmap='coolwarm', s=50, alpha=0.7)
        ax1.set_title(f'Log-Polar Space (Step {step})')
        ax1.set_xlabel('θ (angle)')
        ax1.set_ylabel('ln(r) (log-radius)')
        ax1.set_xlim(0, 2*np.pi)
        ax1.grid(True)
        
        # 2. Cartesian view
        r = np.exp(np.clip(ell, -20, 20))  # Prevent overflow
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        
        # Filter out NaN or infinite values
        mask = np.isfinite(x) & np.isfinite(y)
        scatter2 = ax2.scatter(x[mask], y[mask], c=frozen[mask], cmap='coolwarm', s=50, alpha=0.7)
        ax2.set_title(f'Cartesian Space (Step {step})')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_aspect('equal')
        ax2.grid(True)
        
        # Add colorbar
        cbar = plt.colorbar(scatter1, ax=ax1)
        cbar.set_label('Frozen State (1=frozen)')
        
        # 3. Energy history
        if self.energy_history:
            steps = np.arange(len(self.energy_history))
            ax3.plot(steps, self.energy_history, 'b-', linewidth=2)
            ax3.set_title('Energy History')
            ax3.set_xlabel('Step')
            ax3.set_ylabel('Total Energy')
            ax3.grid(True)
            
            # Mark tachyonic events
            tachyonic_steps = [event['step'] for event in self.tachyonic_events 
                              if event['step'] < len(self.energy_history)]
            
            if tachyonic_steps:
                tachyonic_energies = [self.energy_history[step] for step in tachyonic_steps]
                ax3.scatter(tachyonic_steps, tachyonic_energies, 
                           color='red', s=80, marker='*', label='Tachyonic Events')
                ax3.legend()
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300)
            print(f"Visualization saved to {save_path}")
            plt.close()
        else:
            plt.show()
        
        return fig
    
    def visualize_tachyonic_events(self, save_path: str = None):
        """
        Create a visualization focusing specifically on tachyonic tunneling events.
        
        Args:
            save_path: Path to save the visualization
        """
        if not self.tachyonic_events:
            print("No tachyonic events recorded.")
            return
        
        # Create figure with just one subplot (skip the histogram which had NaN issues)
        fig, ax1 = plt.subplots(figsize=(12, 10))
        
        # Get final state
        final_state = self.position_history[-1]
        
        # Move tensors to CPU
        ell_final = final_state['ell'].cpu().numpy()
        theta_final = final_state['theta'].cpu().numpy()
        frozen_final = final_state['frozen'].cpu().numpy()
        
        # Convert to Cartesian
        r_final = np.exp(np.clip(ell_final, -20, 20))
        x_final = r_final * np.cos(theta_final)
        y_final = r_final * np.sin(theta_final)
        
        # Plot tokens in Cartesian space
        mask_final = np.isfinite(x_final) & np.isfinite(y_final)
        ax1.scatter(x_final[mask_final], y_final[mask_final], 
                   c=frozen_final[mask_final], cmap='Blues', 
                   s=30, alpha=0.4, label='Tokens')
        
        # Add circles at multiples of φ
        theta_circle = np.linspace(0, 2*np.pi, 100)
        for i in range(1, 6):
            r_circle = PHI**i
            x_circle = r_circle * np.cos(theta_circle)
            y_circle = r_circle * np.sin(theta_circle)
            ax1.plot(x_circle, y_circle, 'k--', alpha=0.3, linewidth=1)
            ax1.text(r_circle, 0, f"φ^{i}", fontsize=8, alpha=0.6)
        
        # Plot tachyonic events
        # Extract tachyonic event positions from the history
        event_indices = [event['index'] for event in self.tachyonic_events]
        event_steps = [event['step'] for event in self.tachyonic_events]
        
        # Collect before/after positions
        before_x, before_y = [], []
        after_x, after_y = [], []
        
        for i, event in enumerate(self.tachyonic_events):
            idx = event['index']
            step = event['step']
            
            # Check if we have the state before the event
            if step > 0 and step < len(self.position_history):
                # Before state
                ell_before = self.position_history[step-1]['ell'][idx].item()
                theta_before = self.position_history[step-1]['theta'][idx].item()
                
                r_before = np.exp(np.clip(ell_before, -20, 20))
                x_before = r_before * np.cos(theta_before)
                y_before = r_before * np.sin(theta_before)
                
                # After state
                ell_after = self.position_history[step]['ell'][idx].item()
                theta_after = self.position_history[step]['theta'][idx].item()
                
                r_after = np.exp(np.clip(ell_after, -20, 20))
                x_after = r_after * np.cos(theta_after)
                y_after = r_after * np.sin(theta_after)
                
                before_x.append(x_before)
                before_y.append(y_before)
                after_x.append(x_after)
                after_y.append(y_after)
        
        # Plot before-after connections
        for i in range(len(before_x)):
            ax1.plot([before_x[i], after_x[i]], [before_y[i], after_y[i]], 
                    'r-', alpha=0.7, linewidth=1)
        
        # Plot before points
        ax1.scatter(before_x, before_y, color='blue', s=50, alpha=0.8, 
                   label='Before tunneling')
        
        # Plot after points
        ax1.scatter(after_x, after_y, color='red', s=50, alpha=0.8,
                   label='After tunneling')
        
        ax1.set_title(f'Tachyonic Tunneling Events (n={len(self.tachyonic_events)})')
        ax1.set_xlabel('X = r·cos(θ)')
        ax1.set_ylabel('Y = r·sin(θ)')
        ax1.set_aspect('equal')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300)
            print(f"Tachyonic events visualization saved to {save_path}")
            plt.close()
        else:
            plt.show()
        
        return fig

    def stable_levy(self, size: int, alpha: float = ALPHA_LEVY, scale: float = 1.0) -> torch.Tensor:
        """
        Generate stable Lévy random variables using the Chambers-Mallows-Stuck method.
        Implemented directly on GPU for maximum parallelism.
        
        Args:
            size: Number of samples to generate
            alpha: Stability parameter (default: φ)
            scale: Scale parameter
            
        Returns:
            Tensor of Lévy-distributed random values
        """
        # Generate uniform and exponential random variables on GPU
        u = torch.rand(size, device=self.device) * torch.tensor(np.pi, device=self.device)
        w = -torch.log(torch.rand(size, device=self.device))
        
        # Alpha as tensor
        alpha_tensor = torch.tensor(alpha, device=self.device)
        
        # Apply CMS formula
        levy = (
            torch.sin(alpha_tensor * u) / torch.pow(torch.sin(u), 1/alpha_tensor) * 
            torch.pow(torch.sin((1-alpha_tensor) * u) / w, (1-alpha_tensor)/alpha_tensor)
        )
        
        # Scale and clamp for stability
        return scale * levy.clamp(-10, 10)

def run_tachyonic_gpu_demo():
    """Run a demonstration of the GPU-accelerated tachyonic field with tunneling."""
    print("\n===== TACHYONIC FIELD THEORY GPU DEMO =====")
    print(f"Golden ratio φ = {PHI}")
    print(f"Using device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # Create output directory
    os.makedirs("output", exist_ok=True)
    
    # Create model
    model = TachyonicGPU(n_tokens=256)
    
    # Run evolution
    print("\nEvolving tachyonic field...")
    model.evolve(steps=200, record_interval=2)
    
    # Visualize results
    print("\nCreating visualizations...")
    model.visualize_field(save_path="output/tachyonic_gpu_field.png")
    model.visualize_tachyonic_events(save_path="output/tachyonic_gpu_tunneling.png")
    
    # Report statistics
    print(f"\nRun statistics:")
    print(f"- {model.n_tokens} tokens")
    print(f"- {len(model.tachyonic_events)} tachyonic tunneling events")
    print(f"- {model.tokens['frozen'].sum().item()} crystallized tokens ({100*model.tokens['frozen'].float().mean().item():.1f}%)")
    print(f"- Final energy: {model.energy_history[-1]:.4f}")
    
    print("\nDemo completed successfully!")
    
if __name__ == "__main__":
    run_tachyonic_gpu_demo()