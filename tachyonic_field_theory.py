import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math
from typing import Tuple, List, Dict, Optional

class TachyonicFieldTheory:
    """
    PyTorch implementation of the Tachyonic Field Theory based on the mathematical framework
    connecting Gaussian MSE, Lévy flights, and z-rotational dynamics.
    
    Uses log-cylindrical coordinates (ln_r, θ, z) for token representation.
    """
    
    def __init__(
        self, 
        n_tokens: int = 128, 
        field_dim: int = 64, 
        device: str = "cpu",
        seed: int = 42
    ):
        """
        Initialize the Tachyonic Field.
        
        Args:
            n_tokens: Number of tokens/particles in the field
            field_dim: Embedding dimension for the field (not used directly in field dynamics)
            device: Computation device ('cpu' or 'cuda')
            seed: Random seed for reproducibility
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        self.n_tokens = n_tokens
        self.field_dim = field_dim
        self.device = device
        
        # Constants (all derived from golden ratio φ)
        self.phi = (1 + math.sqrt(5)) / 2  # ≈ 1.618
        self.DT = self.phi**(-2)           # Default timestep (≈ 0.382)
        self.sigma_gate = math.pi / self.phi  # Rotor half-width (≈ 1.944)
        self.eps_freeze = self.phi**(-3)   # Force tolerance (≈ 0.236)
        self.Z_step = 2*math.pi / (self.phi**3)  # Rotor increment (≈ 1.49)
        self.alpha_levy = self.phi         # Lévy index (= 1.618)
        
        # Initialize token state in log-cylindrical coordinates
        self.tokens = {
            'ell': torch.zeros(n_tokens, device=device),    # ln(r)
            'theta': torch.zeros(n_tokens, device=device),  # θ
            'z': torch.zeros(n_tokens, device=device),      # z coordinate
            'mass': torch.ones(n_tokens, device=device),    # mass (proportional to ell)
            's': torch.ones(n_tokens, device=device),       # charge
            'frozen': torch.zeros(n_tokens, dtype=torch.bool, device=device)  # crystallization state
        }
        
        # Initialize with a logarithmic spiral pattern
        t = torch.linspace(0, 4*math.pi, n_tokens, device=device)
        self.tokens['ell'] = 0.1 * t          # logarithmic growth
        self.tokens['theta'] = t               # spiral angle
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)  # mass proportional to radius
        
        # Random signs for charge
        self.tokens['s'] = torch.where(
            torch.rand(n_tokens, device=device) > 0.5,
            torch.ones(n_tokens, device=device),
            -torch.ones(n_tokens, device=device)
        )
        
        # Hebbian log-coupling matrix (sparse in principle, but dense for simplicity)
        self.Hlog = -10.0 * torch.ones((n_tokens, n_tokens), device=device)  # initialize with weak couplings
        
        # Set up trackers for visualization and convergence
        self.Z_rotor = 0.0
        self.position_history = []
        self.energy_history = []
        self.tachyonic_events = []
        
        # Save initial state
        self._record_state(0)
    
    def _to_cartesian(self, ell: torch.Tensor, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert log-cylindrical to Cartesian coordinates."""
        r = torch.exp(ell)
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        return x, y
    
    def _compute_log_distances(self) -> torch.Tensor:
        """
        Compute pairwise distances in a numerically stable way using log-sum-exp.
        
        Returns:
            Log of the distance matrix (n_tokens × n_tokens)
        """
        x, y = self._to_cartesian(self.tokens['ell'], self.tokens['theta'])
        
        # Compute pairwise differences in log space
        x_diff = x.unsqueeze(0) - x.unsqueeze(1)  # shape: [n_tokens, n_tokens]
        y_diff = y.unsqueeze(0) - y.unsqueeze(1)  # shape: [n_tokens, n_tokens]
        
        # Compute log distances using log-sum-exp trick for numerical stability
        log_x_diff_sq = 2 * torch.log(torch.abs(x_diff) + 1e-8)
        log_y_diff_sq = 2 * torch.log(torch.abs(y_diff) + 1e-8)
        
        # log(sqrt(exp(log_x_diff_sq) + exp(log_y_diff_sq)))
        max_log = torch.maximum(log_x_diff_sq, log_y_diff_sq)
        log_dist = 0.5 * (max_log + torch.log(
            torch.exp(log_x_diff_sq - max_log) + 
            torch.exp(log_y_diff_sq - max_log) + 1e-10
        ))
        
        # Set diagonal to large negative value
        log_dist.fill_diagonal_(-float('inf'))
        
        return log_dist
    
    def _compute_repulsion(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute repulsive forces between tokens based on inverse-distance law.
        Uses einsum for vectorized parallel computation.
        
        Returns:
            Tuple of (F_ell, F_theta) - radial and angular force components
        """
        # Get positions and charges
        ell = self.tokens['ell']
        theta = self.tokens['theta']
        s = self.tokens['s']
        
        # Convert to Cartesian for force calculations
        x, y = self._to_cartesian(ell, theta)
        
        # Reshape for broadcasting in einsum
        x_i = x.unsqueeze(-1)  # [n_tokens, 1]
        y_i = y.unsqueeze(-1)  # [n_tokens, 1]
        x_j = x.unsqueeze(0)   # [1, n_tokens]
        y_j = y.unsqueeze(0)   # [1, n_tokens]
        
        # Einsum implementation for pairwise differences
        # x_diff[i,j] = x[i] - x[j]
        x_diff = torch.einsum('i,j->ij', x, torch.ones_like(x)) - torch.einsum('i,j->ji', x, torch.ones_like(x))
        y_diff = torch.einsum('i,j->ij', y, torch.ones_like(y)) - torch.einsum('i,j->ji', y, torch.ones_like(y))
        
        # Alternative direct implementation
        # x_diff = x_i - x_j  # [n_tokens, n_tokens]
        # y_diff = y_i - y_j  # [n_tokens, n_tokens]
        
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
        # fx[i,j] = force_magnitude[i,j] * x_diff[i,j] / dist[i,j]
        fx = torch.einsum('ij,ij->ij', force_magnitude, x_diff / dist.clamp(min=1e-10))
        fy = torch.einsum('ij,ij->ij', force_magnitude, y_diff / dist.clamp(min=1e-10))
        
        # Sum forces from all other tokens - reduction along columns
        fx_total = torch.einsum('ij->i', fx)  # [n_tokens]
        fy_total = torch.einsum('ij->i', fy)  # [n_tokens]
        
        # Convert Cartesian forces to log-cylindrical using einsum
        r = torch.exp(ell)
        
        # F_r = fx * cos(theta) + fy * sin(theta)
        F_r = torch.einsum('i,i->i', fx_total, torch.cos(theta)) + torch.einsum('i,i->i', fy_total, torch.sin(theta))
        
        # F_theta = r * (fy * cos(theta) - fx * sin(theta))
        F_theta = torch.einsum('i,i->i', r, 
                               torch.einsum('i,i->i', fy_total, torch.cos(theta)) - 
                               torch.einsum('i,i->i', fx_total, torch.sin(theta)))
        
        # F_ell = F_r * r
        F_ell = torch.einsum('i,i->i', F_r, r)
        
        return F_ell, F_theta
        
    def _compute_repulsion_log_domain(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute repulsive forces entirely in log domain for numerical stability.
        Particularly useful for long sequences with wide dynamic range.
        
        Returns:
            Tuple of (F_ell, F_theta) - radial and angular force components
        """
        # Get positions and charges
        ell = self.tokens['ell']
        theta = self.tokens['theta']
        s = self.tokens['s']
        
        # Working in log-space allows us to handle very large dynamic ranges
        # Instead of computing r = exp(ell) which could overflow,
        # we keep everything in log form as long as possible
        
        # Compute log of pairwise differences in a numerically stable way
        # We'll work with pairs of (log|value|, sign)
        
        # First create the mesh of all ell pairs
        ell_i = ell.unsqueeze(1)  # [n, 1]
        ell_j = ell.unsqueeze(0)  # [1, n]
        
        # Compute log of radial difference terms
        # For terms like log|exp(ell_i)*cos(theta_i) - exp(ell_j)*cos(theta_j)|
        # Use log-sum-exp trick for numerical stability
        
        # Compute intermediate terms: log|exp(ell_i)*cos(theta_i)| and log|exp(ell_j)*cos(theta_j)|
        # which simplify to ell_i + log|cos(theta_i)| etc.
        log_x_i = ell + torch.log(torch.abs(torch.cos(theta)) + 1e-10)
        log_y_i = ell + torch.log(torch.abs(torch.sin(theta)) + 1e-10)
        
        sign_x_i = torch.sign(torch.cos(theta))
        sign_y_i = torch.sign(torch.sin(theta))
        
        # Create matrices for pairwise operations
        log_x_i_mat = log_x_i.unsqueeze(1)  # [n, 1]
        log_x_j_mat = log_x_i.unsqueeze(0)  # [1, n]
        sign_x_i_mat = sign_x_i.unsqueeze(1)  # [n, 1]
        sign_x_j_mat = sign_x_i.unsqueeze(0)  # [1, n]
        
        log_y_i_mat = log_y_i.unsqueeze(1)  # [n, 1]
        log_y_j_mat = log_y_i.unsqueeze(0)  # [1, n]
        sign_y_i_mat = sign_y_i.unsqueeze(1)  # [n, 1]
        sign_y_j_mat = sign_y_i.unsqueeze(0)  # [1, n]
        
        # Compute pairwise distances in log space
        # This is complex because we need to handle the case where x_i and x_j have different signs
        
        # Case 1: same sign - use log subtraction formula: log|a-b| = log(max(a,b)) + log(1 - min(a,b)/max(a,b))
        same_sign_x = (sign_x_i_mat * sign_x_j_mat) > 0
        same_sign_y = (sign_y_i_mat * sign_y_j_mat) > 0
        
        # For x components
        max_log_x = torch.maximum(log_x_i_mat, log_x_j_mat)
        min_log_x = torch.minimum(log_x_i_mat, log_x_j_mat)
        log_ratio_x = min_log_x - max_log_x  # log(min/max)
        
        # Handle same sign case: log|a-b| = log(max(a,b)) + log(1 - min(a,b)/max(a,b))
        log_diff_x = torch.where(
            same_sign_x,
            max_log_x + torch.log(torch.abs(1 - torch.exp(log_ratio_x)) + 1e-10),
            # Different sign case: log|a+b| = log(max(|a|,|b|)) + log(1 + min(|a|,|b|)/max(|a|,|b|))
            max_log_x + torch.log(1 + torch.exp(log_ratio_x))
        )
        
        # For y components (same logic)
        max_log_y = torch.maximum(log_y_i_mat, log_y_j_mat)
        min_log_y = torch.minimum(log_y_i_mat, log_y_j_mat)
        log_ratio_y = min_log_y - max_log_y  # log(min/max)
        
        log_diff_y = torch.where(
            same_sign_y,
            max_log_y + torch.log(torch.abs(1 - torch.exp(log_ratio_y)) + 1e-10),
            max_log_y + torch.log(1 + torch.exp(log_ratio_y))
        )
        
        # Compute log of squared distance: log(dx^2 + dy^2)
        # Using log-sum-exp: log(a+b) = log(a) + log(1 + exp(log(b) - log(a))) if a > b
        log_dx_sq = 2 * log_diff_x
        log_dy_sq = 2 * log_diff_y
        
        max_log_sq = torch.maximum(log_dx_sq, log_dy_sq)
        min_log_sq = torch.minimum(log_dx_sq, log_dy_sq)
        
        log_dist_sq = max_log_sq + torch.log(1 + torch.exp(min_log_sq - max_log_sq))
        log_dist = 0.5 * log_dist_sq  # log of distance
        
        # Set diagonal to very negative value (equivalent to 0 in normal space)
        log_dist.fill_diagonal_(-float('inf'))
        
        # Compute force in log space: log(force) = log(s_i*s_j) - 2*log(dist)
        s_matrix = s.unsqueeze(0) * s.unsqueeze(1)  # [n_tokens, n_tokens]
        log_force = torch.log(torch.abs(s_matrix) + 1e-10) - 2 * log_dist
        force_sign = torch.sign(s_matrix)
        
        # Now we need to compute the force components and convert back from log space
        # We'll use the fact that F_r = Σ_j F_ij * (r_i - r_j)/r_ij
        
        # This part is challenging to do entirely in log space, so we'll convert
        # back to linear space for the final force calculation while trying to
        # maintain numerical stability
        
        # Compute force magnitude and normalize by distance
        force_magnitude = torch.exp(log_force.clamp(max=30)) * force_sign  # Clamp to prevent overflow
        force_magnitude.fill_diagonal_(0.0)  # No self-force
        
        # We need to reconstruct x_diff and y_diff from our log-space calculations
        # We'll go back to Cartesian coordinates for simplicity
        
        # Convert to Cartesian (limiting the range to avoid numerical issues)
        x = torch.exp(ell.clamp(max=20)) * torch.cos(theta)
        y = torch.exp(ell.clamp(max=20)) * torch.sin(theta)
        
        # Compute pairwise differences
        x_i = x.unsqueeze(1)
        x_j = x.unsqueeze(0)
        y_i = y.unsqueeze(1)
        y_j = y.unsqueeze(0)
        
        x_diff = x_i - x_j
        y_diff = y_i - y_j
        
        # Compute distance directly for direction vectors
        dist_sq = x_diff**2 + y_diff**2
        dist = torch.sqrt(dist_sq.clamp(min=1e-10))
        
        # Compute normalized direction vectors
        dir_x = x_diff / dist.clamp(min=1e-10)
        dir_y = y_diff / dist.clamp(min=1e-10)
        
        # Apply force along each direction
        fx = force_magnitude * dir_x
        fy = force_magnitude * dir_y
        
        # Sum forces from all other tokens
        fx_total = torch.sum(fx, dim=1)  # [n_tokens]
        fy_total = torch.sum(fy, dim=1)  # [n_tokens]
        
        # Convert to log-cylindrical coordinates
        r = torch.exp(ell)
        F_r = (fx_total * torch.cos(theta) + fy_total * torch.sin(theta))
        F_theta = r * (fy_total * torch.cos(theta) - fx_total * torch.sin(theta))
        
        # F_ell = F_r * dr/dell = F_r * r
        F_ell = F_r * r
        
        return F_ell, F_theta
    
    def _compute_hebbian_pitch(self) -> torch.Tensor:
        """
        Compute the Hebbian pitch (angular preference) for each token.
        
        Returns:
            Angular pitch for each token
        """
        # Vectorized matrix-vector multiplication using the Hebbian coupling
        H_exp = torch.exp(self.Hlog.clamp(max=10))  # Prevent overflow
        
        # Compute pitch components
        theta = self.tokens['theta']
        p_x = H_exp @ torch.cos(theta)
        p_y = H_exp @ torch.sin(theta)
        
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
        
        # Compute angular difference (handling circular wrap-around)
        dtheta_pitch = torch.remainder(pitch - theta + math.pi, 2*math.pi) - math.pi
        
        # Strength of pitch alignment (proportional to φ)
        kappa = self.phi
        
        # Force is proportional to angle difference
        F_theta_pitch = -kappa * dtheta_pitch
        
        return F_theta_pitch
    
    def _apply_boundary_force(self, F_ell: torch.Tensor) -> torch.Tensor:
        """
        Apply boundary force to prevent tokens from moving too far from origin.
        
        Args:
            F_ell: Current radial force
            
        Returns:
            Updated radial force
        """
        ell = self.tokens['ell']
        
        # Identify tokens beyond boundary (φ^5 in log space)
        boundary = math.log(self.phi**5)
        too_far = ell > boundary
        
        # Apply inward force proportional to distance beyond boundary
        k_bound = self.phi
        F_ell = F_ell.clone()  # Avoid in-place modification
        F_ell[too_far] -= k_bound * (ell[too_far] - boundary)
        
        return F_ell
    
    def _update_hebbian_matrix(self) -> None:
        """
        Update the Hebbian log-coupling matrix based on token positions.
        Uses einsum for vectorized operations.
        """
        # Current positions
        ell = self.tokens['ell']
        theta = self.tokens['theta']
        
        # Pairwise angular alignment (cosine similarity) using einsum
        # cos_dtheta[i,j] = cos(theta[i] - theta[j])
        theta_i = theta.unsqueeze(1)  # [n, 1]
        theta_j = theta.unsqueeze(0)  # [1, n]
        dtheta = theta_i - theta_j
        
        cos_dtheta = torch.einsum('ij->ij', torch.cos(dtheta))
        
        # Update strength based on radial position using einsum
        # ell_factor[i,j] = exp(-|ell[i] - ell[j]|/phi)
        ell_i = ell.unsqueeze(1)  # [n, 1]
        ell_j = ell.unsqueeze(0)  # [1, n]
        ell_diff = torch.abs(ell_i - ell_j)
        
        ell_factor = torch.einsum('ij->ij', torch.exp(-ell_diff / self.phi))
        
        # Decay existing couplings (sparse update in principle)
        decay_rate = self.DT * 0.1
        self.Hlog = self.Hlog * (1 - decay_rate)
        
        # Strengthen connections for aligned tokens
        # Only for active tokens (could be optimized with sparse updates)
        active = ~self.tokens['frozen']
        active_i = active.unsqueeze(1)  # [n, 1]
        active_j = active.unsqueeze(0)  # [1, n]
        active_matrix = active_i & active_j
        
        # Update rule: stronger coupling when phases align
        update = torch.einsum('ij,ij->ij', 
                              decay_rate * self.phi * cos_dtheta,
                              ell_factor)
        
        # Apply active mask
        update = torch.where(active_matrix, update, torch.zeros_like(update))
        
        # No self-coupling
        update.fill_diagonal_(0)
        
        # Apply update
        self.Hlog = self.Hlog + update
    
    def _update_hebbian_matrix_sequence(self) -> None:
        """
        Update the Hebbian log-coupling matrix optimized for long sequences.
        Uses chunked processing and sequential patterns.
        """
        # Current positions
        ell = self.tokens['ell']
        theta = self.tokens['theta']
        active = ~self.tokens['frozen']
        
        # For long sequences, we focus more on local connections
        # and apply log-domain bias toward sequential structure
        
        # Decay existing couplings
        decay_rate = self.DT * 0.1
        self.Hlog = self.Hlog * (1 - decay_rate)
        
        # Process in chunks for better memory efficiency with long sequences
        chunk_size = min(128, self.n_tokens)
        n_chunks = (self.n_tokens + chunk_size - 1) // chunk_size
        
        for i in range(n_chunks):
            start_i = i * chunk_size
            end_i = min((i+1) * chunk_size, self.n_tokens)
            
            # Extract current chunk
            ell_i = ell[start_i:end_i]
            theta_i = theta[start_i:end_i]
            active_i = active[start_i:end_i]
            
            # Process connections to all other tokens
            for j in range(n_chunks):
                start_j = j * chunk_size
                end_j = min((j+1) * chunk_size, self.n_tokens)
                
                # Extract target chunk
                ell_j = ell[start_j:end_j]
                theta_j = theta[start_j:end_j]
                active_j = active[start_j:end_j]
                
                # Compute pairwise differences for this chunk pair
                dtheta_ij = theta_i.unsqueeze(1) - theta_j.unsqueeze(0)
                cos_dtheta_ij = torch.cos(dtheta_ij)
                
                # Compute radial factor
                ell_diff_ij = torch.abs(ell_i.unsqueeze(1) - ell_j.unsqueeze(0))
                ell_factor_ij = torch.exp(-ell_diff_ij / self.phi)
                
                # Sequential structure bias - favor connections between nearby tokens in sequence
                # This creates a log-cylindrical sequence structure
                seq_dist = torch.abs(
                    torch.arange(start_i, end_i, device=self.device).unsqueeze(1) - 
                    torch.arange(start_j, end_j, device=self.device).unsqueeze(0)
                )
                
                # Stronger coupling for sequential neighbors with golden ratio decay
                seq_factor = torch.exp(-seq_dist / (self.phi * 3))
                
                # Only apply sequential bias for tokens that are active
                active_ij = active_i.unsqueeze(1) & active_j.unsqueeze(0)
                
                # Combined update factors
                update_ij = decay_rate * self.phi * cos_dtheta_ij * ell_factor_ij * seq_factor
                
                # Apply active mask
                update_ij = torch.where(active_ij, update_ij, torch.zeros_like(update_ij))
                
                # Don't update self-connections if this is a diagonal chunk
                if i == j:
                    # Create mask for diagonal elements
                    self_mask = torch.eye(end_i - start_i, device=self.device, dtype=torch.bool)
                    update_ij.masked_fill_(self_mask, 0.0)
                
                # Update the corresponding block in the Hebbian matrix
                self.Hlog[start_i:end_i, start_j:end_j] += update_ij
    
    def _stable_levy(self, size: int, alpha: float = None, scale: float = 1.0) -> torch.Tensor:
        """
        Generate stable Lévy random variables using the Chambers-Mallows-Stuck method.
        
        Args:
            size: Number of samples to generate
            alpha: Stability parameter (default: φ)
            scale: Scale parameter
            
        Returns:
            Tensor of Lévy-distributed random values
        """
        if alpha is None:
            alpha = self.alpha_levy
            
        # Ensure alpha is in valid range
        alpha = max(min(alpha, 1.999), 1.001)  # Keep slightly away from boundaries for numerical stability
        
        # Generate uniform and exponential random variables
        u = torch.rand(size, device=self.device) * math.pi
        w = -torch.log(torch.rand(size, device=self.device))
        
        # Apply CMS formula
        levy = (torch.sin(alpha * u) / torch.pow(torch.sin(u), 1/alpha) * 
                torch.pow(torch.sin((1-alpha) * u) / w, (1-alpha)/alpha))
        
        # Scale and ensure stability
        return scale * levy.clamp(-10, 10)  # Prevent extreme jumps
    
    def _step_heun_euler(self):
        """
        Perform a single time-step of the field evolution using Heun-Euler integration.
        This is the original method providing good energy conservation and stability.
        
        Returns:
            Tuple of (F_ell, F_theta, active, v_ell, v_theta)
        """
        # 1. Update rotor position (z-rotational dynamics)
        self.Z_rotor = (self.Z_rotor + self.Z_step) % (2*math.pi)
        
        # 2. Determine active tokens (within gate width of rotor)
        dtheta_rotor = torch.remainder(self.tokens['theta'] - self.Z_rotor + math.pi, 2*math.pi) - math.pi
        active = (~self.tokens['frozen']) & (torch.abs(dtheta_rotor) < self.sigma_gate)
        
        # 3. Compute forces
        # 3.1 Repulsive forces
        F_ell, F_theta = self._compute_repulsion()
        
        # 3.2 Hebbian pitch force
        pitch = self._compute_hebbian_pitch()
        F_theta_pitch = self._compute_pitch_force(pitch)
        F_theta = F_theta + F_theta_pitch
        
        # 3.3 Boundary force
        F_ell = self._apply_boundary_force(F_ell)
        
        # 4. Compute velocities
        mass = self.tokens['mass'].clamp(min=1e-5)
        v_ell = F_ell / mass
        v_theta = F_theta / mass
        
        # 5. Heun-Euler integration step
        # 5.1 Predictor step (simple Euler)
        ell_pred = self.tokens['ell'] + v_ell * self.DT
        theta_pred = torch.remainder(self.tokens['theta'] + v_theta * self.DT, 2*math.pi)
        mass_pred = torch.ones_like(ell_pred) * ell_pred.clamp(min=1e-5)  # mass ~ ell
        
        # 5.2 Save current tokens
        tokens_current = {k: v.clone() for k, v in self.tokens.items()}
        
        # 5.3 Temporarily update tokens to predicted state
        self.tokens['ell'] = ell_pred
        self.tokens['theta'] = theta_pred
        self.tokens['mass'] = mass_pred
        
        # 5.4 Compute forces at predicted state
        F_ell_pred, F_theta_pred = self._compute_repulsion()
        pitch_pred = self._compute_hebbian_pitch()
        F_theta_pred = F_theta_pred + self._compute_pitch_force(pitch_pred)
        F_ell_pred = self._apply_boundary_force(F_ell_pred)
        
        # 5.5 Restore current tokens
        self.tokens = tokens_current
        
        # 5.6 Compute average slopes for corrector
        v_ell_pred = F_ell_pred / mass_pred
        v_theta_pred = F_theta_pred / mass_pred
        
        v_ell_avg = 0.5 * (v_ell + v_ell_pred)
        v_theta_avg = 0.5 * (v_theta + v_theta_pred)
        
        # 5.7 Final update with corrector
        self.tokens['ell'] = (self.tokens['ell'] + v_ell_avg * self.DT).clamp(min=0)
        self.tokens['theta'] = torch.remainder(self.tokens['theta'] + v_theta_avg * self.DT, 2*math.pi)
        self.tokens['z'] = torch.full_like(self.tokens['z'], self.Z_rotor)
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        return F_ell, F_theta, active, v_ell, v_theta
    
    def _step_verlet(self):
        """
        Perform a single time-step using velocity Verlet integration.
        This method has better energy conservation properties for Hamiltonian systems.
        
        Returns:
            Tuple of (F_ell, F_theta, active, v_ell, v_theta)
        """
        # Store old velocities and positions
        if not hasattr(self, 'v_ell') or not hasattr(self, 'v_theta'):
            # Initialize velocities on first call
            self.v_ell = torch.zeros_like(self.tokens['ell'])
            self.v_theta = torch.zeros_like(self.tokens['theta'])
        
        # 1. Update rotor position (z-rotational dynamics)
        self.Z_rotor = (self.Z_rotor + self.Z_step) % (2*math.pi)
        
        # 2. Determine active tokens (within gate width of rotor)
        dtheta_rotor = torch.remainder(self.tokens['theta'] - self.Z_rotor + math.pi, 2*math.pi) - math.pi
        active = (~self.tokens['frozen']) & (torch.abs(dtheta_rotor) < self.sigma_gate)
        
        # 3. Compute forces at current position
        F_ell, F_theta = self._compute_repulsion()
        pitch = self._compute_hebbian_pitch()
        F_theta_pitch = self._compute_pitch_force(pitch)
        F_theta = F_theta + F_theta_pitch
        F_ell = self._apply_boundary_force(F_ell)
        
        # 4. First half of velocity update (v(t+dt/2))
        mass = self.tokens['mass'].clamp(min=1e-5)
        a_ell = F_ell / mass
        a_theta = F_theta / mass
        
        v_ell_half = self.v_ell + 0.5 * a_ell * self.DT
        v_theta_half = self.v_theta + 0.5 * a_theta * self.DT
        
        # 5. Position update with half-step velocity
        self.tokens['ell'] = (self.tokens['ell'] + v_ell_half * self.DT).clamp(min=0)
        self.tokens['theta'] = torch.remainder(self.tokens['theta'] + v_theta_half * self.DT, 2*math.pi)
        self.tokens['z'] = torch.full_like(self.tokens['z'], self.Z_rotor)
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        # 6. Recompute forces at new position
        F_ell_new, F_theta_new = self._compute_repulsion()
        pitch_new = self._compute_hebbian_pitch()
        F_theta_new = F_theta_new + self._compute_pitch_force(pitch_new)
        F_ell_new = self._apply_boundary_force(F_ell_new)
        
        # 7. Second half of velocity update
        mass_new = self.tokens['mass'].clamp(min=1e-5)
        a_ell_new = F_ell_new / mass_new
        a_theta_new = F_theta_new / mass_new
        
        self.v_ell = v_ell_half + 0.5 * a_ell_new * self.DT
        self.v_theta = v_theta_half + 0.5 * a_theta_new * self.DT
        
        return F_ell_new, F_theta_new, active, self.v_ell, self.v_theta
    
    def _step_symplectic_euler(self):
        """
        Perform a single time-step using symplectic Euler integration.
        This method preserves the symplectic structure of Hamiltonian systems.
        
        Returns:
            Tuple of (F_ell, F_theta, active, v_ell, v_theta)
        """
        # Initialize velocities if not existing
        if not hasattr(self, 'v_ell') or not hasattr(self, 'v_theta'):
            self.v_ell = torch.zeros_like(self.tokens['ell'])
            self.v_theta = torch.zeros_like(self.tokens['theta'])
            
        # 1. Update rotor position (z-rotational dynamics)
        self.Z_rotor = (self.Z_rotor + self.Z_step) % (2*math.pi)
        
        # 2. Determine active tokens (within gate width of rotor)
        dtheta_rotor = torch.remainder(self.tokens['theta'] - self.Z_rotor + math.pi, 2*math.pi) - math.pi
        active = (~self.tokens['frozen']) & (torch.abs(dtheta_rotor) < self.sigma_gate)
        
        # 3. Compute forces at current position
        F_ell, F_theta = self._compute_repulsion()
        pitch = self._compute_hebbian_pitch()
        F_theta_pitch = self._compute_pitch_force(pitch)
        F_theta = F_theta + F_theta_pitch
        F_ell = self._apply_boundary_force(F_ell)
        
        # 4. Update velocities first (v(t+dt))
        mass = self.tokens['mass'].clamp(min=1e-5)
        self.v_ell = self.v_ell + (F_ell / mass) * self.DT
        self.v_theta = self.v_theta + (F_theta / mass) * self.DT
        
        # 5. Then update positions using updated velocities
        self.tokens['ell'] = (self.tokens['ell'] + self.v_ell * self.DT).clamp(min=0)
        self.tokens['theta'] = torch.remainder(self.tokens['theta'] + self.v_theta * self.DT, 2*math.pi)
        self.tokens['z'] = torch.full_like(self.tokens['z'], self.Z_rotor)
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        return F_ell, F_theta, active, self.v_ell, self.v_theta
    
    def _identify_tokens_by_pitch(self):
        """
        Identify and categorize tokens based on their pitch and position in phase space.
        This helps track token behavior and clustering during evolution.
        """
        if not hasattr(self, 'token_categories'):
            # Initialize token categories on first call
            self.token_categories = torch.zeros(self.n_tokens, dtype=torch.long, device=self.device)
            self.category_history = []
        
        # Get current pitch for all tokens
        pitch = self._compute_hebbian_pitch()
        
        # Calculate pitch alignment (how well tokens align with their target pitch)
        theta = self.tokens['theta']
        pitch_alignment = torch.abs(torch.remainder(pitch - theta + math.pi, 2*math.pi) - math.pi)
        
        # Categorize tokens based on position and pitch alignment
        # Category 1: Well-aligned tokens (pitch alignment < π/4)
        # Category 2: Moderately aligned tokens (π/4 <= pitch alignment < π/2)
        # Category 3: Misaligned tokens (pitch alignment >= π/2)
        # Category 4: Frozen tokens
        
        aligned = pitch_alignment < (math.pi / 4)
        moderate = (pitch_alignment >= (math.pi / 4)) & (pitch_alignment < (math.pi / 2))
        misaligned = pitch_alignment >= (math.pi / 2)
        
        # Update categories
        self.token_categories = torch.zeros(self.n_tokens, dtype=torch.long, device=self.device)
        self.token_categories[aligned & ~self.tokens['frozen']] = 1
        self.token_categories[moderate & ~self.tokens['frozen']] = 2
        self.token_categories[misaligned & ~self.tokens['frozen']] = 3
        self.token_categories[self.tokens['frozen']] = 4
        
        # Store history
        if len(self.position_history) % 5 == 0:  # Only store every 5 steps to save memory
            self.category_history.append(self.token_categories.clone().cpu().numpy())
    
    def step(self, integrator="heun-euler", use_log_domain=False, sequence_mode=False) -> Dict[str, torch.Tensor]:
        """
        Perform a single time-step of the tachyonic field evolution.
        
        Args:
            integrator: Integration method to use ("heun-euler", "verlet", or "symplectic")
            use_log_domain: Whether to use log-domain calculations for numerical stability
            sequence_mode: Whether to apply sequence-specific optimizations for long sequences
            
        Returns:
            Updated token state
        """
        # Choose integration method
        if integrator == "verlet":
            F_ell, F_theta, active, v_ell, v_theta = self._step_verlet(use_log_domain)
        elif integrator == "symplectic":
            F_ell, F_theta, active, v_ell, v_theta = self._step_symplectic_euler(use_log_domain)
        else:  # Default to Heun-Euler
            F_ell, F_theta, active, v_ell, v_theta = self._step_heun_euler(use_log_domain)
        
        # 6. Check for crystallization (freezing tokens when forces are small)
        small_force = (torch.abs(F_ell) < self.eps_freeze) & (torch.abs(F_theta) < self.eps_freeze) & active
        self.tokens['frozen'][small_force] = True
        
        # 7. Tachyonic transitions - using einsum for vectorized operations
        # Compute velocity ratio: |v_theta|/|v_ell| using einsum for better parallelism
        v_ell_abs = torch.abs(v_ell)
        v_theta_abs = torch.abs(v_theta)
        
        # Avoid division by zero
        v_ell_safe = torch.maximum(v_ell_abs, torch.tensor(1e-5, device=self.device))
        
        # Compute ratio using einsum for potential optimizations
        if sequence_mode and self.n_tokens > 256:
            # For very long sequences, use chunked processing
            chunk_size = 256
            n_chunks = (self.n_tokens + chunk_size - 1) // chunk_size
            
            v_ratio_chunks = []
            for i in range(n_chunks):
                start_idx = i * chunk_size
                end_idx = min((i+1) * chunk_size, self.n_tokens)
                
                # Process chunk
                v_ratio_chunk = torch.einsum('i,i->i', 
                                            v_theta_abs[start_idx:end_idx],
                                            1.0 / v_ell_safe[start_idx:end_idx])
                v_ratio_chunks.append(v_ratio_chunk)
                
            # Combine chunks
            v_ratio = torch.cat(v_ratio_chunks)
        else:
            # Direct computation for smaller sequences
            v_ratio = torch.einsum('i,i->i', v_theta_abs, 1.0 / v_ell_safe)
        
        tachyonic_mask = (v_ratio > self.phi) & active & (~self.tokens['frozen'])
        
        if tachyonic_mask.any():
            # Count tachyonic tokens for efficiency
            tachyonic_count = tachyonic_mask.sum().item()
            
            # Phase flip - using einsum for better parallelism
            phase_flip = torch.ones(tachyonic_count, device=self.device) * math.pi
            self.tokens['theta'][tachyonic_mask] = torch.remainder(
                torch.einsum('i,i->i', 
                            self.tokens['theta'][tachyonic_mask],
                            torch.ones_like(phase_flip)) + phase_flip, 
                2*math.pi)
            
            # Lévy jump in log-radius
            levy_jumps = self._stable_levy(tachyonic_count, alpha=self.phi)
            
            # Apply jumps with einsum for vectorized operation
            self.tokens['ell'][tachyonic_mask] = torch.einsum('i,i->i',
                                                            self.tokens['ell'][tachyonic_mask],
                                                            torch.ones_like(levy_jumps)) + levy_jumps
            
            # Update mass after jump - using vectorized operations
            self.tokens['mass'] = torch.clamp(self.tokens['ell'], min=1e-5)
            
            # Also update velocities for verlet and symplectic integrators
            if hasattr(self, 'v_ell') and hasattr(self, 'v_theta'):
                # Reset velocities after jump to avoid numerical instabilities
                damping = torch.tensor(0.1, device=self.device)
                self.v_ell[tachyonic_mask] = torch.einsum('i,i->i', 
                                                         self.v_ell[tachyonic_mask], 
                                                         torch.ones_like(levy_jumps) * damping)
                self.v_theta[tachyonic_mask] = torch.einsum('i,i->i', 
                                                           self.v_theta[tachyonic_mask], 
                                                           torch.ones_like(levy_jumps) * damping)
            
            # Record tachyonic events for visualization
            self.tachyonic_events.append({
                'step': len(self.position_history),
                'indices': tachyonic_mask.nonzero().flatten().tolist(),
                'positions': {
                    'ell': self.tokens['ell'][tachyonic_mask].clone().cpu().numpy(),
                    'theta': self.tokens['theta'][tachyonic_mask].clone().cpu().numpy()
                }
            })
        
        # 8. Update Hebbian log-coupling matrix with sequence-aware optimizations
        if sequence_mode:
            self._update_hebbian_matrix_sequence()
        else:
            self._update_hebbian_matrix()
        
        # Identify tokens based on pitch and position in phase space
        self._identify_tokens_by_pitch()
        
        # Return updated tokens
        return self.tokens
        
    def _step_heun_euler(self, use_log_domain=False):
        """
        Perform a single time-step of the field evolution using Heun-Euler integration.
        
        Args:
            use_log_domain: Whether to use log-domain calculations for numerical stability
            
        Returns:
            Tuple of (F_ell, F_theta, active, v_ell, v_theta)
        """
        # 1. Update rotor position (z-rotational dynamics)
        self.Z_rotor = (self.Z_rotor + self.Z_step) % (2*math.pi)
        
        # 2. Determine active tokens (within gate width of rotor)
        dtheta_rotor = torch.remainder(self.tokens['theta'] - self.Z_rotor + math.pi, 2*math.pi) - math.pi
        active = (~self.tokens['frozen']) & (torch.abs(dtheta_rotor) < self.sigma_gate)
        
        # 3. Compute forces - choose method based on numerical stability needs
        if use_log_domain:
            F_ell, F_theta = self._compute_repulsion_log_domain()
        else:
            F_ell, F_theta = self._compute_repulsion()
        
        # 3.2 Hebbian pitch force
        pitch = self._compute_hebbian_pitch()
        F_theta_pitch = self._compute_pitch_force(pitch)
        F_theta = F_theta + F_theta_pitch
        
        # 3.3 Boundary force
        F_ell = self._apply_boundary_force(F_ell)
        
        # 4. Compute velocities
        mass = self.tokens['mass'].clamp(min=1e-5)
        v_ell = F_ell / mass
        v_theta = F_theta / mass
        
        # 5. Heun-Euler integration step
        # 5.1 Predictor step (simple Euler)
        ell_pred = self.tokens['ell'] + v_ell * self.DT
        theta_pred = torch.remainder(self.tokens['theta'] + v_theta * self.DT, 2*math.pi)
        mass_pred = torch.ones_like(ell_pred) * ell_pred.clamp(min=1e-5)  # mass ~ ell
        
        # 5.2 Save current tokens
        tokens_current = {k: v.clone() for k, v in self.tokens.items()}
        
        # 5.3 Temporarily update tokens to predicted state
        self.tokens['ell'] = ell_pred
        self.tokens['theta'] = theta_pred
        self.tokens['mass'] = mass_pred
        
        # 5.4 Compute forces at predicted state
        if use_log_domain:
            F_ell_pred, F_theta_pred = self._compute_repulsion_log_domain()
        else:
            F_ell_pred, F_theta_pred = self._compute_repulsion()
            
        pitch_pred = self._compute_hebbian_pitch()
        F_theta_pred = F_theta_pred + self._compute_pitch_force(pitch_pred)
        F_ell_pred = self._apply_boundary_force(F_ell_pred)
        
        # 5.5 Restore current tokens
        self.tokens = tokens_current
        
        # 5.6 Compute average slopes for corrector
        v_ell_pred = F_ell_pred / mass_pred
        v_theta_pred = F_theta_pred / mass_pred
        
        v_ell_avg = 0.5 * (v_ell + v_ell_pred)
        v_theta_avg = 0.5 * (v_theta + v_theta_pred)
        
        # 5.7 Final update with corrector
        self.tokens['ell'] = (self.tokens['ell'] + v_ell_avg * self.DT).clamp(min=0)
        self.tokens['theta'] = torch.remainder(self.tokens['theta'] + v_theta_avg * self.DT, 2*math.pi)
        self.tokens['z'] = torch.full_like(self.tokens['z'], self.Z_rotor)
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        return F_ell, F_theta, active, v_ell, v_theta
    
    def _step_verlet(self, use_log_domain=False):
        """
        Perform a single time-step using velocity Verlet integration.
        
        Args:
            use_log_domain: Whether to use log-domain calculations for numerical stability
            
        Returns:
            Tuple of (F_ell, F_theta, active, v_ell, v_theta)
        """
        # Store old velocities and positions
        if not hasattr(self, 'v_ell') or not hasattr(self, 'v_theta'):
            # Initialize velocities on first call
            self.v_ell = torch.zeros_like(self.tokens['ell'])
            self.v_theta = torch.zeros_like(self.tokens['theta'])
        
        # 1. Update rotor position (z-rotational dynamics)
        self.Z_rotor = (self.Z_rotor + self.Z_step) % (2*math.pi)
        
        # 2. Determine active tokens (within gate width of rotor)
        dtheta_rotor = torch.remainder(self.tokens['theta'] - self.Z_rotor + math.pi, 2*math.pi) - math.pi
        active = (~self.tokens['frozen']) & (torch.abs(dtheta_rotor) < self.sigma_gate)
        
        # 3. Compute forces at current position
        if use_log_domain:
            F_ell, F_theta = self._compute_repulsion_log_domain()
        else:
            F_ell, F_theta = self._compute_repulsion()
            
        pitch = self._compute_hebbian_pitch()
        F_theta_pitch = self._compute_pitch_force(pitch)
        F_theta = F_theta + F_theta_pitch
        F_ell = self._apply_boundary_force(F_ell)
        
        # 4. First half of velocity update (v(t+dt/2))
        mass = self.tokens['mass'].clamp(min=1e-5)
        a_ell = F_ell / mass
        a_theta = F_theta / mass
        
        v_ell_half = self.v_ell + 0.5 * a_ell * self.DT
        v_theta_half = self.v_theta + 0.5 * a_theta * self.DT
        
        # 5. Position update with half-step velocity
        self.tokens['ell'] = (self.tokens['ell'] + v_ell_half * self.DT).clamp(min=0)
        self.tokens['theta'] = torch.remainder(self.tokens['theta'] + v_theta_half * self.DT, 2*math.pi)
        self.tokens['z'] = torch.full_like(self.tokens['z'], self.Z_rotor)
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        # 6. Recompute forces at new position
        if use_log_domain:
            F_ell_new, F_theta_new = self._compute_repulsion_log_domain()
        else:
            F_ell_new, F_theta_new = self._compute_repulsion()
            
        pitch_new = self._compute_hebbian_pitch()
        F_theta_new = F_theta_new + self._compute_pitch_force(pitch_new)
        F_ell_new = self._apply_boundary_force(F_ell_new)
        
        # 7. Second half of velocity update
        mass_new = self.tokens['mass'].clamp(min=1e-5)
        a_ell_new = F_ell_new / mass_new
        a_theta_new = F_theta_new / mass_new
        
        self.v_ell = v_ell_half + 0.5 * a_ell_new * self.DT
        self.v_theta = v_theta_half + 0.5 * a_theta_new * self.DT
        
        return F_ell_new, F_theta_new, active, self.v_ell, self.v_theta
    
    def _step_symplectic_euler(self, use_log_domain=False):
        """
        Perform a single time-step using symplectic Euler integration.
        
        Args:
            use_log_domain: Whether to use log-domain calculations for numerical stability
            
        Returns:
            Tuple of (F_ell, F_theta, active, v_ell, v_theta)
        """
        # Initialize velocities if not existing
        if not hasattr(self, 'v_ell') or not hasattr(self, 'v_theta'):
            self.v_ell = torch.zeros_like(self.tokens['ell'])
            self.v_theta = torch.zeros_like(self.tokens['theta'])
            
        # 1. Update rotor position (z-rotational dynamics)
        self.Z_rotor = (self.Z_rotor + self.Z_step) % (2*math.pi)
        
        # 2. Determine active tokens (within gate width of rotor)
        dtheta_rotor = torch.remainder(self.tokens['theta'] - self.Z_rotor + math.pi, 2*math.pi) - math.pi
        active = (~self.tokens['frozen']) & (torch.abs(dtheta_rotor) < self.sigma_gate)
        
        # 3. Compute forces at current position
        if use_log_domain:
            F_ell, F_theta = self._compute_repulsion_log_domain()
        else:
            F_ell, F_theta = self._compute_repulsion()
            
        pitch = self._compute_hebbian_pitch()
        F_theta_pitch = self._compute_pitch_force(pitch)
        F_theta = F_theta + F_theta_pitch
        F_ell = self._apply_boundary_force(F_ell)
        
        # 4. Update velocities first (v(t+dt))
        mass = self.tokens['mass'].clamp(min=1e-5)
        self.v_ell = self.v_ell + (F_ell / mass) * self.DT
        self.v_theta = self.v_theta + (F_theta / mass) * self.DT
        
        # 5. Then update positions using updated velocities
        self.tokens['ell'] = (self.tokens['ell'] + self.v_ell * self.DT).clamp(min=0)
        self.tokens['theta'] = torch.remainder(self.tokens['theta'] + self.v_theta * self.DT, 2*math.pi)
        self.tokens['z'] = torch.full_like(self.tokens['z'], self.Z_rotor)
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        return F_ell, F_theta, active, self.v_ell, self.v_theta
    
    def _compute_total_energy(self) -> torch.Tensor:
        """
        Compute the total energy of the system (repulsive + Hebbian).
        
        Returns:
            Scalar energy value
        """
        # Repulsive energy (inverse distance)
        x, y = self._to_cartesian(self.tokens['ell'], self.tokens['theta'])
        x_diff = x.unsqueeze(0) - x.unsqueeze(1)  # [n_tokens, n_tokens]
        y_diff = y.unsqueeze(0) - y.unsqueeze(1)  # [n_tokens, n_tokens]
        dist = torch.sqrt(x_diff**2 + y_diff**2 + 1e-10)
        
        s_matrix = self.tokens['s'].unsqueeze(0) * self.tokens['s'].unsqueeze(1)
        repulsive_energy = torch.sum(s_matrix / dist.clamp(min=1e-10)) / 2  # Divide by 2 to avoid double counting
        
        # Hebbian energy (phase alignment)
        pitch = self._compute_hebbian_pitch()
        theta = self.tokens['theta']
        dtheta_pitch = torch.remainder(pitch - theta + math.pi, 2*math.pi) - math.pi
        hebbian_energy = torch.sum(dtheta_pitch**2) * self.phi / 2
        
        # Total energy
        total_energy = repulsive_energy + hebbian_energy
        
        return total_energy
    
    def _record_state(self, step: int) -> None:
        """
        Record current state for visualization and analysis.
        
        Args:
            step: Current step number
        """
        # Save token positions
        position_snapshot = {
            'ell': self.tokens['ell'].clone().cpu().numpy(),
            'theta': self.tokens['theta'].clone().cpu().numpy(),
            'z': self.tokens['z'].clone().cpu().numpy(),
            'frozen': self.tokens['frozen'].clone().cpu().numpy()
        }
        self.position_history.append(position_snapshot)
        
        # Compute and save energy
        energy = self._compute_total_energy().item()
        self.energy_history.append(energy)
    
    def evolve(self, steps: int = 100, record_interval: int = 1, integrator: str = "heun-euler", 
              use_log_domain: bool = False, sequence_mode: bool = False, long_sequence: bool = False) -> Dict:
        """
        Evolve the tachyonic field for the specified number of steps.
        
        Args:
            steps: Number of evolution steps
            record_interval: Interval at which to record state
            integrator: Integration method ("heun-euler", "verlet", or "symplectic")
            use_log_domain: Whether to use log-domain calculations for numerical stability
            sequence_mode: Whether to use sequence-specific optimizations
            long_sequence: Whether to optimize for very long sequences (>1000 tokens)
            
        Returns:
            Dictionary containing evolution history
        """
        print(f"Evolving with {integrator} integrator" + 
              (", log domain" if use_log_domain else "") +
              (", sequence mode" if sequence_mode else "") +
              (", long sequence optimizations" if long_sequence else "") +
              "...")
        
        # Different integrators show different physical properties:
        # - heun-euler: Good all-around stability and accuracy (2nd order)
        # - verlet: Better energy conservation for oscillatory systems (2nd order)
        # - symplectic: Preserves phase space volume, good for long-term stability
        
        # For long sequences, use adaptive record interval
        actual_record_interval = record_interval
        if long_sequence and self.n_tokens > 1000:
            actual_record_interval = max(record_interval, steps // 50)  # No more than 50 snapshots
            print(f"Long sequence detected. Using record interval {actual_record_interval}")
        
        # For long sequences, set up progress tracking
        progress_interval = max(1, steps // 20)  # Show progress at most 20 times
        
        for t in range(steps):
            # Show progress for long evolutions
            if t % progress_interval == 0 and t > 0:
                frozen_ratio = self.tokens['frozen'].float().mean().item()
                print(f"Step {t}/{steps} - {100*frozen_ratio:.1f}% tokens crystallized")
            
            # Perform single evolution step with specified parameters
            self.step(integrator=integrator, use_log_domain=use_log_domain, sequence_mode=sequence_mode)
            
            # Record state at specified intervals
            if t % actual_record_interval == 0:
                self._record_state(t)
                
            # Early stopping if all or most tokens are frozen (for efficiency)
            frozen_ratio = self.tokens['frozen'].float().mean().item()
            if frozen_ratio > 0.98:  # 98% frozen is close enough for practical purposes
                print(f"Over 98% tokens crystallized at step {t}. Stopping early.")
                # Record final state if we're stopping early and haven't just recorded
                if t % actual_record_interval != 0:
                    self._record_state(t)
                break
        
        # Return evolution history
        result = {
            'position_history': self.position_history,
            'energy_history': self.energy_history,
            'tachyonic_events': self.tachyonic_events
        }
        
        # Include token categories if available
        if hasattr(self, 'category_history') and self.category_history:
            result['category_history'] = self.category_history
            
        return result
        
    def initialize_long_sequence(self, seq_length: int, pattern: str = "linear"):
        """
        Initialize tokens in a sequence-specific pattern optimized for NLP-like sequences.
        
        Args:
            seq_length: Length of the sequence to initialize
            pattern: Sequence pattern type ("linear", "attention", "hierarchical")
        """
        self.n_tokens = seq_length
        
        # Recreate token arrays with new size
        self.tokens = {
            'ell': torch.zeros(seq_length, device=self.device),
            'theta': torch.zeros(seq_length, device=self.device),
            'z': torch.zeros(seq_length, device=self.device),
            'mass': torch.ones(seq_length, device=self.device),
            's': torch.ones(seq_length, device=self.device),
            'frozen': torch.zeros(seq_length, dtype=torch.bool, device=self.device)
        }
        
        # Reset Hebbian matrix for new size
        self.Hlog = -10.0 * torch.ones((seq_length, seq_length), device=self.device)
        
        # Apply different initialization patterns
        if pattern == "linear":
            # Linear sequence pattern - tokens arranged in a spiral with position encoding
            # This creates a natural positional embedding in the log-cylindrical space
            t = torch.linspace(0, 4*math.pi, seq_length, device=self.device)
            self.tokens['ell'] = 0.2 + 0.02 * t  # Slow logarithmic growth
            self.tokens['theta'] = self.phi * t   # Golden angle spacing for optimal packing
            
            # Alternate charges to create rhythm pattern
            self.tokens['s'] = torch.where(
                torch.arange(seq_length, device=self.device) % 3 == 0,
                torch.ones(seq_length, device=self.device),
                -torch.ones(seq_length, device=self.device)
            )
            
        elif pattern == "attention":
            # Attention-like pattern - clusters of tokens with strong relationships
            # First distribute tokens in clusters
            n_clusters = min(int(seq_length / 10), 20)  # About 10 tokens per cluster, max 20 clusters
            
            cluster_sizes = [seq_length // n_clusters] * n_clusters
            # Distribute remainder
            remainder = seq_length - sum(cluster_sizes)
            for i in range(remainder):
                cluster_sizes[i % n_clusters] += 1
            
            # Initialize parameters
            ell_values = []
            theta_values = []
            s_values = []
            
            # Create clusters
            cursor = 0
            for i, cluster_size in enumerate(cluster_sizes):
                # Base angle and radius for this cluster
                base_theta = (2*math.pi / n_clusters) * i
                base_ell = 1.0 + 0.5 * (i % 3)  # Vary cluster distance
                
                # Create tokens in this cluster
                for j in range(cluster_size):
                    # Arrange in small spiral within cluster
                    theta = base_theta + 0.2 * j / cluster_size
                    ell = base_ell + 0.05 * (j / cluster_size)
                    
                    ell_values.append(ell)
                    theta_values.append(theta)
                    s_values.append(1 if j % 2 == 0 else -1)  # Alternate charges
                    
                    cursor += 1
            
            # Convert to tensors
            self.tokens['ell'] = torch.tensor(ell_values, device=self.device)
            self.tokens['theta'] = torch.tensor(theta_values, device=self.device)
            self.tokens['s'] = torch.tensor(s_values, device=self.device)
            
        elif pattern == "hierarchical":
            # Hierarchical pattern - tokens arranged in Fibonacci spiral 
            # with distance reflecting hierarchical relationships
            levels = min(int(math.log(seq_length, 2)), 10)  # Number of hierarchical levels
            
            # Initialize parameters
            ell_values = []
            theta_values = []
            s_values = []
            
            # Create hierarchical structure
            remaining = seq_length
            tokens_at_level = [0] * levels
            
            # Distribute tokens across levels (more tokens at deeper levels)
            for i in range(levels):
                if i == levels - 1:
                    # Last level gets all remaining tokens
                    tokens_at_level[i] = remaining
                else:
                    # Higher levels get fewer tokens
                    tokens_at_level[i] = max(1, int(seq_length * (1/self.phi)**(i+1)))
                    remaining -= tokens_at_level[i]
            
            # Ensure we don't exceed sequence length
            if remaining < 0:
                # Adjust the deepest level
                tokens_at_level[-1] += remaining
            
            # Create tokens level by level
            for level, n_tokens_level in enumerate(tokens_at_level):
                if n_tokens_level <= 0:
                    continue
                
                # Base radius for this level
                base_ell = 0.5 + level * 0.5
                
                # Distribute tokens around circle at this level
                for i in range(n_tokens_level):
                    theta = (2*math.pi / n_tokens_level) * i + (level * math.pi / levels)
                    ell = base_ell + (0.1 * i / max(1, n_tokens_level))
                    
                    ell_values.append(ell)
                    theta_values.append(theta)
                    s_values.append(1 if level % 2 == 0 else -1)  # Alternate charges by level
            
            # Convert to tensors and ensure we have exactly seq_length tokens
            ell_values = ell_values[:seq_length]
            theta_values = theta_values[:seq_length]
            s_values = s_values[:seq_length]
            
            # Pad if needed (shouldn't happen with proper distribution)
            while len(ell_values) < seq_length:
                ell_values.append(1.0)
                theta_values.append(0.0)
                s_values.append(1.0)
            
            self.tokens['ell'] = torch.tensor(ell_values, device=self.device)
            self.tokens['theta'] = torch.tensor(theta_values, device=self.device)
            self.tokens['s'] = torch.tensor(s_values, device=self.device)
        
        else:
            # Default to simple linear initialization
            t = torch.linspace(0, 4*math.pi, seq_length, device=self.device)
            self.tokens['ell'] = 0.2 + 0.01 * t
            self.tokens['theta'] = t
        
        # Initialize mass
        self.tokens['mass'] = self.tokens['ell'].clamp(min=1e-5)
        
        # Reset history
        self.position_history = []
        self.energy_history = []
        self.tachyonic_events = []
        if hasattr(self, 'category_history'):
            self.category_history = []
        
        # Record initial state
        self._record_state(0)
        
        return self.tokens
    
    def visualize_field(self, step: int = -1, save_path: Optional[str] = None, show_categories: bool = True):
        """
        Visualize the current state of the tachyonic field.
        
        Args:
            step: Which step to visualize (-1 for most recent)
            save_path: Path to save the visualization (None for display only)
            show_categories: Whether to color tokens by category instead of frozen state
        """
        if not self.position_history:
            print("No history recorded yet. Run evolve() first.")
            return
            
        if step == -1:
            step = len(self.position_history) - 1
            
        # Get the state at the specified step
        state = self.position_history[step]
        
        # Determine coloring scheme
        if show_categories and hasattr(self, 'category_history') and len(self.category_history) > 0:
            # Find the closest category history step
            category_steps = np.arange(0, len(self.position_history), 5)  # We record every 5 steps
            closest_idx = np.argmin(np.abs(category_steps - step))
            closest_step = min(closest_idx, len(self.category_history) - 1)
            
            # Use categories for coloring
            colors = self.category_history[closest_step]
            cmap = 'viridis'
            color_label = 'Token Category'
        else:
            # Use frozen state for coloring
            colors = state['frozen']
            cmap = 'coolwarm'
            color_label = 'Frozen State'
        
        # Create figure with 2 subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Log-polar view (ell, theta)
        scatter1 = ax1.scatter(state['theta'], state['ell'], 
                   c=colors, cmap=cmap, 
                   s=50, alpha=0.7)
        ax1.set_title(f'Log-Polar Space (Step {step})')
        ax1.set_xlabel('θ (angle)')
        ax1.set_ylabel('ln(r) (log-radius)')
        ax1.set_xlim(0, 2*math.pi)
        ax1.grid(True)
        
        # Add colorbar for categories
        if show_categories and hasattr(self, 'category_history'):
            cbar1 = plt.colorbar(scatter1, ax=ax1)
            cbar1.set_label(color_label)
            if cmap == 'viridis':
                # Add category labels
                cbar1.set_ticks([0.5, 1.5, 2.5, 3.5, 4.5])
                cbar1.set_ticklabels(['None', 'Well-aligned', 'Moderate', 'Misaligned', 'Frozen'])
        
        # Plot 2: Cartesian view
        r = np.exp(state['ell'])
        x = r * np.cos(state['theta'])
        y = r * np.sin(state['theta'])
        
        scatter2 = ax2.scatter(x, y, 
                   c=colors, cmap=cmap, 
                   s=50, alpha=0.7)
        ax2.set_title(f'Cartesian Space (Step {step})')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_aspect('equal')
        ax2.grid(True)
        
        # Add colorbar for categories
        if show_categories and hasattr(self, 'category_history'):
            cbar2 = plt.colorbar(scatter2, ax=ax2)
            cbar2.set_label(color_label)
            if cmap == 'viridis':
                # Add category labels
                cbar2.set_ticks([0.5, 1.5, 2.5, 3.5, 4.5])
                cbar2.set_ticklabels(['None', 'Well-aligned', 'Moderate', 'Misaligned', 'Frozen'])
        
        # Highlight tachyonic events that occurred before this step
        tachyonic_before_step = [event for event in self.tachyonic_events 
                                if event['step'] <= step]
        
        if tachyonic_before_step:
            for event in tachyonic_before_step[-5:]:  # Show last 5 events only to avoid clutter
                event_r = np.exp(event['positions']['ell'])
                event_x = event_r * np.cos(event['positions']['theta'])
                event_y = event_r * np.sin(event['positions']['theta'])
                
                ax2.scatter(event_x, event_y, marker='*', s=200, 
                           facecolors='none', edgecolors='red', linewidth=2)
        
        # Add pitch vectors for each token if we have pitch data
        if hasattr(self, '_compute_hebbian_pitch'):
            # Save current tokens to restore later
            tokens_current = {k: v.clone() for k, v in self.tokens.items()}
            
            # Temporarily set tokens to the state at the specified step
            for key in ['ell', 'theta', 'z', 'frozen']:
                if key in self.tokens and key in state:
                    self.tokens[key] = torch.tensor(state[key], device=self.device)
            
            # Compute pitch for all tokens at this state
            pitch = self._compute_hebbian_pitch().cpu().numpy()
            
            # Draw pitch direction for every 5th token (to avoid clutter)
            indices = np.arange(0, len(pitch), 5)
            for i in indices:
                # Draw arrow from token position toward pitch direction
                dx = 0.2 * np.cos(pitch[i])
                dy = 0.2 * np.sin(pitch[i])
                ax2.arrow(x[i], y[i], dx, dy, 
                        head_width=0.05, head_length=0.1, 
                        fc='g', ec='g', alpha=0.6)
            
            # Restore tokens
            self.tokens = tokens_current
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_energy_history(self, save_path: Optional[str] = None):
        """
        Plot the energy history over the evolution.
        
        Args:
            save_path: Path to save the plot (None for display only)
        """
        if not self.energy_history:
            print("No energy history recorded yet. Run evolve() first.")
            return
            
        plt.figure(figsize=(10, 6))
        plt.plot(self.energy_history, 'b-', linewidth=2)
        
        # Mark tachyonic events
        for event in self.tachyonic_events:
            plt.axvline(x=event['step'], color='r', linestyle='--', alpha=0.5)
            
        plt.title('Tachyonic Field Energy History')
        plt.xlabel('Evolution Step')
        plt.ylabel('Total Energy')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def create_animation(self, save_path: str = None, interval: int = 100):
        """
        Create an animation of the field evolution.
        
        Args:
            save_path: Path to save the animation (None for display only)
            interval: Time between frames in milliseconds
        """
        if not self.position_history:
            print("No history recorded yet. Run evolve() first.")
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Prepare data for animation
        n_frames = len(self.position_history)
        
        # Initialize scatter plots
        scatter1 = ax1.scatter([], [], c=[], cmap='coolwarm', s=50, alpha=0.7)
        scatter2 = ax2.scatter([], [], c=[], cmap='coolwarm', s=50, alpha=0.7)
        title1 = ax1.set_title('Log-Polar Space (Step 0)')
        title2 = ax2.set_title('Cartesian Space (Step 0)')
        
        # Safely calculate axis limits
        max_ell = 0
        for state in self.position_history:
            max_ell = max(max_ell, float(np.nanmax(state['ell']) or 0))
        
        ax1.set_xlim(0, 2*math.pi)
        ax1.set_ylim(0, max(max_ell * 1.1, 1.0))
        ax1.set_xlabel('θ (angle)')
        ax1.set_ylabel('ln(r) (log-radius)')
        ax1.grid(True)
        
        # Determine Cartesian limits safely
        all_x = []
        all_y = []
        for state in self.position_history:
            r = np.exp(state['ell'].clip(-20, 20))  # Prevent overflow
            x = r * np.cos(state['theta'])
            y = r * np.sin(state['theta'])
            # Filter out any NaN or infinite values
            x_filtered = x[np.isfinite(x)]
            y_filtered = y[np.isfinite(y)]
            if len(x_filtered) > 0:
                all_x.extend(x_filtered)
            if len(y_filtered) > 0:
                all_y.extend(y_filtered)
            
        if all_x and all_y:
            max_extent = max(max(abs(np.min(all_x)), abs(np.max(all_x))),
                            max(abs(np.min(all_y)), abs(np.max(all_y)))) * 1.1
            max_extent = min(max_extent, 100)  # Limit to reasonable values
        else:
            max_extent = 10.0  # Default if no valid points
        
        ax2.set_xlim(-max_extent, max_extent)
        ax2.set_ylim(-max_extent, max_extent)
        ax2.set_aspect('equal')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.grid(True)
        
        # Plot for tachyonic events
        tachyonic_scatter = ax2.scatter([], [], marker='*', s=200, 
                                       facecolors='none', edgecolors='red', linewidth=2)
        
        # Animation update function
        def update(frame):
            state = self.position_history[frame]
            
            # Update log-polar plot
            scatter1.set_offsets(np.column_stack((state['theta'], state['ell'])))
            scatter1.set_array(state['frozen'])
            title1.set_text(f'Log-Polar Space (Step {frame})')
            
            # Update Cartesian plot with safe conversion
            r = np.exp(state['ell'].clip(-20, 20))  # Prevent overflow
            x = r * np.cos(state['theta'])
            y = r * np.sin(state['theta'])
            
            # Replace any NaN or inf values
            mask = np.isfinite(x) & np.isfinite(y)
            valid_x = x[mask]
            valid_y = y[mask]
            valid_frozen = state['frozen'][mask]
            
            if len(valid_x) > 0:
                scatter2.set_offsets(np.column_stack((valid_x, valid_y)))
                scatter2.set_array(valid_frozen)
            else:
                scatter2.set_offsets(np.empty((0, 2)))
                scatter2.set_array(np.array([]))
                
            title2.set_text(f'Cartesian Space (Step {frame})')
            
            # Show tachyonic events up to this frame
            tachyonic_before_frame = [event for event in self.tachyonic_events 
                                     if event['step'] <= frame]
            
            if tachyonic_before_frame:
                event_x = []
                event_y = []
                for event in tachyonic_before_frame[-5:]:  # Show last 5 events only
                    try:
                        event_r = np.exp(np.clip(event['positions']['ell'], -20, 20))
                        x = event_r * np.cos(event['positions']['theta'])
                        y = event_r * np.sin(event['positions']['theta'])
                        
                        # Filter out NaN or inf
                        mask = np.isfinite(x) & np.isfinite(y)
                        event_x.extend(x[mask])
                        event_y.extend(y[mask])
                    except Exception:
                        pass
                
                if event_x and event_y:
                    tachyonic_scatter.set_offsets(np.column_stack((event_x, event_y)))
                else:
                    tachyonic_scatter.set_offsets(np.empty((0, 2)))
            else:
                tachyonic_scatter.set_offsets(np.empty((0, 2)))
                
            return scatter1, scatter2, title1, title2, tachyonic_scatter
        
        ani = FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=True)
        
        plt.tight_layout()
        
        if save_path:
            ani.save(save_path, writer='pillow', fps=10)
            plt.close()
        else:
            plt.show()
            
        return ani

def run_tachyonic_demo():
    """Run a demonstration of the tachyonic field evolution."""
    print("Initializing Tachyonic Field Theory model...")
    
    # Create model
    tft = TachyonicFieldTheory(n_tokens=64, field_dim=32)
    
    # Run evolution
    print("Evolving field for 200 steps...")
    tft.evolve(steps=200, record_interval=2)
    
    # Visualize results
    print("Creating visualizations...")
    
    try:
        # Final state visualization
        tft.visualize_field(step=-1, save_path='/mnt/c/Users/casma/OneDrive/Desktop/physicsFirst/g-qfnn/output/tachyonic_field_phase_space.png')
        
        # Energy history
        tft.plot_energy_history(save_path='/mnt/c/Users/casma/OneDrive/Desktop/physicsFirst/g-qfnn/output/tachyonic_field_energy.png')
        
        # Display Hebbian matrix
        H_exp = torch.exp(tft.Hlog.clamp(max=10)).cpu().numpy()
        plt.figure(figsize=(8, 8))
        plt.imshow(H_exp, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='Coupling Strength')
        plt.title('Hebbian Coupling Matrix')
        plt.savefig('/mnt/c/Users/casma/OneDrive/Desktop/physicsFirst/g-qfnn/output/tachyonic_field_hebbian.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Visualize token distribution
        final_state = tft.position_history[-1]
        
        # Create color array based on freezing status
        colors = np.where(final_state['frozen'], 'blue', 'red')
        
        # Plot tokens in 3D space
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        r = np.exp(final_state['ell'])
        x = r * np.cos(final_state['theta'])
        y = r * np.sin(final_state['theta'])
        z = final_state['z']
        
        ax.scatter(x, y, z, c=colors, s=50, alpha=0.7)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z (Rotor)')
        ax.set_title('Final Token Distribution')
        plt.savefig('/mnt/c/Users/casma/OneDrive/Desktop/physicsFirst/g-qfnn/output/tachyonic_field_tokens.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Skipping animation creation due to potential rendering issues...")
        # Uncomment below to create animation if your environment supports it
        # tft.create_animation(save_path='/mnt/c/Users/casma/OneDrive/Desktop/physicsFirst/g-qfnn/output/tachyonic_field_animation.gif', interval=100)
        
    except Exception as e:
        print(f"Error during visualization: {e}")
    
    print("Demo completed. Visualizations saved to output directory.")
    return tft

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run the demo
    tft = run_tachyonic_demo()