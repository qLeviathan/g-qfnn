import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import copy

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2
DT = PHI ** (-2)
LAMBDA_CUTOFF = PHI ** 2
SIGMA_GATE = np.pi / PHI
EPS_FREEZE = PHI ** (-3)
Z_STEP = 2 * np.pi / (PHI ** 3)

# Import the base model
from ttest import PhysicsInformedNN

@dataclass
class AblationConfig:
    """Configuration for ablation studies on the tachyonic PINN model"""
    # Base parameters
    output_dir: str = "ablation_results"
    seq_len: int = 200
    evolution_steps: int = 100
    
    # Coordinate system variants
    coordinate_systems: List[str] = None
    
    # Lévy flight parameters (α values)
    levy_alphas: List[float] = None
    
    # Force formulations
    force_types: List[str] = None
    
    # Crystallization thresholds
    eps_freeze_factors: List[float] = None
    
    # Tachyonic threshold variations
    tachyonic_thresholds: List[float] = None
    
    # Integration schemes
    integration_schemes: List[str] = None
    
    # Rotor rates
    z_step_factors: List[float] = None
    
    # Network architectures
    network_configs: List[Dict] = None
    
    # Mass scaling factors
    mass_scales: List[float] = None
    
    def __post_init__(self):
        """Initialize default values if not provided"""
        if self.coordinate_systems is None:
            self.coordinate_systems = ["cylindrical", "log_cartesian", "polar"]
            
        if self.levy_alphas is None:
            self.levy_alphas = [1.0, PHI, 2.0]
            
        if self.force_types is None:
            self.force_types = ["repulsive", "attractive", "mixed"]
            
        if self.eps_freeze_factors is None:
            self.eps_freeze_factors = [0.1, 1.0, 10.0]
            
        if self.tachyonic_thresholds is None:
            self.tachyonic_thresholds = [1.0, PHI, PHI**2]
            
        if self.integration_schemes is None:
            self.integration_schemes = ["euler", "rk4", "heun"]
            
        if self.z_step_factors is None:
            self.z_step_factors = [0.5, 1.0, 2.0]
            
        if self.network_configs is None:
            self.network_configs = [
                {"hidden_dim": 32, "layers": 2, "activation": "tanh"},
                {"hidden_dim": 64, "layers": 3, "activation": "tanh"},
                {"hidden_dim": 128, "layers": 2, "activation": "relu"}
            ]
            
        if self.mass_scales is None:
            self.mass_scales = [0.5, 1.0, 2.0]


class TachyonicVariant(PhysicsInformedNN):
    """
    Variant of the PhysicsInformedNN that allows specific component modifications
    for ablation studies
    """
    def __init__(self, 
                 hidden_dim=64,
                 coordinate_system="cylindrical",
                 levy_alpha=PHI,
                 force_type="repulsive",
                 eps_freeze_factor=1.0,
                 tachyonic_threshold=PHI,
                 integration_scheme="euler",
                 z_step_factor=1.0,
                 network_config=None,
                 mass_scale=1.0):
        """
        Initialize with specific component variants
        
        Args:
            hidden_dim: Size of hidden layers
            coordinate_system: 'cylindrical', 'log_cartesian', or 'polar'
            levy_alpha: Lévy flight distribution parameter
            force_type: 'repulsive', 'attractive', or 'mixed'
            eps_freeze_factor: Multiplier for EPS_FREEZE
            tachyonic_threshold: Velocity threshold for superluminal jumps
            integration_scheme: 'euler', 'rk4', or 'heun'
            z_step_factor: Multiplier for Z_STEP
            network_config: Dict with network architecture parameters
            mass_scale: Base mass scale factor
        """
        super().__init__(hidden_dim=hidden_dim)
        
        # Store variant parameters
        self.coordinate_system = coordinate_system
        self.levy_alpha = levy_alpha
        self.force_type = force_type
        self.eps_freeze_factor = eps_freeze_factor
        self.tachyonic_threshold = tachyonic_threshold
        self.integration_scheme = integration_scheme
        self.z_step_factor = z_step_factor
        
        # Apply mass scale
        self.mass_scale = nn.Parameter(torch.tensor(mass_scale))
        
        # Apply network config if provided
        if network_config:
            self._apply_network_config(network_config)
            
        # Set to CPU
        self.to('cpu')
    
    def _apply_network_config(self, config):
        """Apply custom network architecture"""
        hidden_dim = config.get("hidden_dim", 64)
        layers = config.get("layers", 3)
        activation = config.get("activation", "tanh")
        
        # Select activation function
        act_fn = nn.Tanh() if activation == "tanh" else nn.ReLU()
        
        # Rebuild encoder
        encoder_layers = []
        encoder_layers.append(nn.Linear(3, hidden_dim))
        encoder_layers.append(act_fn)
        
        for _ in range(layers - 1):
            encoder_layers.append(nn.Linear(hidden_dim, hidden_dim))
            encoder_layers.append(act_fn)
            
        self.encoder = nn.Sequential(*encoder_layers)
        self.field_dynamics = nn.Linear(hidden_dim, 3)
        self.prediction_head = nn.Linear(hidden_dim, 1)
    
    def cylindrical_coordinates(self, batch_size, seq_len, device='cpu'):
        """Initialize positions in different coordinate systems"""
        indices = torch.arange(seq_len, device=device).float()
        
        if self.coordinate_system == "cylindrical":
            # Golden spiral for theta
            theta = indices * 2 * math.pi / self.phi
            theta = theta % (2 * math.pi)
            
            # Radial positions (log-spaced)
            ln_r = torch.log(1 + 0.1 * indices)
            
            # Z starts at 0
            z = torch.zeros_like(theta)
            
            # Stack into tensor [batch, seq, 3]
            coords = torch.stack([ln_r, theta, z], dim=-1)
            
        elif self.coordinate_system == "log_cartesian":
            # Log-Cartesian coordinates
            t = indices * 2 * math.pi / self.phi  # Parameter along golden spiral
            x_log = torch.log(1 + 0.1 * torch.cos(t) * indices)
            y_log = torch.log(1 + 0.1 * torch.sin(t) * indices)
            z = torch.zeros_like(t)
            
            coords = torch.stack([x_log, y_log, z], dim=-1)
            
        elif self.coordinate_system == "polar":
            # Regular polar (not log-radius)
            theta = indices * 2 * math.pi / self.phi
            theta = theta % (2 * math.pi)
            
            # Linear radial positions
            r = 0.1 * indices
            z = torch.zeros_like(theta)
            
            coords = torch.stack([r, theta, z], dim=-1)
            
        else:
            raise ValueError(f"Unknown coordinate system: {self.coordinate_system}")
            
        # Expand for batch dimension
        coords = coords.unsqueeze(0).expand(batch_size, -1, -1)
        return coords
        
    def compute_forces(self, coords):
        """Compute physical forces with different formulations"""
        batch_size, seq_len, _ = coords.shape
        
        # Extract components based on coordinate system
        if self.coordinate_system == "cylindrical":
            ln_r = coords[..., 0]
            theta = coords[..., 1]
            z = coords[..., 2]
            
            # Convert to Cartesian for distance calculation
            x = torch.exp(ln_r) * torch.cos(theta)
            y = torch.exp(ln_r) * torch.sin(theta)
            
        elif self.coordinate_system == "log_cartesian":
            x_log = coords[..., 0]
            y_log = coords[..., 1]
            z = coords[..., 2]
            
            # Convert to Cartesian
            x = torch.exp(x_log)
            y = torch.exp(y_log)
            
        elif self.coordinate_system == "polar":
            r = coords[..., 0]
            theta = coords[..., 1]
            z = coords[..., 2]
            
            # Convert to Cartesian
            x = r * torch.cos(theta)
            y = r * torch.sin(theta)
            
        # Compute pairwise forces based on force type
        forces = torch.zeros_like(coords)
        
        for i in range(batch_size):
            # Pairwise distances
            x_i = x[i].unsqueeze(1)  # [seq, 1]
            y_i = y[i].unsqueeze(1)  # [seq, 1]
            x_j = x[i].unsqueeze(0)  # [1, seq]
            y_j = y[i].unsqueeze(0)  # [1, seq]
            
            dx = x_i - x_j  # [seq, seq]
            dy = y_i - y_j  # [seq, seq]
            
            # Squared distance
            d_sq = dx**2 + dy**2 + 1e-8  # Avoid division by zero
            
            # Force magnitude based on force type
            if self.force_type == "repulsive":
                force_mag = self.field_strength / torch.sqrt(d_sq)
            elif self.force_type == "attractive":
                force_mag = -self.field_strength / torch.sqrt(d_sq)
            elif self.force_type == "mixed":
                # Attractive between close tokens, repulsive at distance
                threshold = 1.0
                close_mask = d_sq < threshold**2
                force_mag = torch.where(
                    close_mask,
                    -self.field_strength / torch.sqrt(d_sq),  # Attractive
                    self.field_strength / torch.sqrt(d_sq)    # Repulsive
                )
            
            # Set diagonal to zero (no self-interaction)
            force_mag = force_mag * (1 - torch.eye(seq_len, device=coords.device))
            
            # Convert forces back to appropriate coordinate system
            if self.coordinate_system == "cylindrical":
                r_i = torch.exp(ln_r[i]).unsqueeze(1)
                
                # Radial force component
                forces[i, :, 0] = torch.sum(force_mag * (dx * x_i + dy * y_i) / r_i, dim=1)
                
                # Angular force component
                forces[i, :, 1] = torch.sum(force_mag * (dx * y_i - dy * x_i) / (r_i**2), dim=1)
                
            elif self.coordinate_system == "log_cartesian":
                # Compute forces in Cartesian, then convert to log
                F_x = torch.sum(force_mag * dx, dim=1)
                F_y = torch.sum(force_mag * dy, dim=1)
                
                # Convert to log-domain (d(log x)/dt = (1/x) * dx/dt)
                forces[i, :, 0] = F_x / torch.exp(x_log[i])
                forces[i, :, 1] = F_y / torch.exp(y_log[i])
                
            elif self.coordinate_system == "polar":
                r_i = r[i].unsqueeze(1)
                
                # Radial force component
                forces[i, :, 0] = torch.sum(force_mag * (dx * x_i + dy * y_i) / (r_i + 1e-8), dim=1)
                
                # Angular force component
                forces[i, :, 1] = torch.sum(force_mag * (dx * y_i - dy * x_i) / (r_i**2 + 1e-8), dim=1)
        
        # Apply boundary force
        if self.coordinate_system == "cylindrical":
            too_far = ln_r > np.log(self.phi**5)
            for i in range(batch_size):
                forces[i, too_far[i], 0] -= (ln_r[i, too_far[i]] - np.log(self.phi**5))
                
        elif self.coordinate_system == "log_cartesian":
            too_far = (x_log**2 + y_log**2) > np.log(self.phi**10)
            for i in range(batch_size):
                forces[i, too_far[i], 0] -= 0.5 * x_log[i, too_far[i]]
                forces[i, too_far[i], 1] -= 0.5 * y_log[i, too_far[i]]
                
        elif self.coordinate_system == "polar":
            too_far = r > self.phi**5
            for i in range(batch_size):
                forces[i, too_far[i], 0] -= (r[i, too_far[i]] - self.phi**5)
        
        return forces
    
    def _generate_levy_jumps(self, n, device='cpu'):
        """Generate Lévy jumps with configurable alpha parameter"""
        alpha = self.levy_alpha
        
        if alpha == 2.0:
            # Gaussian (special case)
            return torch.randn(n, device=device)
        
        elif alpha == 1.0:
            # Cauchy (special case)
            return torch.tan(math.pi * (torch.rand(n, device=device) - 0.5))
        
        else:
            # General alpha (approximation via CMS method)
            u = torch.rand(n, device=device) * math.pi
            w = torch.rand(n, device=device).neg().log_()
            
            levy = (torch.sin(alpha * u) / torch.pow(torch.sin(u), 1.0/alpha) * 
                    torch.pow(torch.sin((1-alpha) * u) / w, (1-alpha)/alpha))
            
            # Scale appropriately
            scale = 1.0
            return levy * scale
        
    def integrate_step(self, coords, velocities, dt):
        """Apply different integration schemes"""
        if self.integration_scheme == "euler":
            # Simple Euler step
            return coords + velocities * dt
            
        elif self.integration_scheme == "rk4":
            # 4th order Runge-Kutta
            # Step 1
            k1 = velocities
            
            # Step 2
            mid_coords = coords + 0.5 * dt * k1
            k2 = self.compute_forces(mid_coords) / (self.mass_scale * mid_coords[..., 0].unsqueeze(-1) + 1e-8)
            
            # Step 3
            mid_coords2 = coords + 0.5 * dt * k2
            k3 = self.compute_forces(mid_coords2) / (self.mass_scale * mid_coords2[..., 0].unsqueeze(-1) + 1e-8)
            
            # Step 4
            final_coords = coords + dt * k3
            k4 = self.compute_forces(final_coords) / (self.mass_scale * final_coords[..., 0].unsqueeze(-1) + 1e-8)
            
            # Combine
            return coords + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
            
        elif self.integration_scheme == "heun":
            # Heun's method (predictor-corrector)
            # Predict
            pred_coords = coords + velocities * dt
            
            # Compute forces at predicted position
            pred_forces = self.compute_forces(pred_coords)
            pred_velocities = pred_forces / (self.mass_scale * pred_coords[..., 0].unsqueeze(-1) + 1e-8)
            
            # Correct
            return coords + 0.5 * dt * (velocities + pred_velocities)
            
        else:
            raise ValueError(f"Unknown integration scheme: {self.integration_scheme}")
        
    def tachyonic_evolution(self, coords, steps=10):
        """Evolve coordinates with modified parameters"""
        batch_size, seq_len, _ = coords.shape
        
        # Mass depends on coordinate system
        if self.coordinate_system == "cylindrical":
            masses = self.mass_scale * coords[..., 0]
        elif self.coordinate_system == "log_cartesian":
            masses = self.mass_scale * (coords[..., 0] + coords[..., 1])
        elif self.coordinate_system == "polar":
            masses = self.mass_scale * coords[..., 0]
        
        # Track history
        history = [coords.clone()]
        
        # Z-rotor phase
        z_rotor = 0.0
        z_step = Z_STEP * self.z_step_factor
        
        # Modified crystallization threshold
        eps_freeze = EPS_FREEZE * self.eps_freeze_factor
        
        # Token states
        frozen = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=coords.device)
        
        # Track metrics
        metrics = {
            "tachyonic_jumps": 0,
            "frozen_tokens": 0,
            "energy": []
        }
        
        for step in range(steps):
            # Update rotor
            z_rotor = (z_rotor + z_step) % (2 * np.pi)
            
            # Gate mask based on angular position
            # For non-cylindrical, use 2nd component for gating
            if self.coordinate_system == "cylindrical" or self.coordinate_system == "polar":
                dtheta_rotor = torch.remainder(coords[..., 1] - z_rotor + math.pi, 2*math.pi) - math.pi
            else:
                # For log-Cartesian, use tan(y/x) for angle
                dtheta_rotor = torch.remainder(
                    torch.atan2(coords[..., 1], coords[..., 0]) - z_rotor + math.pi, 
                    2*math.pi
                ) - math.pi
                
            active = (~frozen) & (torch.abs(dtheta_rotor) < SIGMA_GATE)
            
            # Compute forces
            forces = self.compute_forces(coords)
            
            # Compute velocity (F = ma)
            velocities = forces / (masses.unsqueeze(-1) + 1e-8)
            
            # Update positions using selected integration scheme
            new_coords = self.integrate_step(coords.clone(), velocities, DT)
            
            # Apply only to active tokens
            for i in range(batch_size):
                active_indices = torch.where(active[i])[0]
                if len(active_indices) > 0:
                    coords[i, active_indices] = new_coords[i, active_indices]
            
            # Update z component to current rotor
            coords[..., 2] = z_rotor
            
            # Check for crystallization (v ≈ 0)
            small_force = (torch.abs(forces[..., 0]) < eps_freeze) & (torch.abs(forces[..., 1]) < eps_freeze) & active
            
            for i in range(batch_size):
                frozen[i, small_force[i]] = True
                metrics["frozen_tokens"] += small_force[i].sum().item()
            
            # Check for tachyonic jumps (v > threshold)
            # Total velocity depends on coordinate system
            if self.coordinate_system == "cylindrical":
                v_r = velocities[..., 0]
                v_theta = velocities[..., 1] * torch.exp(coords[..., 0])  # Convert to arc length
                v_total = torch.sqrt(v_r**2 + v_theta**2)
                
            elif self.coordinate_system == "log_cartesian":
                v_x = velocities[..., 0] * torch.exp(coords[..., 0])
                v_y = velocities[..., 1] * torch.exp(coords[..., 1])
                v_total = torch.sqrt(v_x**2 + v_y**2)
                
            elif self.coordinate_system == "polar":
                v_r = velocities[..., 0]
                v_theta = velocities[..., 1] * coords[..., 0]  # r*dθ/dt
                v_total = torch.sqrt(v_r**2 + v_theta**2)
            
            tunnel_mask = (v_total > self.tachyonic_threshold) & active & (~frozen)
            
            if tunnel_mask.any():
                for i in range(batch_size):
                    # Find indices where tunnel_mask is True for this batch item
                    indices = torch.where(tunnel_mask[i])[0]
                    
                    if len(indices) > 0:
                        metrics["tachyonic_jumps"] += len(indices)
                        
                        # Handle based on coordinate system
                        if self.coordinate_system == "cylindrical" or self.coordinate_system == "polar":
                            # Phase flip
                            coords[i, indices, 1] = torch.remainder(coords[i, indices, 1] + math.pi, 2*math.pi)
                            
                        elif self.coordinate_system == "log_cartesian":
                            # Phase flip in log-Cartesian is more complex
                            tmp = coords[i, indices, 0].clone()
                            coords[i, indices, 0] = -coords[i, indices, 1]
                            coords[i, indices, 1] = -tmp
                        
                        # Generate Lévy jumps appropriate for coordinate system
                        levy_jumps = self._generate_levy_jumps(len(indices), device=coords.device)
                        
                        if self.coordinate_system == "cylindrical":
                            coords[i, indices, 0] = torch.clamp(coords[i, indices, 0] + levy_jumps, min=0)
                        elif self.coordinate_system == "log_cartesian":
                            # Apply to both dimensions
                            coords[i, indices, 0] = coords[i, indices, 0] + levy_jumps * 0.7
                            coords[i, indices, 1] = coords[i, indices, 1] + self._generate_levy_jumps(len(indices), device=coords.device) * 0.7
                        elif self.coordinate_system == "polar":
                            coords[i, indices, 0] = torch.clamp(coords[i, indices, 0] + levy_jumps, min=0)
            
            # Compute energy (approximate)
            if step % 10 == 0:
                energy = 0.0
                for i in range(batch_size):
                    for j in range(seq_len):
                        for k in range(j+1, seq_len):
                            if self.coordinate_system == "cylindrical":
                                xi = torch.exp(coords[i, j, 0]) * torch.cos(coords[i, j, 1])
                                yi = torch.exp(coords[i, j, 0]) * torch.sin(coords[i, j, 1])
                                xj = torch.exp(coords[i, k, 0]) * torch.cos(coords[i, k, 1])
                                yj = torch.exp(coords[i, k, 0]) * torch.sin(coords[i, k, 1])
                            elif self.coordinate_system == "log_cartesian":
                                xi = torch.exp(coords[i, j, 0])
                                yi = torch.exp(coords[i, j, 1])
                                xj = torch.exp(coords[i, k, 0])
                                yj = torch.exp(coords[i, k, 1])
                            elif self.coordinate_system == "polar":
                                xi = coords[i, j, 0] * torch.cos(coords[i, j, 1])
                                yi = coords[i, j, 0] * torch.sin(coords[i, j, 1])
                                xj = coords[i, k, 0] * torch.cos(coords[i, k, 1])
                                yj = coords[i, k, 0] * torch.sin(coords[i, k, 1])
                                
                            d = torch.sqrt((xi-xj)**2 + (yi-yj)**2)
                            if d > 0:
                                energy += 1.0 / d
                
                metrics["energy"].append(energy.item())
            
            # Record history every few steps
            if step % 5 == 0:
                history.append(coords.clone())
                
            # Early stopping if all frozen
            if frozen.all():
                break
                
        return coords, history, frozen, metrics

def run_ablation_study(config: AblationConfig):
    """Run a full ablation study across all parameter variations"""
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Initialize results dictionary
    results = {}
    
    # 1. Test coordinate systems
    print("\n=== Testing Coordinate Systems ===")
    coord_results = {}
    
    for coord_sys in config.coordinate_systems:
        print(f"Testing coordinate system: {coord_sys}")
        model = TachyonicVariant(coordinate_system=coord_sys)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"coord_{coord_sys}.png"),
            title=f"Coordinate System: {coord_sys}"
        )
        
        coord_results[coord_sys] = metrics
    
    results['coordinate_systems'] = coord_results
    
    # 2. Test Lévy flight parameters
    print("\n=== Testing Lévy Flight Parameters ===")
    levy_results = {}
    
    for alpha in config.levy_alphas:
        print(f"Testing Lévy alpha: {alpha}")
        model = TachyonicVariant(levy_alpha=alpha)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"levy_alpha_{alpha}.png"),
            title=f"Lévy Alpha: {alpha}"
        )
        
        # Generate Lévy distribution visualization
        visualize_levy_distribution(
            model, 
            os.path.join(config.output_dir, f"levy_dist_alpha_{alpha}.png"),
            alpha=alpha
        )
        
        levy_results[alpha] = metrics
    
    results['levy_alphas'] = levy_results
    
    # 3. Test force formulations
    print("\n=== Testing Force Formulations ===")
    force_results = {}
    
    for force_type in config.force_types:
        print(f"Testing force type: {force_type}")
        model = TachyonicVariant(force_type=force_type)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"force_{force_type}.png"),
            title=f"Force Type: {force_type}"
        )
        
        force_results[force_type] = metrics
    
    results['force_types'] = force_results
    
    # Continue with other ablation components...
    # 4. Crystallization thresholds
    print("\n=== Testing Crystallization Thresholds ===")
    freeze_results = {}
    
    for factor in config.eps_freeze_factors:
        print(f"Testing freeze threshold factor: {factor}")
        model = TachyonicVariant(eps_freeze_factor=factor)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"freeze_{factor}.png"),
            title=f"Freeze Threshold Factor: {factor}"
        )
        
        freeze_results[factor] = metrics
    
    results['eps_freeze_factors'] = freeze_results
    
    # 5. Tachyonic thresholds
    print("\n=== Testing Tachyonic Thresholds ===")
    tachyonic_results = {}
    
    for threshold in config.tachyonic_thresholds:
        print(f"Testing tachyonic threshold: {threshold}")
        model = TachyonicVariant(tachyonic_threshold=threshold)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"tachyonic_{threshold}.png"),
            title=f"Tachyonic Threshold: {threshold}"
        )
        
        tachyonic_results[threshold] = metrics
    
    results['tachyonic_thresholds'] = tachyonic_results
    
    # 6. Integration schemes
    print("\n=== Testing Integration Schemes ===")
    integration_results = {}
    
    for scheme in config.integration_schemes:
        print(f"Testing integration scheme: {scheme}")
        model = TachyonicVariant(integration_scheme=scheme)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"integration_{scheme}.png"),
            title=f"Integration Scheme: {scheme}"
        )
        
        integration_results[scheme] = metrics
    
    results['integration_schemes'] = integration_results
    
    # 7. Rotor rates
    print("\n=== Testing Rotor Rates ===")
    rotor_results = {}
    
    for factor in config.z_step_factors:
        print(f"Testing Z-step factor: {factor}")
        model = TachyonicVariant(z_step_factor=factor)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"rotor_{factor}.png"),
            title=f"Z-Step Factor: {factor}"
        )
        
        rotor_results[factor] = metrics
    
    results['z_step_factors'] = rotor_results
    
    # 8. Network architectures
    print("\n=== Testing Network Architectures ===")
    network_results = {}
    
    for i, config_dict in enumerate(config.network_configs):
        config_name = f"{config_dict['hidden_dim']}_{config_dict['layers']}_{config_dict['activation']}"
        print(f"Testing network config: {config_name}")
        model = TachyonicVariant(network_config=config_dict)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"network_{config_name}.png"),
            title=f"Network: {config_name}"
        )
        
        network_results[config_name] = metrics
    
    results['network_configs'] = network_results
    
    # 9. Mass scales
    print("\n=== Testing Mass Scales ===")
    mass_results = {}
    
    for scale in config.mass_scales:
        print(f"Testing mass scale: {scale}")
        model = TachyonicVariant(mass_scale=scale)
        
        # Run model with this variation
        start_time = time.time()
        x = torch.zeros(1, config.seq_len)
        
        with torch.no_grad():
            outputs = model(x, run_evolution=True, evolution_steps=config.evolution_steps)
            
        end_time = time.time()
        
        # Extract metrics
        metrics = outputs.get('metrics', {})
        metrics['runtime'] = end_time - start_time
        
        # Save visualization
        visualize_field_state(
            outputs, 
            os.path.join(config.output_dir, f"mass_{scale}.png"),
            title=f"Mass Scale: {scale}"
        )
        
        mass_results[scale] = metrics
    
    results['mass_scales'] = mass_results
    
    # Generate summary plots
    generate_summary_plots(results, config.output_dir)
    
    return results

def visualize_field_state(outputs, filename, title="Field State"):
    """Create visualization of field state with metrics"""
    coords = outputs['coordinates'][0]  # [seq_len, 3]
    history = outputs['history']
    frozen = outputs['frozen'][0]
    
    # Handle possible metrics
    metrics = outputs.get('metrics', {})
    
    # Convert to Cartesian for visualization
    if coords.shape[-1] == 3:  # [r/ln_r, theta, z] or [x_log, y_log, z]
        # Determine if cylindrical or log-cartesian from data range
        theta_range = coords[:, 1].max() - coords[:, 1].min()
        
        if theta_range > 6.0:  # Likely log-cartesian
            x = torch.exp(coords[:, 0].clamp(-20, 20)).numpy()
            y = torch.exp(coords[:, 1].clamp(-20, 20)).numpy()
        else:  # Likely cylindrical or polar
            ln_r = coords[:, 0].clamp(-20, 20).numpy()
            theta = coords[:, 1].numpy()
            
            # Check if log-radius or regular radius
            if ln_r.max() > 10:  # Likely log-radius
                r = np.exp(ln_r)
            else:  # Likely regular radius
                r = ln_r
                
            x = r * np.cos(theta)
            y = r * np.sin(theta)
    else:
        # Fallback - treat as regular Cartesian
        x = coords[:, 0].numpy()
        y = coords[:, 1].numpy()
    
    z = coords[:, 2].numpy() if coords.shape[-1] > 2 else np.zeros_like(x)
    
    # Create figure
    fig = plt.figure(figsize=(15, 12))
    
    # 2D projection
    ax1 = fig.add_subplot(221)
    scatter = ax1.scatter(x, y, c=frozen.numpy(), cmap='coolwarm', s=30)
    ax1.set_title(f'{title} - Final Positions\nFrozen: {frozen.sum().item()}/{len(frozen)}')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.grid(True)
    ax1.axis('equal')
    
    # 3D view
    ax2 = fig.add_subplot(222, projection='3d')
    scatter = ax2.scatter(x, y, z, c=frozen.numpy(), cmap='coolwarm', s=30)
    ax2.set_title('3D State')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    # Trajectory visualization
    ax3 = fig.add_subplot(223)
    
    # Extract a few trajectories for clarity
    seq_len = coords.shape[0]
    idx_selection = np.linspace(0, seq_len-1, min(10, seq_len), dtype=int)
    
    for idx in idx_selection:
        trajectory_x = []
        trajectory_y = []
        
        for h_coords in history:
            if h_coords.shape[0] > idx:
                # Same logic as above to determine coordinates
                theta_range = h_coords[0, :, 1].max() - h_coords[0, :, 1].min()
                
                if theta_range > 6.0:  # Likely log-cartesian
                    h_x = np.exp(h_coords[0, idx, 0].clamp(-20, 20).item())
                    h_y = np.exp(h_coords[0, idx, 1].clamp(-20, 20).item())
                else:  # Likely cylindrical or polar
                    h_ln_r = h_coords[0, idx, 0].clamp(-20, 20).item()
                    h_theta = h_coords[0, idx, 1].item()
                    
                    # Check if log-radius or regular radius
                    if h_ln_r > 10:  # Likely log-radius
                        h_r = np.exp(h_ln_r)
                    else:  # Likely regular radius
                        h_r = h_ln_r
                        
                    h_x = h_r * np.cos(h_theta)
                    h_y = h_r * np.sin(h_theta)
                    
                trajectory_x.append(h_x)
                trajectory_y.append(h_y)
        
        ax3.plot(trajectory_x, trajectory_y, 'o-', alpha=0.5, linewidth=1, markersize=3)
    
    ax3.set_title('Token Trajectories')
    ax3.grid(True)
    ax3.axis('equal')
    
    # Metrics
    ax4 = fig.add_subplot(224)
    ax4.axis('off')
    
    metric_text = f"Model Performance Metrics:\n\n"
    
    if 'tachyonic_jumps' in metrics:
        metric_text += f"Tachyonic jumps: {metrics['tachyonic_jumps']}\n"
    
    if 'frozen_tokens' in metrics:
        metric_text += f"Total freezing events: {metrics['frozen_tokens']}\n"
    
    if 'runtime' in metrics:
        metric_text += f"Runtime: {metrics['runtime']:.3f} seconds\n"
    
    if 'energy' in metrics and len(metrics['energy']) > 0:
        metric_text += f"Final energy: {metrics['energy'][-1]:.3f}\n"
        metric_text += f"Energy change: {metrics['energy'][0] - metrics['energy'][-1]:.3f}\n"
        
        # Add small energy plot if available
        if len(metrics['energy']) > 1:
            ax_energy = fig.add_axes([0.65, 0.25, 0.25, 0.15])
            ax_energy.plot(metrics['energy'])
            ax_energy.set_title('Energy History')
            ax_energy.grid(True)
    
    ax4.text(0.1, 0.5, metric_text, va='center', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close(fig)

def visualize_levy_distribution(model, filename, alpha=PHI, samples=10000):
    """Visualize Lévy distribution with given alpha"""
    device = 'cpu'
    
    # Generate samples
    jumps = model._generate_levy_jumps(samples, device)
    
    # Create figure
    fig = plt.figure(figsize=(10, 6))
    
    # Distribution
    ax1 = fig.add_subplot(121)
    ax1.hist(jumps.numpy(), bins=100, density=True, alpha=0.7)
    ax1.set_title(f'Lévy Distribution (α={alpha})')
    ax1.set_xlabel('Jump Size')
    ax1.set_ylabel('Density')
    ax1.grid(True)
    
    # Log-scale for heavy tails
    ax2 = fig.add_subplot(122)
    ax2.hist(jumps.numpy(), bins=100, density=True, alpha=0.7, log=True)
    ax2.set_title(f'Lévy Distribution (log scale)')
    ax2.set_xlabel('Jump Size')
    ax2.set_ylabel('Log Density')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close(fig)

def generate_summary_plots(results, output_dir):
    """Create summary plots for all ablation components"""
    # 1. Runtime comparison
    runtime_data = {}
    
    for component, variations in results.items():
        if component != 'network_configs':  # Handle separately due to naming
            runtime_data[component] = {str(k): v['runtime'] for k, v in variations.items()}
    
    # Handle network configs separately
    if 'network_configs' in results:
        runtime_data['network_configs'] = {k: v['runtime'] for k, v in results['network_configs'].items()}
    
    # Create runtime comparison plot
    fig, axs = plt.subplots(len(runtime_data), 1, figsize=(10, 3*len(runtime_data)))
    
    for i, (component, data) in enumerate(runtime_data.items()):
        ax = axs[i] if len(runtime_data) > 1 else axs
        
        keys = list(data.keys())
        values = list(data.values())
        
        ax.bar(keys, values)
        ax.set_title(f'{component} Runtime Comparison')
        ax.set_ylabel('Time (s)')
        ax.grid(True, axis='y')
        
        # Rotate x labels if needed
        if len(keys) > 4 or max(len(str(k)) for k in keys) > 10:
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'runtime_comparison.png'))
    plt.close(fig)
    
    # 2. Tachyonic jumps comparison
    jumps_data = {}
    
    for component, variations in results.items():
        if component != 'network_configs':  # Handle separately due to naming
            jumps_data[component] = {str(k): v.get('tachyonic_jumps', 0) for k, v in variations.items()}
    
    # Handle network configs separately
    if 'network_configs' in results:
        jumps_data['network_configs'] = {k: v.get('tachyonic_jumps', 0) for k, v in results['network_configs'].items()}
    
    # Create jumps comparison plot
    fig, axs = plt.subplots(len(jumps_data), 1, figsize=(10, 3*len(jumps_data)))
    
    for i, (component, data) in enumerate(jumps_data.items()):
        ax = axs[i] if len(jumps_data) > 1 else axs
        
        keys = list(data.keys())
        values = list(data.values())
        
        ax.bar(keys, values)
        ax.set_title(f'{component} Tachyonic Jumps Comparison')
        ax.set_ylabel('Jumps')
        ax.grid(True, axis='y')
        
        # Rotate x labels if needed
        if len(keys) > 4 or max(len(str(k)) for k in keys) > 10:
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'tachyonic_jumps_comparison.png'))
    plt.close(fig)
    
    # 3. Energy convergence comparison
    # Only include components with energy data
    energy_data = {}
    
    for component, variations in results.items():
        component_data = {}
        for k, v in variations.items():
            if 'energy' in v and len(v['energy']) > 0:
                component_data[str(k)] = v['energy']
        
        if component_data:
            energy_data[component] = component_data
    
    # Create energy convergence plots
    for component, variations in energy_data.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for name, energy_values in variations.items():
            ax.plot(energy_values, label=name)
        
        ax.set_title(f'{component} Energy Convergence')
        ax.set_xlabel('Steps (x10)')
        ax.set_ylabel('Energy')
        ax.grid(True)
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'energy_{component}.png'))
        plt.close(fig)
    
    # 4. Create combined summary report
    summary_text = "# Tachyonic PINN Ablation Study Summary\n\n"
    
    # Add runtime summary
    summary_text += "## Runtime Comparison\n\n"
    for component, data in runtime_data.items():
        summary_text += f"### {component}\n"
        summary_text += "| Variation | Runtime (s) |\n"
        summary_text += "|-----------|------------|\n"
        
        for k, v in data.items():
            summary_text += f"| {k} | {v:.3f} |\n"
        
        summary_text += "\n"
    
    # Add tachyonic jumps summary
    summary_text += "## Tachyonic Jumps Comparison\n\n"
    for component, data in jumps_data.items():
        summary_text += f"### {component}\n"
        summary_text += "| Variation | Jumps |\n"
        summary_text += "|-----------|-------|\n"
        
        for k, v in data.items():
            summary_text += f"| {k} | {v} |\n"
        
        summary_text += "\n"
    
    # Write summary to file
    with open(os.path.join(output_dir, 'ablation_summary.md'), 'w') as f:
        f.write(summary_text)

def run_specific_ablation(component, variation):
    """Run a specific ablation test"""
    print(f"Running specific ablation: {component} = {variation}")
    
    if component == "coordinate_system":
        model = TachyonicVariant(coordinate_system=variation)
    elif component == "levy_alpha":
        model = TachyonicVariant(levy_alpha=float(variation))
    elif component == "force_type":
        model = TachyonicVariant(force_type=variation)
    elif component == "eps_freeze_factor":
        model = TachyonicVariant(eps_freeze_factor=float(variation))
    elif component == "tachyonic_threshold":
        model = TachyonicVariant(tachyonic_threshold=float(variation))
    elif component == "integration_scheme":
        model = TachyonicVariant(integration_scheme=variation)
    elif component == "z_step_factor":
        model = TachyonicVariant(z_step_factor=float(variation))
    elif component == "mass_scale":
        model = TachyonicVariant(mass_scale=float(variation))
    else:
        raise ValueError(f"Unknown component: {component}")
    
    # Run model
    x = torch.zeros(1, 200)
    
    with torch.no_grad():
        outputs = model(x, run_evolution=True, evolution_steps=100)
    
    # Visualize
    os.makedirs("single_ablation", exist_ok=True)
    visualize_field_state(
        outputs, 
        os.path.join("single_ablation", f"{component}_{variation}.png"),
        title=f"{component}: {variation}"
    )
    
    return outputs

if __name__ == "__main__":
    print("=== TACHYONIC PINN ABLATION STUDY ===")
    print(f"φ = {PHI}")
    print("Testing all design components for rigorous analysis")
    
    # Run full ablation study
    config = AblationConfig()
    results = run_ablation_study(config)
    
    print("\n✨ Ablation Study Complete ✨")
    print(f"Results saved to {config.output_dir}/")