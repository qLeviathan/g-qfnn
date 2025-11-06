import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tachyonic_field_theory import TachyonicFieldTheory
import math
import time
import os
from typing import Tuple, Dict, Optional, List, Union
from functools import partial
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Constants
PHI = (1 + np.sqrt(5)) / 2  # Golden ratio ≈ 1.618033988749895

class AblationStudyConfig:
    """Configuration class for different ablation studies"""
    def __init__(
        self,
        name: str,
        description: str,
        use_log_domain: bool = False,
        use_einsum: bool = False,
        use_sequence_mode: bool = False,
        integrator: str = "heun-euler",
        attention_mechanism: str = "tachyonic",
        use_negative_distances: bool = False,
        use_hebbian_learning: bool = True
    ):
        self.name = name
        self.description = description
        self.use_log_domain = use_log_domain
        self.use_einsum = use_einsum
        self.use_sequence_mode = use_sequence_mode
        self.integrator = integrator
        self.attention_mechanism = attention_mechanism
        self.use_negative_distances = use_negative_distances
        self.use_hebbian_learning = use_hebbian_learning
        
    def __str__(self):
        return f"{self.name}: {self.description}"


class SchrodingerFieldOperator:
    """
    Schrödinger field operator for complex-valued quantum dynamics.
    Integrates with the tachyonic field framework for ablation study.
    """
    def __init__(self, hamiltonian_strength: float = 1.0, diffusion_coeff: float = 0.01):
        self.h_strength = hamiltonian_strength
        self.diffusion = diffusion_coeff
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def compute_forces(self, psi: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            psi: Current state [batch_size, seq_len, 2]
            context: Attention-weighted context [batch_size, seq_len, 2]
        Returns:
            Force field terms [batch_size, seq_len, 2]
        """
        # Ensure inputs are on the correct device
        if psi.device != self.device:
            self.device = psi.device  # Update the device to match input
            
        # Ensure context is on the same device as psi
        if context.device != psi.device:
            context = context.to(psi.device)
            
        # Convert real-valued (x,y) to complex-valued for Schrödinger dynamics
        psi_complex = torch.complex(psi[..., 0], psi[..., 1])
        context_complex = torch.complex(context[..., 0], context[..., 1])
        
        # Hamiltonian term: -i·(context - ψ)
        # In Schrödinger equation: i·∂ψ/∂t = Ĥψ
        hamiltonian = -1j * self.h_strength * (context_complex - psi_complex)
        
        # Diffusion (Laplacian) term: D·∇²ψ
        # For 1D sequence, approximate: Σ(ψ_j - ψ_i) for neighboring tokens
        psi_left = torch.roll(psi_complex, -1, dims=1)
        psi_right = torch.roll(psi_complex, 1, dims=1)
        
        # Simple discrete Laplacian: (ψ_left + ψ_right - 2·ψ)
        laplacian = psi_left + psi_right - 2 * psi_complex
        diffusion_term = self.diffusion * laplacian
        
        # Combine terms in Schrödinger equation: ∂ψ/∂t = -i·Ĥψ + D·∇²ψ
        force_complex = hamiltonian + diffusion_term
        
        # Convert back to real-valued tensor [batch_size, seq_len, 2]
        force_real = torch.stack([force_complex.real, force_complex.imag], dim=-1)
        
        return force_real


class CartesianNegativeDistanceAttention:
    """
    Implementation of negative distance attention using Cartesian coordinates.
    Adapted to integrate with tachyonic field framework.
    """
    
    def __init__(
        self,
        temperature=PHI,
        memory_influence=0.1
    ):
        """
        Initialize the Cartesian Negative Distance Attention module.
        
        Args:
            temperature: Temperature parameter for attention scaling
            memory_influence: Hebbian memory influence factor
        """
        self.temperature = temperature
        self.memory_influence = memory_influence
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Memory matrix for Hebbian learning
        self.memory = None
        self.memory_decay = 0.99
        
    def compute_attention(self, embeddings):
        """
        Compute negative distance attention weights from Cartesian embeddings.
        
        Args:
            embeddings: Cartesian embeddings of shape [batch_size, seq_len, 2]
            
        Returns:
            attention_weights: Attention weights [batch_size, seq_len, seq_len]
        """
        # Ensure embeddings are on the correct device
        if embeddings.device != self.device:
            self.device = embeddings.device  # Update the device to match
        
        batch_size, seq_len, _ = embeddings.shape
        
        # Compute negative distance matrix
        neg_dist = self.compute_negative_distance_matrix(embeddings)
        
        # Apply temperature scaling
        attention_weights = self.apply_golden_kernel(neg_dist)
        
        # Apply memory bias if enabled
        if self.memory_influence > 0:
            attention_weights = self.apply_memory_bias(attention_weights, embeddings)
        
        return attention_weights
        
    def update_embeddings(self, embeddings, context, temperature=PHI):
        """
        Update embeddings using optimal step size.
        
        Args:
            embeddings: Current embeddings [batch_size, seq_len, 2]
            context: Attention-weighted context [batch_size, seq_len, 2]
            temperature: Temperature parameter
            
        Returns:
            Updated embeddings
        """
        # Simple update rule: move embeddings toward context with optimal step size
        step_size = 0.1
        return embeddings + step_size * (context - embeddings)
    
    def compute_negative_distance_matrix(self, embeddings):
        """
        Compute the negative squared Euclidean distance matrix directly from 
        Cartesian coordinates.
        
        Args:
            embeddings: Cartesian embeddings of shape [batch_size, seq_len, 2]
            
        Returns:
            Negative distance matrix of shape [batch_size, seq_len, seq_len]
        """
        batch_size, seq_len, _ = embeddings.shape
        
        # Expand dimensions for broadcasting
        emb_i = embeddings.unsqueeze(2)  # [batch_size, seq_len, 1, 2]
        emb_j = embeddings.unsqueeze(1)  # [batch_size, 1, seq_len, 2]
        
        # Compute squared Euclidean distance
        squared_distance = ((emb_i - emb_j) ** 2).sum(dim=-1)
        
        # Return negative distance
        return -squared_distance
    
    def apply_golden_kernel(self, negative_distance):
        """
        Apply φ-scaled exponential kernel to negative distance matrix.
        
        Args:
            negative_distance: Negative distance matrix [batch_size, seq_len, seq_len]
            
        Returns:
            Probability kernel matrix [batch_size, seq_len, seq_len]
        """
        # Apply exponential kernel with golden ratio temperature
        kernel = torch.exp(negative_distance / self.temperature)
        
        # Normalize rows
        kernel = kernel / (kernel.sum(dim=-1, keepdim=True) + 1e-9)
        
        return kernel
    
    def apply_memory_bias(self, kernel, embeddings):
        """
        Apply Hebbian memory bias to the attention kernel.
        
        Args:
            kernel: Original attention kernel
            embeddings: Cartesian embeddings
            
        Returns:
            Memory-biased kernel
        """
        batch_size, seq_len, _ = embeddings.shape
        
        # Initialize memory if not already done
        if self.memory is None:
            self.memory = torch.zeros(batch_size, seq_len, seq_len, device=embeddings.device)
            
        # Compute outer product for Hebbian update
        embedding_sum = embeddings.sum(dim=-1)
        outer_product = embedding_sum.unsqueeze(-1) @ embedding_sum.unsqueeze(1)
        
        # Update memory with Hebbian rule
        self.memory = self.memory_decay * self.memory + (1 - self.memory_decay) * outer_product
        
        # Apply memory bias to kernel
        biased_kernel = kernel * torch.exp(self.memory_influence * self.memory)
        
        # Renormalize
        biased_kernel = biased_kernel / (biased_kernel.sum(dim=-1, keepdim=True) + 1e-9)
        
        return biased_kernel


class TachyonicAblationStudy:
    """
    Comprehensive ablation study for Tachyonic Field Theory to identify
    which components are most important for language modeling tasks.
    """
    
    def __init__(self, configs=None, sequence_length=128, token_dim=2):
        """
        Initialize the ablation study with different configurations.
        
        Args:
            configs: List of AblationStudyConfig objects
            sequence_length: Length of sequences to test
            token_dim: Dimensionality of token representations
        """
        self.sequence_length = sequence_length
        self.token_dim = token_dim
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set up default configurations if none provided
        if configs is None:
            self.configs = self._create_default_configs()
        else:
            self.configs = configs
            
        # Components for various ablation configurations
        self.schrodinger_op = SchrodingerFieldOperator()
        self.neg_distance_attn = CartesianNegativeDistanceAttention()
        
        # Results container
        self.results = {}
        
    def _create_default_configs(self):
        """Create default set of ablation configurations"""
        return [
            AblationStudyConfig(
                name="baseline",
                description="Baseline tachyonic field with standard integration",
                use_log_domain=False,
                use_einsum=False,
                use_sequence_mode=False,
                integrator="heun-euler",
                attention_mechanism="tachyonic"
            ),
            AblationStudyConfig(
                name="optimized",
                description="Optimized tachyonic field with einsum and log domain",
                use_log_domain=True,
                use_einsum=True,
                use_sequence_mode=True,
                integrator="symplectic",
                attention_mechanism="tachyonic"
            ),
            AblationStudyConfig(
                name="schrodinger",
                description="Schrödinger field operator with complex dynamics",
                use_log_domain=False,
                use_einsum=True,
                use_sequence_mode=True,
                integrator="heun-euler",
                attention_mechanism="schrodinger"
            ),
            AblationStudyConfig(
                name="neg_distance",
                description="Negative distance attention in Cartesian space",
                use_log_domain=False,
                use_einsum=True,
                use_sequence_mode=True,
                integrator="symplectic",
                attention_mechanism="negative_distance",
                use_negative_distances=True
            ),
            AblationStudyConfig(
                name="no_hebbian",
                description="Tachyonic field without Hebbian learning",
                use_log_domain=True,
                use_einsum=True,
                use_sequence_mode=True,
                integrator="verlet",
                attention_mechanism="tachyonic",
                use_hebbian_learning=False
            )
        ]
    
    def prepare_data(self, pattern="linear"):
        """
        Prepare token sequences for ablation studies.
        
        Args:
            pattern: Initialization pattern type
            
        Returns:
            TachyonicFieldTheory model with initialized sequence
        """
        # Create model
        model = TachyonicFieldTheory(n_tokens=self.sequence_length)
        
        # Initialize sequence
        model.initialize_long_sequence(self.sequence_length, pattern=pattern)
        
        return model
        
    def run_ablation(self, steps=100, pattern="linear"):
        """
        Run ablation studies with all configurations.
        
        Args:
            steps: Number of evolution steps
            pattern: Token sequence pattern
            
        Returns:
            Dictionary of results for each configuration
        """
        results = {}
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), "output", "ablation_study")
        os.makedirs(output_dir, exist_ok=True)
        
        for config in self.configs:
            print(f"\nRunning ablation study: {config.name}")
            print(f"Description: {config.description}")
            
            # Track metrics
            start_time = time.time()
            
            # Create base model
            model = self.prepare_data(pattern=pattern)
            
            # Run model with current configuration
            if config.attention_mechanism == "schrodinger":
                result = self._run_schrodinger_model(model, config, steps)
            elif config.attention_mechanism == "negative_distance":
                result = self._run_negative_distance_model(model, config, steps)
            else:
                result = self._run_tachyonic_model(model, config, steps)
            
            # Calculate runtime
            elapsed = time.time() - start_time
            
            # Store results
            results[config.name] = {
                "config": config,
                "elapsed_time": elapsed,
                "steps_per_second": steps / elapsed,
                "final_energy": result["energy_history"][-1] if "energy_history" in result else float('nan'),
                "tachyonic_events": len(result["tachyonic_events"]) if "tachyonic_events" in result else 0,
                "model": model,
                "result": result
            }
            
            print(f"  Completed in {elapsed:.2f} seconds ({steps / elapsed:.2f} steps/sec)")
            print(f"  Tachyonic events: {results[config.name]['tachyonic_events']}")
            
            # Create visualization
            self._create_ablation_visualization(
                model, config, result,
                save_path=os.path.join(output_dir, f"ablation_{config.name}.png")
            )
            
        # Create comparison plots
        self._create_comparison_plots(results, output_dir)
        
        self.results = results
        return results
    
    def _run_tachyonic_model(self, model, config, steps):
        """Run standard tachyonic field model with configuration options"""
        return model.evolve(
            steps=steps, 
            record_interval=5,
            integrator=config.integrator,
            use_log_domain=config.use_log_domain,
            sequence_mode=config.use_sequence_mode
        )
    
    def _run_schrodinger_model(self, model, config, steps):
        """Run Schrödinger field operator model"""
        # Save the original step method
        original_step = model.step
        
        # Override step method with Schrödinger dynamics
        def schrodinger_step(integrator="heun-euler", use_log_domain=False, sequence_mode=False):
            # Get current token positions in Cartesian coordinates
            ell = model.tokens['ell']
            theta = model.tokens['theta']
            
            # Convert to complex representation
            r = torch.exp(ell.clamp(max=20))  # Prevent overflow
            x = r * torch.cos(theta)
            y = r * torch.sin(theta)
            
            # Reshape for Schrödinger operator
            psi = torch.stack([x, y], dim=-1).unsqueeze(0)  # [1, seq_len, 2]
            
            # Use attention to compute context
            attention = torch.softmax(-torch.cdist(psi, psi) / PHI, dim=-1)
            context = torch.bmm(attention, psi)
            
            # Compute forces using Schrödinger operator
            forces = self.schrodinger_op.compute_forces(psi, context)
            
            # Extract force components
            fx = forces[0, :, 0]
            fy = forces[0, :, 1]
            
            # Convert forces back to log-cylindrical coordinates
            # F_r = fx*cos(θ) + fy*sin(θ)
            # F_θ = r*[fy*cos(θ) - fx*sin(θ)]
            F_r = fx * torch.cos(theta) + fy * torch.sin(theta)
            F_theta = r * (fy * torch.cos(theta) - fx * torch.sin(theta))
            
            # Convert to log-cylindrical force
            F_ell = F_r * r
            
            # Apply original integrator with these forces
            active = ~model.tokens['frozen']
            
            # Choose integration method based on config
            if config.integrator == "verlet":
                if not hasattr(model, 'v_ell') or not hasattr(model, 'v_theta'):
                    model.v_ell = torch.zeros_like(model.tokens['ell'])
                    model.v_theta = torch.zeros_like(model.tokens['theta'])
                
                # Update velocities
                mass = model.tokens['mass'].clamp(min=1e-5)
                model.v_ell = model.v_ell + (F_ell / mass) * model.DT
                model.v_theta = model.v_theta + (F_theta / mass) * model.DT
                
                # Update positions
                model.tokens['ell'] = (model.tokens['ell'] + model.v_ell * model.DT).clamp(min=0)
                model.tokens['theta'] = torch.remainder(model.tokens['theta'] + model.v_theta * model.DT, 2*math.pi)
                
            else:  # Default to Heun-Euler
                # Compute velocities
                mass = model.tokens['mass'].clamp(min=1e-5)
                v_ell = F_ell / mass
                v_theta = F_theta / mass
                
                # Update positions
                model.tokens['ell'] = (model.tokens['ell'] + v_ell * model.DT).clamp(min=0)
                model.tokens['theta'] = torch.remainder(model.tokens['theta'] + v_theta * model.DT, 2*math.pi)
            
            # Update z-coordinate
            model.tokens['z'] = torch.full_like(model.tokens['z'], model.Z_rotor)
            model.tokens['mass'] = model.tokens['ell'].clamp(min=1e-5)
            
            # Check for crystallization
            small_force = (torch.abs(F_ell) < model.eps_freeze) & (torch.abs(F_theta) < model.eps_freeze) & active
            model.tokens['frozen'][small_force] = True
            
            # Return velocities for tachyonic transitions
            return F_ell, F_theta, active, v_ell if 'v_ell' not in dir(model) else model.v_ell, v_theta if 'v_theta' not in dir(model) else model.v_theta
        
        # Patch the model's step method
        model.step = schrodinger_step
        
        # Run evolution
        result = model.evolve(steps=steps, record_interval=5)
        
        # Restore original step method
        model.step = original_step
        
        return result
    
    def _run_negative_distance_model(self, model, config, steps):
        """Run negative distance attention model"""
        # Create negative distance attention model
        neg_dist_attn = self.neg_distance_attn
        
        # Save the original step method
        original_step = model.step
        
        # Override step method with negative distance dynamics
        def neg_dist_step(integrator="heun-euler", use_log_domain=False, sequence_mode=False):
            # Get current token positions in Cartesian coordinates
            ell = model.tokens['ell']
            theta = model.tokens['theta']
            
            # Convert to Cartesian coordinates
            r = torch.exp(ell.clamp(max=20))  # Prevent overflow
            x = r * torch.cos(theta)
            y = r * torch.sin(theta)
            
            # Reshape for negative distance attention
            embeddings = torch.stack([x, y], dim=-1).unsqueeze(0)  # [1, seq_len, 2]
            
            # Compute attention weights using negative distance
            attention_weights = neg_dist_attn.compute_attention(embeddings)
            
            # Create context using attention
            context = torch.bmm(attention_weights, embeddings)
            
            # Compute gradient as the difference between embeddings and context
            gradient = embeddings - context
            
            # Convert gradient to Cartesian forces
            fx = gradient[0, :, 0]
            fy = gradient[0, :, 1]
            
            # Convert forces back to log-cylindrical coordinates
            # F_r = fx*cos(θ) + fy*sin(θ)
            # F_θ = r*[fy*cos(θ) - fx*sin(θ)]
            F_r = fx * torch.cos(theta) + fy * torch.sin(theta)
            F_theta = r * (fy * torch.cos(theta) - fx * torch.sin(theta))
            
            # Convert to log-cylindrical force
            F_ell = F_r * r
            
            # Apply original integrator with these forces
            active = ~model.tokens['frozen']
            
            # Choose integration method based on config
            if config.integrator == "verlet":
                if not hasattr(model, 'v_ell') or not hasattr(model, 'v_theta'):
                    model.v_ell = torch.zeros_like(model.tokens['ell'])
                    model.v_theta = torch.zeros_like(model.tokens['theta'])
                
                # Update velocities
                mass = model.tokens['mass'].clamp(min=1e-5)
                model.v_ell = model.v_ell + (F_ell / mass) * model.DT
                model.v_theta = model.v_theta + (F_theta / mass) * model.DT
                
                # Update positions
                model.tokens['ell'] = (model.tokens['ell'] + model.v_ell * model.DT).clamp(min=0)
                model.tokens['theta'] = torch.remainder(model.tokens['theta'] + model.v_theta * model.DT, 2*math.pi)
                
            else:  # Default to Heun-Euler
                # Compute velocities
                mass = model.tokens['mass'].clamp(min=1e-5)
                v_ell = F_ell / mass
                v_theta = F_theta / mass
                
                # Update positions
                model.tokens['ell'] = (model.tokens['ell'] + v_ell * model.DT).clamp(min=0)
                model.tokens['theta'] = torch.remainder(model.tokens['theta'] + v_theta * model.DT, 2*math.pi)
            
            # Update z-coordinate
            model.tokens['z'] = torch.full_like(model.tokens['z'], model.Z_rotor)
            model.tokens['mass'] = model.tokens['ell'].clamp(min=1e-5)
            
            # Check for crystallization
            small_force = (torch.abs(F_ell) < model.eps_freeze) & (torch.abs(F_theta) < model.eps_freeze) & active
            model.tokens['frozen'][small_force] = True
            
            # Return velocities for tachyonic transitions
            return F_ell, F_theta, active, v_ell if 'v_ell' not in dir(model) else model.v_ell, v_theta if 'v_theta' not in dir(model) else model.v_theta
        
        # Patch the model's step method
        model.step = neg_dist_step
        
        # Update Hebbian matrix if enabled
        original_update_hebbian = model._update_hebbian_matrix
        
        # Override Hebbian update method based on config
        if not config.use_hebbian_learning:
            model._update_hebbian_matrix = lambda: None  # Disable Hebbian updates
            model._update_hebbian_matrix_sequence = lambda: None
        
        # Run evolution
        result = model.evolve(steps=steps, record_interval=5)
        
        # Restore original methods
        model.step = original_step
        model._update_hebbian_matrix = original_update_hebbian
        
        return result
    
    def _create_ablation_visualization(self, model, config, result, save_path):
        """Create detailed visualization for an ablation configuration"""
        plt.figure(figsize=(20, 12))
        
        # Get final state
        final_state = model.position_history[-1]
        
        # 1. Top left: Log-polar view (ell, theta)
        ax1 = plt.subplot2grid((3, 3), (0, 0))
        ax1.scatter(final_state['theta'], final_state['ell'], 
                   c=final_state['frozen'], cmap='coolwarm', 
                   s=30, alpha=0.7)
        ax1.set_title(f'{config.name}: Log-Polar Space')
        ax1.set_xlabel('θ (angle)')
        ax1.set_ylabel('ln(r) (log-radius)')
        ax1.set_xlim(0, 2*math.pi)
        ax1.grid(True)
        
        # 2. Top center: Cartesian view
        ax2 = plt.subplot2grid((3, 3), (0, 1))
        r = np.exp(np.clip(final_state['ell'], -20, 20))
        x = r * np.cos(final_state['theta'])
        y = r * np.sin(final_state['theta'])
        
        # Filter out NaN or infinite values
        mask = np.isfinite(x) & np.isfinite(y)
        ax2.scatter(x[mask], y[mask], 
                  c=final_state['frozen'][mask], cmap='coolwarm', 
                  s=30, alpha=0.7)
        ax2.set_title(f'{config.name}: Cartesian Space')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_aspect('equal')
        ax2.grid(True)
        
        # 3. Top right: Energy history
        ax3 = plt.subplot2grid((3, 3), (0, 2))
        if 'energy_history' in result:
            energy = np.array(result['energy_history'])
            steps = np.arange(len(energy))
            ax3.plot(steps, energy, 'b-', linewidth=2)
            ax3.set_title(f'{config.name}: Energy Evolution')
            ax3.set_xlabel('Evolution Step')
            ax3.set_ylabel('System Energy')
            ax3.grid(True)
        else:
            ax3.text(0.5, 0.5, 'Energy data not available', 
                    ha='center', va='center', fontsize=12)
            ax3.set_title(f'{config.name}: Energy Evolution')
        
        # 4. Middle left: Evolution steps (early, mid, late)
        ax4 = plt.subplot2grid((3, 3), (1, 0), colspan=2)
        
        # Select three steps from history (early, middle, late)
        if len(model.position_history) >= 3:
            step_indices = [0, len(model.position_history)//2, -1]
            step_labels = ['Initial', 'Mid-evolution', 'Final']
            colors = ['blue', 'green', 'red']
            
            for i, (idx, label, color) in enumerate(zip(step_indices, step_labels, colors)):
                state = model.position_history[idx]
                r = np.exp(np.clip(state['ell'], -20, 20))
                x = r * np.cos(state['theta'])
                y = r * np.sin(state['theta'])
                
                # Filter out NaN or infinite values
                mask = np.isfinite(x) & np.isfinite(y)
                ax4.scatter(x[mask], y[mask], 
                          c=color, label=label,
                          s=20, alpha=0.7)
            
            ax4.set_title(f'{config.name}: Evolution Trajectory')
            ax4.set_xlabel('x')
            ax4.set_ylabel('y')
            ax4.legend()
            ax4.grid(True)
        else:
            ax4.text(0.5, 0.5, 'Insufficient history data', 
                    ha='center', va='center', fontsize=12)
            ax4.set_title(f'{config.name}: Evolution Trajectory')
        
        # 5. Middle right: Tachyonic events
        ax5 = plt.subplot2grid((3, 3), (1, 2))
        
        if 'tachyonic_events' in result and result['tachyonic_events']:
            event_counts = np.zeros(steps[-1] + 1 if 'energy_history' in result and len(result['energy_history']) > 0 else 100)
            for event in result['tachyonic_events']:
                event_step = min(event['step'], len(event_counts) - 1)
                event_counts[event_step] += 1
            
            # Smooth the counts for better visualization
            from scipy.ndimage import gaussian_filter1d
            smoothed_counts = gaussian_filter1d(event_counts, sigma=2)
            
            ax5.plot(np.arange(len(event_counts)), smoothed_counts, 'r-', linewidth=2)
            ax5.set_title(f'{config.name}: Tachyonic Events')
            ax5.set_xlabel('Evolution Step')
            ax5.set_ylabel('Event Count')
            ax5.grid(True)
            
            # Add total count
            ax5.text(0.95, 0.95, f'Total: {len(result["tachyonic_events"])}', 
                    ha='right', va='top', fontsize=10,
                    transform=ax5.transAxes,
                    bbox=dict(facecolor='white', alpha=0.5, boxstyle='round,pad=0.3'))
        else:
            ax5.text(0.5, 0.5, 'No tachyonic events', 
                    ha='center', va='center', fontsize=12)
            ax5.set_title(f'{config.name}: Tachyonic Events')
        
        # 6. Bottom left: Attention/force heatmap
        ax6 = plt.subplot2grid((3, 3), (2, 0))
        
        # For attention visualization, we'll create a proxy using distances
        if hasattr(model, 'Hlog'):
            # Use Hebbian matrix as proxy for attention
            heatmap_data = torch.exp(model.Hlog.clamp(max=5)).cpu().numpy()
            im = ax6.imshow(heatmap_data, cmap='inferno')
            ax6.set_title(f'{config.name}: Hebbian Coupling')
            ax6.set_xlabel('Target Token')
            ax6.set_ylabel('Source Token')
            
            # Add colorbar
            divider = make_axes_locatable(ax6)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
        else:
            ax6.text(0.5, 0.5, 'Attention data not available', 
                    ha='center', va='center', fontsize=12)
            ax6.set_title(f'{config.name}: Attention/Coupling')
        
        # 7. Bottom center: Token trajectory in phase space
        ax7 = plt.subplot2grid((3, 3), (2, 1))
        
        # Pick a few tokens to track
        if len(model.position_history) > 0:
            token_indices = [0, min(20, model.n_tokens-1), min(model.n_tokens-1, 50)]
            colors = ['blue', 'green', 'red']
            
            for idx, color in zip(token_indices, colors):
                # Extract trajectory for this token
                theta_traj = [state['theta'][idx] for state in model.position_history]
                ell_traj = [state['ell'][idx] for state in model.position_history]
                
                ax7.plot(theta_traj, ell_traj, color=color, linewidth=1.5, 
                        label=f'Token {idx}', alpha=0.7)
                
                # Mark start and end
                ax7.scatter(theta_traj[0], ell_traj[0], color=color, marker='o', s=50, alpha=0.7)
                ax7.scatter(theta_traj[-1], ell_traj[-1], color=color, marker='*', s=100, alpha=0.7)
            
            ax7.set_title(f'{config.name}: Token Trajectories')
            ax7.set_xlabel('θ (angle)')
            ax7.set_ylabel('ln(r) (log-radius)')
            ax7.set_xlim(0, 2*math.pi)
            ax7.legend(loc='best')
            ax7.grid(True)
        else:
            ax7.text(0.5, 0.5, 'Trajectory data not available', 
                    ha='center', va='center', fontsize=12)
            ax7.set_title(f'{config.name}: Token Trajectories')
        
        # 8. Bottom right: Configuration summary
        ax8 = plt.subplot2grid((3, 3), (2, 2))
        ax8.axis('off')
        
        # Create text summary of configuration
        summary_text = f"""
        Configuration: {config.name}
        
        Attention: {config.attention_mechanism}
        Integrator: {config.integrator}
        Log Domain: {'Yes' if config.use_log_domain else 'No'}
        Einsum Optimization: {'Yes' if config.use_einsum else 'No'}
        Sequence Optimization: {'Yes' if config.use_sequence_mode else 'No'}
        Negative Distance: {'Yes' if config.use_negative_distances else 'No'}
        Hebbian Learning: {'Yes' if config.use_hebbian_learning else 'No'}
        
        Sequence Length: {model.n_tokens}
        """
        
        ax8.text(0.5, 0.5, summary_text, ha='center', va='center',
                transform=ax8.transAxes, fontsize=9,
                bbox=dict(facecolor='lightgray', alpha=0.5, boxstyle='round,pad=0.5'))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_comparison_plots(self, results, output_dir):
        """Create comparison plots between different ablation configurations"""
        # 1. Performance comparison
        plt.figure(figsize=(12, 6))
        
        # Extract data
        config_names = list(results.keys())
        elapsed_times = [results[name]["elapsed_time"] for name in config_names]
        steps_per_second = [results[name]["steps_per_second"] for name in config_names]
        
        # Plot performance
        ax1 = plt.subplot(1, 2, 1)
        ax1.bar(config_names, elapsed_times, color='skyblue')
        ax1.set_title('Execution Time Comparison')
        ax1.set_xlabel('Configuration')
        ax1.set_ylabel('Time (seconds)')
        plt.xticks(rotation=45, ha='right')
        
        for i, v in enumerate(elapsed_times):
            ax1.text(i, v + 0.05, f"{v:.2f}s", ha='center')
        
        ax2 = plt.subplot(1, 2, 2)
        ax2.bar(config_names, steps_per_second, color='salmon')
        ax2.set_title('Processing Speed Comparison')
        ax2.set_xlabel('Configuration')
        ax2.set_ylabel('Steps per Second')
        plt.xticks(rotation=45, ha='right')
        
        for i, v in enumerate(steps_per_second):
            ax2.text(i, v + 0.5, f"{v:.1f}", ha='center')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "ablation_performance_comparison.png"), dpi=300)
        plt.close()
        
        # 2. Tachyonic events comparison
        plt.figure(figsize=(10, 6))
        
        # Extract data
        tachyonic_events = [results[name]["tachyonic_events"] for name in config_names]
        
        # Plot tachyonic events
        plt.bar(config_names, tachyonic_events, color='purple')
        plt.title('Tachyonic Events Comparison')
        plt.xlabel('Configuration')
        plt.ylabel('Number of Events')
        plt.xticks(rotation=45, ha='right')
        
        for i, v in enumerate(tachyonic_events):
            plt.text(i, v + 0.5, str(v), ha='center')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "ablation_tachyonic_comparison.png"), dpi=300)
        plt.close()
        
        # 3. Energy evolution comparison
        plt.figure(figsize=(12, 6))
        
        # Find the minimum length of all energy histories
        energy_histories = []
        for name in config_names:
            if "result" in results[name] and "energy_history" in results[name]["result"]:
                energy_histories.append(results[name]["result"]["energy_history"])
        
        if energy_histories:
            min_length = min(len(hist) for hist in energy_histories)
            
            # Plot energy histories
            for i, name in enumerate(config_names):
                if "result" in results[name] and "energy_history" in results[name]["result"]:
                    energy = np.array(results[name]["result"]["energy_history"][:min_length])
                    steps = np.arange(len(energy))
                    plt.plot(steps, energy, linewidth=2, label=name)
            
            plt.title('Energy Evolution Comparison')
            plt.xlabel('Evolution Step')
            plt.ylabel('System Energy')
            plt.legend()
            plt.grid(True)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "ablation_energy_comparison.png"), dpi=300)
        
        plt.close()
        
        # 4. Token distribution comparison
        plt.figure(figsize=(15, 5 * len(config_names)))
        
        for i, name in enumerate(config_names):
            if "model" in results[name]:
                model = results[name]["model"]
                
                if len(model.position_history) > 0:
                    final_state = model.position_history[-1]
                    
                    # Create visualization in a subplot
                    ax1 = plt.subplot(len(config_names), 2, i*2 + 1)
                    ax2 = plt.subplot(len(config_names), 2, i*2 + 2)
                    
                    # Log-polar view
                    if hasattr(model, 'token_categories') and model.token_categories is not None:
                        colors = model.token_categories.cpu().numpy()
                        cmap = 'viridis'
                    else:
                        colors = final_state['frozen']
                        cmap = 'coolwarm'
                    
                    ax1.scatter(final_state['theta'], final_state['ell'],
                              c=colors, cmap=cmap,
                              s=30, alpha=0.7)
                    ax1.set_title(f'{name}: Log-Polar Space')
                    ax1.set_xlabel('θ (angle)')
                    ax1.set_ylabel('ln(r) (log-radius)')
                    ax1.set_xlim(0, 2*math.pi)
                    ax1.grid(True)
                    
                    # Cartesian view
                    r = np.exp(np.clip(final_state['ell'], -20, 20))
                    x = r * np.cos(final_state['theta'])
                    y = r * np.sin(final_state['theta'])
                    
                    # Filter out NaN or infinite values
                    mask = np.isfinite(x) & np.isfinite(y)
                    ax2.scatter(x[mask], y[mask],
                              c=colors[mask] if isinstance(colors, np.ndarray) else colors,
                              cmap=cmap,
                              s=30, alpha=0.7)
                    ax2.set_title(f'{name}: Cartesian Space')
                    ax2.set_xlabel('x')
                    ax2.set_ylabel('y')
                    ax2.set_aspect('equal')
                    ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "ablation_token_distribution.png"), dpi=300)
        plt.close()
        
    def run_language_task_ablation(self, vocab_size=1000, seq_len=20, num_samples=100, pattern="linear"):
        """
        Run language task-specific ablation to evaluate which components are most
        important for language modeling tasks.
        
        Args:
            vocab_size: Size of vocabulary
            seq_len: Sequence length
            num_samples: Number of evaluation samples
            pattern: Sequence initialization pattern
            
        Returns:
            Dictionary of language task performance for each configuration
        """
        # Create synthetic language task data
        data = self._create_synthetic_language_data(vocab_size, seq_len, num_samples)
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), "output", "ablation_language")
        os.makedirs(output_dir, exist_ok=True)
        
        language_results = {}
        
        for config in self.configs:
            print(f"\nRunning language task ablation: {config.name}")
            print(f"Description: {config.description}")
            
            # Create language model adapter
            language_model = TachyonicLanguageAdapter(
                config=config,
                vocab_size=vocab_size,
                sequence_length=seq_len
            )
            
            # Train on synthetic data
            train_metrics = language_model.train(
                data['train']['tokens'],
                data['train']['targets'],
                epochs=3,
                batch_size=32
            )
            
            # Evaluate on test data
            eval_metrics = language_model.evaluate(
                data['test']['tokens'],
                data['test']['targets']
            )
            
            # Store results
            language_results[config.name] = {
                "config": config,
                "train_metrics": train_metrics,
                "eval_metrics": eval_metrics,
                "language_model": language_model
            }
            
            print(f"  Training loss: {train_metrics['final_loss']:.4f}")
            print(f"  Evaluation accuracy: {eval_metrics['accuracy']:.4f}")
            print(f"  Evaluation perplexity: {eval_metrics['perplexity']:.4f}")
            
            # Create visualization
            self._create_language_visualization(
                language_model, config, train_metrics, eval_metrics,
                save_path=os.path.join(output_dir, f"ablation_language_{config.name}.png")
            )
            
        # Create language performance comparison
        self._create_language_comparison(language_results, output_dir)
        
        return language_results
    
    def _create_synthetic_language_data(self, vocab_size, seq_len, num_samples):
        """Create synthetic data for language modeling tasks"""
        # Training data
        train_tokens = torch.randint(0, vocab_size, (num_samples, seq_len))
        train_targets = torch.randint(0, vocab_size, (num_samples,))
        
        # Test data
        test_tokens = torch.randint(0, vocab_size, (num_samples // 5, seq_len))
        test_targets = torch.randint(0, vocab_size, (num_samples // 5,))
        
        return {
            'train': {
                'tokens': train_tokens,
                'targets': train_targets
            },
            'test': {
                'tokens': test_tokens,
                'targets': test_targets
            }
        }
    
    def _create_language_visualization(self, language_model, config, train_metrics, eval_metrics, save_path):
        """Create visualization for language modeling performance"""
        plt.figure(figsize=(15, 10))
        
        # 1. Training loss curve
        ax1 = plt.subplot(2, 2, 1)
        steps = list(range(len(train_metrics['loss_history'])))
        ax1.plot(steps, train_metrics['loss_history'], 'b-', linewidth=2)
        ax1.set_title(f'{config.name}: Training Loss')
        ax1.set_xlabel('Training Step')
        ax1.set_ylabel('Loss')
        ax1.grid(True)
        
        # 2. Accuracy curve
        ax2 = plt.subplot(2, 2, 2)
        if 'accuracy_history' in train_metrics:
            ax2.plot(steps, train_metrics['accuracy_history'], 'g-', linewidth=2)
            ax2.set_title(f'{config.name}: Training Accuracy')
            ax2.set_xlabel('Training Step')
            ax2.set_ylabel('Accuracy')
            ax2.grid(True)
        else:
            ax2.text(0.5, 0.5, 'Accuracy data not available', 
                    ha='center', va='center', fontsize=12)
            ax2.set_title(f'{config.name}: Training Accuracy')
        
        # 3. Token embeddings visualization
        ax3 = plt.subplot(2, 2, 3)
        
        # Get token embeddings
        if hasattr(language_model, 'visualize_embeddings'):
            language_model.visualize_embeddings(ax3)
        else:
            ax3.text(0.5, 0.5, 'Embedding visualization not available', 
                    ha='center', va='center', fontsize=12)
        ax3.set_title(f'{config.name}: Token Embeddings')
        
        # 4. Evaluation metrics
        ax4 = plt.subplot(2, 2, 4)
        ax4.axis('off')
        
        # Create text summary of evaluation metrics
        metrics_text = f"""
        Configuration: {config.name}
        
        Training Metrics:
        - Final Loss: {train_metrics['final_loss']:.4f}
        - Training Time: {train_metrics.get('training_time', 0):.2f} seconds
        
        Evaluation Metrics:
        - Accuracy: {eval_metrics['accuracy']:.4f}
        - Perplexity: {eval_metrics['perplexity']:.4f}
        - F1 Score: {eval_metrics.get('f1_score', 0):.4f}
        
        Model Configuration:
        - Attention: {config.attention_mechanism}
        - Integrator: {config.integrator}
        - Log Domain: {'Yes' if config.use_log_domain else 'No'}
        - Hebbian Learning: {'Yes' if config.use_hebbian_learning else 'No'}
        """
        
        ax4.text(0.5, 0.5, metrics_text, ha='center', va='center',
                transform=ax4.transAxes, fontsize=10,
                bbox=dict(facecolor='lightgray', alpha=0.5, boxstyle='round,pad=0.5'))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_language_comparison(self, results, output_dir):
        """Create comparison plots for language modeling performance"""
        # Extract data
        config_names = list(results.keys())
        accuracies = [results[name]["eval_metrics"]["accuracy"] for name in config_names]
        perplexities = [results[name]["eval_metrics"]["perplexity"] for name in config_names]
        training_times = [results[name]["train_metrics"].get("training_time", 0) for name in config_names]
        
        # Create comparison figure
        plt.figure(figsize=(15, 10))
        
        # 1. Accuracy comparison
        ax1 = plt.subplot(2, 2, 1)
        ax1.bar(config_names, accuracies, color='green')
        ax1.set_title('Accuracy Comparison')
        ax1.set_xlabel('Configuration')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1.0)
        plt.xticks(rotation=45, ha='right')
        
        for i, v in enumerate(accuracies):
            ax1.text(i, v + 0.02, f"{v:.4f}", ha='center')
        
        # 2. Perplexity comparison (lower is better)
        ax2 = plt.subplot(2, 2, 2)
        ax2.bar(config_names, perplexities, color='red')
        ax2.set_title('Perplexity Comparison (lower is better)')
        ax2.set_xlabel('Configuration')
        ax2.set_ylabel('Perplexity')
        plt.xticks(rotation=45, ha='right')
        
        for i, v in enumerate(perplexities):
            ax2.text(i, v + 0.5, f"{v:.2f}", ha='center')
        
        # 3. Training time comparison
        ax3 = plt.subplot(2, 2, 3)
        ax3.bar(config_names, training_times, color='blue')
        ax3.set_title('Training Time Comparison')
        ax3.set_xlabel('Configuration')
        ax3.set_ylabel('Time (seconds)')
        plt.xticks(rotation=45, ha='right')
        
        for i, v in enumerate(training_times):
            ax3.text(i, v + 0.5, f"{v:.2f}s", ha='center')
        
        # 4. Training loss curves
        ax4 = plt.subplot(2, 2, 4)
        
        for name in config_names:
            loss_history = results[name]["train_metrics"]["loss_history"]
            steps = list(range(len(loss_history)))
            ax4.plot(steps, loss_history, linewidth=2, label=name)
        
        ax4.set_title('Training Loss Curves')
        ax4.set_xlabel('Training Step')
        ax4.set_ylabel('Loss')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "language_performance_comparison.png"), dpi=300)
        plt.close()
        
        # Create table of results
        plt.figure(figsize=(12, 6))
        plt.axis('off')
        
        table_data = []
        for name in config_names:
            config = results[name]["config"]
            eval_metrics = results[name]["eval_metrics"]
            
            row = [
                name,
                config.attention_mechanism,
                config.integrator,
                "Yes" if config.use_log_domain else "No",
                "Yes" if config.use_hebbian_learning else "No",
                f"{eval_metrics['accuracy']:.4f}",
                f"{eval_metrics['perplexity']:.2f}",
                f"{results[name]['train_metrics'].get('training_time', 0):.2f}s"
            ]
            table_data.append(row)
        
        # Create the table
        column_labels = [
            "Configuration", "Attention", "Integrator", "Log Domain", 
            "Hebbian", "Accuracy", "Perplexity", "Training Time"
        ]
        
        table = plt.table(
            cellText=table_data, 
            colLabels=column_labels,
            loc='center',
            cellLoc='center',
            colColours=['lightgray'] * len(column_labels)
        )
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        
        plt.title('Language Modeling Ablation Study Results', fontsize=16, pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "language_results_table.png"), dpi=300, bbox_inches='tight')
        plt.close()


class TachyonicLanguageAdapter:
    """
    Adapts the Tachyonic Field Theory for language modeling tasks.
    This adapter implements a simplified language model interface 
    for the ablation study.
    """
    
    def __init__(self, config, vocab_size=1000, sequence_length=20):
        """
        Initialize the language adapter.
        
        Args:
            config: AblationStudyConfig for this model
            vocab_size: Vocabulary size
            sequence_length: Maximum sequence length
        """
        self.config = config
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model components based on configuration
        self._initialize_components()
        
    def _initialize_components(self):
        """Initialize model components based on configuration"""
        # Token embedding matrix - create on the correct device
        self.token_embedding = nn.Embedding(
            self.vocab_size,
            64  # Embedding dimension
        ).to(self.device)
        
        # Create tachyonic field model on the correct device
        self.field_model = TachyonicFieldTheory(
            n_tokens=self.sequence_length,
            device=self.device
        )
        
        # Output projection on the correct device
        self.output_projection = nn.Linear(64, self.vocab_size).to(self.device)
        
        # Create auxiliary components based on config and ensure they're on the right device
        if self.config.attention_mechanism == "schrodinger":
            self.auxiliary_component = SchrodingerFieldOperator()
            # Update the device of the auxiliary component
            self.auxiliary_component.device = self.device
        elif self.config.attention_mechanism == "negative_distance":
            self.auxiliary_component = CartesianNegativeDistanceAttention()
            # Update the device of the auxiliary component
            self.auxiliary_component.device = self.device
    
    def encode_tokens(self, tokens):
        """Convert token indices to field coordinates"""
        # Get token embeddings - ensure tokens are on same device as embedding layer
        if tokens.device != self.token_embedding.weight.device:
            tokens = tokens.to(self.token_embedding.weight.device)
            
        token_emb = self.token_embedding(tokens)  # [batch_size, seq_len, emb_dim]
        
        # Project to 2D coordinates for field initialization
        batch_size, seq_len = tokens.shape
        
        # Initialize field with token embeddings
        # For each batch item, create a sequence of tokens in the field
        
        # Mock implementation - in a real model, this would map token features to field positions
        field_positions = {
            'ell': torch.zeros(batch_size, seq_len, device=tokens.device),
            'theta': torch.zeros(batch_size, seq_len, device=tokens.device)
        }
        
        # Use a golden ratio distribution for initial token placement
        for i in range(seq_len):
            # Phase angle using golden ratio
            theta = 2 * math.pi * ((PHI * i) % 1.0)
            
            # Radial position (log-space)
            # Use a logarithmic spacing for radial position
            ell = 0.1 + 0.1 * torch.log1p(torch.tensor(i, dtype=torch.float, device=tokens.device))
            
            # Assign to all batch items
            field_positions['theta'][:, i] = theta
            field_positions['ell'][:, i] = ell
            
        return field_positions, token_emb
    
    def evolve_field(self, field_positions, token_embeddings):
        """Evolve the field with token positions"""
        # Create a temporary field model
        temp_field = TachyonicFieldTheory(n_tokens=self.sequence_length, device=self.device)
        
        # Set initial positions
        batch_size = field_positions['ell'].shape[0]
        
        # Process each batch item separately
        evolved_states = []
        
        for b in range(batch_size):
            # Set initial positions for this batch item - ensure correct device
            temp_field.tokens['ell'] = field_positions['ell'][b].to(self.device)
            temp_field.tokens['theta'] = field_positions['theta'][b].to(self.device)
            temp_field.tokens['mass'] = field_positions['ell'][b].clamp(min=1e-5).to(self.device)
            
            # Reset other state
            temp_field.tokens['frozen'] = torch.zeros_like(temp_field.tokens['frozen'])
            temp_field.tokens['z'] = torch.zeros_like(temp_field.tokens['z'])
            temp_field.tokens['s'] = torch.ones_like(temp_field.tokens['s'])
            
            # Ensure token embeddings are on the correct device
            batch_embeddings = token_embeddings[b].to(self.device)
            
            # Evolve field with appropriate integration method
            if self.config.attention_mechanism == "schrodinger":
                # Use Schrödinger dynamics
                self._evolve_with_schrodinger(temp_field, batch_embeddings)
            elif self.config.attention_mechanism == "negative_distance":
                # Use negative distance attention
                self._evolve_with_negative_distance(temp_field, batch_embeddings)
            else:
                # Use standard tachyonic field dynamics
                temp_field.evolve(
                    steps=10,  # Fewer steps for efficiency in language tasks
                    integrator=self.config.integrator,
                    use_log_domain=self.config.use_log_domain,
                    sequence_mode=self.config.use_sequence_mode
                )
            
            # Extract final state
            if len(temp_field.position_history) > 0:
                final_state = temp_field.position_history[-1]
                evolved_states.append({
                    'ell': torch.tensor(final_state['ell'], device=self.device),
                    'theta': torch.tensor(final_state['theta'], device=self.device)
                })
            else:
                # Fallback if no history - ensure device consistency
                evolved_states.append({
                    'ell': temp_field.tokens['ell'].clone().to(self.device),
                    'theta': temp_field.tokens['theta'].clone().to(self.device)
                })
        
        return evolved_states
    
    def _evolve_with_schrodinger(self, field_model, token_embedding):
        """Evolve field with Schrödinger dynamics"""
        # Convert to complex representation
        ell = field_model.tokens['ell']
        theta = field_model.tokens['theta']
        
        # Ensure token_embedding is on the same device as field_model
        token_embedding = token_embedding.to(field_model.tokens['ell'].device)
        
        # Ensure auxiliary_component is on the right device
        if hasattr(self.auxiliary_component, 'device') and self.auxiliary_component.device != field_model.tokens['ell'].device:
            # Move component to the right device if needed
            self.auxiliary_component.device = field_model.tokens['ell'].device
        
        # Convert to Cartesian
        r = torch.exp(ell.clamp(max=20))
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        
        # Create complex representation
        psi = torch.stack([x, y], dim=-1).unsqueeze(0)  # [1, seq_len, 2]
        
        # Simple attention for context
        attention = torch.softmax(-torch.cdist(psi, psi)[0] / PHI, dim=-1)
        context = torch.mm(attention, psi[0])
        
        # Evolve for a few steps
        for _ in range(10):
            # Compute forces
            forces = self.auxiliary_component.compute_forces(psi, context.unsqueeze(0))
            
            # Update positions (simple Euler integration)
            psi = psi + forces * 0.1
            
            # Normalize to maintain stability
            psi = psi / torch.norm(psi, dim=-1, keepdim=True).clamp(min=1e-8)
            
            # Update context
            attention = torch.softmax(-torch.cdist(psi, psi)[0] / PHI, dim=-1)
            context = torch.mm(attention, psi[0])
        
        # Convert back to log-cylindrical
        x, y = psi[0, :, 0], psi[0, :, 1]
        r_new = torch.sqrt(x**2 + y**2)
        theta_new = torch.atan2(y, x)
        
        # Update field tokens
        field_model.tokens['ell'] = torch.log(r_new.clamp(min=1e-5))
        field_model.tokens['theta'] = theta_new % (2*math.pi)
        
        # Create synthetic history
        field_model.position_history = [{
            'ell': field_model.tokens['ell'].clone().cpu().numpy(),
            'theta': field_model.tokens['theta'].clone().cpu().numpy(),
            'frozen': torch.zeros_like(field_model.tokens['frozen']).cpu().numpy(),
            'z': torch.zeros_like(field_model.tokens['z']).cpu().numpy()
        }]
    
    def _evolve_with_negative_distance(self, field_model, token_embedding):
        """Evolve field with negative distance attention"""
        # Convert to Cartesian
        ell = field_model.tokens['ell']
        theta = field_model.tokens['theta']
        
        # Ensure token_embedding is on the same device as field_model
        token_embedding = token_embedding.to(field_model.tokens['ell'].device)
        
        # Ensure auxiliary_component is on the right device
        if hasattr(self.auxiliary_component, 'device') and self.auxiliary_component.device != field_model.tokens['ell'].device:
            # Move component to the right device if needed
            self.auxiliary_component.device = field_model.tokens['ell'].device
        
        r = torch.exp(ell.clamp(max=20))
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        
        # Create embeddings for negative distance attention
        embeddings = torch.stack([x, y], dim=-1).unsqueeze(0)  # [1, seq_len, 2]
        
        # Run negative distance attention
        for _ in range(10):
            # Compute attention weights
            attention_weights = self.auxiliary_component.compute_attention(embeddings)
            
            # Create context using attention
            context = torch.bmm(attention_weights, embeddings)
            
            # Compute gradient as the difference between embeddings and context
            gradient = embeddings - context
            
            # Update embeddings using optimal step size
            embeddings = self.auxiliary_component.update_embeddings(
                embeddings, context, temperature=PHI
            )
        
        # Convert back to log-cylindrical
        x, y = embeddings[0, :, 0], embeddings[0, :, 1]
        r_new = torch.sqrt(x**2 + y**2)
        theta_new = torch.atan2(y, x)
        
        # Update field tokens
        field_model.tokens['ell'] = torch.log(r_new.clamp(min=1e-5))
        field_model.tokens['theta'] = theta_new % (2*math.pi)
        
        # Create synthetic history
        field_model.position_history = [{
            'ell': field_model.tokens['ell'].clone().cpu().numpy(),
            'theta': field_model.tokens['theta'].clone().cpu().numpy(),
            'frozen': torch.zeros_like(field_model.tokens['frozen']).cpu().numpy(),
            'z': torch.zeros_like(field_model.tokens['z']).cpu().numpy()
        }]
    
    def field_to_logits(self, evolved_states, token_embeddings):
        """Convert field states to logits for prediction"""
        batch_size = len(evolved_states)
        
        # Create output representation
        field_features = []
        
        for b in range(batch_size):
            # Convert field coordinates to features - ensure all tensors are on the same device
            # Move data to the device of token embeddings
            target_device = token_embeddings[b].device
            ell = evolved_states[b]['ell'].to(target_device)
            theta = evolved_states[b]['theta'].to(target_device)
            
            # Use polar coordinates as features
            polar_features = torch.stack([
                torch.cos(theta),
                torch.sin(theta),
                ell / ell.max().clamp(min=1e-5)
            ], dim=-1)  # [seq_len, 3]
            
            # Combine with original token embeddings - polar_features already on correct device
            combined_features = torch.cat([
                token_embeddings[b],
                polar_features  # Already on the correct device
            ], dim=-1)  # [seq_len, emb_dim+3]
            
            # Use last token for prediction
            field_features.append(combined_features[-1])
        
        # Stack batch dimension
        field_features = torch.stack(field_features)  # [batch_size, emb_dim+3]
        
        # Ensure field_features is on the same device as the output projection layer
        if field_features.device != self.output_projection.weight.device:
            field_features = field_features.to(self.output_projection.weight.device)
        
        # Project to vocabulary
        logits = self.output_projection(field_features)  # [batch_size, vocab_size]
        
        return logits
    
    def forward(self, tokens):
        """
        Forward pass for token prediction.
        
        Args:
            tokens: Input token indices [batch_size, seq_len]
            
        Returns:
            logits: Prediction logits [batch_size, vocab_size]
        """
        # Encode tokens to field coordinates
        field_positions, token_embeddings = self.encode_tokens(tokens)
        
        # Evolve the field
        evolved_states = self.evolve_field(field_positions, token_embeddings)
        
        # Convert field to logits
        logits = self.field_to_logits(evolved_states, token_embeddings)
        
        return logits
    
    def train(self, tokens, targets, epochs=3, batch_size=32):
        """
        Train the language model on token sequences.
        
        Args:
            tokens: Input token sequences [num_samples, seq_len]
            targets: Target token indices [num_samples]
            epochs: Number of training epochs
            batch_size: Batch size
            
        Returns:
            Dictionary of training metrics
        """
        # Ensure model parameters are on the correct device
        self.token_embedding = self.token_embedding.to(self.device)
        self.output_projection = self.output_projection.to(self.device)
        
        # Make sure field_model is on correct device
        self.field_model = TachyonicFieldTheory(
            n_tokens=self.sequence_length, 
            device=self.device
        )
        
        # Prepare model
        optimizer = torch.optim.Adam(
            list(self.token_embedding.parameters()) + 
            list(self.output_projection.parameters()),
            lr=0.001
        )
        
        # Training metrics
        loss_history = []
        accuracy_history = []
        
        # Start timing
        start_time = time.time()
        
        # Training loop
        num_samples = tokens.shape[0]
        
        for epoch in range(epochs):
            # Shuffle indices
            indices = torch.randperm(num_samples)
            
            for start_idx in range(0, num_samples, batch_size):
                # Get batch indices
                idx = indices[start_idx:start_idx+batch_size]
                
                # Get batch data - ensure on correct device
                batch_tokens = tokens[idx].to(self.device)
                batch_targets = targets[idx].to(self.device)
                
                # Forward pass
                logits = self.forward(batch_tokens)
                
                # Compute loss
                loss = F.cross_entropy(logits, batch_targets)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Update metrics
                loss_history.append(loss.item())
                
                # Compute accuracy
                predictions = torch.argmax(logits, dim=-1)
                accuracy = (predictions == batch_targets).float().mean().item()
                accuracy_history.append(accuracy)
                
                # Print progress
                if (start_idx // batch_size) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs}, Batch {start_idx//batch_size}, "
                          f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}")
        
        # Compute training time
        training_time = time.time() - start_time
        
        # Return metrics
        return {
            'loss_history': loss_history,
            'accuracy_history': accuracy_history,
            'final_loss': loss_history[-1] if loss_history else float('nan'),
            'final_accuracy': accuracy_history[-1] if accuracy_history else 0.0,
            'training_time': training_time
        }
    
    def evaluate(self, tokens, targets):
        """
        Evaluate the language model on test data.
        
        Args:
            tokens: Input token sequences [num_samples, seq_len]
            targets: Target token indices [num_samples]
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Ensure model components are on the right device
        self.token_embedding = self.token_embedding.to(self.device)
        self.output_projection = self.output_projection.to(self.device)
        
        # Prepare model for evaluation
        with torch.no_grad():
            # Forward pass on all test data
            batch_size = 64
            num_samples = tokens.shape[0]
            
            all_predictions = []
            all_logits = []
            
            for start_idx in range(0, num_samples, batch_size):
                end_idx = min(start_idx + batch_size, num_samples)
                
                # Get batch data and ensure it's on the right device
                batch_tokens = tokens[start_idx:end_idx].to(self.device)
                
                # Forward pass
                logits = self.forward(batch_tokens)
                
                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                
                # Move results to CPU for collection
                all_predictions.append(predictions.cpu())
                all_logits.append(logits.cpu())
            
            # Concatenate results
            all_predictions = torch.cat(all_predictions, dim=0)
            all_logits = torch.cat(all_logits, dim=0)
            
            # Make sure targets are on CPU for consistency with predictions
            targets_cpu = targets.cpu() if hasattr(targets, 'cpu') else targets
            
            # Compute metrics
            accuracy = (all_predictions == targets_cpu).float().mean().item()
            
            # Compute perplexity
            loss = F.cross_entropy(all_logits, targets_cpu)
            perplexity = torch.exp(loss).item()
            
            # Compute F1 score (simplified, macro-average)
            f1_scores = []
            for class_idx in range(self.vocab_size):
                # If this class appears in the targets
                if (targets_cpu == class_idx).any():
                    # True positives
                    tp = ((all_predictions == class_idx) & (targets_cpu == class_idx)).sum().item()
                    # False positives
                    fp = ((all_predictions == class_idx) & (targets_cpu != class_idx)).sum().item()
                    # False negatives
                    fn = ((all_predictions != class_idx) & (targets_cpu == class_idx)).sum().item()
                    
                    # Precision and recall
                    precision = tp / max(tp + fp, 1)
                    recall = tp / max(tp + fn, 1)
                    
                    # F1 score
                    if precision + recall > 0:
                        f1 = 2 * precision * recall / (precision + recall)
                        f1_scores.append(f1)
            
            # Macro-average F1 score
            f1_score = sum(f1_scores) / max(len(f1_scores), 1)
        
        return {
            'accuracy': accuracy,
            'perplexity': perplexity,
            'f1_score': f1_score,
            'predictions': all_predictions.numpy(),
            'targets': targets_cpu.numpy() if isinstance(targets_cpu, torch.Tensor) else targets_cpu
        }
    
    def visualize_embeddings(self, ax=None):
        """
        Visualize token embeddings in 2D space.
        
        Args:
            ax: Matplotlib axis to plot on (or None to create new figure)
        """
        # Get a subset of token embeddings
        subset_size = min(100, self.vocab_size)
        token_indices = torch.arange(subset_size)
        embeddings = self.token_embedding(token_indices)
        
        # Use PCA to reduce dimensionality to 2D if needed
        if embeddings.shape[1] > 2:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            embeddings_np = embeddings.detach().cpu().numpy()
            embeddings_2d = pca.fit_transform(embeddings_np)
        else:
            embeddings_2d = embeddings.detach().cpu().numpy()
        
        # Create figure if not provided
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8))
        
        # Scatter plot of embeddings
        scatter = ax.scatter(
            embeddings_2d[:, 0], embeddings_2d[:, 1],
            c=np.arange(subset_size), cmap='viridis',
            alpha=0.7, s=50
        )
        
        # Add colorbar
        if ax.get_figure().get_figwidth() >= 8:  # Only add colorbar if figure is wide enough
            plt.colorbar(scatter, ax=ax, label='Token Index')
        
        # Add some token indices as labels (every 10th token)
        for i in range(0, subset_size, 10):
            ax.annotate(
                str(i), 
                (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                fontsize=8,
                alpha=0.7
            )
        
        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 2')
        ax.grid(alpha=0.3)
        
        return ax


def run_ablation_study():
    """Run comprehensive ablation study on tachyonic field components"""
    print("=" * 60)
    print("TACHYONIC FIELD ABLATION STUDY")
    print("=" * 60)
    
    # Create ablation study
    ablation = TachyonicAblationStudy()
    
    # Run basic ablation
    print("\nRunning basic ablation study...")
    ablation_results = ablation.run_ablation(steps=100, pattern="linear")
    
    # Run language task ablation
    print("\nRunning language task ablation study...")
    language_results = ablation.run_language_task_ablation(
        vocab_size=1000, seq_len=20, num_samples=500
    )
    
    print("\nAblation study completed. Results saved to output/ablation_study/")


if __name__ == "__main__":
    run_ablation_study()