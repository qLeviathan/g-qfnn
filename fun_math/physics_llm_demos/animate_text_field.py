import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import math
from typing import List, Tuple, Dict, Optional

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2
DT = PHI ** (-2)
SIGMA_GATE = np.pi / PHI
EPS_FREEZE = PHI ** (-3)
Z_STEP = 2 * np.pi / (PHI ** 3)

class TachyonicTextField:
    """
    Physics-based text field that evolves tokens in tachyonic field dynamics
    """
    def __init__(self, vocab_size=30000, field_dim=64):
        self.vocab_size = vocab_size
        self.field_dim = field_dim
        self.phi = PHI
        
        # Field parameters
        self.field_strength = torch.tensor(1.0)
        self.mass_scale = torch.tensor(1.0)
        
        # Try to import tokenizer
        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            print("Using BERT tokenizer")
        except:
            print("Warning: transformers package not available, using dummy tokenizer")
            self.tokenizer = DummyTokenizer()
        
        # Make output directory
        os.makedirs("text_animations", exist_ok=True)
    
    def encode_text(self, text: str, max_tokens: int = 32) -> torch.Tensor:
        """Encode text to token IDs"""
        token_ids = self.tokenizer.encode(text, add_special_tokens=True)
        token_ids = token_ids[:max_tokens]  # Truncate if too long
        
        # Pad if too short
        if len(token_ids) < max_tokens:
            token_ids = token_ids + [0] * (max_tokens - len(token_ids))
        
        return torch.tensor(token_ids)
    
    def encode_to_cylindrical(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode tokens into cylindrical field coordinates.
        
        Sequential injection using golden spiral:
        - θ = position * 2π/φ (golden angle)
        - ln(r+1) = Lévy shock determines depth
        - mass = scaled token ID
        """
        seq_len = token_ids.shape[0]
        
        # Golden angle spiral for theta
        positions = torch.arange(seq_len).float()
        theta = positions * 2 * math.pi / self.phi
        theta = theta % (2 * math.pi)
        
        # Lévy shocks for radial positions (simple approximation)
        # Mix Gaussian and Cauchy for stability
        weight = (2 - self.phi) / (2 - 1)
        gaussian = torch.randn(seq_len)
        u = torch.rand(seq_len)
        cauchy = torch.tan(math.pi * (u - 0.5))
        levy_shocks = weight * gaussian + (1 - weight) * cauchy * 0.2
        ln_r = torch.log(1 + 0.1 * positions + torch.abs(levy_shocks) * 0.3)
        
        # Z starts at 0
        z = torch.zeros_like(theta)
        
        # Stack into cylindrical coordinates
        coordinates = torch.stack([ln_r, theta, z], dim=1)
        
        # Semantic masses based on token values
        # Scale to reasonable range and ensure non-zero
        masses = (token_ids.float() / self.vocab_size * 0.9 + 0.1) * ln_r
        
        return coordinates, masses
    
    def compute_forces(self, coords: torch.Tensor, masses: torch.Tensor) -> torch.Tensor:
        """Compute repulsive forces between tokens"""
        n_tokens = coords.shape[0]
        
        # Extract components
        ln_r = coords[:, 0]
        theta = coords[:, 1]
        
        # Convert to Cartesian for distance calculation
        x = torch.exp(ln_r) * torch.cos(theta)
        y = torch.exp(ln_r) * torch.sin(theta)
        
        # Compute forces
        forces = torch.zeros_like(coords)
        
        # Pairwise distances in Cartesian
        x_i = x.unsqueeze(1)  # [n, 1]
        y_i = y.unsqueeze(1)  # [n, 1]
        x_j = x.unsqueeze(0)  # [1, n]
        y_j = y.unsqueeze(0)  # [1, n]
        
        dx = x_i - x_j  # [n, n]
        dy = y_i - y_j  # [n, n]
        
        # Squared distance
        d_sq = dx**2 + dy**2 + 1e-8  # Avoid division by zero
        
        # Force magnitude
        force_mag = self.field_strength / torch.sqrt(d_sq)
        
        # No self-interaction
        force_mag = force_mag * (1 - torch.eye(n_tokens))
        
        # Components in cylindrical coordinates
        r_i = torch.exp(ln_r).unsqueeze(1)  # [n, 1]
        
        # Radial force
        F_r = torch.sum(force_mag * (dx * x_i + dy * y_i) / r_i, dim=1)
        
        # Angular force
        F_theta = torch.sum(force_mag * (dx * y_i - dy * x_i) / (r_i**2), dim=1)
        
        # Assemble forces
        forces[:, 0] = F_r
        forces[:, 1] = F_theta
        
        # Apply boundary force for radial component
        too_far = ln_r > math.log(self.phi**5)
        forces[too_far, 0] -= (ln_r[too_far] - math.log(self.phi**5))
        
        return forces
    
    def generate_levy_jump(self, n: int = 1) -> torch.Tensor:
        """Generate Lévy jump with α=φ"""
        # Mixture of Gaussian and Cauchy
        weight = (2 - self.phi) / (2 - 1)  # Linear interpolation
        
        gaussian = torch.randn(n)
        u = torch.rand(n)
        cauchy = torch.tan(np.pi * (u - 0.5))
        
        # Mix with scaling
        jump = weight * gaussian + (1 - weight) * cauchy * 0.5
        
        # Keep reasonable range
        return torch.clamp(jump, -3, 3)
    
    def run_text_evolution(self, text: str, num_tokens: int = 32, steps: int = 60, 
                          integration_scheme: str = 'verlet') -> Dict:
        """Run field evolution with text tokens"""
        # Encode text to token IDs
        token_ids = self.encode_text(text, max_tokens=num_tokens)
        num_tokens = len(token_ids)
        
        # Encode to cylindrical coordinates
        coords, masses = self.encode_to_cylindrical(token_ids)
        
        # Initialize tracking
        frozen = torch.zeros(num_tokens, dtype=torch.bool)
        z_rotor = 0.0
        
        # History for animation
        theta_frames = [coords[:, 1].clone()]
        ln_r_frames = [coords[:, 0].clone()]
        frozen_frames = [frozen.clone()]
        jump_events = []
        coherence_history = []
        
        # Initial coherence
        delta_theta = coords[:, 1].unsqueeze(0) - coords[:, 1].unsqueeze(1)
        coherence = torch.cos(delta_theta).abs().mean().item()
        coherence_history.append(coherence)
        
        # Evolution loop
        for step in range(steps):
            # Update Z-rotor
            z_rotor = (z_rotor + Z_STEP) % (2 * math.pi)
            
            # Gate active tokens (only process tokens close to rotor angle)
            dtheta_rotor = torch.remainder(coords[:, 1] - z_rotor + math.pi, 2*math.pi) - math.pi
            active = (~frozen) & (torch.abs(dtheta_rotor) < SIGMA_GATE)
            
            # Compute forces
            forces = self.compute_forces(coords, masses)
            
            # Compute velocities (F = ma)
            velocities = forces / (masses.unsqueeze(1) + 1e-8)
            
            # Apply integration scheme
            if integration_scheme == 'euler':
                # Simple Euler step
                coords[active] = coords[active] + velocities[active] * DT
                
            elif integration_scheme == 'heun':
                # Heun's method (predictor-corrector)
                # Predictor step
                pred_coords = coords.clone()
                pred_coords[active] = coords[active] + velocities[active] * DT
                
                # Compute forces at predicted position
                pred_forces = self.compute_forces(pred_coords, masses)
                pred_velocities = pred_forces / (masses.unsqueeze(1) + 1e-8)
                
                # Corrector step
                coords[active] = coords[active] + 0.5 * DT * (velocities[active] + pred_velocities[active])
                
            elif integration_scheme == 'verlet':
                # Velocity Verlet (better energy conservation)
                # Position update
                coords[active] = coords[active] + velocities[active] * DT + 0.5 * forces[active] / (masses[active].unsqueeze(1) + 1e-8) * DT**2
                
                # Recompute forces at new positions
                new_forces = self.compute_forces(coords, masses)
                
                # Velocity update
                active_indices = torch.where(active)[0]
                velocities[active_indices] = velocities[active_indices] + 0.5 * DT * (
                    forces[active_indices] + new_forces[active_indices]
                ) / (masses[active_indices].unsqueeze(1) + 1e-8)
            
            # Update Z coordinate to current rotor
            coords[:, 2] = z_rotor
            
            # Check for crystallization (v ≈ 0)
            small_force = (torch.abs(forces[:, 0]) < EPS_FREEZE) & (torch.abs(forces[:, 1]) < EPS_FREEZE) & active
            frozen[small_force] = True
            
            # Check for tachyonic jumps (v > φ)
            # Use torch.norm for numerical stability
            v = torch.stack([
                velocities[:, 0],
                velocities[:, 1] * torch.exp(coords[:, 0].clamp(-20, 20))  # Convert to arc length, clamp for stability
            ], dim=1)
            v_total = torch.norm(v, dim=1)
            
            # Catch any NaNs and replace with zeros
            v_total = torch.nan_to_num(v_total, nan=0.0, posinf=self.phi, neginf=0.0)
            
            tunnel_mask = (v_total > self.phi) & active & (~frozen)
            
            if tunnel_mask.any():
                # Record jump events
                jump_indices = torch.where(tunnel_mask)[0]
                for idx in jump_indices:
                    jump_events.append((step, idx.item()))
                
                # Phase flip
                coords[tunnel_mask, 1] = torch.remainder(coords[tunnel_mask, 1] + math.pi, 2*math.pi)
                
                # Lévy jumps for radial position
                levy_jumps = self.generate_levy_jump(tunnel_mask.sum())
                coords[tunnel_mask, 0] = torch.clamp(coords[tunnel_mask, 0] + levy_jumps, min=0)
            
            # Compute coherence
            delta_theta = coords[:, 1].unsqueeze(0) - coords[:, 1].unsqueeze(1)
            coherence = torch.cos(delta_theta).abs().mean().item()
            coherence_history.append(coherence)
            
            # Record history
            theta_frames.append(coords[:, 1].clone())
            ln_r_frames.append(coords[:, 0].clone())
            frozen_frames.append(frozen.clone())
            
            # Check for early convergence
            if frozen.all():
                break
        
        # Return animation data
        return {
            'token_ids': token_ids,
            'tokens': [self.tokenizer.decode([int(t)]) if t > 0 else "" for t in token_ids],
            'theta': theta_frames,
            'ln_r': ln_r_frames,
            'frozen': frozen_frames,
            'jumps': jump_events,
            'coherence': coherence_history,
            'steps': len(theta_frames)
        }
    
    def create_text_animation(self, frame_data: Dict, save_path: Optional[str] = None) -> str:
        """Create animation of text field evolution"""
        if save_path is None:
            # Generate filename from first few tokens
            text_sample = ''.join(frame_data['tokens'][:3]).replace(' ', '_')
            if len(text_sample) > 20:
                text_sample = text_sample[:20]
            save_path = f"text_animations/text_field_{text_sample}.gif"
        
        token_ids = frame_data['token_ids']
        tokens = frame_data['tokens']
        theta_frames = frame_data['theta']
        ln_r_frames = frame_data['ln_r']
        frozen_frames = frame_data['frozen']
        jump_events = frame_data['jumps']
        coherence_history = frame_data['coherence']
        steps = frame_data['steps']
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
        
        # Phase space plot (unit circle)
        scat = ax1.scatter([], [], c=[], cmap='coolwarm', s=100, alpha=0.8)
        ax1.set_xlim(-1.2, 1.2)
        ax1.set_ylim(-1.2, 1.2)
        ax1.set_title("Symbolic Token Weave (Ψ Alignment)")
        ax1.grid(True)
        ax1.set_aspect('equal')
        
        # Add unit circle
        theta_circle = np.linspace(0, 2*np.pi, 100)
        ax1.plot(np.cos(theta_circle), np.sin(theta_circle), 'k--', alpha=0.3)
        
        # Coherence plot
        ax2.set_xlim(0, steps)
        ax2.set_ylim(0, 1)
        ax2.set_title("Ψ Coherence")
        ax2.set_xlabel("Evolution Step")
        ax2.set_ylabel("Coherence")
        ax2.grid(True)
        line, = ax2.plot([], [], 'r-', linewidth=2)
        
        # Text elements for tokens
        token_texts = []
        for i in range(len(token_ids)):
            token = tokens[i]
            if token:  # Skip empty/padding tokens
                text = ax1.text(0, 0, token, fontsize=9, ha='center', va='center', 
                              bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.7))
                token_texts.append(text)
            else:
                token_texts.append(None)
        
        # Step counter
        step_text = ax1.text(0.05, 0.95, "", transform=ax1.transAxes,
                           fontsize=12, verticalalignment='top')
        
        def init():
            scat.set_offsets(np.zeros((0, 2)))
            scat.set_array(np.array([]))
            line.set_data([], [])
            step_text.set_text("")
            for text in token_texts:
                if text:
                    text.set_position((-100, -100))  # Move off-screen
            return [scat, line, step_text] + [text for text in token_texts if text]
        
        def update(frame):
            # Update phase space plot
            theta = theta_frames[frame]
            ln_r = ln_r_frames[frame]
            frozen = frozen_frames[frame]
            
            # Convert to Cartesian
            x = torch.cos(theta)
            y = torch.sin(theta)
            
            # Get valid tokens (non-padding)
            valid_mask = token_ids > 0
            valid_x = x[valid_mask]
            valid_y = y[valid_mask]
            valid_frozen = frozen[valid_mask]
            
            # Color by frozen state
            colors = valid_frozen.float()
            
            # Update scatter plot
            offsets = torch.stack([valid_x, valid_y], dim=1).numpy()
            scat.set_offsets(offsets)
            scat.set_array(colors)
            
            # Update token text positions
            for i, (is_valid, text) in enumerate(zip(valid_mask, token_texts)):
                if is_valid and text:
                    # Check for finite values
                    pos_x = x[i].item()
                    pos_y = y[i].item()
                    
                    if not (np.isfinite(pos_x) and np.isfinite(pos_y)):
                        # Use unit circle position if NaN
                        pos_x = np.cos(theta[i].item())
                        pos_y = np.sin(theta[i].item())
                    
                    text.set_position((pos_x, pos_y))
                    
                    # Highlight based on state
                    if frozen[i]:
                        text.set_bbox(dict(boxstyle="round,pad=0.2", fc="lightgreen", alpha=0.9))
                    else:
                        text.set_bbox(dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.7))
            
            # Update coherence plot
            line.set_data(range(frame+1), coherence_history[:frame+1])
            
            # Update step counter
            step_text.set_text(f"Step: {frame}")
            
            # Highlight tachyonic jumps that occurred at this frame
            frame_jumps = [j for j in jump_events if j[0] == frame]
            if frame_jumps:
                jump_indices = [j[1] for j in frame_jumps]
                for idx in jump_indices:
                    if token_texts[idx]:
                        token_texts[idx].set_bbox(dict(boxstyle="round,pad=0.2", fc="red", alpha=0.9))
            
            return [scat, line, step_text] + [text for text in token_texts if text]
        
        # Create animation
        ani = animation.FuncAnimation(fig, update, frames=range(steps),
                                    init_func=init, blit=True, interval=200)
        
        # Save animation
        ani.save(save_path, writer='pillow', fps=8)
        plt.close()
        
        print(f"Text animation saved to {save_path}")
        return save_path


class DummyTokenizer:
    """Simple tokenizer for when transformers package is not available"""
    def __init__(self):
        pass
    
    def encode(self, text, add_special_tokens=True):
        """Convert text to token IDs (simple character-level)"""
        # Simple character-level tokenization
        token_ids = [ord(c) % 30000 for c in text]
        if add_special_tokens:
            token_ids = [101] + token_ids + [102]  # [CLS] and [SEP] equivalents
        return token_ids
    
    def decode(self, token_ids):
        """Convert token IDs back to text"""
        if isinstance(token_ids, list) and len(token_ids) == 1:
            token_id = token_ids[0]
            if token_id == 0:  # Padding
                return ""
            elif token_id == 101:  # [CLS]
                return "[CLS]"
            elif token_id == 102:  # [SEP]
                return "[SEP]"
            else:
                # Try to convert back to character
                try:
                    return chr(token_id % 128)  # Map back to ASCII range
                except:
                    return "?"
        return "".join([self.decode([t]) for t in token_ids])


def main():
    """Create text-based field animations"""
    print("=== TACHYONIC TEXT FIELD ANIMATION ===")
    print(f"Golden ratio φ = {PHI}")
    
    # Initialize field
    field = TachyonicTextField()
    
    # Run with example texts
    sample_texts = [
        "Why do leaves change color in the fall?",
        "The quantum field theory describes fundamental particles",
        "Golden ratio patterns appear throughout nature"
    ]
    
    # Run for different integration schemes
    for scheme in ['euler', 'heun', 'verlet']:
        print(f"\nRunning with {scheme} integration...")
        
        for text in sample_texts:
            print(f"Processing text: '{text[:20]}...'")
            frame_data = field.run_text_evolution(
                text, 
                num_tokens=32, 
                steps=60, 
                integration_scheme=scheme
            )
            
            save_path = f"text_animations/{scheme}_{text[:10].replace(' ', '_')}.gif"
            field.create_text_animation(frame_data, save_path)
    
    print("\n✨ Text animations complete! ✨")

if __name__ == "__main__":
    main()