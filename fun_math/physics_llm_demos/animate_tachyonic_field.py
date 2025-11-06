import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
from ttest import PhysicsInformedNN

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2
DT = PHI ** (-2)

class AnimatedTachyonicField:
    """
    Create animated visualizations of tachyonic field dynamics
    """
    def __init__(self, tachyonic_threshold=PHI, integration_scheme='euler'):
        self.model = PhysicsInformedNN(hidden_dim=64)
        self.model.phi = tachyonic_threshold
        self.integration_scheme = integration_scheme
        
        # Make output directory
        os.makedirs("animations", exist_ok=True)
        
    def run_evolution(self, seq_len=100, steps=60):
        """Run field evolution and collect frame data"""
        # Initialize input (doesn't matter for visualization)
        x = torch.zeros(1, seq_len)
        
        # Track history
        theta_frames = []
        ln_r_frames = []
        frozen_frames = []
        jump_events = []
        
        # Run evolution with frame capture
        with torch.no_grad():
            # Initialize the system
            coords = self.model.cylindrical_coordinates(1, seq_len)
            masses = self.model.mass_scale * coords[..., 0]
            frozen = torch.zeros(1, seq_len, dtype=torch.bool)
            
            # Z-rotor
            z_rotor = 0.0
            
            # Record initial state
            theta_frames.append(coords[0, :, 1].clone())
            ln_r_frames.append(coords[0, :, 0].clone())
            frozen_frames.append(frozen[0].clone())
            
            # Evolution steps
            for step in range(steps):
                # Update rotor
                z_rotor = (z_rotor + 2 * np.pi / (PHI**3)) % (2 * np.pi)
                
                # Gate active tokens
                dtheta_rotor = torch.remainder(coords[..., 1] - z_rotor + np.pi, 2*np.pi) - np.pi
                active = (~frozen) & (torch.abs(dtheta_rotor) < np.pi/PHI)
                
                # Compute forces
                forces = self.model.compute_forces(coords)
                
                # Compute velocities
                velocities = forces / (masses.unsqueeze(-1) + 1e-8)
                
                # Update positions based on integration scheme
                if self.integration_scheme == 'euler':
                    # Simple Euler
                    for i in range(1):  # Batch size 1
                        active_indices = torch.where(active[i])[0]
                        if len(active_indices) > 0:
                            coords[i, active_indices] = coords[i, active_indices] + velocities[i, active_indices] * DT
                
                elif self.integration_scheme == 'heun':
                    # Heun's method (predictor-corrector)
                    pred_coords = coords.clone()
                    for i in range(1):  # Batch size 1
                        active_indices = torch.where(active[i])[0]
                        if len(active_indices) > 0:
                            pred_coords[i, active_indices] = coords[i, active_indices] + velocities[i, active_indices] * DT
                    
                    # Compute forces at predicted position
                    pred_forces = self.model.compute_forces(pred_coords)
                    pred_velocities = pred_forces / (masses.unsqueeze(-1) + 1e-8)
                    
                    # Corrector step
                    for i in range(1):  # Batch size 1
                        active_indices = torch.where(active[i])[0]
                        if len(active_indices) > 0:
                            coords[i, active_indices] = coords[i, active_indices] + 0.5 * DT * (
                                velocities[i, active_indices] + pred_velocities[i, active_indices]
                            )
                
                elif self.integration_scheme == 'verlet':
                    # Velocity Verlet (for better energy conservation)
                    # Step 1: Update positions using current velocities
                    for i in range(1):  # Batch size 1
                        active_indices = torch.where(active[i])[0]
                        if len(active_indices) > 0:
                            coords[i, active_indices] = coords[i, active_indices] + velocities[i, active_indices] * DT + 0.5 * forces[i, active_indices] / (masses[i, active_indices].unsqueeze(-1) + 1e-8) * DT**2
                    
                    # Step 2: Compute new forces at updated positions
                    new_forces = self.model.compute_forces(coords)
                    
                    # Step 3: Update velocities using average of old and new forces
                    for i in range(1):  # Batch size 1
                        active_indices = torch.where(active[i])[0]
                        if len(active_indices) > 0:
                            velocities[i, active_indices] = velocities[i, active_indices] + 0.5 * DT * (
                                forces[i, active_indices] + new_forces[i, active_indices]
                            ) / (masses[i, active_indices].unsqueeze(-1) + 1e-8)
                
                # Update z component to current rotor
                coords[..., 2] = z_rotor
                
                # Check for crystallization (v ≈ 0)
                small_force = (torch.abs(forces[..., 0]) < self.model.phi**(-3)) & (torch.abs(forces[..., 1]) < self.model.phi**(-3)) & active
                
                for i in range(1):  # Batch size 1
                    frozen[i, small_force[i]] = True
                
                # Check for tachyonic jumps (v > φ)
                # Use torch.norm for numerical stability
                v = torch.stack([
                    velocities[..., 0],
                    velocities[..., 1] * torch.exp(coords[..., 0].clamp(-20, 20))  # Arc length, clamp for stability
                ], dim=-1)
                v_total = torch.norm(v, dim=-1)
                
                # Catch any NaNs and replace with zeros
                v_total = torch.nan_to_num(v_total, nan=0.0, posinf=self.model.phi, neginf=0.0)
                
                tunnel_mask = (v_total > self.model.phi) & active & (~frozen)
                
                if tunnel_mask.any():
                    for i in range(1):  # Batch size 1
                        indices = torch.where(tunnel_mask[i])[0]
                        
                        if len(indices) > 0:
                            # Record jump events for animation
                            for idx in indices:
                                jump_events.append((step, idx.item()))
                            
                            # Phase flip
                            coords[i, indices, 1] = torch.remainder(coords[i, indices, 1] + np.pi, 2*np.pi)
                            
                            # Lévy jumps
                            levy_jumps = torch.randn(len(indices)) * PHI * 0.5
                            coords[i, indices, 0] = torch.clamp(coords[i, indices, 0] + levy_jumps, min=0)
                
                # Record frame data
                theta_frames.append(coords[0, :, 1].clone())
                ln_r_frames.append(coords[0, :, 0].clone())
                frozen_frames.append(frozen[0].clone())
        
        # Return animation data
        return {
            'theta': theta_frames,
            'ln_r': ln_r_frames,
            'frozen': frozen_frames,
            'jumps': jump_events,
            'steps': steps
        }
    
    def create_animation(self, frame_data, save_path=None):
        """Create animation of field evolution"""
        if save_path is None:
            save_path = f"animations/tachyonic_field_{self.integration_scheme}.gif"
        
        theta_frames = frame_data['theta']
        ln_r_frames = frame_data['ln_r']
        frozen_frames = frame_data['frozen']
        jump_events = frame_data['jumps']
        steps = frame_data['steps']
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Token phase space scatter (left plot)
        scat = ax1.scatter([], [], c=[], cmap='coolwarm', s=80, alpha=0.7)
        ax1.set_xlim(-1.2, 1.2)
        ax1.set_ylim(-1.2, 1.2)
        ax1.set_title("Tachyonic Field Token Phase Space")
        ax1.grid(True)
        
        # Log-cylindrical view (right plot)
        scat2 = ax2.scatter([], [], c=[], cmap='coolwarm', s=80, alpha=0.7)
        ax2.set_title("Log-Cylindrical Space (ln(r), θ)")
        ax2.grid(True)
        
        # Coherence metric tracking
        coherence_history = []
        for i in range(len(theta_frames)):
            delta_theta = theta_frames[i].unsqueeze(0) - theta_frames[i].unsqueeze(1)
            coherence = torch.cos(delta_theta).abs().mean().item()
            coherence_history.append(coherence)
        
        # Add coherence plot
        ax_coh = fig.add_axes([0.15, 0.05, 0.3, 0.2])
        line, = ax_coh.plot([], [], 'r-')
        ax_coh.set_xlim(0, steps)
        ax_coh.set_ylim(0, 1)
        ax_coh.set_title('Φ Coherence')
        ax_coh.grid(True)
        
        def init():
            scat.set_offsets(np.zeros((0, 2)))
            scat.set_array(np.array([]))
            scat2.set_offsets(np.zeros((0, 2)))
            scat2.set_array(np.array([]))
            line.set_data([], [])
            return scat, scat2, line
        
        def update(frame):
            # Update phase space plot
            theta = theta_frames[frame]
            ln_r = ln_r_frames[frame]
            frozen = frozen_frames[frame]
            
            # Convert to Cartesian
            x = torch.cos(theta)
            y = torch.sin(theta)
            offsets = torch.stack([x, y], dim=1).numpy()
            
            # Color by frozen state and radial position
            colors = frozen.float() + ln_r.clamp(0, 5)/5
            
            scat.set_offsets(offsets)
            scat.set_array(colors)
            
            # Update log-cylindrical plot
            offsets2 = torch.stack([theta, ln_r], dim=1).numpy()
            scat2.set_offsets(offsets2)
            scat2.set_array(colors)
            
            # Update coherence plot
            line.set_data(range(frame+1), coherence_history[:frame+1])
            
            # Highlight tachyonic jumps that occurred at this frame
            frame_jumps = [j for j in jump_events if j[0] == frame]
            if frame_jumps:
                jump_indices = [j[1] for j in frame_jumps]
                jump_x = x[jump_indices].numpy()
                jump_y = y[jump_indices].numpy()
                ax1.scatter(jump_x, jump_y, color='red', s=150, alpha=0.5, marker='*')
                
                jump_theta = theta[jump_indices].numpy()
                jump_r = ln_r[jump_indices].numpy()
                ax2.scatter(jump_theta, jump_r, color='red', s=150, alpha=0.5, marker='*')
            
            return scat, scat2, line
        
        # Create animation
        ani = animation.FuncAnimation(fig, update, frames=range(len(theta_frames)),
                                     init_func=init, blit=False, interval=100)
        
        # Save animation
        ani.save(save_path, writer='pillow', fps=10)
        plt.close()
        
        print(f"Animation saved to {save_path}")
        return save_path

def main():
    """Create animations with different integration schemes"""
    print("=== TACHYONIC FIELD ANIMATION ===")
    print(f"Golden ratio φ = {PHI}")
    
    # Test different integration schemes
    for scheme in ['euler', 'heun', 'verlet']:
        print(f"\nRunning {scheme} integration animation...")
        animator = AnimatedTachyonicField(integration_scheme=scheme)
        frame_data = animator.run_evolution(seq_len=100, steps=60)
        animator.create_animation(frame_data)
    
    # Test different tachyonic thresholds
    for threshold in [1.0, PHI, PHI**2]:
        print(f"\nRunning animation with tachyonic threshold φ={threshold:.3f}...")
        animator = AnimatedTachyonicField(tachyonic_threshold=threshold, integration_scheme='verlet')
        frame_data = animator.run_evolution(seq_len=100, steps=60)
        animator.create_animation(frame_data, 
                                 save_path=f"animations/tachyonic_threshold_{threshold:.3f}.gif")
    
    print("\n✨ Animations complete! ✨")

if __name__ == "__main__":
    main()