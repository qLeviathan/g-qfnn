import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import math

# Define constants based on golden ratio
PHI = (1 + np.sqrt(5)) / 2
DT = PHI ** (-2)
SIGMA_GATE = np.pi / PHI
EPS_FREEZE = PHI ** (-3)
Z_STEP = 2 * np.pi / (PHI ** 3)

class SimpleTextField:
    """Simple implementation of text field with tachyonic physics"""
    def __init__(self):
        # Try to import tokenizer
        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            print("Using BERT tokenizer")
        except:
            print("Using simple character tokenizer")
            self.tokenizer = SimpleTokenizer()
        
        # Create output directory
        os.makedirs("simple_animations", exist_ok=True)
    
    def encode_text(self, text, max_tokens=16):
        """Encode text to token IDs and tokens"""
        if hasattr(self.tokenizer, 'encode'):
            token_ids = self.tokenizer.encode(text, add_special_tokens=True)
            token_ids = token_ids[:max_tokens]  # Truncate if too long
            
            # Pad if too short
            if len(token_ids) < max_tokens:
                token_ids = token_ids + [0] * (max_tokens - len(token_ids))
                
            # Get token strings
            tokens = []
            for tid in token_ids:
                if tid == 0:
                    tokens.append("")
                else:
                    tokens.append(self.tokenizer.decode([tid]))
        else:
            # Character-level tokenization
            chars = list(text[:max_tokens])
            # Pad if too short
            if len(chars) < max_tokens:
                chars = chars + [""] * (max_tokens - len(chars))
            token_ids = [ord(c) if c else 0 for c in chars]
            tokens = chars
        
        return torch.tensor(token_ids), tokens
    
    def run_evolution(self, text, steps=60):
        """Run simplified field evolution on text"""
        # Encode text
        token_ids, tokens = self.encode_text(text)
        num_tokens = len(token_ids)
        
        # Only use non-empty tokens
        valid_mask = [t != "" for t in tokens]
        valid_tokens = [t for t, v in zip(tokens, valid_mask) if v]
        valid_ids = token_ids[valid_mask]
        
        # Initialize positions on unit circle with golden angle spacing
        num_valid = len(valid_tokens)
        thetas = [i * 2 * np.pi / PHI for i in range(num_valid)]
        
        # Token state
        positions = []  # Will store (x, y) for each token at each step
        frozen = [False] * num_valid
        jumps = []  # Will store (step, token_idx) for jumps
        
        # Initial positions
        x = [np.cos(t) for t in thetas]
        y = [np.sin(t) for t in thetas]
        positions.append(list(zip(x, y)))
        
        # Coherence calculation
        coherence = []
        initial_coherence = self._calc_coherence(thetas)
        coherence.append(initial_coherence)
        
        # Evolution loop
        for step in range(steps):
            # Phase angle for this step
            phase = step * Z_STEP % (2 * np.pi)
            
            # New positions will be calculated
            new_x = x.copy()
            new_y = y.copy()
            new_thetas = thetas.copy()
            
            # Apply field physics to each token
            for i in range(num_valid):
                if frozen[i]:
                    continue
                
                # Active gate (only process tokens close to current phase)
                dtheta = (thetas[i] - phase + np.pi) % (2 * np.pi) - np.pi
                if abs(dtheta) > SIGMA_GATE:
                    continue
                
                # Calculate repulsion forces from other tokens
                fx, fy = 0, 0
                for j in range(num_valid):
                    if i == j:
                        continue
                    
                    # Distance between tokens
                    dx = x[i] - x[j]
                    dy = y[i] - y[j]
                    dist = np.sqrt(dx*dx + dy*dy) + 1e-6  # Avoid division by zero
                    
                    # Repulsive force (inverse distance)
                    force = 1.0 / dist
                    
                    # Add to total force
                    fx += force * dx / dist
                    fy += force * dy / dist
                
                # Update position (simple Euler step)
                new_x[i] += fx * DT
                new_y[i] += fy * DT
                
                # Normalize to keep on unit circle
                norm = np.sqrt(new_x[i]*new_x[i] + new_y[i]*new_y[i])
                new_x[i] /= norm
                new_y[i] /= norm
                
                # Update theta
                new_thetas[i] = np.arctan2(new_y[i], new_x[i]) % (2 * np.pi)
                
                # Calculate velocity
                vx = (new_x[i] - x[i]) / DT
                vy = (new_y[i] - y[i]) / DT
                velocity = np.sqrt(vx*vx + vy*vy)
                
                # Check for crystallization (v ≈ 0)
                if velocity < EPS_FREEZE:
                    frozen[i] = True
                    
                # Check for tachyonic jumps (v > φ)
                elif velocity > PHI:
                    jumps.append((step, i))
                    
                    # Phase flip
                    new_thetas[i] = (new_thetas[i] + np.pi) % (2 * np.pi)
                    new_x[i] = np.cos(new_thetas[i])
                    new_y[i] = np.sin(new_thetas[i])
            
            # Update positions
            x = new_x
            y = new_y
            thetas = new_thetas
            
            # Store new positions
            positions.append(list(zip(x, y)))
            
            # Calculate coherence
            step_coherence = self._calc_coherence(thetas)
            coherence.append(step_coherence)
        
        # Return simulation results
        return {
            'tokens': valid_tokens,
            'positions': positions,
            'frozen': frozen,
            'jumps': jumps,
            'coherence': coherence,
            'steps': steps
        }
    
    def _calc_coherence(self, thetas):
        """Calculate phase coherence between tokens"""
        n = len(thetas)
        if n <= 1:
            return 1.0
        
        coherence_sum = 0
        for i in range(n):
            for j in range(i+1, n):
                coherence_sum += np.cos(thetas[i] - thetas[j])
        
        # Normalize
        return abs(coherence_sum) / (n * (n-1) / 2)
    
    def create_animation(self, results, save_path=None):
        """Create animation of the text field evolution"""
        tokens = results['tokens']
        positions = results['positions']
        frozen = results['frozen']
        jumps = results['jumps']
        coherence = results['coherence']
        steps = results['steps']
        
        if save_path is None:
            # Create filename from text
            text_sample = ''.join(tokens[:3]).replace(' ', '_')
            if len(text_sample) > 20:
                text_sample = text_sample[:20]
            save_path = f"simple_animations/text_{text_sample}.gif"
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        # Phase space plot (unit circle)
        ax1.set_xlim(-1.5, 1.5)
        ax1.set_ylim(-1.5, 1.5)
        ax1.set_title("Token Phase Space")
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
        for _ in range(len(tokens)):
            text = ax1.text(0, 0, "", fontsize=10, ha='center', va='center', 
                          bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.7))
            token_texts.append(text)
        
        # Step counter
        step_text = ax1.text(0.05, 0.95, "", transform=ax1.transAxes,
                          fontsize=12, verticalalignment='top')
        
        def init():
            line.set_data([], [])
            step_text.set_text("")
            for text in token_texts:
                text.set_position((-100, -100))  # Move off-screen
                text.set_text("")
            return [line, step_text] + token_texts
        
        def update(frame):
            # Update token positions
            for i, (token, text) in enumerate(zip(tokens, token_texts)):
                x, y = positions[frame][i]
                text.set_position((x, y))
                text.set_text(token)
                
                # Color based on state
                if frame > 0 and frozen[i]:
                    text.set_bbox(dict(boxstyle="round,pad=0.2", fc="lightgreen", alpha=0.9))
                else:
                    text.set_bbox(dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.7))
            
            # Update coherence plot
            line.set_data(range(frame+1), coherence[:frame+1])
            
            # Update step counter
            step_text.set_text(f"Step: {frame}")
            
            # Highlight jumps
            frame_jumps = [j for j in jumps if j[0] == frame]
            for _, idx in frame_jumps:
                token_texts[idx].set_bbox(dict(boxstyle="round,pad=0.2", fc="red", alpha=0.9))
            
            return [line, step_text] + token_texts
        
        # Create animation
        ani = animation.FuncAnimation(
            fig, update, frames=range(min(steps+1, len(positions))),
            init_func=init, blit=True, interval=200
        )
        
        # Save animation
        ani.save(save_path, writer='pillow', fps=8)
        plt.close()
        
        print(f"Animation saved to {save_path}")
        return save_path


class SimpleTokenizer:
    """Very simple character-level tokenizer"""
    def __init__(self):
        pass
    
    def encode(self, text, add_special_tokens=True):
        """Convert text to character codes"""
        if add_special_tokens:
            return [101] + [ord(c) for c in text] + [102]
        return [ord(c) for c in text]
    
    def decode(self, ids):
        """Convert character codes back to text"""
        if isinstance(ids, list) and len(ids) == 1:
            if ids[0] == 101:
                return "[CLS]"
            elif ids[0] == 102:
                return "[SEP]"
            else:
                return chr(ids[0])
        return "".join([chr(i) if i > 0 else "" for i in ids])


def main():
    """Run text field animations"""
    print("=== SIMPLE TEXT FIELD ANIMATION ===")
    print(f"Golden ratio φ = {PHI}")
    
    # Initialize field
    field = SimpleTextField()
    
    # Run with example texts
    sample_texts = [
        "Why do leaves change color in the fall?",
        "The quantum field theory describes fundamental particles",
        "Golden ratio patterns appear throughout nature"
    ]
    
    for text in sample_texts:
        print(f"\nProcessing text: '{text[:20]}...'")
        results = field.run_evolution(text, steps=60)
        field.create_animation(results)
    
    print("\n✨ Text animations complete! ✨")

if __name__ == "__main__":
    main()