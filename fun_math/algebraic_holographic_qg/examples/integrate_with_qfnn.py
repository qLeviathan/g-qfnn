"""
Integration Example: Algebraic Holographic QG + Log-Cylindrical QFNN

Demonstrates how to connect:
1. Algebraic holographic quantum gravity (this module)
2. Existing log-cylindrical quantum field neural networks

Key bridge: Both use log-cylindrical coordinates and φ-based dynamics

Strategy:
- Token embeddings → Zeckendorf integers
- Log-cylindrical positions → AdS bulk coordinates
- Hebbian updates → Holographic RG flow
- Field collapse → Boundary measurement
"""

import sys
import os

# Add parent directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../core'))

import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import algebraic holographic QG
from phi_algebra import PhiNumber, phi_calc
from zeckendorf_ops import ZeckendorfCodec, TachyonicCascade
from ads_cft_correspondence import HolographicDictionary, CFTOperator
from quantum_gravity_field import AlgebraicHolographicQG, QuantumGravityState

# Import existing QFNN (if available)
try:
    from fun_math.gwave_core import GwaveCore
    GWAVE_AVAILABLE = True
except ImportError:
    GWAVE_AVAILABLE = False
    print("Warning: GwaveCore not available, using standalone mode")


class ZeckendorfTokenEmbedding:
    """
    Token embedding using Zeckendorf representation

    Maps token ID → Zeckendorf integer → log-cylindrical coordinates

    This bridges discrete tokens (language) with continuous geometry (physics)
    """

    def __init__(self, vocab_size: int = 1000, embedding_dim: int = 64):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        self.codec = ZeckendorfCodec()
        self.dictionary = HolographicDictionary()
        self.phi = (1 + np.sqrt(5)) / 2

        # Precompute Zeckendorf embeddings
        self._build_embedding_table()

    def _build_embedding_table(self):
        """Build lookup table: token_id → (ln_r, θ, z)"""
        self.embeddings = torch.zeros((self.vocab_size, 3))

        for token_id in range(self.vocab_size):
            # Map token to Zeckendorf integer
            zeck_n = token_id + 1  # Avoid zero

            # Get holographic bulk coordinates
            operator = CFTOperator(zeck_n)
            bulk = self.dictionary.boundary_to_bulk(operator)

            # Store as (ln_r, θ, z)
            self.embeddings[token_id, 0] = np.log(bulk['r'] + 1e-6)  # ln_r
            self.embeddings[token_id, 1] = bulk['theta']              # θ
            self.embeddings[token_id, 2] = bulk['z']                  # z

    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Embed tokens into log-cylindrical space

        Args:
            token_ids: (batch, seq_len) tensor of token IDs

        Returns:
            embeddings: (batch, seq_len, 3) tensor of (ln_r, θ, z)
        """
        return self.embeddings[token_ids]

    def decode(self, coordinates: torch.Tensor) -> torch.Tensor:
        """
        Inverse: log-cylindrical coordinates → token IDs

        Args:
            coordinates: (batch, seq_len, 3) tensor of (ln_r, θ, z)

        Returns:
            token_ids: (batch, seq_len) tensor
        """
        batch_size, seq_len, _ = coordinates.shape
        token_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)

        for b in range(batch_size):
            for s in range(seq_len):
                ln_r, theta, z = coordinates[b, s]
                r = torch.exp(ln_r).item()

                # Find closest embedding
                distances = torch.sum((self.embeddings - coordinates[b, s])**2, dim=1)
                token_ids[b, s] = torch.argmin(distances)

        return token_ids


class HolographicQFNN:
    """
    Quantum Field Neural Network with holographic structure

    Combines:
    - Zeckendorf token embeddings (boundary operators)
    - Log-cylindrical field dynamics (bulk evolution)
    - Holographic RG flow (learning)
    """

    def __init__(self, vocab_size: int = 1000, max_tokens: int = 100):
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens

        # Algebraic holographic QG
        self.qg = AlgebraicHolographicQG()

        # Token embedding
        self.embedding = ZeckendorfTokenEmbedding(vocab_size)

        # Physics core (if available)
        if GWAVE_AVAILABLE:
            self.gwave = GwaveCore(max_tokens=max_tokens, field_dim=64)
        else:
            self.gwave = None

        self.phi = (1 + np.sqrt(5)) / 2

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: tokens → embeddings → field evolution → logits

        Args:
            token_ids: (batch, seq_len) token IDs

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = token_ids.shape

        # 1. Embed tokens in log-cylindrical space
        positions = self.embedding(token_ids)  # (batch, seq_len, 3)

        # 2. Field evolution
        if self.gwave is not None:
            # Use existing Gwave dynamics
            evolved_positions = self._evolve_with_gwave(positions)
        else:
            # Standalone holographic evolution
            evolved_positions = self._evolve_holographic(positions)

        # 3. Decode back to token space
        logits = self._compute_logits(evolved_positions)

        return logits

    def _evolve_with_gwave(self, positions: torch.Tensor) -> torch.Tensor:
        """Evolve using existing GwaveCore"""
        batch_size, seq_len, dim = positions.shape

        # Convert to numpy for GwaveCore
        pos_np = positions.detach().cpu().numpy()

        evolved_list = []
        for b in range(batch_size):
            # Set positions in GwaveCore
            self.gwave.active_tokens = seq_len
            self.gwave.positions[:seq_len] = pos_np[b]

            # Evolve one step
            for _ in range(3):  # Multiple substeps
                forces_ln_r, forces_theta, forces_z = self.gwave._compute_repulsive_forces()
                self.gwave.positions[:seq_len, 0] += self.gwave.dt * forces_ln_r[:seq_len]
                self.gwave.positions[:seq_len, 1] += self.gwave.dt * forces_theta[:seq_len]
                self.gwave.positions[:seq_len, 2] += self.gwave.dt * forces_z[:seq_len]

            evolved_list.append(self.gwave.positions[:seq_len].copy())

        return torch.tensor(np.array(evolved_list), dtype=torch.float32)

    def _evolve_holographic(self, positions: torch.Tensor) -> torch.Tensor:
        """Evolve using holographic RG flow (standalone)"""
        batch_size, seq_len, dim = positions.shape
        evolved = positions.clone()

        # Simple RG flow: move toward IR (decrease ln_r)
        dt = self.phi ** (-2)

        for b in range(batch_size):
            for s in range(seq_len):
                ln_r, theta, z = positions[b, s]

                # RG flow toward IR: d(ln_r)/dt = -β
                beta = 0.1  # Flow rate
                evolved[b, s, 0] = ln_r - dt * beta

                # Angular flow (golden angle rotation)
                evolved[b, s, 1] = (theta + dt * 2 * np.pi / (self.phi**3)) % (2 * np.pi)

        return evolved

    def _compute_logits(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Compute logits from evolved positions

        Uses distance to embedding table (nearest neighbor in log-cylindrical space)
        """
        batch_size, seq_len, _ = positions.shape
        logits = torch.zeros((batch_size, seq_len, self.vocab_size))

        for b in range(batch_size):
            for s in range(seq_len):
                # Compute distances to all vocabulary embeddings
                pos = positions[b, s]  # (3,)
                distances = torch.sum((self.embedding.embeddings - pos)**2, dim=1)  # (vocab_size,)

                # Convert to logits (negative distance = higher probability)
                temperature = 0.1
                logits[b, s] = -distances / temperature

        return logits


def demo_integration():
    """Demonstrate integration of algebraic holographic QG with QFNN"""
    print("Algebraic Holographic QG + QFNN Integration Demo")
    print("=" * 70)

    # 1. Create model
    print("\n1. Initializing Holographic QFNN...")
    vocab_size = 100
    model = HolographicQFNN(vocab_size=vocab_size, max_tokens=20)
    print(f"   Vocabulary size: {vocab_size}")
    print(f"   Using GwaveCore: {GWAVE_AVAILABLE}")

    # 2. Create sample input
    print("\n2. Creating sample input...")
    batch_size, seq_len = 2, 10
    token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    print(f"   Input shape: {token_ids.shape}")
    print(f"   Sample tokens: {token_ids[0, :5].tolist()}")

    # 3. Forward pass
    print("\n3. Running forward pass...")
    logits = model.forward(token_ids)
    print(f"   Output shape: {logits.shape}")

    # Get predictions
    predicted_ids = torch.argmax(logits, dim=-1)
    print(f"   Predicted tokens: {predicted_ids[0, :5].tolist()}")

    # 4. Analyze holographic structure
    print("\n4. Analyzing holographic structure...")
    embeddings = model.embedding(token_ids[0])  # First sequence
    print("   Token embeddings (ln_r, θ, z):")
    for i in range(min(5, seq_len)):
        ln_r, theta, z = embeddings[i]
        print(f"     Token {token_ids[0, i].item():3d}: "
              f"({ln_r:.3f}, {theta:.3f}, {z:.3f})")

    # 5. Visualize in 3D
    print("\n5. Creating 3D visualization...")
    visualize_holographic_embedding(model.embedding, num_samples=50)

    # 6. Demonstrate quantum gravity operations
    print("\n6. Demonstrating quantum gravity operations...")
    qg = AlgebraicHolographicQG()

    # Create superposition of token states
    sample_tokens = token_ids[0, :4].tolist()
    sample_tokens = [t+1 for t in sample_tokens]  # Zeckendorf needs positive integers

    print(f"   Creating superposition of tokens: {sample_tokens}")
    state = qg.create_superposition(sample_tokens)
    print(f"   State entropy: {state.entanglement_entropy():.4f}")

    # Evolve
    trajectory = qg.evolve(state, time=0.5, num_steps=3)
    print(f"   Evolved {len(trajectory)-1} steps")

    # Measure
    measured_n, collapsed = qg.measurement.measure(trajectory[-1])
    print(f"   Measured token: {measured_n} (collapsed)")

    print("\n" + "=" * 70)
    print("Integration demo complete!")
    print("\nKey insights:")
    print("  • Tokens embed as Zeckendorf integers in AdS bulk")
    print("  • Log-cylindrical coordinates naturally holographic")
    print("  • Field evolution = RG flow = learning")
    print("  • Measurement uses Z[φ] norm (no complex numbers!)")
    print("  • φ emerges from both algebra AND geometry")


def visualize_holographic_embedding(embedding: ZeckendorfTokenEmbedding, num_samples: int = 50):
    """Visualize token embeddings in log-cylindrical space"""
    fig = plt.figure(figsize=(12, 5))

    # Plot 1: Log-cylindrical coordinates
    ax1 = fig.add_subplot(121, projection='3d')

    sample_ids = torch.linspace(0, embedding.vocab_size-1, num_samples, dtype=torch.long)
    coords = embedding(sample_ids).numpy()

    ln_r = coords[:, 0]
    theta = coords[:, 1]
    z = coords[:, 2]

    # Convert to Cartesian for visualization
    r = np.exp(ln_r)
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    scatter = ax1.scatter(x, y, z, c=sample_ids, cmap='viridis', s=50)
    ax1.set_xlabel('X (r cos θ)')
    ax1.set_ylabel('Y (r sin θ)')
    ax1.set_zlabel('Z')
    ax1.set_title('Token Embeddings in Log-Cylindrical Space')
    plt.colorbar(scatter, ax=ax1, label='Token ID')

    # Plot 2: Radial-Angular distribution
    ax2 = fig.add_subplot(122, projection='polar')
    ax2.scatter(theta, r, c=sample_ids, cmap='viridis', s=50, alpha=0.6)
    ax2.set_title('Radial-Angular Distribution')

    plt.tight_layout()
    plt.savefig('holographic_embedding_visualization.png', dpi=150)
    print("   Saved visualization to: holographic_embedding_visualization.png")
    plt.close()


if __name__ == "__main__":
    demo_integration()
