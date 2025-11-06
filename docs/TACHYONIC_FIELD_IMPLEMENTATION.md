# Tachyonic Field Tensor Engine Documentation

This document provides comprehensive technical documentation for the Tachyonic Field implementation, focusing on the `PhiFieldCore.py` implementation with its triple-parallel evolution and N-position relative tensoring approach.

## Table of Contents

1. [Core Architecture](#core-architecture)
2. [Mathematical Foundations](#mathematical-foundations)
3. [Implementation Details](#implementation-details)
4. [Evolution Dynamics](#evolution-dynamics)
5. [Visualization Capabilities](#visualization-capabilities)
6. [Usage Guide](#usage-guide)
7. [Future Extensions](#future-extensions)

## Core Architecture

The Tachyonic Field Tensor Engine implements a physics-first approach to neural computation, based on these key principles:

1. **Field-based computation** rather than weight-based neural networks
2. **Log-cylindrical coordinate system** for token representation
3. **Triple-parallel evolution** of dynamics
4. **N-position relative tensoring** for relational structures
5. **Tachyonic transitions** for escaping local minima
6. **Crystallization** for memory formation

The architecture replaces traditional transformer attention with direct physical dynamics, where tokens interact through field forces rather than learned weights.

### Key Components

- **Token Field**: Tokens exist in a 3D cylindrical space (ln_r, θ, z)
- **Phi Constants**: All parameters derived from the golden ratio φ
- **N-Position Kernel**: K_{ij} = φ^(-|i-j|) for relational structure
- **Force Calculator**: Computes repulsive forces between tokens
- **Hebbian Memory**: Persistent memory through phase crystallization
- **Tachyonic Detector**: Identifies superluminal events (v > φ)

## Mathematical Foundations

### Log-Cylindrical Coordinates

Tokens exist in a logarithmic-cylindrical space:
- **ln_r**: Logarithmic radial position (log-radius)
- **θ**: Angular position around the cylinder
- **z**: Position along the cylinder axis

This coordinate system provides:
- Numerical stability across many orders of magnitude
- Natural phi-resonance shells at ln_r = n·ln(φ)
- Efficient distance calculations in log-space

### N-Position Relative Tensor

The N-Position tensor K provides structured relationships between token positions:

```
K_{ij} = φ^(-|i-j|), K ∈ ℝ^(N×N)
```

This creates a power-law decay of relationships between tokens based on their positional distance, providing:
- Long-range context with diminishing influence
- Structured relational memory
- Golden ratio harmonics

### Phi-Derived Constants

All critical system parameters derive from the golden ratio φ:

| Constant | Value | Derivation | Purpose |
|----------|-------|------------|---------|
| φ | 1.618... | (1+√5)/2 | Golden ratio |
| DT | 0.382... | φ^(-2) | Time step |
| λ | 2.618... | φ^2 | Force cutoff |
| σ_gate | 1.944... | π/φ | Rotor half-width |
| ε_freeze | 0.236... | φ^(-3) | Crystallization threshold |
| Z_step | 1.49... | 2π/φ^3 | Rotor increment |

## Implementation Details

### Triple-Parallel Evolution

The system evolves through three parallel mechanisms:

1. **Repulsive Integration (∇_r)**:
   ```python
   F_i^{rep} = ∑_j K_{ij} · exp(-||x_i - x_j||/λ)
   ```
   Computes pairwise repulsive forces modulated by the K tensor and λ cutoff.

2. **Phase Modulation (∇_θ)**:
   ```python
   Δθ_i = -∇_θ V_{hebb}(θ_i - pitch_i)
   ```
   Hebbian phase memory creates gradient toward previously established phases.

3. **Lévy Sampling (α = φ)**:
   ```python
   Δℓ_i = Lévy(α = φ)
   ```
   Stochastic Lévy jumps with α = φ provide exploration capabilities.

### Integration Scheme

The system uses a Heun-Euler predictor-corrector integration scheme for stability:

1. **Predictor Step**:
   ```python
   x_pred = x + v * dt
   ```

2. **Force Recalculation**:
   ```python
   F_pred = compute_forces(x_pred)
   v_pred = F_pred / m
   ```

3. **Corrector Step**:
   ```python
   x_new = x + 0.5 * dt * (v + v_pred)
   ```

This provides O(dt³) global error and preserves energy monotonicity.

### Tachyonic Transition Rule

When a token's velocity exceeds φ:

1. **Phase Flip**:
   ```python
   θ_i → θ_i + π
   ```

2. **Lévy Jump**:
   ```python
   ln_r_i += Lévy(α = φ)
   ```

This allows tokens to escape local minima through superluminal tunneling.

### Crystallization

Tokens crystallize when forces drop below the threshold φ^(-3):

```python
if |F_i| < φ^(-3) and |v_i| < φ^(-3):
    frozen[i] = True
    add_to_memory_crystals(x_i)
```

Crystallized tokens form stable memory attractors that influence future evolution.

## Evolution Dynamics

### Field Initialization

1. Initialize tokens in log-cylindrical space
2. Arrange in golden spiral pattern (θ = i * 2π/φ)
3. Apply Lévy shocks for radial distribution
4. Set masses proportional to input token values

### Gating Mechanism

The z-rotor creates an angular gate that selectively activates tokens:

```python
z_rotor = (z_rotor + z_step) % (2*π)
dθ_rotor = (θ - z_rotor + π) % (2*π) - π
active = (~frozen) & (|dθ_rotor| < π/φ)
```

This creates sequential processing of tokens as the rotor sweeps around the cylinder.

### Field History

The system maintains history of:
- Token positions (ln_r, θ, z)
- Frozen states
- Coherence metrics
- Tachyonic events

This history enables visualization and analysis of field evolution.

## Visualization Capabilities

The implementation provides several visualization capabilities:

### Phase Space Plot

Shows tokens in 2D Cartesian projection:
- x = exp(ln_r) * cos(θ)
- y = exp(ln_r) * sin(θ)

Tokens are colored by their frozen state, with phi-shells marked as dashed circles.

### Log-Polar Plot

Shows tokens in log-polar coordinates:
- Radius = ln_r
- Angle = θ

This view clearly shows phi-resonance shells as horizontal lines.

### Coherence Plot

Tracks phase coherence over time:
- Coherence = |⟨exp(iθ)⟩|
- Higher values indicate more aligned phases

### Memory Crystals

Visualizes crystallized memory tokens:
- Position = (ln_r, θ)
- Color = crystal strength

## Usage Guide

### Basic Usage

```python
# Initialize field
field = PhiFieldCore(batch_size=1, seq_len=32)

# Create token IDs
token_ids = torch.arange(1, 33).unsqueeze(0)

# Inject tokens
field.inject_tokens(token_ids)

# Evolve field
results = field.evolve(steps=100)

# Visualize
field.visualize_field(save_path="phi_field_final.png")
field.create_animation(save_path="phi_field_evolution.gif")
```

### Customization Options

- **Batch Size**: Process multiple sequences in parallel
- **Field Dimensions**: Adjust sequence length and field dimensionality
- **Evolution Steps**: Control number of field evolution steps
- **Custom Visualizations**: Create domain-specific visualizations

## Future Extensions

1. **Sparse Implementations**:
   - Use spatial hashing for O(N) force computation
   - Barnes-Hut tree for O(N log N) long-range forces

2. **GPU Acceleration**:
   - Parallelize force computation
   - Batch token evolution

3. **Integration with Language Models**:
   - Token embedding
   - Output projection
   - Training framework

4. **Adaptive Time Steps**:
   - Larger time steps for initial spread
   - Fine-grained steps near crystallization

5. **Advanced Visualization**:
   - 3D interactive visualization
   - Field energy landscapes
   - Tachyonic event analysis

6. **Sparse Memory Crystals**:
   - Efficient storage of memory patterns
   - Locality-sensitive hashing
   - Hierarchical memory organization

---

## Technical Reference

### Key Constants

```python
PHI = (1 + np.sqrt(5)) / 2  # φ ≈ 1.618
DT = PHI ** (-2)            # ≈ 0.382
LAMBDA_CUTOFF = PHI ** 2    # ≈ 2.618
SIGMA_GATE = np.pi / PHI    # ≈ 1.944
EPS_FREEZE = PHI ** (-3)    # ≈ 0.236
Z_STEP = 2 * np.pi / (PHI ** 3)  # ≈ 1.49
```

### N-Position Kernel Generation

```python
def _build_position_kernel(N):
    i_indices = torch.arange(N).unsqueeze(0)
    j_indices = torch.arange(N).unsqueeze(1)
    position_differences = torch.abs(i_indices - j_indices)
    return PHI ** (-position_differences)
```

### Lévy Flight Generation

```python
def generate_levy_shocks(batch_size, seq_len, alpha=PHI):
    weight = (2 - alpha) / (2 - 1) if alpha < 2 else 0
    gaussian = torch.randn(batch_size, seq_len)
    uniform = torch.rand(batch_size, seq_len)
    cauchy = torch.tan(np.pi * (uniform - 0.5))
    levy = weight * gaussian + (1 - weight) * cauchy * 0.2
    return torch.clamp(levy, -3.0, 3.0)
```

### Coherence Calculation

```python
def _calculate_coherence():
    z = torch.exp(1j * theta)
    mean_z = torch.mean(z)
    return torch.abs(mean_z).item()
```