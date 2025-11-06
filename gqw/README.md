# Golden Quantum Wave (GQW)

A physics-based computational framework implementing relativistic field dynamics with phi-resonance shells for advanced sequence modeling and attractor formation.

## Core Principles

GQW replaces traditional neural network attention with a relativistic field theory based on the golden ratio (φ):

- **Log-cylindrical coordinate system** (ℓ=ln(r), θ, z) models token interactions in phase space
- **Phi-resonance shells** create stable attractors at ln(r) = n·ln(φ)
- **Tachyonic transitions** enable long-range connections when velocity exceeds φ
- **Angular inertia** tracks information flow through radial dimension
- **Crystallization** occurs when tokens reach equilibrium, creating stable memory structures

The framework is built on the golden ratio (φ = 1.618033...), which appears in multiple aspects of the dynamics:

- Timestep: DT = φ⁻² ≈ 0.382
- Tachyonic threshold: v > φ
- Lévy-stable distribution parameter: α = φ
- Angular gate width: σ = π/φ ≈ 1.944
- Rotor increment: Z_step = 2π/φ³ ≈ 1.49

## Implementation

The repository contains the following components:

- `core.py` - The foundational relativistic field simulator with phi-based dynamics
- `language_model.py` - Language modeling implementation using the GQW framework
- `resonance_tau.py` - Analysis of how phi-resonance evolves over tau cycles
- `phi_shell_injector.py` - Focused test for tracking phi-twist injection
- `tests.py` - Basic test suite for the core functionality

## Getting Started

### Installation

```bash
# Clone the repository
git clone https://github.com/username/gqw.git
cd gqw

# Install dependencies
pip install numpy matplotlib nltk
```

### Running the Demos

```bash
# Run the basic language model demonstration
python language_model.py

# Run the resonance tau analysis
python resonance_tau.py

# Run the phi-shell injection test
python phi_shell_injector.py
```

## Theoretical Foundation

The GQW framework is based on the following theoretical principles:

1. **Log-Cylindrical Geometry**: Using log-radius (ℓ=ln(r)) creates natural scaling behavior and improved numerical stability.

2. **Phi-Resonance Shells**: Tokens naturally organize at radii r = φⁿ (or equivalently, ℓ = n·ln(φ)), creating stable attractor manifolds.

3. **Tachyonic Field Theory**: When token velocity exceeds φ, it undergoes phase inversion (rotation by π) and experiences a Lévy jump in the radial direction, enabling long-range connections.

4. **Attractor Crystallization**: Tokens freeze at equilibrium points, creating stable memory structures that encode semantic relationships.

5. **Lévy-Stable Distributions**: Using α=φ for the Lévy index creates scale-invariant, heavy-tailed jumps for effective exploration of the field space.

## Visualization Examples

The framework generates various visualizations to help understand the dynamics:

- Token evolution in phase space
- Phi-shell distributions over time
- Angular and radial inertia tracking
- Phase coherence analysis
- Tachyonic event mapping

## Applications

The GQW framework can be applied to a variety of sequence modeling tasks:

- Language modeling and text generation
- Time series prediction
- Semantic embedding for retrieval
- Classification with memory formation

## Citation

If you use this framework in your research, please cite:

```
@article{gqw2024,
  title={Golden Quantum Wave: Relativistic Field Dynamics for Sequence Modeling},
  author={Author, A.},
  journal={arXiv preprint},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.