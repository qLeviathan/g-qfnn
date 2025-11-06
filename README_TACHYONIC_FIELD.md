# Tachyonic Field Theory Implementation

This repository contains a PyTorch implementation of the Tachyonic Field Theory, which is a physics-based approach to machine learning and optimization. The implementation is based on the mathematical framework connecting Gaussian MSE, Lévy flights, and z-rotational dynamics.

## Core Concepts

Tachyonic Field Theory is built on several key physical principles:

1. **Log-Cylindrical Coordinates**: Tokens/particles are represented in log-cylindrical coordinates (ln_r, θ, z), which allows for stable numerical operations across many orders of magnitude.

2. **Triple-Parallel Evolution**: 
   - Repulsive Integration: Tokens interact via inverse-distance forces
   - Phase Modulation: Hebbian coupling drives phase alignment
   - Lévy Sampling: Tachyonic transitions enable exploration of parameter space

3. **Golden Ratio (φ) Physics**: All key parameters are derived from the golden ratio (φ ≈ 1.618), which emerges naturally as the optimal balance between exploration and exploitation:
   - Default timestep: DT = φ^(-2) ≈ 0.382
   - Rotor half-width: σ_gate = π/φ ≈ 1.944
   - Force tolerance: ε_freeze = φ^(-3) ≈ 0.236
   - Rotor increment: Z_step = 2π/φ^3 ≈ 1.49
   - Lévy index: α = φ ≈ 1.618

4. **Tachyonic Transitions**: When the ratio of angular to radial velocity exceeds φ, a token undergoes a phase flip and a Lévy jump, enabling escape from local minima.

5. **Crystallization**: Tokens "freeze" when forces drop below the tolerance threshold, allowing for stable memory formation.

## Implementation Files

- **`tachyonic_field_theory.py`**: Core implementation of the Tachyonic Field Theory, including:
  - Log-cylindrical token representation
  - Repulsive force calculation
  - Hebbian coupling matrix
  - Heun-Euler integration for numerical stability
  - Tachyonic transitions and Lévy flights
  - Visualization utilities

- **`run_tachyonic_simulation.py`**: Runner script for simulating different configurations:
  - Standard spiral initialization
  - High-density clustered tokens
  - Fibonacci-based pattern with golden ratio spacing
  - Comparative analysis of evolution dynamics

- **`phi_based_optimization.py`**: Optimization algorithm based on Tachyonic Field Theory:
  - Maps field dynamics to parameter space optimization
  - Handles arbitrary objective functions and dimensions
  - Benchmarked on standard optimization test functions
  - Visualization of optimization trajectories

## Mathematical Foundation

The implementation is based on a rigorous mathematical framework that establishes connections between:

1. **Gaussian MSE and Field Potentials**: Gradient descent in neural networks is mathematically equivalent to overdamped Langevin dynamics in a field potential created by the MSE loss.

2. **Lévy Flights and Exploration**: The Lévy process with α = φ provides the optimal balance between local exploitation and global exploration.

3. **Z-Rotational Dynamics and Phase Learning**: The z-rotational dynamics follow a modified Kuramoto model where phase coherence maximization is equivalent to loss minimization.

4. **Convergence Guarantee**: The system with log-cylindrical coordinates, MSE-derived force field, Lévy jumps with α = φ, and z-rotational dynamics with frequency 2π/φ³ converges to global minima with probability 1.

## Usage Examples

### Basic Field Evolution

```python
from tachyonic_field_theory import TachyonicFieldTheory

# Create model
tft = TachyonicFieldTheory(n_tokens=128, field_dim=64)

# Run evolution
tft.evolve(steps=200)

# Visualize results
tft.visualize_field()
tft.plot_energy_history()
```

### Running Simulations

```python
from run_tachyonic_simulation import run_simulation

# Run a simulation with custom parameters
results = run_simulation(
    n_tokens=256, 
    steps=300,
    initialization="fibonacci",
    name="custom_sim"
)
```

### Optimization

```python
from phi_based_optimization import PhiOptimizer

# Define objective function
def objective(x):
    return torch.sum((x - 1.0)**2, dim=1)  # Simple quadratic function

# Create optimizer
optimizer = PhiOptimizer(
    objective_fn=objective,
    param_bounds=[(-10, 10), (-10, 10)],  # 2D bounds
    n_particles=64
)

# Run optimization
best_pos, best_val = optimizer.optimize(n_steps=200)

# Visualize convergence
optimizer.plot_convergence()
optimizer.plot_search_trajectory()
```

## Visualizations

The implementation includes comprehensive visualization tools:

1. **Field State**: View token positions in log-polar and Cartesian spaces
2. **Energy History**: Track system energy convergence over time
3. **Tachyonic Events**: Visualize superluminal transitions in phase space
4. **Hebbian Coupling**: Visualize the learned coupling matrix
5. **Optimization Trajectories**: Track particles in parameter space during optimization

## Optimization Benchmarks

The Phi-based optimizer has been tested on standard benchmark functions:

1. **Rosenbrock (2D)**: Nonconvex function with narrow valley
2. **Himmelblau (2D)**: Function with four local minima
3. **Rastrigin (3D)**: Highly multimodal function with many local minima
4. **Ackley (4D)**: Highly multimodal function with many local minima

Performance metrics for each function are available in the output directory.

## Theoretical Advantages

Compared to traditional approaches, Tachyonic Field Theory offers several advantages:

1. **Escape from Local Minima**: Tachyonic transitions enable efficient escape from local minima without requiring excessively high "temperature" parameters.

2. **Numerical Stability**: Log-cylindrical coordinates and Heun integration ensure stability across many orders of magnitude.

3. **Self-Organizing Memory**: Crystallization and Hebbian coupling enable the formation of stable memory patterns.

4. **Optimal Exploration/Exploitation**: The golden ratio naturally provides the optimal balance between exploring new regions and exploiting known good regions.

5. **Theoretical Guarantees**: The approach has mathematical guarantees of convergence under appropriate conditions.

## Future Work

Planned extensions to this implementation include:

1. **GPU Acceleration**: Implement sparse spatial hashing for O(N) scaling
2. **Barnes-Hut Tree**: Implement tree-based approximation for large-scale systems
3. **Adaptive Timestep**: Implement variable timestep based on system energy
4. **Distributed Evolution**: Scale to multiple GPUs for massive token counts
5. **Integration with Deep Learning**: Apply as an optimizer or architecture for neural networks

## References

The theoretical foundation for this implementation is derived from the mathematics connecting:

1. Fokker-Planck-Kolmogorov equations with fractional extensions
2. Lévy stable distributions and their role in optimal search
3. Kuramoto models of phase synchronization
4. Hebbian learning in physical systems
5. Crystallization in many-body physics

## Acknowledgments

This implementation draws inspiration from both physics and machine learning, particularly:

- Quantum field theory and relativistic dynamics
- Non-equilibrium statistical mechanics
- Geometric deep learning
- Self-organizing systems
- Fractional calculus