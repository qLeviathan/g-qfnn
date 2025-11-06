# G-QFNN Repository Structure & Organization

This document provides a comprehensive overview of the repository structure, scripts, and implementation approaches to facilitate code cleanup and organization.

## Table of Contents

1. [Core Framework Scripts](#core-framework-scripts)
2. [Physics Implementations](#physics-implementations)
3. [Applied Domain Scripts](#applied-domain-scripts)
4. [Testing & Experimental Scripts](#testing--experimental-scripts)
5. [Redundant Implementations](#redundant-implementations)
6. [Implementation Approaches](#implementation-approaches)
7. [Recommendations for Cleanup](#recommendations-for-cleanup)

## Core Framework Scripts

### Main Framework

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/core.py` | Core field architecture | Tensor-based with einsum | Golden ratio embeddings, field evolution |
| `/model.py` | Field-Theoretic LM | Class-based PyTorch | Quantum field evolution, Hebbian learning |
| `/trainer.py` | Training framework | PyTorch training loops | Field-theoretic training |
| `/inference.py` | Inference functionality | PyTorch inference | Field model inference |
| `/data.py` | Data handling | PyTorch datasets | Data preprocessing |
| `/collapse.py` | Wave function collapse | PyTorch tensor ops | Born rule, field collapse |
| `/perturbations.py` | Field perturbations | PyTorch tensor ops | Lévy jumps, stochastic field |

### GQW Implementation (Most Recent)

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/gqw/core.py` | Tachyonic Field Resonator | Class-based | Log-cylindrical coordinates, tachyonic events |
| `/gqw/language_model.py` | LM integration | Class extension | Quantum field language model |
| `/gqw/phi_shell_injector.py` | Phi-twist testing | Procedural | Golden ratio shells, crystallization |
| `/gqw/resonance_tau.py` | Resonance analysis | Class-based | Tau cycles, angular inertia |
| `/gqw/tests.py` | Testing | Unit tests | Core validation |
| `/gqw/run_all.py` | Runner script | Procedural | Test orchestration |

## Physics Implementations

### Core Physics Modules

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/gwave_core.py` | Geometric Wave | Class-based | Log-cylindrical manifold, phi-ratio |
| `/fun_math/physics/gwave_core_refactored.py` | Refactored version | Class-based | Same as gwave_core |
| `/fun_math/physics/gwave_core_fixed.py` | Fixed version | Bug fixes | Same as gwave_core |
| `/fun_math/physics/repulsion.py` | Phi-harmonic repulsion | Class-based | Repulsive forces, phi resonance |
| `/fun_math/physics/log_form_helical_dynamics.py` | Helical dynamics | NumPy math | Log-form helical trajectories |
| `/fun_math/logDomainEinsumVortex.py` | Log-domain ops | Einsum tensor | Log-space stability, quantum vortex |
| `/fun_math/physics/Relativistic Vortex Spacetime Dynamics.py` | Vortex dynamics | NumPy | Relativistic vortices |

### Visualization & Experiments

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/physics/gwave_advanced_viz.py` | Advanced visualization | Matplotlib | Field visualizations |
| `/fun_math/physics/generate_dual_vortex_viz.py` | Vortex visualization | Matplotlib | Dual vortex dynamics |
| `/fun_math/physics/generate_journal_viz.py` | Journal figures | Matplotlib | Publication visuals |
| `/fun_math/gwaveNbody.py` | N-body simulation | NumPy | N-body problem |
| `/fun_math/helical_trajectory_demo.py` | Helical demo | Visualization | Helical motion |
| `/fun_math/physics/gwave_experiments.py` | Experimental tests | NumPy | Field dynamics testing |

### Educational Physics Implementations

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/physics_llm_demos/qfnndemo/qfnn_physics.py` | Quantum Feynman NN | PyTorch | Quantum mechanics, path integrals |
| `/fun_math/physics_llm_demos/qfnndemo/test_qfnn_physics.py` | QFNN testing | Unit tests | Validation |
| `/fun_math/physics_llm_demos/qfnndemo/ogToy.py` | Toy implementation | Procedural | Simplified prototype |
| `/fun_math/physics_llm_demos/learn_here/log_coords.py` | Log coordinates | Functions | Log transformations |
| `/fun_math/physics_llm_demos/learn_here/log_coords/log_coords.py` | Module version | Functions | Same as above |
| `/fun_math/physics_llm_demos/learn_here/dual_vortex.py` | Dual vortex | Functions | Vortex dynamics |
| `/fun_math/physics_llm_demos/learn_here/log_coords/dual_vortex.py` | Module version | Functions | Same as above |
| `/fun_math/physics_llm_demos/learn_here/log_hebbian.py` | Log Hebbian | Functions | Log-domain Hebbian learning |
| `/fun_math/physics_llm_demos/learn_here/log_coords/log_hebbian.py` | Module version | Functions | Same as above |
| `/fun_math/physics_llm_demos/learn_here/nlogn.py` | N log N algorithm | Algorithm | Efficient computation |
| `/fun_math/physics_llm_demos/learn_here/quantum_field_nn.py` | Quantum field NN | PyTorch | Quantum field neural network |

### Cylindrical Manifold Implementations

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/physics_llm_demos/cylinderTests/multi_cylindrical_manifold.py` | Multi-cylindrical | Class-based | Multiple cylindrical manifolds |
| `/fun_math/physics_llm_demos/cylinderTests/hourglass_cylindrical_manifold.py` | Hourglass geometry | Class-based | Hourglass-shaped manifold |

## Applied Domain Scripts

### Financial Models

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/finance/demos/options_model_demo.py` | Options pricing | Class-based | Xi/Psi quantum options |
| `/fun_math/finance/demos/interest_stablecoin_model_demo.py` | Stablecoin model | Class-based | Interest rates, stablecoin stability |
| `/fun_math/finance/demos/enhanced_multi_sector_model.py` | Multi-sector model | Class-based | Sector correlations |
| `/fun_math/finance/demos/sector_model.py` | Sector modeling | Class-based | Sector predictions |
| `/fun_math/finance/demos/finModel.py` | Financial modeling | Class-based | General finance models |
| `/fun_math/finance/demos/threshold_signal_generator.py` | Signal generation | Functions | Trading signals |
| `/fun_math/finance/demos/alternativemeasures.py` | Alternative measures | Functions | Risk metrics |

### Chemistry Models

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/chemistry/demos/quantum_electrochemical/quantum_electrochemical_simulator.py` | Electrochemical sim | Class-based | Quantum electrochemistry |
| `/fun_math/chemistry/demos/quantum_electrochemical/quantum_cold_fusion_simulator.py` | Cold fusion sim | Class-based | Quantum cold fusion |
| `/fun_math/chemistry/demos/quantum_electrochemical/run_cold_fusion_simulation.py` | Simulation runner | Procedural | Cold fusion execution |
| `/fun_math/chemistry/demos/quantum_electrochemical/plot_cold_fusion_timeline.py` | Timeline plotting | Matplotlib | Cold fusion visualization |
| `/fun_math/chemistry/demos/run_electrochemical_sim.py` | Runner script | Procedural | Electrochemical simulation |

## Testing & Experimental Scripts

### System Tests

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/test_all.py` | Main test runner | Test runner | System tests |
| `/tests/test1_manifold.py` | Manifold testing | Pytest | Manifold structure |
| `/tests/test2_dynamics.py` | Dynamics testing | Pytest | Field dynamics |
| `/tests/test3_embeddings.py` | Embedding testing | Pytest | Field embeddings |
| `/tests/test4_quantum.py` | Quantum testing | Pytest | Quantum behaviors |
| `/tests/test5_fibonacci.py` | Fibonacci testing | Pytest | Fibonacci patterns |
| `/tests/test6_consciousness.py` | Consciousness testing | Pytest | Field consciousness |

### Newly Created Scripts

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/physics_llm_demos/PhiFieldCore.py` | Tachyonic field engine | Class-based PyTorch | Triple-parallel evolution, N-position tensor |
| `/fun_math/physics_llm_demos/animate_tachyonic_field.py` | Field animation | Matplotlib animation | Tachyonic dynamics visualization |
| `/fun_math/physics_llm_demos/animate_text_field.py` | Text token animation | Matplotlib animation | Text field visualization |
| `/fun_math/physics_llm_demos/simple_text_animation.py` | Simplified animation | Matplotlib animation | Minimal text field visualization |
| `/fun_math/physics_llm_demos/ttest.py` | Initial test | Procedural | Tachyonic field test |
| `/fun_math/physics_llm_demos/levy_analysis.py` | Lévy analysis | Statistical analysis | Lévy flight distribution |
| `/fun_math/physics_llm_demos/simple_levy.py` | Simplified Lévy | Statistical analysis | Lévy distribution test |
| `/fun_math/physics_llm_demos/tachyonic_analysis.py` | Tachyonic analysis | Analysis framework | Tachyonic jump analysis |

### Experimental Scripts

| File Path | Purpose | Implementation | Key Concepts |
|-----------|---------|---------------|--------------|
| `/fun_math/QVLM.py` | Quantum Vector LM | Class-based | Quantum vector language model |
| `/fun_math/PhiEncodingTests.py` | Phi encoding tests | Procedural | Golden ratio encoding |
| `/fun_math/fib_analysis.py` | Fibonacci analysis | Procedural | Fibonacci sequence properties |
| `/fun_math/example_script.py` | Example implementation | Procedural | Basic example |
| `/fun_math/example_script_updated.py` | Updated example | Procedural | Updated example |
| `/fun_math/holotornado_predictor.py` | Holotornado prediction | Class-based | Tornado prediction |
| `/fun_math/physics_llm_demos/shrodinger.py` | Schrödinger equation | Numerical solution | Wave equation |
| `/fun_math/physics_llm_demos/sss.py` | Simplified solver | Numerical solution | Simple solver |

## Redundant Implementations

### Log-Cylindrical Coordinate System

**Redundant implementations**:
- `/fun_math/physics_llm_demos/learn_here/log_coords.py`
- `/fun_math/physics_llm_demos/learn_here/log_coords/log_coords.py` (module version)
- `/gqw/core.py` (integrated implementation)
- `/fun_math/gwave_core.py` (integrated implementation)

**Recommendation**: Consolidate into a single utility library.

### Phi-Shell Resonance

**Redundant implementations**:
- `/gqw/phi_shell_injector.py` (dedicated test)
- `/gqw/resonance_tau.py` (analysis framework)
- `/fun_math/physics/repulsion.py` (repulsion implementation)

**Recommendation**: Merge implementations, keeping different use cases as separate methods.

### Quantum Field Neural Networks

**Redundant implementations**:
- `/model.py` (main model)
- `/fun_math/physics_llm_demos/qfnndemo/qfnn_physics.py` (educational implementation)
- `/fun_math/QVLM.py` (vector language model)
- `/fun_math/physics_llm_demos/learn_here/quantum_field_nn.py` (simplified implementation)

**Recommendation**: Keep main implementation and educational version, remove others.

### GWave Implementation

**Redundant implementations**:
- `/fun_math/gwave_core.py` (original)
- `/fun_math/physics/gwave_core_refactored.py` (refactored)
- `/fun_math/physics/gwave_core_fixed.py` (fixed version)
- `/gqw/core.py` (completely new implementation)

**Recommendation**: Keep only `/gqw/core.py` as the most advanced implementation.

## Implementation Approaches

### Tensor Operation Approaches

1. **Einsum Operations**:
   - `/core.py` (force calculation using `einsum('bij,bjd->bid', G, field)`)
   - `/fun_math/logDomainEinsumVortex.py` (extensive einsum for log-domain operations)
   - `/fun_math/physics_llm_demos/qfnndemo/qfnn_physics.py` (propagator calculation)

2. **Vectorized Operations**:
   - `/gqw/core.py` (vectorized distance and force calculations)
   - `/fun_math/gwave_core.py` (vectorized position updates)
   - `/model.py` (vectorized field evolution)

3. **Loop-based Operations**:
   - `/gqw/resonance_tau.py` (explicit loops for token analysis)
   - `/fun_math/finance/demos/options_model_demo.py` (loops for option pricing)
   - `/fun_math/physics/repulsion.py` (loops for field dynamics)

### Mathematical Representation

1. **Log-Cylindrical Space**:
   - `/gqw/core.py` (full log-cylindrical implementation)
   - `/fun_math/physics_llm_demos/learn_here/log_coords.py` (utility functions)
   - `/fun_math/gwave_core.py` (log-cylindrical metrics)

2. **Golden Ratio-based**:
   - `/core.py` (GoldenEmbedding class)
   - `/gqw/phi_shell_injector.py` (phi-shells)
   - `/fun_math/PhiEncodingTests.py` (encoding tests)

## Recommendations for Cleanup

1. **Core Architecture Consolidation**:
   - Standardize on `/gqw/core.py` as the primary implementation
   - Remove deprecated versions in `/fun_math/physics/`
   - Create utility libraries for shared mathematical operations

2. **Library Organization**:
   - Create a dedicated `math_utils` package for log-cylindrical coordinates, levy jumps, etc.
   - Organize visualization scripts into a `visualization` package
   - Separate educational demos from production code

3. **Implementation Consistency**:
   - Standardize on PyTorch tensor operations where possible
   - Favor vectorized implementations over loop-based ones
   - Use einsum operations for complex tensor calculations
   - Document physical principles and mathematical derivations

4. **Documentation Structure**:
   - Create a proper README for each subdirectory
   - Add docstrings to all classes and functions
   - Provide examples of usage
   - Document mathematical foundations

5. **Testing Framework**:
   - Expand test coverage
   - Standardize test structure
   - Add benchmarks for performance comparison

6. **Applied Domain Separation**:
   - Move financial models to a dedicated `applications/finance` directory
   - Move chemistry models to `applications/chemistry` directory
   - Create proper interfaces between core libraries and applications

By following these recommendations, the repository can be significantly streamlined, improving maintainability, readability, and extensibility.