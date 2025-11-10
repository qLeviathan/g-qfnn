"""
Algebraic Holographic Quantum Gravity
====================================

A framework unifying:
- Golden ratio algebra Z[φ]
- Zeckendorf representations
- AdS/CFT holographic duality
- Log-cylindrical quantum field neural networks

Core modules:
- phi_algebra: Exact arithmetic in Z[φ] ring
- zeckendorf_ops: Topological cascades and diamond lattice
- ads_cft_correspondence: Boundary-bulk holographic mapping
- quantum_gravity_field: Unified quantum gravity framework
"""

from .phi_algebra import PhiNumber, FibonacciLucas, phi_calc
from .zeckendorf_ops import ZeckendorfCodec, TachyonicCascade, DiamondLattice
from .ads_cft_correspondence import (
    AdSGeometry,
    CFTOperator,
    HolographicDictionary,
    HolographicRGFlow
)
from .quantum_gravity_field import (
    QuantumGravityState,
    HolographicEvolution,
    MeasurementOperator,
    AlgebraicHolographicQG
)

__all__ = [
    # Algebra
    'PhiNumber',
    'FibonacciLucas',
    'phi_calc',
    # Zeckendorf
    'ZeckendorfCodec',
    'TachyonicCascade',
    'DiamondLattice',
    # AdS/CFT
    'AdSGeometry',
    'CFTOperator',
    'HolographicDictionary',
    'HolographicRGFlow',
    # Quantum Gravity
    'QuantumGravityState',
    'HolographicEvolution',
    'MeasurementOperator',
    'AlgebraicHolographicQG',
]

__version__ = '0.1.0'
__author__ = 'g-qfnn team'
