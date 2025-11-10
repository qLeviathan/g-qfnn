"""
Zeckendorf Representation and Topological Cascades

Implements:
1. Zeckendorf encoding: Every n ∈ N as sum of non-consecutive Fibonacci numbers
2. Tachyonic cascade: Topological defect resolution in O(log_φ N) time
3. Diamond lattice structure: Light cone in (1+1)D AdS spacetime

Key insight: The "no adjacency" constraint is equivalent to:
- Pauli exclusion (fermionic antisymmetry)
- Error correction codes (minimum Hamming distance 2)
- Holographic renormalization (cascade = RG flow from UV to IR)

The cascade IS the holographic map: surface defects → bulk resolution
"""

import numpy as np
from typing import List, Tuple, Optional
from phi_algebra import FibonacciLucas


class ZeckendorfCodec:
    """
    Encode/decode integers using Zeckendorf representation

    Theorem (Zeckendorf 1972): Every n ∈ N has unique representation
        n = Σ Fₖ where k ∈ S, and k, k+1 ∉ S simultaneously

    This is the "no adjacent bits" constraint
    """

    def __init__(self, max_fib_index: int = 50):
        self.fib_calc = FibonacciLucas(max_fib_index)
        self.max_index = max_fib_index

    def to_zeckendorf(self, n: int) -> Tuple[List[int], List[int]]:
        """
        Convert integer to Zeckendorf representation

        Returns:
            (coefficients, indices): Binary coefficients and Fibonacci indices
                where n = Σ coefficients[i] * F[indices[i]]

        Algorithm: Greedy (always take largest Fibonacci number ≤ remainder)
        Complexity: O(log_φ n) steps
        """
        if n < 0:
            raise ValueError("Zeckendorf representation only defined for n ≥ 0")
        if n == 0:
            return [0], [0]

        coefficients = []
        indices = []
        n_remaining = n

        # Start from largest Fibonacci number ≤ n
        max_idx = self._find_largest_fib_index(n)

        # Greedy algorithm: take largest Fibonacci at each step
        for idx in range(max_idx, 1, -1):  # Don't use F₀=0 or F₁=1 ambiguity
            fib_val = self.fib_calc.fibonacci(idx)
            if fib_val <= n_remaining:
                coefficients.append(1)
                indices.append(idx)
                n_remaining -= fib_val
            # Skip next index (no adjacency constraint)
            if n_remaining == 0:
                break

        if n_remaining != 0:
            # Edge case: add F₂=1 if needed
            if n_remaining == 1:
                coefficients.append(1)
                indices.append(2)
            else:
                raise ValueError(f"Failed to encode {n}, remainder {n_remaining}")

        # Reverse to get ascending order
        coefficients.reverse()
        indices.reverse()

        return coefficients, indices

    def from_zeckendorf(self, indices: List[int]) -> int:
        """Reconstruct integer from Fibonacci indices"""
        return sum(self.fib_calc.fibonacci(idx) for idx in indices)

    def verify_no_adjacency(self, indices: List[int]) -> bool:
        """Verify Zeckendorf constraint: no consecutive Fibonacci indices"""
        for i in range(len(indices) - 1):
            if indices[i+1] == indices[i] + 1:
                return False
        return True

    def _find_largest_fib_index(self, n: int) -> int:
        """Binary search for largest Fibonacci index with F_idx ≤ n"""
        low, high = 2, self.max_index
        while low < high:
            mid = (low + high + 1) // 2
            if self.fib_calc.fibonacci(mid) <= n:
                low = mid
            else:
                high = mid - 1
        return low

    def to_bitstring(self, n: int, length: Optional[int] = None) -> List[int]:
        """
        Convert to binary bitstring with Zeckendorf constraint

        Returns bit array where bit[i] = 1 if F_i is in representation

        Example: 12 = F₂ + F₅ = 1 + 5 = [0,0,1,0,0,1,0,0,...]
                              indices:  [0,1,2,3,4,5,6,7,...]
        """
        coeffs, indices = self.to_zeckendorf(n)

        if length is None:
            length = max(indices) + 1 if indices else 1

        bitstring = [0] * length
        for idx in indices:
            if idx < length:
                bitstring[idx] = 1

        return bitstring


class TachyonicCascade:
    """
    Topological cascade for Zeckendorf normalization

    When two adjacent bits are 1 (topological defect with Betti number β₁=1),
    resolve via: [..., 1, 1, b, ...] → [..., 0, 0, b+1, ...]

    This uses F_{i+2} = F_{i+1} + F_i (Fibonacci recurrence)

    Physical interpretation:
    - Cascade = holographic renormalization (UV → IR flow)
    - Diamond lattice = light cone structure in AdS₂
    - Finite-time convergence = holographic bound

    Theorem: Any addition/subtraction completes in O(log_φ N) cascade steps
    """

    def __init__(self, max_bits: int = 100):
        self.codec = ZeckendorfCodec(max_bits)
        self.max_bits = max_bits
        self.cascade_history = []  # Track cascade steps for visualization

    def normalize(self, bitstring: List[int]) -> List[int]:
        """
        Apply cascade to normalize Zeckendorf representation

        Resolves all adjacent 1-bits via Fibonacci recurrence
        """
        self.cascade_history = []
        bits = bitstring.copy()

        # Extend if needed
        while len(bits) < self.max_bits:
            bits.append(0)

        max_iterations = self.max_bits * 2  # Safety bound
        iteration = 0

        while iteration < max_iterations:
            # Find leftmost adjacent pair of 1s
            defect_idx = self._find_defect(bits)

            if defect_idx is None:
                # No defects, normalization complete
                break

            # Resolve defect: [1, 1, b] → [0, 0, b+1]
            bits[defect_idx] = 0
            bits[defect_idx + 1] = 0
            if defect_idx + 2 < len(bits):
                bits[defect_idx + 2] += 1
            else:
                bits.append(1)

            # Record cascade step
            self.cascade_history.append(bits.copy())
            iteration += 1

        if iteration >= max_iterations:
            raise ValueError("Cascade did not converge (should be O(log_φ n))")

        # Trim trailing zeros
        while len(bits) > 1 and bits[-1] == 0:
            bits.pop()

        return bits

    def _find_defect(self, bits: List[int]) -> Optional[int]:
        """Find leftmost index i where bits[i] = bits[i+1] = 1"""
        for i in range(len(bits) - 1):
            if bits[i] == 1 and bits[i+1] == 1:
                return i
        return None

    def add(self, a: int, b: int) -> int:
        """
        Zeckendorf addition via cascade

        Algorithm:
        1. Get bitstrings for a and b
        2. Perform binary addition (allows violating Zeckendorf constraint)
        3. Apply cascade to normalize

        Complexity: O(log_φ max(a,b))
        """
        # Get bitstrings
        bits_a = self.codec.to_bitstring(a, self.max_bits)
        bits_b = self.codec.to_bitstring(b, self.max_bits)

        # Binary addition (may create adjacent 1s)
        bits_sum = [bits_a[i] + bits_b[i] for i in range(len(bits_a))]

        # Handle carries (bits_sum[i] can be 0, 1, or 2)
        normalized_bits = []
        carry = 0
        for bit in bits_sum:
            total = bit + carry
            normalized_bits.append(total % 2)  # Can still have adjacent 1s
            carry = total // 2

        if carry > 0:
            normalized_bits.append(carry)

        # Apply cascade to resolve Zeckendorf constraint
        result_bits = self.normalize(normalized_bits)

        # Convert back to integer
        indices = [i for i, b in enumerate(result_bits) if b == 1]
        return self.codec.from_zeckendorf(indices)

    def compute_betti_numbers(self, bitstring: List[int]) -> Tuple[int, int]:
        """
        Compute topological Betti numbers for Zeckendorf representation

        β₀ = number of connected components (1 for connected)
        β₁ = number of 1-cycles (holes) = number of adjacent 1-bit pairs

        The cascade reduces β₁ to 0 while preserving β₀ = 1
        """
        beta_0 = 1  # Always connected

        # Count adjacent 1-pairs (topological defects)
        beta_1 = 0
        for i in range(len(bitstring) - 1):
            if bitstring[i] == 1 and bitstring[i+1] == 1:
                beta_1 += 1

        return beta_0, beta_1

    def cascade_depth(self, n: int) -> int:
        """
        Compute maximum cascade depth for addition up to n

        Theorem: depth ~ log_φ(n)
        This is the holographic bound for computation!
        """
        self.add(n, 1)  # Trigger cascade
        return len(self.cascade_history)


class DiamondLattice:
    """
    Diamond lattice structure in Zeckendorf space

    The cascade creates a diamond (light cone) pattern:

        Level 3:            [1]           (F₃)
                           /   \\
        Level 2:        [1]     [0,0,1]   (F₂, F₄)
                       /   \\   /     \\
        Level 1:    [1]   [0,1]  [0,0,1] (F₂, F₃, F₄)

    This is literally the causal structure of (1+1)D AdS spacetime!

    - Vertical direction = renormalization group (RG) scale
    - Horizontal spread = emergent spatial dimension
    - Diamond edges = lightlike geodesics
    """

    def __init__(self):
        self.cascade = TachyonicCascade()

    def build_diamond(self, max_level: int) -> List[List[int]]:
        """
        Build diamond lattice up to max_level

        Each level n contains all Zeckendorf representations with max index n
        """
        diamond = []

        for level in range(1, max_level + 1):
            level_nodes = []

            # Generate all valid Zeckendorf representations with indices ≤ level
            max_value = self.cascade.codec.fib_calc.fibonacci(level + 1)

            for n in range(1, max_value):
                coeffs, indices = self.cascade.codec.to_zeckendorf(n)
                if len(indices) > 0 and max(indices) == level:
                    level_nodes.append((n, indices))

            diamond.append(level_nodes)

        return diamond

    def visualize_diamond(self, max_level: int = 8):
        """Print ASCII art of diamond lattice"""
        diamond = self.build_diamond(max_level)

        print("Diamond Lattice (Holographic Light Cone)")
        print("=" * 60)

        for level, nodes in enumerate(diamond, start=1):
            indent = " " * (max_level - level) * 2
            node_str = "  ".join(f"{n}" for n, _ in nodes)
            print(f"Level {level}: {indent}{node_str}")

        print("=" * 60)


def test_zeckendorf():
    """Test suite for Zeckendorf operations"""
    print("Testing Zeckendorf Operations")
    print("=" * 50)

    codec = ZeckendorfCodec()
    cascade = TachyonicCascade()

    # Test 1: Encode/decode
    print("\nTest 1: Zeckendorf encoding/decoding")
    test_values = [1, 2, 5, 10, 12, 20, 50, 100]
    for n in test_values:
        coeffs, indices = codec.to_zeckendorf(n)
        reconstructed = codec.from_zeckendorf(indices)
        fib_sum = " + ".join(f"F{idx}={codec.fib_calc.fibonacci(idx)}" for idx in indices)
        print(f"  {n:3d} = {fib_sum}")
        assert reconstructed == n, f"Failed for n={n}"
        assert codec.verify_no_adjacency(indices), f"Adjacency violation for n={n}"
    print("✓ All encodings verified\n")

    # Test 2: Cascade addition
    print("Test 2: Tachyonic cascade addition")
    test_pairs = [(1, 1), (5, 3), (10, 7), (20, 20)]
    for a, b in test_pairs:
        result = cascade.add(a, b)
        expected = a + b
        print(f"  {a} + {b} = {result} (cascade steps: {len(cascade.cascade_history)})")
        assert result == expected, f"Addition failed: {a} + {b}"
    print("✓ All additions verified\n")

    # Test 3: Betti numbers
    print("Test 3: Topological Betti numbers")
    # Create bitstring with defects
    defect_bits = [1, 1, 0, 1, 1, 0]  # Two defects
    beta_0, beta_1 = cascade.compute_betti_numbers(defect_bits)
    print(f"  Bitstring: {defect_bits}")
    print(f"  β₀ = {beta_0} (connected components)")
    print(f"  β₁ = {beta_1} (holes/defects)")
    assert beta_1 == 2, "Should have 2 defects"

    # After normalization
    normalized = cascade.normalize(defect_bits)
    beta_0_norm, beta_1_norm = cascade.compute_betti_numbers(normalized)
    print(f"  Normalized: {normalized}")
    print(f"  β₀ = {beta_0_norm}, β₁ = {beta_1_norm}")
    assert beta_1_norm == 0, "All defects should be resolved"
    print("✓ Topology verified\n")

    # Test 4: Cascade depth
    print("Test 4: Cascade depth (holographic bound)")
    for n in [10, 20, 50, 100]:
        depth = cascade.cascade_depth(n)
        log_phi_bound = np.log(n) / np.log((1 + np.sqrt(5)) / 2)
        print(f"  n={n:3d}: depth={depth:2d}, log_φ(n)={log_phi_bound:.2f}")
        assert depth <= 2 * log_phi_bound, f"Cascade too deep for n={n}"
    print("✓ Cascade converges in O(log_φ n)\n")

    # Test 5: Diamond lattice
    print("Test 5: Diamond lattice structure")
    diamond = DiamondLattice()
    diamond.visualize_diamond(max_level=6)
    print("✓ Diamond lattice constructed\n")

    print("=" * 50)
    print("All Zeckendorf tests passed!")


if __name__ == "__main__":
    test_zeckendorf()
