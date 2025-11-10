"""
Golden Ratio Algebra: Z[φ] Ring Operations

Implements exact arithmetic in the golden ratio field Q(√5) ⊃ Z[φ]
where φ = (1+√5)/2 and ψ = (1-√5)/2 = -1/φ

Key properties:
- φ² = φ + 1 (defining relation)
- φ · ψ = -1 (multiplicative inverse up to sign)
- φ - ψ = √5 (field discriminant)
- Z[φ] ≅ Z[ψ] as rings

This provides INTEGER-ONLY complex-number-like arithmetic via:
  J² = -1 where J: (Fₙ, Lₙ) ↦ (-Lₙ, Fₙ)
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Union


@dataclass
class PhiNumber:
    """
    Represents a + b·φ where a, b ∈ Z (or Q for rationals)

    Stored as (phi_coeff, unit_coeff) = (b, a)
    Value: a + b·φ
    """
    phi_coeff: float  # Coefficient of φ
    unit_coeff: float  # Constant term

    @property
    def phi(self):
        """Golden ratio constant"""
        return (1 + np.sqrt(5)) / 2

    @property
    def psi(self):
        """Golden ratio conjugate"""
        return (1 - np.sqrt(5)) / 2

    def to_float(self) -> float:
        """Convert to floating point (loses exactness)"""
        return self.unit_coeff + self.phi_coeff * self.phi

    def __add__(self, other: Union['PhiNumber', float]) -> 'PhiNumber':
        """Addition in Z[φ]: (a+bφ) + (c+dφ) = (a+c) + (b+d)φ"""
        if isinstance(other, PhiNumber):
            return PhiNumber(
                self.phi_coeff + other.phi_coeff,
                self.unit_coeff + other.unit_coeff
            )
        else:
            return PhiNumber(self.phi_coeff, self.unit_coeff + other)

    def __mul__(self, other: Union['PhiNumber', float]) -> 'PhiNumber':
        """
        Multiplication in Z[φ] using φ² = φ + 1

        (a+bφ)(c+dφ) = ac + (ad+bc)φ + bdφ²
                      = ac + (ad+bc)φ + bd(φ+1)
                      = (ac+bd) + (ad+bc+bd)φ
        """
        if isinstance(other, PhiNumber):
            a, b = self.unit_coeff, self.phi_coeff
            c, d = other.unit_coeff, other.phi_coeff
            return PhiNumber(
                phi_coeff=a*d + b*c + b*d,  # Linear coefficient
                unit_coeff=a*c + b*d         # Constant coefficient
            )
        else:
            return PhiNumber(self.phi_coeff * other, self.unit_coeff * other)

    def __sub__(self, other: Union['PhiNumber', float]) -> 'PhiNumber':
        """Subtraction"""
        if isinstance(other, PhiNumber):
            return PhiNumber(
                self.phi_coeff - other.phi_coeff,
                self.unit_coeff - other.unit_coeff
            )
        else:
            return PhiNumber(self.phi_coeff, self.unit_coeff - other)

    def __truediv__(self, other: Union['PhiNumber', float]) -> 'PhiNumber':
        """
        Division in Z[φ] using norm form

        (a+bφ)/(c+dφ) = (a+bφ)(c-dφ+dφ-d²φ) / (c+dφ)(conjugate)

        Conjugate in Q(√5): σ(a+bφ) = a+bψ
        Norm: N(a+bφ) = (a+bφ)(a+bψ) = a² + ab(φ+ψ) + b²φψ
                       = a² + ab - b²  (since φ+ψ=1, φψ=-1)
        """
        if isinstance(other, PhiNumber):
            a, b = self.unit_coeff, self.phi_coeff
            c, d = other.unit_coeff, other.phi_coeff

            # Norm of denominator
            norm = c**2 + c*d - d**2

            if abs(norm) < 1e-10:
                raise ValueError("Division by zero in Z[φ]")

            # Numerator after multiplication by conjugate
            # (a+bφ)(c+dψ) = ac + adψ + bcφ + bdφψ
            #               = ac - bd + (ad + bc - bd)/(φ-ψ) terms...
            # Simplified using φψ = -1, φ+ψ = 1:
            num_unit = a*c - b*d
            num_phi = b*c - a*d - b*d

            return PhiNumber(num_phi / norm, num_unit / norm)
        else:
            return PhiNumber(self.phi_coeff / other, self.unit_coeff / other)

    def __pow__(self, n: int) -> 'PhiNumber':
        """
        Exponentiation by squaring in Z[φ]

        Uses Fibonacci identity: φⁿ = Fₙφ + Fₙ₋₁
        """
        if n == 0:
            return PhiNumber(0, 1)
        if n == 1:
            return self
        if n < 0:
            return (self ** (-n)).__invert__()

        # Binary exponentiation
        result = PhiNumber(0, 1)
        base = self
        while n > 0:
            if n % 2 == 1:
                result = result * base
            base = base * base
            n //= 2
        return result

    def __invert__(self) -> 'PhiNumber':
        """Multiplicative inverse in Q(φ)"""
        return PhiNumber(0, 1) / self

    def conjugate(self) -> 'PhiNumber':
        """
        Galois conjugate: σ(a+bφ) = a+bψ

        In Z[φ] representation:
        a + bψ = a + b(1-φ) = (a+b) - bφ
        """
        return PhiNumber(-self.phi_coeff, self.unit_coeff + self.phi_coeff)

    def norm(self) -> float:
        """
        Field norm: N(a+bφ) = (a+bφ)(a+bψ) = a² + ab - b²

        Always an integer for a,b ∈ Z
        """
        a, b = self.unit_coeff, self.phi_coeff
        return a**2 + a*b - b**2

    def trace(self) -> float:
        """
        Field trace: Tr(a+bφ) = (a+bφ) + (a+bψ) = 2a + b

        Always an integer for a,b ∈ Z
        """
        return 2*self.unit_coeff + self.phi_coeff

    def __repr__(self) -> str:
        return f"{self.unit_coeff:.3f} + {self.phi_coeff:.3f}φ"

    def __eq__(self, other: 'PhiNumber') -> bool:
        """Equality with tolerance for numerical errors"""
        return (abs(self.unit_coeff - other.unit_coeff) < 1e-10 and
                abs(self.phi_coeff - other.phi_coeff) < 1e-10)


class FibonacciLucas:
    """
    Binet formula and Fibonacci/Lucas number calculations

    Key identities:
    - Fₙ = (φⁿ - ψⁿ)/√5
    - Lₙ = φⁿ + ψⁿ
    - Cassini: Fₙ₋₁Fₙ₊₁ - Fₙ² = (-1)ⁿ
    - φⁿ = Fₙφ + Fₙ₋₁
    """

    def __init__(self, max_n: int = 100):
        self.phi = (1 + np.sqrt(5)) / 2
        self.psi = (1 - np.sqrt(5)) / 2

        # Precompute Fibonacci and Lucas numbers
        self.fib = self._compute_fibonacci(max_n)
        self.lucas = self._compute_lucas(max_n)

    def _compute_fibonacci(self, max_n: int) -> np.ndarray:
        """Compute Fibonacci numbers up to Fₙ"""
        fib = np.zeros(max_n + 1, dtype=np.int64)
        fib[0], fib[1] = 0, 1
        for i in range(2, max_n + 1):
            fib[i] = fib[i-1] + fib[i-2]
        return fib

    def _compute_lucas(self, max_n: int) -> np.ndarray:
        """Compute Lucas numbers up to Lₙ"""
        lucas = np.zeros(max_n + 1, dtype=np.int64)
        lucas[0], lucas[1] = 2, 1
        for i in range(2, max_n + 1):
            lucas[i] = lucas[i-1] + lucas[i-2]
        return lucas

    def fibonacci(self, n: int) -> int:
        """Get nth Fibonacci number"""
        if n < len(self.fib):
            return int(self.fib[n])
        # Extend if needed
        return self._extend_fibonacci(n)

    def lucas_num(self, n: int) -> int:
        """Get nth Lucas number"""
        if n < len(self.lucas):
            return int(self.lucas[n])
        return self._extend_lucas(n)

    def _extend_fibonacci(self, n: int) -> int:
        """Extend Fibonacci sequence dynamically"""
        while len(self.fib) <= n:
            next_fib = self.fib[-1] + self.fib[-2]
            self.fib = np.append(self.fib, next_fib)
        return int(self.fib[n])

    def _extend_lucas(self, n: int) -> int:
        """Extend Lucas sequence dynamically"""
        while len(self.lucas) <= n:
            next_lucas = self.lucas[-1] + self.lucas[-2]
            self.lucas = np.append(self.lucas, next_lucas)
        return int(self.lucas[n])

    def phi_power(self, n: int) -> PhiNumber:
        """
        Compute φⁿ exactly as PhiNumber

        φⁿ = Fₙφ + Fₙ₋₁
        """
        if n == 0:
            return PhiNumber(0, 1)
        if n < 0:
            # φ⁻ⁿ = (-1)ⁿ⁺¹ (ψⁿ) = (-1)ⁿ⁺¹ (Fₙψ + Fₙ₋₁)
            sign = (-1) ** (n + 1)
            fn = self.fibonacci(-n)
            fn_1 = self.fibonacci(-n - 1)
            # Convert ψ representation to φ: a + bψ = (a+b) - bφ
            return PhiNumber(-sign * fn, sign * (fn + fn_1))

        fn = self.fibonacci(n)
        fn_1 = self.fibonacci(n - 1) if n > 0 else 0
        return PhiNumber(fn, fn_1)

    def verify_cassini(self, n: int) -> bool:
        """
        Verify Cassini identity: Fₙ₋₁Fₙ₊₁ - Fₙ² = (-1)ⁿ
        """
        fn_1 = self.fibonacci(n - 1)
        fn = self.fibonacci(n)
        fn_plus = self.fibonacci(n + 1)

        lhs = fn_1 * fn_plus - fn**2
        rhs = (-1) ** n
        return lhs == rhs

    def binet_formula(self, n: int) -> float:
        """
        Binet's formula: Fₙ = (φⁿ - ψⁿ)/√5

        Returns float approximation (exact version uses phi_power)
        """
        return (self.phi**n - self.psi**n) / np.sqrt(5)


# Create global instance for convenience
phi_calc = FibonacciLucas()


def test_phi_algebra():
    """Test suite for φ algebra operations"""
    print("Testing Z[φ] Ring Operations")
    print("=" * 50)

    # Test 1: φ² = φ + 1
    phi_num = PhiNumber(1, 0)  # φ
    phi_squared = phi_num * phi_num
    phi_plus_one = phi_num + 1
    print(f"φ² = {phi_squared}")
    print(f"φ + 1 = {phi_plus_one}")
    assert phi_squared == phi_plus_one, "φ² = φ + 1 failed!"
    print("✓ φ² = φ + 1\n")

    # Test 2: φ · ψ = -1
    psi_num = PhiNumber(-1, 1)  # ψ = 1 - φ
    product = phi_num * psi_num
    print(f"φ · ψ = {product}")
    assert abs(product.to_float() - (-1)) < 1e-10, "φ · ψ = -1 failed!"
    print("✓ φ · ψ = -1\n")

    # Test 3: Fibonacci powers
    print("Testing φⁿ = Fₙφ + Fₙ₋₁:")
    for n in range(1, 10):
        phi_n = phi_calc.phi_power(n)
        fn = phi_calc.fibonacci(n)
        fn_1 = phi_calc.fibonacci(n - 1)
        expected = PhiNumber(fn, fn_1)
        print(f"  φ^{n} = {phi_n} = F{n}φ + F{n-1}")
        assert phi_n == expected, f"φ^{n} calculation failed!"
    print("✓ All Fibonacci power identities verified\n")

    # Test 4: Cassini identity
    print("Testing Cassini identity Fₙ₋₁Fₙ₊₁ - Fₙ² = (-1)ⁿ:")
    for n in range(2, 15):
        assert phi_calc.verify_cassini(n), f"Cassini failed at n={n}"
        print(f"  n={n:2d}: ✓")
    print("✓ All Cassini identities verified\n")

    # Test 5: Complex structure operator J
    print("Testing J² = -1 where J:(F,L) ↦ (-L,F):")
    for n in [3, 5, 8, 13]:
        fn = phi_calc.fibonacci(n)
        ln = phi_calc.lucas_num(n)
        # J: (F,L) → (-L,F)
        j_once = (-ln, fn)
        # J²: (F,L) → J(-L,F) → (-F,-L) = -(F,L)
        j_twice = (-j_once[1], -j_once[0])
        print(f"  n={n:2d}: (F,L)=({fn:4d},{ln:4d}) → J→({j_once[0]:4d},{j_once[1]:4d}) → J²→({j_twice[0]:4d},{j_twice[1]:4d})")
        assert j_twice == (-fn, -ln), "J² = -I failed!"
    print("✓ J² = -I verified (imaginary unit structure without i!)\n")

    print("=" * 50)
    print("All tests passed! Z[φ] algebra is fully functional.")


if __name__ == "__main__":
    test_phi_algebra()
