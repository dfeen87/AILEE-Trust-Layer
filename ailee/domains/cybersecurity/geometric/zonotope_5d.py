# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Five-dimensional cut-and-project decomposition and canonical hypercube zonotope.

Implements R^5 = E_parallel^2 + E_perp^3 with acceptance window
W = pi_perp([-1/2, 1/2]^5) and scaled variants alpha * W under three explicit
numerical representations:
  1. EXACT_RATIONAL_FRACTION: Cayley-parameterized SO(5, Q) orthogonal matrices
     using exact fractions.Fraction arithmetic (zero rounding, non-aperiodic).
  2. CONTROLLED_DECIMAL_80: Controlled 80-digit decimal arithmetic for the
     canonical de Bruijn 5-fold Penrose basis and a bi-injective totally-dense
     algebraic Q(sqrt(5), sqrt(3)) twist.
  3. IEEE754_FLOAT64: Standard double-precision floating-point reference used
     explicitly to quantify numerical sensitivity and boundary flip bounds.

Experimental Phase 1 research module only; grants no execution authority.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from enum import Enum
from fractions import Fraction
from typing import Any, Optional, Sequence, Tuple, Union

Scalar = Union[Fraction, Decimal, float]

DEFAULT_DECIMAL_PRECISION = 80
ZONO_POLICY_ID = "ailee/cybersecurity/geometric/zonotope-5d/v1"


class BasisFamily5D(str, Enum):
    DE_BRUIJN_5D = "DE_BRUIJN_5D"
    BI_INJECTIVE_5D = "BI_INJECTIVE_5D"
    RATIONAL_CONVERGENT_5D = "RATIONAL_CONVERGENT_5D"


class PrecisionMode(str, Enum):
    EXACT_RATIONAL_FRACTION = "EXACT_RATIONAL_FRACTION"
    CONTROLLED_DECIMAL_80 = "CONTROLLED_DECIMAL_80"
    IEEE754_FLOAT64 = "IEEE754_FLOAT64"


class ZonotopeReason(str, Enum):
    INSIDE = "INSIDE"
    ON_BOUNDARY = "ON_BOUNDARY"
    OUTSIDE = "OUTSIDE"
    INVALID_INPUT = "INVALID_INPUT"


class ZonotopeValidationError(ValueError):
    """Raised when inputs or projection configurations violate contracts."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ZonotopeValidationError(message)


def _is_real_scalar(value: object) -> bool:
    if type(value) is bool:
        return False
    if type(value) in (int, Fraction):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is Decimal:
        return value.is_finite()
    return False


def _is_positive_real(value: object) -> bool:
    if not _is_real_scalar(value):
        return False
    if isinstance(value, (int, float, Fraction, Decimal)):
        return value > 0
    return False


def _fingerprint(domain: str, payload: object) -> str:
    encoded = json.dumps(
        [domain, payload],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _dot(a: Tuple[Any, ...], b: Tuple[Any, ...]) -> Any:
    return sum((x * y for x, y in zip(a, b)), start=type(a[0])(0))


def _cross3(a: Tuple[Any, ...], b: Tuple[Any, ...]) -> Tuple[Any, Any, Any]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _debruijn_decimal_rows(
    prec: int = DEFAULT_DECIMAL_PRECISION,
) -> Tuple[Tuple[Decimal, ...], ...]:
    """Orthonormal 5x5 matrix for de Bruijn's R^5 = E_parallel^2 + E_perp^3."""
    with localcontext() as ctx:
        ctx.prec = prec + 20
        five = Decimal(5)
        sqrt5 = five.sqrt()
        s_scale = (Decimal(2) / five).sqrt()
        inv_sqrt5 = Decimal(1) / sqrt5

        c1 = (sqrt5 - Decimal(1)) / Decimal(4)
        c2 = -(sqrt5 + Decimal(1)) / Decimal(4)
        s1 = (Decimal(10) + Decimal(2) * sqrt5).sqrt() / Decimal(4)
        s2 = (Decimal(10) - Decimal(2) * sqrt5).sqrt() / Decimal(4)

        u0 = tuple(s_scale * c for c in (Decimal(1), c1, c2, c2, c1))
        u1 = tuple(s_scale * s for s in (Decimal(0), s1, s2, -s2, -s1))
        v0 = tuple(s_scale * c for c in (Decimal(1), c2, c1, c1, c2))
        v1 = tuple(s_scale * s for s in (Decimal(0), s2, -s1, s1, -s2))
        v2 = (inv_sqrt5,) * 5

    with localcontext() as ctx:
        ctx.prec = prec
        return tuple(tuple(+x for x in row) for row in (u0, u1, v0, v1, v2))


def _bi_injective_decimal_rows(
    prec: int = DEFAULT_DECIMAL_PRECISION,
) -> Tuple[Tuple[Decimal, ...], ...]:
    """Bi-injective totally-dense R^5 = E_parallel^2 + E_perp^3 algebraic basis.

    Rotates (u0, v2) of the de Bruijn basis by (1, sqrt(3))/2, placing the
    parallel/perpendicular kernels over Q(sqrt(5), sqrt(6)) so that both
    pi_parallel|_{Z^5} and pi_perp|_{Z^5} have trivial kernel and dense image.
    """
    with localcontext() as ctx:
        ctx.prec = prec + 20
        u0, u1, v0, v1, v2 = _debruijn_decimal_rows(prec + 20)
        sqrt3 = Decimal(3).sqrt()
        half = Decimal(1) / Decimal(2)
        u0_p = tuple(half * (a + sqrt3 * b) for a, b in zip(u0, v2))
        v2_p = tuple(half * (-sqrt3 * a + b) for a, b in zip(u0, v2))
    with localcontext() as ctx:
        ctx.prec = prec
        return tuple(tuple(+x for x in row) for row in (u0_p, u1, v0, v1, v2_p))


def _invert_fraction_matrix(
    mat: Sequence[Sequence[Fraction]],
) -> Tuple[Tuple[Fraction, ...], ...]:
    n = len(mat)
    work = [
        [Fraction(v) for v in row] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i, row in enumerate(mat)
    ]
    for i in range(n):
        pivot = next((j for j in range(i, n) if work[j][i] != 0), -1)
        _require(pivot >= 0, "singular matrix in rational Cayley transform")
        if pivot != i:
            work[i], work[pivot] = work[pivot], work[i]
        scale = work[i][i]
        work[i] = [v / scale for v in work[i]]
        for j in range(n):
            if j != i and work[j][i] != 0:
                factor = work[j][i]
                work[j] = [a - factor * b for a, b in zip(work[j], work[i])]
    return tuple(tuple(row[n:]) for row in work)


def _cayley_rational_rows(
    target_rows: Tuple[Tuple[Decimal, ...], ...], max_denominator: int
) -> Tuple[Tuple[Fraction, ...], ...]:
    """Exact SO(5, Q) matrix approximating a SO(5, R) target via Cayley transform."""
    _require(
        type(max_denominator) is int and 1 <= max_denominator <= 10_000_000,
        "max_denominator must be an integer in [1, 10_000_000]",
    )
    # Build floating-point target and ensure det = +1 by optional last-row sign flip.
    r_flt = [[float(x) for x in row] for row in target_rows]
    # Compute (I - R)(I + R)^(-1) using exact float Gauss-Jordan in 5x5.
    i_plus_r = [
        [r_flt[i][j] + (1.0 if i == j else 0.0) for j in range(5)] for i in range(5)
    ]
    i_minus_r = [
        [(1.0 if i == j else 0.0) - r_flt[i][j] for j in range(5)] for i in range(5)
    ]
    # Solve (I + R)^T * A^T = (I - R)^T  ==> A = (I - R)(I + R)^(-1)
    aug = [i_plus_r[i] + [1.0 if i == j else 0.0 for j in range(5)] for i in range(5)]
    for i in range(5):
        pivot = max(range(i, 5), key=lambda r: abs(aug[r][i]))
        _require(abs(aug[pivot][i]) > 1e-9, "target rotation has eigenvalue near -1")
        aug[i], aug[pivot] = aug[pivot], aug[i]
        div = aug[i][i]
        aug[i] = [v / div for v in aug[i]]
        for j in range(5):
            if j != i:
                fac = aug[j][i]
                aug[j] = [a - fac * b for a, b in zip(aug[j], aug[i])]
    inv_i_plus_r = [row[5:] for row in aug]
    a_flt = [
        [sum(i_minus_r[i][k] * inv_i_plus_r[k][j] for k in range(5)) for j in range(5)]
        for i in range(5)
    ]
    a_q = [[Fraction(0) for _ in range(5)] for _ in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            val = 0.5 * (a_flt[i][j] - a_flt[j][i])
            frac = Fraction(val).limit_denominator(max_denominator)
            a_q[i][j] = frac
            a_q[j][i] = -frac
    i_plus_aq = [
        [a_q[i][j] + (Fraction(1) if i == j else Fraction(0)) for j in range(5)]
        for i in range(5)
    ]
    i_minus_aq = [
        [(Fraction(1) if i == j else Fraction(0)) - a_q[i][j] for j in range(5)]
        for i in range(5)
    ]
    inv_q = _invert_fraction_matrix(i_plus_aq)
    r_q = tuple(
        tuple(
            sum((i_minus_aq[i][k] * inv_q[k][j] for k in range(5)), Fraction(0))
            for j in range(5)
        )
        for i in range(5)
    )
    return r_q


def _compute_zonotope_facets(
    perp_rows: Tuple[Tuple[Any, ...], ...],
    precision_mode: PrecisionMode,
    decimal_precision: int,
) -> Tuple[Tuple[Tuple[Any, Any, Any], Any], ...]:
    """Exact H-representation pairs (normal, support_bound) of W = pi_perp([-1/2, 1/2]^5)."""
    cols = [tuple(perp_rows[r][c] for r in range(3)) for c in range(5)]
    facets = []
    if precision_mode is PrecisionMode.EXACT_RATIONAL_FRACTION:
        half = Fraction(1, 2)
        for i in range(5):
            for j in range(i + 1, 5):
                n = _cross3(cols[i], cols[j])
                if any(comp != 0 for comp in n):
                    # Exact rational normal without square root preserves exactness.
                    bound = half * sum(abs(_dot(n, col)) for col in cols)
                    facets.append((n, bound))
    elif precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
        with localcontext() as ctx:
            ctx.prec = decimal_precision
            half_d = Decimal("0.5")
            for i in range(5):
                for j in range(i + 1, 5):
                    n = _cross3(cols[i], cols[j])
                    norm_sq = _dot(n, n)
                    if norm_sq > Decimal("1e-60"):
                        norm = norm_sq.sqrt()
                        n_unit = (n[0] / norm, n[1] / norm, n[2] / norm)
                        bound_d = half_d * sum(
                            (abs(_dot(n_unit, col)) for col in cols), Decimal(0)
                        )
                        facets.append((n_unit, bound_d))
    else:
        for i in range(5):
            for j in range(i + 1, 5):
                n = _cross3(cols[i], cols[j])
                norm = math.sqrt(sum(c * c for c in n))
                if norm > 1e-12:
                    n_unit_f = (n[0] / norm, n[1] / norm, n[2] / norm)
                    bound_f = 0.5 * sum(abs(_dot(n_unit_f, col)) for col in cols)
                    facets.append((n_unit_f, bound_f))
    _require(len(facets) > 0, "degenerate perpendicular projection spans < 3D")
    return tuple(facets)


@dataclass(frozen=True)
class ZonotopeEvaluation:
    """Result of evaluating a candidate 5D state against W = pi_perp([-alpha/2, alpha/2]^5)."""

    member: bool
    reason: ZonotopeReason
    gauge: Optional[float]
    signed_margin: Optional[float]
    exact_gauge: Optional[Scalar]
    exact_signed_margin: Optional[Scalar]
    scale: float
    parallel_coords: Optional[Tuple[float, float]]
    perpendicular_coords: Optional[Tuple[float, float, float]]
    precision_mode: PrecisionMode


@dataclass(frozen=True)
class CutAndProject5D:
    """5D superspace decomposition R^5 = E_parallel^2 + E_perp^3 and hypercube zonotope."""

    family: BasisFamily5D
    precision_mode: PrecisionMode
    rows: Tuple[Tuple[Scalar, ...], ...]
    decimal_precision: int = DEFAULT_DECIMAL_PRECISION
    max_denominator: Optional[int] = None
    source_family: Optional[BasisFamily5D] = None
    facets: Tuple[Tuple[Tuple[Scalar, Scalar, Scalar], Scalar], ...] = field(init=False)
    orthogonality_residual: float = field(init=False)
    config_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require(type(self.family) is BasisFamily5D, "invalid basis family")
        _require(type(self.precision_mode) is PrecisionMode, "invalid precision mode")
        _require(
            len(self.rows) == 5 and all(len(r) == 5 for r in self.rows),
            "5x5 matrix required",
        )
        if self.precision_mode is PrecisionMode.EXACT_RATIONAL_FRACTION:
            _require(
                all(type(x) is Fraction for row in self.rows for x in row),
                "EXACT_RATIONAL_FRACTION requires Fraction entries",
            )
            max_err_q = Fraction(0)
            for i in range(5):
                for j in range(i + 1):
                    expected = Fraction(1 if i == j else 0)
                    err_q = abs(_dot(self.rows[i], self.rows[j]) - expected)
                    if err_q > max_err_q:
                        max_err_q = err_q
            _require(max_err_q == 0, "rational basis must be exact-orthogonal")
            res_f = 0.0
        elif self.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
            _require(
                all(type(x) is Decimal for row in self.rows for x in row),
                "CONTROLLED_DECIMAL_80 requires Decimal entries",
            )
            with localcontext() as ctx:
                ctx.prec = self.decimal_precision
                max_err_d = Decimal(0)
                for i in range(5):
                    for j in range(i + 1):
                        expected_d = Decimal(1 if i == j else 0)
                        err_d = abs(_dot(self.rows[i], self.rows[j]) - expected_d)
                        if err_d > max_err_d:
                            max_err_d = err_d
            _require(
                max_err_d < Decimal("1e-70"), "controlled decimal orthogonality failed"
            )
            res_f = float(max_err_d)
        else:
            _require(
                all(
                    type(x) is float and math.isfinite(x)
                    for row in self.rows
                    for x in row
                ),
                "IEEE754_FLOAT64 requires finite float entries",
            )
            max_err_f = 0.0
            for i in range(5):
                for j in range(i + 1):
                    expected_f = 1.0 if i == j else 0.0
                    err_f = abs(_dot(self.rows[i], self.rows[j]) - expected_f)
                    if err_f > max_err_f:
                        max_err_f = err_f
            _require(max_err_f < 1e-12, "float64 orthogonality failed")
            res_f = max_err_f

        facets = _compute_zonotope_facets(
            self.rows[2:], self.precision_mode, self.decimal_precision
        )
        object.__setattr__(self, "facets", facets)
        object.__setattr__(self, "orthogonality_residual", res_f)
        object.__setattr__(
            self,
            "config_id",
            _fingerprint(
                "cut-and-project-5d/v1",
                {
                    "policy_id": ZONO_POLICY_ID,
                    "family": self.family.value,
                    "precision_mode": self.precision_mode.value,
                    "decimal_precision": self.decimal_precision,
                    "max_denominator": self.max_denominator,
                    "source_family": (
                        self.source_family.value if self.source_family else None
                    ),
                    "rows": [[str(x) for x in row] for row in self.rows],
                },
            ),
        )

    @property
    def parallel_lattice_injective(self) -> bool:
        return (
            self.family is BasisFamily5D.BI_INJECTIVE_5D
            and self.precision_mode is not PrecisionMode.EXACT_RATIONAL_FRACTION
        )

    @property
    def perpendicular_lattice_injective(self) -> bool:
        return self.family in (
            BasisFamily5D.DE_BRUIJN_5D,
            BasisFamily5D.BI_INJECTIVE_5D,
        )

    @property
    def perpendicular_lattice_dense_in_r3(self) -> bool:
        return self.family is BasisFamily5D.BI_INJECTIVE_5D

    @property
    def ideal_model_set_aperiodic(self) -> bool:
        # Any rational orthogonal approximation has nontrivial periodic lattice intersection.
        return self.family in (
            BasisFamily5D.DE_BRUIJN_5D,
            BasisFamily5D.BI_INJECTIVE_5D,
        )

    @classmethod
    def de_bruijn(
        cls,
        precision_mode: PrecisionMode = PrecisionMode.CONTROLLED_DECIMAL_80,
        decimal_precision: int = DEFAULT_DECIMAL_PRECISION,
    ) -> CutAndProject5D:
        _require(
            precision_mode
            in (PrecisionMode.CONTROLLED_DECIMAL_80, PrecisionMode.IEEE754_FLOAT64),
            "irrational de Bruijn basis requires Decimal or float64 precision mode",
        )
        dec_rows = _debruijn_decimal_rows(decimal_precision)
        rows: Tuple[Tuple[Scalar, ...], ...] = (
            dec_rows
            if precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80
            else tuple(tuple(float(x) for x in r) for r in dec_rows)
        )
        return cls(
            family=BasisFamily5D.DE_BRUIJN_5D,
            precision_mode=precision_mode,
            rows=rows,
            decimal_precision=decimal_precision,
        )

    @classmethod
    def bi_injective(
        cls,
        precision_mode: PrecisionMode = PrecisionMode.CONTROLLED_DECIMAL_80,
        decimal_precision: int = DEFAULT_DECIMAL_PRECISION,
    ) -> CutAndProject5D:
        _require(
            precision_mode
            in (PrecisionMode.CONTROLLED_DECIMAL_80, PrecisionMode.IEEE754_FLOAT64),
            "irrational bi-injective basis requires Decimal or float64 precision mode",
        )
        dec_rows = _bi_injective_decimal_rows(decimal_precision)
        rows: Tuple[Tuple[Scalar, ...], ...] = (
            dec_rows
            if precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80
            else tuple(tuple(float(x) for x in r) for r in dec_rows)
        )
        return cls(
            family=BasisFamily5D.BI_INJECTIVE_5D,
            precision_mode=precision_mode,
            rows=rows,
            decimal_precision=decimal_precision,
        )

    @classmethod
    def rational_convergent(
        cls,
        max_denominator: int = 256,
        *,
        source_family: BasisFamily5D = BasisFamily5D.BI_INJECTIVE_5D,
    ) -> CutAndProject5D:
        _require(
            source_family
            in (BasisFamily5D.DE_BRUIJN_5D, BasisFamily5D.BI_INJECTIVE_5D),
            "source_family must be DE_BRUIJN_5D or BI_INJECTIVE_5D",
        )
        target = (
            _debruijn_decimal_rows(DEFAULT_DECIMAL_PRECISION)
            if source_family is BasisFamily5D.DE_BRUIJN_5D
            else _bi_injective_decimal_rows(DEFAULT_DECIMAL_PRECISION)
        )
        q_rows = _cayley_rational_rows(target, max_denominator)
        return cls(
            family=BasisFamily5D.RATIONAL_CONVERGENT_5D,
            precision_mode=PrecisionMode.EXACT_RATIONAL_FRACTION,
            rows=q_rows,
            max_denominator=max_denominator,
            source_family=source_family,
        )

    def _coerce_vector(self, x: object) -> Optional[Tuple[Scalar, ...]]:
        if not isinstance(x, (tuple, list)) or len(x) != 5:
            return None
        if not all(_is_real_scalar(v) for v in x):
            return None
        if self.precision_mode is PrecisionMode.EXACT_RATIONAL_FRACTION:
            return tuple(
                (
                    v
                    if type(v) is Fraction
                    else (Fraction(v) if type(v) is int else Fraction(str(v)))
                )
                for v in x
            )
        if self.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
            with localcontext() as ctx:
                ctx.prec = self.decimal_precision
                return tuple(
                    (
                        v
                        if type(v) is Decimal
                        else (
                            Decimal(v.numerator) / Decimal(v.denominator)
                            if type(v) is Fraction
                            else (Decimal(v) if type(v) is int else Decimal(str(v)))
                        )
                    )
                    for v in x
                )
        return tuple(float(v) for v in x)

    def project_spaces(
        self, x: Sequence[Any]
    ) -> Tuple[Tuple[Scalar, Scalar], Tuple[Scalar, Scalar, Scalar]]:
        vec = self._coerce_vector(x)
        _require(vec is not None, "input must be a finite 5-element real vector")
        assert vec is not None
        if self.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
            with localcontext() as ctx:
                ctx.prec = self.decimal_precision
                u0 = _dot(self.rows[0], vec)
                u1 = _dot(self.rows[1], vec)
                y0 = _dot(self.rows[2], vec)
                y1 = _dot(self.rows[3], vec)
                y2 = _dot(self.rows[4], vec)
                return (u0, u1), (y0, y1, y2)
        u0 = _dot(self.rows[0], vec)
        u1 = _dot(self.rows[1], vec)
        y0 = _dot(self.rows[2], vec)
        y1 = _dot(self.rows[3], vec)
        y2 = _dot(self.rows[4], vec)
        return (u0, u1), (y0, y1, y2)

    def zonotope_gauge_perp(self, y: Tuple[Scalar, Scalar, Scalar]) -> Scalar:
        """Minkowski gauge mu_W(y) = max_{i<j} |<n_ij, y>| / h_W(n_ij)."""
        if self.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
            with localcontext() as ctx:
                ctx.prec = self.decimal_precision
                ratios = [abs(_dot(n, y)) / bound for n, bound in self.facets]
                return max(ratios)
        ratios = [abs(_dot(n, y)) / bound for n, bound in self.facets]
        return max(ratios)

    def evaluate_zonotope(
        self,
        x: object,
        scale: Union[int, float, Fraction, Decimal] = 1,
        *,
        boundary_tol: float = 0.0,
    ) -> ZonotopeEvaluation:
        """Evaluate x against scaled canonical hypercube projection alpha * pi_perp([-1/2, 1/2]^5)."""
        if not _is_positive_real(scale):
            return ZonotopeEvaluation(
                False,
                ZonotopeReason.INVALID_INPUT,
                None,
                None,
                None,
                None,
                float("nan"),
                None,
                None,
                self.precision_mode,
            )
        vec = self._coerce_vector(x)
        if vec is None:
            return ZonotopeEvaluation(
                False,
                ZonotopeReason.INVALID_INPUT,
                None,
                None,
                None,
                None,
                float(scale),
                None,
                None,
                self.precision_mode,
            )
        u, y = self.project_spaces(vec)
        gauge_s = self.zonotope_gauge_perp(y)
        if self.precision_mode is PrecisionMode.EXACT_RATIONAL_FRACTION:
            scale_q = (
                scale
                if type(scale) is Fraction
                else (
                    Fraction(scale)
                    if type(scale) in (int, Decimal)
                    else Fraction(str(scale))
                )
            )
            assert isinstance(gauge_s, Fraction)
            margin_q = scale_q - gauge_s
            scale_s: Scalar = scale_q
            margin: Scalar = margin_q
            is_zero = margin_q == 0
            is_pos = margin_q > 0
        elif self.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
            with localcontext() as ctx:
                ctx.prec = self.decimal_precision
                scale_d = (
                    scale
                    if type(scale) is Decimal
                    else (
                        Decimal(scale.numerator) / Decimal(scale.denominator)
                        if type(scale) is Fraction
                        else (
                            Decimal(scale)
                            if type(scale) is int
                            else Decimal(str(scale))
                        )
                    )
                )
                assert isinstance(gauge_s, Decimal)
                margin_d = scale_d - gauge_s
                scale_s = scale_d
                margin = margin_d
                is_zero = margin_d == 0
                is_pos = margin_d > 0
        else:
            scale_f = float(scale)
            assert isinstance(gauge_s, float)
            margin_f_exact = scale_f - gauge_s
            scale_s = scale_f
            margin = margin_f_exact
            is_zero = margin_f_exact == 0.0
            is_pos = margin_f_exact > 0.0

        margin_f = float(margin)
        gauge_f = float(gauge_s)
        tol = float(boundary_tol)
        if abs(margin_f) <= tol if tol > 0.0 else is_zero:
            member = True
            reason = ZonotopeReason.ON_BOUNDARY
        elif margin_f > tol if tol > 0.0 else is_pos:
            member = True
            reason = ZonotopeReason.INSIDE
        else:
            member = False
            reason = ZonotopeReason.OUTSIDE

        return ZonotopeEvaluation(
            member=member,
            reason=reason,
            gauge=gauge_f,
            signed_margin=margin_f,
            exact_gauge=gauge_s,
            exact_signed_margin=margin,
            scale=float(scale_s),
            parallel_coords=(float(u[0]), float(u[1])),
            perpendicular_coords=(float(y[0]), float(y[1]), float(y[2])),
            precision_mode=self.precision_mode,
        )

    def rows_as_floats(self) -> Tuple[Tuple[float, ...], ...]:
        """Float64 view for vectorized NumPy baseline comparisons only."""
        return tuple(tuple(float(x) for x in r) for r in self.rows)

    def facets_as_floats(self) -> Tuple[Tuple[Tuple[float, float, float], float], ...]:
        """Float64 facet normals & bounds for vectorized NumPy evaluation only."""
        return tuple(
            ((float(n[0]), float(n[1]), float(n[2])), float(b)) for n, b in self.facets
        )
