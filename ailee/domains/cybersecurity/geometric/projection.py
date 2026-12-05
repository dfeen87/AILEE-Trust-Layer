# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Exact orthogonal decompositions for Phase I mathematical experiments.

Inspired by the cut-and-project acceptance predicate investigated by Marcel
Krüger and Don Michael Feeney Jr. (May 2026). No modular map or cryptographic
hardness assumption is implemented.

Rows store a + b√2 with integer a,b and a shared positive norm squared s.
Actual orthonormal coordinates are row·(x + γ) / √s, in feature ticks.
Keeping the numerator and s separate permits exact membership comparisons.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import total_ordering
from math import isqrt
from typing import Optional, Tuple

from .invariants import (
    MAX_ABS_TICKS,
    MAX_FEATURES,
    NUMERICAL_CONTRACT,
    FeatureSchema,
    _bounded_tuple,
    _fingerprint,
    _integer,
    _require,
)

MAX_MATRIX_COMPONENT = 10_000
MAX_NORMALIZER_SQUARED = MAX_MATRIX_COMPONENT**2
# A sum of at most MAX_FEATURES terms with |x_i + γ_i| <= 2 MAX_ABS_TICKS.
MAX_COORDINATE_COMPONENT = MAX_FEATURES * MAX_MATRIX_COMPONENT * 2 * MAX_ABS_TICKS
MAX_SQUARED_COMPONENT = 12 * MAX_FEATURES * MAX_COORDINATE_COMPONENT**2
MAX_QUADRATIC_COMPONENT = 2**120


def _sign_parts(a: int, b: int) -> int:
    """Sign of a+b√2, without rounding or computing √2."""
    if a == 0:
        return (b > 0) - (b < 0)
    if b == 0 or (a > 0) == (b > 0):
        return 1 if a > 0 else -1
    magnitude = a * a - 2 * b * b
    # Irrationality of √2 excludes equality for nonzero opposite-sign terms.
    return ((magnitude > 0) - (magnitude < 0)) * (1 if a > 0 else -1)


@total_ordering
@dataclass(frozen=True)
class Quadratic:
    """A bounded exact algebraic integer a + b√2 (no float conversion)."""

    a: int
    b: int = 0

    def __post_init__(self) -> None:
        _require(
            _integer(self.a, -MAX_QUADRATIC_COMPONENT, MAX_QUADRATIC_COMPONENT)
            and _integer(self.b, -MAX_QUADRATIC_COMPONENT, MAX_QUADRATIC_COMPONENT),
            "quadratic components must be bounded integers",
        )

    def __lt__(self, other: object) -> bool:
        if type(other) is not Quadratic:
            return NotImplemented
        return _sign_parts(self.a - other.a, self.b - other.b) < 0

    def __add__(self, other: Quadratic) -> Quadratic:
        if type(other) is not Quadratic:
            return NotImplemented
        return Quadratic(self.a + other.a, self.b + other.b)

    def __sub__(self, other: Quadratic) -> Quadratic:
        if type(other) is not Quadratic:
            return NotImplemented
        return Quadratic(self.a - other.a, self.b - other.b)

    def __mul__(self, other: Quadratic) -> Quadratic:
        if type(other) is not Quadratic:
            return NotImplemented
        return Quadratic(
            self.a * other.a + 2 * self.b * other.b, self.a * other.b + self.b * other.a
        )

    def __neg__(self) -> Quadratic:
        return Quadratic(-self.a, -self.b)

    def __abs__(self) -> Quadratic:
        return -self if self.sign < 0 else self

    @property
    def sign(self) -> int:
        return _sign_parts(self.a, self.b)


_ZERO = Quadratic(0)
_ONE = Quadratic(1)
_SQRT2 = Quadratic(0, 1)
_Row = Tuple[Quadratic, ...]
_Rows = Tuple[_Row, ...]


class ProjectionKind(str, Enum):
    RATIONAL_ORTHOGONAL = "RATIONAL_ORTHOGONAL"
    SQRT2_CUT_AND_PROJECT = "SQRT2_CUT_AND_PROJECT"


def _coordinate(value: object, limit: int = MAX_COORDINATE_COMPONENT) -> bool:
    return (
        type(value) is Quadratic
        and _integer(value.a, -limit, limit)
        and _integer(value.b, -limit, limit)
    )


def _matrix(value: object, dimension: int, minimum_rows: int) -> bool:
    return _bounded_tuple(value, minimum_rows, dimension) and all(
        _bounded_tuple(row, dimension, dimension)
        and all(_coordinate(coef, MAX_MATRIX_COMPONENT) for coef in row)
        for row in value  # type: ignore[union-attr]
    )


def _dot(left: _Row, right: _Row) -> Quadratic:
    a = b = 0
    for x, y in zip(left, right):
        a += x.a * y.a + 2 * x.b * y.b
        b += x.a * y.b + x.b * y.a
    return Quadratic(a, b)


def _paired_rows(n: int, c: Quadratic, s: Quadratic) -> Tuple[_Rows, _Rows]:
    """The direct product of orthogonal two-dimensional decompositions."""
    _require(n >= 2 and n % 2 == 0, "paired decomposition requires even dimension")
    parallel, perpendicular = [], []
    for i in range(0, n, 2):
        u, v = [_ZERO] * n, [_ZERO] * n
        u[i], u[i + 1] = c, s
        v[i], v[i + 1] = -s, c
        parallel.append(tuple(u))
        perpendicular.append(tuple(v))
    return tuple(parallel), tuple(perpendicular)


def _offset(
    schema: FeatureSchema, offset_ticks: Optional[Tuple[int, ...]]
) -> Tuple[int, ...]:
    _require(type(schema) is FeatureSchema, "a validated feature schema is required")
    return (0,) * len(schema.features) if offset_ticks is None else offset_ticks


def _integer_rows(rows: object, n: int, minimum: int) -> _Rows:
    _require(_bounded_tuple(rows, minimum, n), "invalid rational matrix dimensions")
    result = []
    for row in rows:  # type: ignore[union-attr]
        _require(_bounded_tuple(row, n, n), "invalid rational row dimensions")
        _require(
            all(
                _integer(value, -MAX_MATRIX_COMPONENT, MAX_MATRIX_COMPONENT)
                for value in row
            ),
            "invalid rational coefficient",
        )
        result.append(tuple(Quadratic(value) for value in row))
    return tuple(result)


@dataclass(frozen=True)
class ProjectionResult:
    projection_id: str
    normalizer_squared: int
    parallel: Tuple[Quadratic, ...]
    perpendicular: Tuple[Quadratic, ...]

    @property
    def discarded_dimensions(self) -> int:
        """Continuous-state dimensions not used by the window predicate."""
        return len(self.parallel)


@dataclass(frozen=True)
class ProjectionConfig:
    """Complete mutually orthogonal row bases of E∥ and E⊥.

    Only the exact, canonical paired √2 family carries the cut-and-project
    classification. Arbitrary rational rotations are non-aperiodic reference
    geometry, even when they approximate the irrational orientation closely.
    """

    schema: FeatureSchema
    kind: ProjectionKind
    parallel_rows: _Rows
    perpendicular_rows: _Rows
    normalizer_squared: int
    offset_ticks: Tuple[int, ...]
    projection_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require(
            type(self.schema) is FeatureSchema and type(self.kind) is ProjectionKind,
            "invalid projection kind or feature schema",
        )
        n = len(self.schema.features)
        _require(
            _integer(self.normalizer_squared, 1, MAX_NORMALIZER_SQUARED),
            "invalid squared normalizer",
        )
        _require(
            _matrix(self.parallel_rows, n, 0)
            and _matrix(self.perpendicular_rows, n, 1),
            "malformed projection matrices",
        )
        rows = self.parallel_rows + self.perpendicular_rows
        _require(
            len(rows) == n,
            "parallel and perpendicular dimensions must sum to ambient dimension",
        )
        _require(
            _bounded_tuple(self.offset_ticks, n, n)
            and all(
                _integer(value, -MAX_ABS_TICKS, MAX_ABS_TICKS)
                for value in self.offset_ticks
            ),
            "invalid projection offset",
        )

        if self.kind is ProjectionKind.RATIONAL_ORTHOGONAL:
            _require(
                all(coef.b == 0 for row in rows for coef in row),
                "rational rows must be rational",
            )
            _require(
                isqrt(self.normalizer_squared) ** 2 == self.normalizer_squared,
                "rational normalization must have an exact integer denominator",
            )
        else:
            parallel, perpendicular = _paired_rows(n, _ONE, _SQRT2)
            _require(
                self.normalizer_squared == 3
                and self.parallel_rows == parallel
                and self.perpendicular_rows == perpendicular,
                "cut-and-project classification requires the exact paired sqrt(2) construction",
            )

        # Gram matrix = sI establishes full rank, normalized rows and the
        # orthogonal direct sum exactly, with zero numerical tolerance.
        for i, row in enumerate(rows):
            for j in range(i + 1):
                expected = Quadratic(self.normalizer_squared if i == j else 0)
                _require(
                    _dot(row, rows[j]) == expected,
                    "projection rows are degenerate, non-normalized or non-orthogonal",
                )

        object.__setattr__(
            self,
            "projection_id",
            _fingerprint(
                "projection/v1",
                {
                    "numerical_contract": NUMERICAL_CONTRACT,
                    "schema_id": self.schema.schema_id,
                    "kind": self.kind.value,
                    "parallel_rows": [
                        [asdict(coef) for coef in row] for row in self.parallel_rows
                    ],
                    "perpendicular_rows": [
                        [asdict(coef) for coef in row]
                        for row in self.perpendicular_rows
                    ],
                    "normalizer_squared": self.normalizer_squared,
                    "offset_ticks": self.offset_ticks,
                },
            ),
        )

    @property
    def ambient_dimension(self) -> int:
        return len(self.schema.features)

    @property
    def projected_dimension(self) -> int:
        return len(self.perpendicular_rows)

    @property
    def discarded_dimensions(self) -> int:
        return len(self.parallel_rows)

    @property
    def internal_lattice_injective(self) -> bool:
        """Injectivity of exact internal coordinates on the integer-tick lattice.

        For the paired irrational family, b - a√2 = 0 for integers a,b only
        when both vanish. This is distinct from injectivity on continuous R^N
        and does not make the window membership bit a full-state test.
        """
        return (
            self.projected_dimension == self.ambient_dimension
            or self.kind is ProjectionKind.SQRT2_CUT_AND_PROJECT
        )

    @classmethod
    def rational(
        cls,
        schema: FeatureSchema,
        parallel_rows: Tuple[Tuple[int, ...], ...],
        perpendicular_rows: Tuple[Tuple[int, ...], ...],
        denominator: int,
        *,
        offset_ticks: Optional[Tuple[int, ...]] = None,
    ) -> ProjectionConfig:
        offset = _offset(schema, offset_ticks)
        _require(
            _integer(denominator, 1, MAX_MATRIX_COMPONENT),
            "invalid rational denominator",
        )
        n = len(schema.features)
        return cls(
            schema,
            ProjectionKind.RATIONAL_ORTHOGONAL,
            _integer_rows(parallel_rows, n, 0),
            _integer_rows(perpendicular_rows, n, 1),
            denominator**2,
            offset,
        )

    @classmethod
    def identity(cls, schema: FeatureSchema) -> ProjectionConfig:
        """Full-state conventional reference: E∥={0}."""
        _require(
            type(schema) is FeatureSchema, "a validated feature schema is required"
        )
        n = len(schema.features)
        return cls.rational(
            schema, (), tuple(tuple(int(i == j) for j in range(n)) for i in range(n)), 1
        )

    @classmethod
    def paired_rational(
        cls,
        schema: FeatureSchema,
        cosine_numerator: int = 5289,
        sine_numerator: int = 7480,
        denominator: int = 9161,
        *,
        offset_ticks: Optional[Tuple[int, ...]] = None,
    ) -> ProjectionConfig:
        """Rational rotation closely approximating the canonical √2 family."""
        offset = _offset(schema, offset_ticks)
        _require(
            _integer(cosine_numerator, -MAX_MATRIX_COMPONENT, MAX_MATRIX_COMPONENT)
            and _integer(sine_numerator, -MAX_MATRIX_COMPONENT, MAX_MATRIX_COMPONENT)
            and _integer(denominator, 1, MAX_MATRIX_COMPONENT),
            "invalid rational coefficients",
        )
        parallel, perpendicular = _paired_rows(
            len(schema.features), Quadratic(cosine_numerator), Quadratic(sine_numerator)
        )
        return cls(
            schema,
            ProjectionKind.RATIONAL_ORTHOGONAL,
            parallel,
            perpendicular,
            denominator**2,
            offset,
        )

    @classmethod
    def cut_and_project_sqrt2(
        cls, schema: FeatureSchema, *, offset_ticks: Optional[Tuple[int, ...]] = None
    ) -> ProjectionConfig:
        """Exact irrational paired superspace; no rational approximation of √2."""
        offset = _offset(schema, offset_ticks)
        parallel, perpendicular = _paired_rows(len(schema.features), _ONE, _SQRT2)
        return cls(
            schema,
            ProjectionKind.SQRT2_CUT_AND_PROJECT,
            parallel,
            perpendicular,
            3,
            offset,
        )

    def project(self, ticks: Tuple[int, ...]) -> ProjectionResult:
        """O(N²) bounded orthogonal coordinates; no discarded-state security claim."""
        checked = self.schema.validate_vector(ticks)
        shifted = tuple(
            value + offset for value, offset in zip(checked, self.offset_ticks)
        )

        def coordinates(rows: _Rows) -> Tuple[Quadratic, ...]:
            return tuple(
                Quadratic(
                    sum(coef.a * value for coef, value in zip(row, shifted)),
                    sum(coef.b * value for coef, value in zip(row, shifted)),
                )
                for row in rows
            )

        return ProjectionResult(
            self.projection_id,
            self.normalizer_squared,
            coordinates(self.parallel_rows),
            coordinates(self.perpendicular_rows),
        )
