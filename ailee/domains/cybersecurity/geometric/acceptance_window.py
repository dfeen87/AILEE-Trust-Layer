# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Compact closed acceptance windows with exact algebraic boundary semantics.

All coordinates are projection numerators sharing a squared normalizer s.
Box margin is signed nearest-face slack (divided by √s in feature ticks);
sphere margin is signed *squared* radius slack (divided by s in ticks²).
Neither margin is a risk probability or authentication signal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional, Tuple, Union

from .invariants import MAX_FEATURES, _bounded_tuple, _fingerprint, _integer, _require
from .projection import (
    MAX_NORMALIZER_SQUARED,
    MAX_SQUARED_COMPONENT,
    Quadratic,
    _coordinate,
)


class WindowKind(str, Enum):
    HYPERRECTANGLE = "HYPERRECTANGLE"
    HYPERSPHERE = "HYPERSPHERE"


class WindowReason(str, Enum):
    INSIDE = "INSIDE"
    ON_BOUNDARY = "ON_BOUNDARY"
    OUTSIDE = "OUTSIDE"
    INVALID_POINT = "INVALID_POINT"
    SCALE_MISMATCH = "SCALE_MISMATCH"


class MarginKind(str, Enum):
    FACE_SLACK = "FACE_SLACK"
    SQUARED_RADIUS_SLACK = "SQUARED_RADIUS_SLACK"


@dataclass(frozen=True)
class WindowEvaluation:
    member: bool
    reason: WindowReason
    margin: Optional[Quadratic]
    margin_kind: MarginKind
    normalizer_squared: int


def _coordinates(value: object, dimension: Optional[int] = None) -> bool:
    minimum, maximum = (
        (1, MAX_FEATURES) if dimension is None else (dimension, dimension)
    )
    return _bounded_tuple(value, minimum, maximum) and all(
        _coordinate(item) for item in value  # type: ignore[union-attr]
    )


def _squared_distance(
    point: Tuple[Quadratic, ...], center: Tuple[Quadratic, ...]
) -> Quadratic:
    # Called only with validated, equal-dimensional coordinates.
    a = b = 0
    for value, origin in zip(point, center):
        da, db = value.a - origin.a, value.b - origin.b
        a += da * da + 2 * db * db
        b += 2 * da * db
    return Quadratic(a, b)


def _max_deviation(
    point: Tuple[Quadratic, ...], center: Tuple[Quadratic, ...]
) -> Quadratic:
    return max(abs(value - origin) for value, origin in zip(point, center))


def _invalid_point(
    point: object,
    dimension: int,
    actual_scale: object,
    scale: int,
    margin_kind: MarginKind,
) -> Optional[WindowEvaluation]:
    if type(actual_scale) is not int or actual_scale != scale:
        return WindowEvaluation(
            False, WindowReason.SCALE_MISMATCH, None, margin_kind, scale
        )
    if not _coordinates(point, dimension):
        return WindowEvaluation(
            False, WindowReason.INVALID_POINT, None, margin_kind, scale
        )
    return None


def _membership(margin: Quadratic, kind: MarginKind, scale: int) -> WindowEvaluation:
    sign = margin.sign
    reason = (
        WindowReason.INSIDE
        if sign > 0
        else (WindowReason.ON_BOUNDARY if sign == 0 else WindowReason.OUTSIDE)
    )
    return WindowEvaluation(sign >= 0, reason, margin, kind, scale)


@dataclass(frozen=True)
class HyperrectangleWindow:
    """Product of non-degenerate closed intervals in perpendicular coordinates."""

    lower: Tuple[Quadratic, ...]
    upper: Tuple[Quadratic, ...]
    normalizer_squared: int
    window_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require(
            _integer(self.normalizer_squared, 1, MAX_NORMALIZER_SQUARED),
            "invalid window normalization",
        )
        _require(
            _coordinates(self.lower) and _coordinates(self.upper, len(self.lower)),
            "invalid box bounds",
        )
        _require(
            all(lo < hi for lo, hi in zip(self.lower, self.upper)),
            "box intervals must have positive width",
        )
        object.__setattr__(
            self,
            "window_id",
            _fingerprint(
                "acceptance-window/v1",
                {
                    "geometry": self.kind.value,
                    "lower": [asdict(value) for value in self.lower],
                    "upper": [asdict(value) for value in self.upper],
                    "normalizer_squared": self.normalizer_squared,
                    "boundary": "closed",
                },
            ),
        )

    @property
    def dimension(self) -> int:
        return len(self.lower)

    @property
    def kind(self) -> WindowKind:
        return WindowKind.HYPERRECTANGLE

    def evaluate(
        self, point: Tuple[Quadratic, ...], *, normalizer_squared: int
    ) -> WindowEvaluation:
        invalid = _invalid_point(
            point,
            self.dimension,
            normalizer_squared,
            self.normalizer_squared,
            MarginKind.FACE_SLACK,
        )
        if invalid is not None:
            return invalid
        margin = min(
            min(value - lo, hi - value)
            for value, lo, hi in zip(point, self.lower, self.upper)
        )
        return _membership(margin, MarginKind.FACE_SLACK, self.normalizer_squared)


@dataclass(frozen=True)
class HypersphereWindow:
    """A closed Euclidean ball with strictly positive squared radius."""

    center: Tuple[Quadratic, ...]
    radius_squared: Quadratic
    normalizer_squared: int
    window_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require(
            _integer(self.normalizer_squared, 1, MAX_NORMALIZER_SQUARED),
            "invalid window normalization",
        )
        _require(_coordinates(self.center), "invalid sphere center")
        _require(
            _coordinate(self.radius_squared, MAX_SQUARED_COMPONENT)
            and self.radius_squared.sign > 0,
            "invalid squared radius",
        )
        object.__setattr__(
            self,
            "window_id",
            _fingerprint(
                "acceptance-window/v1",
                {
                    "geometry": self.kind.value,
                    "center": [asdict(value) for value in self.center],
                    "radius_squared": asdict(self.radius_squared),
                    "normalizer_squared": self.normalizer_squared,
                    "boundary": "closed",
                },
            ),
        )

    @property
    def dimension(self) -> int:
        return len(self.center)

    @property
    def kind(self) -> WindowKind:
        return WindowKind.HYPERSPHERE

    def evaluate(
        self, point: Tuple[Quadratic, ...], *, normalizer_squared: int
    ) -> WindowEvaluation:
        invalid = _invalid_point(
            point,
            self.dimension,
            normalizer_squared,
            self.normalizer_squared,
            MarginKind.SQUARED_RADIUS_SLACK,
        )
        if invalid is not None:
            return invalid
        margin = self.radius_squared - _squared_distance(point, self.center)
        return _membership(
            margin, MarginKind.SQUARED_RADIUS_SLACK, self.normalizer_squared
        )


AcceptanceWindow = Union[HyperrectangleWindow, HypersphereWindow]


def _is_rational_window(window: AcceptanceWindow) -> bool:
    if type(window) is HyperrectangleWindow:
        return all(value.b == 0 for value in window.lower + window.upper)
    return window.radius_squared.b == 0 and all(value.b == 0 for value in window.center)
