# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Unit, mathematical fidelity, and property tests for 5D cut-and-project zonotope."""

from dataclasses import FrozenInstanceError
from decimal import Decimal, localcontext
from fractions import Fraction
import itertools
import random

import pytest

from ailee.domains.cybersecurity.geometric.zonotope_5d import (
    BasisFamily5D,
    CutAndProject5D,
    PrecisionMode,
    ZonotopeReason,
    ZonotopeValidationError,
)


@pytest.mark.parametrize(
    "builder",
    [
        lambda: CutAndProject5D.de_bruijn(PrecisionMode.CONTROLLED_DECIMAL_80),
        lambda: CutAndProject5D.bi_injective(PrecisionMode.CONTROLLED_DECIMAL_80),
        lambda: CutAndProject5D.de_bruijn(PrecisionMode.IEEE754_FLOAT64),
        lambda: CutAndProject5D.bi_injective(PrecisionMode.IEEE754_FLOAT64),
        lambda: CutAndProject5D.rational_convergent(
            64, source_family=BasisFamily5D.DE_BRUIJN_5D
        ),
        lambda: CutAndProject5D.rational_convergent(
            256, source_family=BasisFamily5D.BI_INJECTIVE_5D
        ),
    ],
)
def test_5d_basis_orthogonality_and_norm_conservation(builder):
    proj = builder()
    assert len(proj.facets) == 10
    if proj.precision_mode is PrecisionMode.EXACT_RATIONAL_FRACTION:
        assert proj.orthogonality_residual == 0.0
        assert not proj.ideal_model_set_aperiodic
        assert not proj.parallel_lattice_injective
    elif proj.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
        assert proj.orthogonality_residual < 1e-75
        assert proj.ideal_model_set_aperiodic
    else:
        assert proj.orthogonality_residual < 1e-13

    rng = random.Random(2026)
    for _ in range(64):
        x = tuple(Fraction(rng.randint(-10_000, 10_000), 1000) for _ in range(5))
        u, y = proj.project_spaces(x)
        if proj.precision_mode is PrecisionMode.EXACT_RATIONAL_FRACTION:
            norm_sq_proj = sum((c * c for c in u + y), Fraction(0))
            norm_sq_raw = sum((c * c for c in x), Fraction(0))
            assert norm_sq_proj == norm_sq_raw
        elif proj.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
            with localcontext() as ctx:
                ctx.prec = proj.decimal_precision
                x_d = tuple(Decimal(c.numerator) / Decimal(c.denominator) for c in x)
                norm_sq_proj = sum((c * c for c in u + y), Decimal(0))
                norm_sq_raw = sum((c * c for c in x_d), Decimal(0))
                assert abs(norm_sq_proj - norm_sq_raw) < Decimal("1e-70")


def test_canonical_hypercube_vertices_and_parallel_null_space():
    for proj in (
        CutAndProject5D.de_bruijn(PrecisionMode.CONTROLLED_DECIMAL_80),
        CutAndProject5D.bi_injective(PrecisionMode.CONTROLLED_DECIMAL_80),
        CutAndProject5D.rational_convergent(
            256, source_family=BasisFamily5D.BI_INJECTIVE_5D
        ),
    ):
        # Every vertex of [-1/2, 1/2]^5 must project inside or onto W = pi_perp([-1/2, 1/2]^5)
        for bits in itertools.product((-0.5, 0.5), repeat=5):
            res = proj.evaluate_zonotope(bits, scale=1, boundary_tol=1e-14)
            assert res.member, f"Hypercube vertex {bits} must lie in W"
            assert res.gauge is not None and res.gauge <= 1.0 + 1e-12

        # Any vector lying purely in E_parallel has zero perpendicular projection and gauge == 0
        for coeff in ((1.5, -2.5), (-10.0, 7.0)):
            if proj.precision_mode is PrecisionMode.CONTROLLED_DECIMAL_80:
                with localcontext() as ctx:
                    ctx.prec = proj.decimal_precision
                    x_par = tuple(
                        Decimal(str(coeff[0])) * proj.rows[0][k]
                        + Decimal(str(coeff[1])) * proj.rows[1][k]
                        for k in range(5)
                    )
            else:
                x_par = tuple(
                    Fraction(str(coeff[0])) * proj.rows[0][k]
                    + Fraction(str(coeff[1])) * proj.rows[1][k]
                    for k in range(5)
                )
            res = proj.evaluate_zonotope(x_par, scale=1)
            assert res.member and res.reason is ZonotopeReason.INSIDE
            assert res.gauge is not None and res.gauge < 1e-70


def test_zonotope_h_rep_matches_lp_feasibility():
    scipy_opt = pytest.importorskip("scipy.optimize")
    np = pytest.importorskip("numpy")
    proj = CutAndProject5D.bi_injective(PrecisionMode.IEEE754_FLOAT64)
    v_mat = np.array(proj.rows_as_floats()[2:], dtype=float)
    rng = np.random.default_rng(777)
    for _ in range(250):
        x = tuple(float(v) for v in rng.normal(0.0, 0.45, size=5))
        res = proj.evaluate_zonotope(x, scale=1.0)
        y = np.array(res.perpendicular_coords, dtype=float)
        lp = scipy_opt.linprog(
            np.zeros(5), A_eq=v_mat, b_eq=y, bounds=[(-0.5, 0.5)] * 5, method="highs"
        )
        # Skip points within 1e-12 of boundary to avoid simplex numeric tie ambiguity
        if res.signed_margin is not None and abs(res.signed_margin) > 1e-10:
            assert res.member == bool(lp.success)


def test_rational_convergent_error_monotonicity_and_precision_sensitivity():
    irr = CutAndProject5D.bi_injective(PrecisionMode.CONTROLLED_DECIMAL_80)
    irr_rows = irr.rows_as_floats()
    prev_err = float("inf")
    for max_den in (8, 32, 256, 4096):
        rat = CutAndProject5D.rational_convergent(
            max_den, source_family=BasisFamily5D.BI_INJECTIVE_5D
        )
        rat_rows = rat.rows_as_floats()
        err = max(
            abs(rat_rows[i][j] - irr_rows[i][j]) for i in range(5) for j in range(5)
        )
        assert err < prev_err
        prev_err = err
    assert prev_err < 1e-5

    # Boundary precision sensitivity: point within 1e-40 inside W vs float64 rounding
    f64 = CutAndProject5D.bi_injective(PrecisionMode.IEEE754_FLOAT64)
    # Construct a point along one facet normal direction at distance 1 - 1e-16
    n0, b0 = irr.facets[0]
    with localcontext() as ctx:
        ctx.prec = irr.decimal_precision
        # y = (1 - 1e-30) * b0 * n0 / ||n0||^2 (n0 is unit)
        y_target = tuple((Decimal(1) - Decimal("1e-30")) * b0 * c for c in n0)
        # Lift back to R^5 via V^T * y
        x_exact = tuple(
            sum((irr.rows[2 + r][k] * y_target[r] for r in range(3)), Decimal(0))
            for k in range(5)
        )
    res_dec = irr.evaluate_zonotope(x_exact, scale=1)
    assert res_dec.member and res_dec.exact_signed_margin is not None
    assert res_dec.exact_signed_margin > 0
    # Float64 conversion cannot distinguish 1e-30 below boundary
    res_f64 = f64.evaluate_zonotope(tuple(float(v) for v in x_exact), scale=1.0)
    assert abs(res_f64.signed_margin or 0.0) < 1e-14


def test_fail_closed_invalid_inputs_and_immutability():
    proj = CutAndProject5D.de_bruijn(PrecisionMode.CONTROLLED_DECIMAL_80)
    with pytest.raises(FrozenInstanceError):
        proj.decimal_precision = 10  # type: ignore[misc]
    for bad_x in (
        None,
        (),
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, float("nan")),
        (0.0, 0.0, 0.0, 0.0, float("inf")),
        (True, 0, 0, 0, 0),
        "12345",
    ):
        res = proj.evaluate_zonotope(bad_x, scale=1)
        assert not res.member and res.reason is ZonotopeReason.INVALID_INPUT
    for bad_scale in (0, -1, True, float("nan"), float("inf")):
        res = proj.evaluate_zonotope((0, 0, 0, 0, 0), scale=bad_scale)  # type: ignore[arg-type]
        assert not res.member and res.reason is ZonotopeReason.INVALID_INPUT
    with pytest.raises(ZonotopeValidationError):
        CutAndProject5D.rational_convergent(0)
