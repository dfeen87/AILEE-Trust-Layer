"""Ordinary matched-control regression checks using disposable offline state."""

import pytest

pytest.importorskip("cryptography")

from scripts.phase5d_implementation_comparison import run


def test_matched_implementation_expectations_and_nonmutation():
    report = run()
    assert len(report["rows"]) == 210
    assert report["matched_witness_decision_parity"] == {"matches": 70, "total": 70}
    for name, metrics in report["metrics"].items():
        assert metrics["conformance"] == metrics["total"] == 70
        assert metrics["nominal_authorized"] == metrics["nominal_total"] == 10
        expected = 50 if name == "phase5b_local" else 60
        assert metrics["target_denied"] == expected
        assert (
            metrics["denial_nonmutation_passed"]
            == metrics["denial_nonmutation_total"]
            == expected
        )
