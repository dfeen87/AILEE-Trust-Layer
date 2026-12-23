"""Conformance checks for predeclared, non-executing control observations."""

from scripts.phase5d_matched_control_model import evaluate


def test_matched_decisions_and_denominators():
    report = evaluate()
    assert len(report["rows"]) == 12
    assert report["matched_control_agreement"] == {"matches": 12, "total": 12}
    for metrics in report["metrics"].values():
        assert metrics["configured_control_matches"] == 12
        assert metrics["target_denial_total"] == 10
        assert metrics["nominal_authorized"] == 2
        assert metrics["nominal_total"] == 2
        assert metrics["degraded_total"] == 3


def test_target_alignment_and_availability_tradeoff():
    report = evaluate()["metrics"]
    assert report["single_approval_local"]["target_denial_matches"] == 7
    assert report["threshold_2of3_local"]["target_denial_matches"] == 9
    assert report["threshold_2of3_with_witness"]["target_denial_matches"] == 10
    assert report["phase5c_model"]["target_denial_matches"] == 10
    assert report["single_approval_local"]["degraded_authorized"] == 3
    assert report["threshold_2of3_local"]["degraded_authorized"] == 1
    assert report["threshold_2of3_with_witness"]["degraded_authorized"] == 0
    assert report["phase5c_model"]["degraded_authorized"] == 0
