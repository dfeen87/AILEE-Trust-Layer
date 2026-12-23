"""Finite model-conformance regression for the ordinary public-interface trace."""

import shutil
import pytest

pytest.importorskip("cryptography")

from scripts.phase5e_implementation_trace import run


@pytest.mark.skipif(shutil.which("z3") is None, reason="Z3 CLI unavailable")
def test_observed_transition_matches_and_explicit_loss_boundary():
    report = run()
    assert report["initial_state_satisfiable"]
    assert report["exact_matches"] == report["exact_total"] == 11
    assert all(row["solver"] == ["sat", "unsat"] for row in report["rows"])
    assert report["untrusted_restart_contained"]
    assert report["unresolved_restart_counter_refinement"]
