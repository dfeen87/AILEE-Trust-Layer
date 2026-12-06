# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 4B tests for causal shadow-mode temporal geometry telemetry."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Optional

import pytest

from ailee.domains.wallet_governance import (
    HmacTestFixtureVerifier,
    IndependentContainmentGuard,
    IntentRecord,
    NetworkMode,
    ScriptType,
    TemporalShadowBaseline,
    TemporalShadowConfig,
    TemporalShadowMonitor,
    PersistentWalletSimulator,
    RecoveryRequest,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletGovernancePipeline,
    WalletLedgerState,
    WalletPolicyConfig,
    generate_secp256k1_scalar_csprng,
)


def _synthetic_training_runs(
    seed: int = 20260999, n_runs: int = 12, seq_len: int = 40
) -> list:
    rng = random.Random(seed)
    runs = []
    for _ in range(n_runs):
        state = [0.0] * 5
        seq = []
        for _t in range(seq_len):
            eps = [rng.gauss(0.0, 0.05) for _ in range(5)]
            eps[1] += 0.4 * eps[0]
            state = [max(-0.9, min(0.9, 0.7 * s + e)) for s, e in zip(state, eps)]
            seq.append(tuple(state))
        runs.append(seq)
    return runs


def test_temporal_shadow_is_strictly_causal():
    runs = _synthetic_training_runs()
    baseline = TemporalShadowBaseline.fit_from_training_runs(
        runs, TemporalShadowConfig(lookback=8)
    )

    prefix = runs[0][:14]
    tail_a = runs[1][14:24]
    tail_b = [(0.85, -0.85, 0.85, -0.85, 0.85) for _ in range(10)]

    mon_a = TemporalShadowMonitor(baseline)
    mon_b = TemporalShadowMonitor(baseline)
    obs_a = [mon_a.observe(x) for x in prefix + tail_a]
    obs_b = [mon_b.observe(x) for x in prefix + tail_b]

    # Every step in prefix MUST match bit-for-bit regardless of future steps
    for t in range(len(prefix)):
        assert obs_a[t].coupled_score == obs_b[t].coupled_score
        assert obs_a[t].uncoupled_score == obs_b[t].uncoupled_score
        assert obs_a[t].temporal_cov_score == obs_b[t].temporal_cov_score
        assert obs_a[t].zonotope_gauge == obs_b[t].zonotope_gauge
        assert obs_a[t].audit_digest == obs_b[t].audit_digest

    # Perturbed future step MUST alter step 14
    assert obs_a[14].coupled_score != obs_b[14].coupled_score


def test_shadow_monitor_is_non_authorizing_and_isolated_from_execution():
    runs = _synthetic_training_runs()
    base = TemporalShadowBaseline.fit_from_training_runs(
        runs, TemporalShadowConfig(lookback=8)
    ).with_thresholds(
        coupled_threshold=-10.0,
        uncoupled_threshold=-10.0,
        temporal_cov_threshold=-10.0,
        static_zonotope_threshold=0.0,
    )
    assert base.config.experimental_only is True
    assert base.config.authorizing is False

    mon = TemporalShadowMonitor(base)
    assert not hasattr(mon, "authorize")
    assert not hasattr(mon, "execute")
    assert not hasattr(mon, "clear_with_authority")

    # Even when every shadow alert fires, WalletGovernancePipeline & keys remain untouched
    verifier = HmacTestFixtureVerifier()
    ledger = WalletLedgerState()
    containment = IndependentContainmentGuard()
    pipe = WalletGovernancePipeline(WalletPolicyConfig(), ledger, containment, verifier)
    pubkey_hex = "02" + "22" * 32
    draft = WalletCandidateTx(
        request_id="shadow-tx-1",
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        inputs=(
            TxInputSpec(
                "aa" * 32,
                0,
                5_000_000,
                ScriptType.P2WPKH_UNEXPOSED,
                pubkey_hex,
                "bcrt1qshadowin00000000000000000000000000",
            ),
        ),
        outputs=(
            TxOutputSpec("bcrt1qshadowout0000000000000000000000000", 2_000_000),
            TxOutputSpec(
                "bcrt1qshadowchg0000000000000000000000000", 2_998_000, is_change=True
            ),
        ),
        fee_sats=2_000,
        tx_vbytes=200,
        nonce=1,
        created_at_ms=1_780_600_000_000,
        policy_version_claimed=2,
        classical_pubkey_hex=pubkey_hex,
        classical_signature_hex="00",
    )
    from dataclasses import replace

    tx = replace(
        draft,
        classical_signature_hex=verifier.sign(
            draft.canonical_message_bytes(), pubkey_hex
        ),
    )
    intent = IntentRecord(
        request_id="shadow-tx-1",
        expected_recipient_address="bcrt1qshadowout0000000000000000000000000",
        expected_spend_sats=2_000_000,
        max_fee_sats=20_000,
        owned_change_addresses=("bcrt1qshadowchg0000000000000000000000000",),
        current_time_ms=1_780_600_001_000,
    )
    dec = pipe.evaluate(tx, intent)
    assert dec.execution_authorized and dec.state_vector is not None

    shadow_obs = mon.observe(dec.state_vector.core_5d)
    assert shadow_obs.coupled_alert and shadow_obs.static_zonotope_alert
    assert shadow_obs.advisory_only is True
    assert shadow_obs.execution_authority is False
    assert not containment.active
    assert len(mon.telemetry_log) == 1

    # Key generation remains strictly decoupled
    scalar = generate_secp256k1_scalar_csprng()
    assert scalar >= 1


def test_uncoupled_ablation_and_input_validation():
    runs = _synthetic_training_runs()
    cfg = TemporalShadowConfig(lookback=8)
    base = TemporalShadowBaseline.fit_from_training_runs(runs, cfg)

    # Modifying coupling normalization only affects coupled_score, never uncoupled_score
    from dataclasses import replace

    alt_base = replace(
        base, norm_couple=(base.norm_couple[0] + 10.0, base.norm_couple[1])
    )
    mon1 = TemporalShadowMonitor(base)
    mon2 = TemporalShadowMonitor(alt_base)
    for x in runs[0][:15]:
        o1 = mon1.observe(x)
        o2 = mon2.observe(x)
        assert o1.uncoupled_score == o2.uncoupled_score
        assert o1.temporal_cov_score == o2.temporal_cov_score
    assert o1.coupled_score != o2.coupled_score

    # Fail-closed validation on invalid configs and observations
    with pytest.raises(ValueError):
        TemporalShadowConfig(lookback=1)
    with pytest.raises(ValueError):
        TemporalShadowConfig(ridge=0.0)
    with pytest.raises(ValueError):
        mon1.observe((0.0, 0.0, float("nan"), 0.0, 0.0))
    with pytest.raises(ValueError):
        mon1.observe((0.0, 0.0, float("inf"), 0.0, 0.0))
    with pytest.raises(ValueError):
        mon1.observe((True, 0.0, 0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mon1.observe((0.0, 0.0, 0.0, 0.0))


def test_vectorized_benchmark_parity_when_numpy_available():
    np = pytest.importorskip("numpy")
    from scripts.phase4b_temporal_geometry_benchmark import _score_runs_vectorized

    runs = _synthetic_training_runs(n_runs=6, seq_len=32)
    base = TemporalShadowBaseline.fit_from_training_runs(
        runs, TemporalShadowConfig(lookback=16)
    )
    arr = np.asarray([runs[0]], dtype=np.float64)
    vec_scores = _score_runs_vectorized(arr, base)
    mon = TemporalShadowMonitor(base)
    for t in range(len(runs[0])):
        obs = mon.observe(runs[0][t])
        assert math.isclose(
            obs.coupled_score,
            float(vec_scores["kf_temporal_coupled"][0, t]),
            abs_tol=1e-10,
        )
        assert math.isclose(
            obs.uncoupled_score,
            float(vec_scores["kf_uncoupled_ablation"][0, t]),
            abs_tol=1e-10,
        )
        assert math.isclose(
            obs.temporal_cov_score,
            float(vec_scores["temporal_covariance_baseline"][0, t]),
            abs_tol=1e-10,
        )
        assert math.isclose(
            obs.zonotope_gauge,
            float(vec_scores["static_zonotope_5d"][0, t]),
            abs_tol=1e-10,
        )


def test_end_to_end_simulator_decisions_and_recovery_invariant_to_shadow_alerts(
    tmp_path: Path,
):
    """Same simulator inputs and initial state must produce identical authorization,
    containment, and recovery outcomes regardless of whether shadow alerts fire.
    """
    verifier = HmacTestFixtureVerifier()

    def _run_sequence(*, with_shadow_alerts: bool) -> dict:
        sim_dir = tmp_path / ("with_shadow" if with_shadow_alerts else "baseline")
        sim = PersistentWalletSimulator.initialize(sim_dir, classical_verifier=verifier)
        mon: Optional[TemporalShadowMonitor] = None
        if with_shadow_alerts:
            base = TemporalShadowBaseline.fit_from_training_runs(
                _synthetic_training_runs(n_runs=6, seq_len=16),
                TemporalShadowConfig(lookback=4),
            ).with_thresholds(
                coupled_threshold=-1e6,
                uncoupled_threshold=-1e6,
                temporal_cov_threshold=-1e6,
                static_zonotope_threshold=-1.0,
            )
            mon = TemporalShadowMonitor(base)

        def _tx(
            req_id: str, nonce: int, in_tag: str, chg_tag: str, policy_ver: int = 2
        ) -> WalletCandidateTx:
            pk = "02" + in_tag.encode("ascii").hex().ljust(64, "b")[:64]
            in_addr = f"bcrt1q{in_tag:<34}".replace(" ", "0")
            out_addr = f"bcrt1q{'recip':<34}".replace(" ", "0")
            chg_addr = f"bcrt1q{chg_tag:<34}".replace(" ", "0")
            draft = WalletCandidateTx(
                request_id=req_id,
                network=NetworkMode.REGTEST,
                action_kind=WalletActionKind.SPEND,
                inputs=(
                    TxInputSpec(
                        "aa" * 32,
                        0,
                        5_000_000,
                        ScriptType.P2WPKH_UNEXPOSED,
                        pk,
                        in_addr,
                    ),
                ),
                outputs=(
                    TxOutputSpec(out_addr, 2_000_000),
                    TxOutputSpec(chg_addr, 2_998_000, is_change=True),
                ),
                fee_sats=2_000,
                tx_vbytes=200,
                nonce=nonce,
                created_at_ms=1_780_700_000_000,
                policy_version_claimed=policy_ver,
                classical_pubkey_hex=pk,
                classical_signature_hex="00",
            )
            return replace(
                draft,
                classical_signature_hex=verifier.sign(
                    draft.canonical_message_bytes(), pk
                ),
            )

        def _int(req_id: str) -> IntentRecord:
            return IntentRecord(
                request_id=req_id,
                expected_recipient_address=f"bcrt1q{'recip':<34}".replace(" ", "0"),
                expected_spend_sats=2_000_000,
                max_fee_sats=20_000,
                owned_change_addresses=(
                    f"bcrt1q{'c1':<34}".replace(" ", "0"),
                    f"bcrt1q{'c2':<34}".replace(" ", "0"),
                    f"bcrt1q{'c3':<34}".replace(" ", "0"),
                ),
                current_time_ms=1_780_700_001_000,
            )

        tx_seq = [
            _tx("iso-1", 1, "i1", "c1", policy_ver=2),
            _tx("iso-2", 2, "i2", "c2", policy_ver=1),  # triggers containment
            _tx("iso-3", 3, "i3", "c3", policy_ver=2),  # blocked while contained
        ]
        decisions = []
        for tx in tx_seq:
            dec = sim.evaluate_tx(tx, _int(tx.request_id))
            decisions.append(
                (
                    dec.outcome,
                    dec.reason,
                    dec.execution_authorized,
                    dec.layer4_containment_active,
                    dec.audit_digest,
                )
            )
            if mon is not None and dec.state_vector is not None:
                obs = mon.observe(dec.state_vector.core_5d)
                assert (
                    obs.coupled_alert and obs.uncoupled_alert and obs.temporal_cov_alert
                )

        status_before_rec = sim.status()
        tok = sim.issue_release_token("sec-ops", nonce=1)
        rec_dec = sim.recover_containment(RecoveryRequest(token=tok))
        status_after_rec = sim.status()

        post_dec = sim.evaluate_tx(
            _tx("iso-4", 4, "i4", "c3", policy_ver=2), _int("iso-4")
        )
        decisions.append(
            (
                post_dec.outcome,
                post_dec.reason,
                post_dec.execution_authorized,
                post_dec.layer4_containment_active,
                post_dec.audit_digest,
            )
        )
        return {
            "decisions": decisions,
            "status_before": status_before_rec,
            "recovery": (
                rec_dec.recovered,
                rec_dec.containment_active,
                rec_dec.reason,
                rec_dec.audit_digest,
            ),
            "status_after": status_after_rec,
        }

    baseline_run = _run_sequence(with_shadow_alerts=False)
    shadow_run = _run_sequence(with_shadow_alerts=True)
    assert shadow_run["decisions"] == baseline_run["decisions"]
    assert shadow_run["status_before"] == baseline_run["status_before"]
    assert shadow_run["recovery"] == baseline_run["recovery"]
    assert shadow_run["status_after"] == baseline_run["status_after"]
