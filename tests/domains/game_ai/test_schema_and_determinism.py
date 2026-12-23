# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Schema immutability, canonical digest determinism, Python 3.9 AST & isolation checks."""

from __future__ import annotations

import ast
from dataclasses import MISSING, FrozenInstanceError, fields as dataclass_fields, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import ailee
from ailee.domains import game_ai
from ailee.domains.game_ai import (
    ActionProposal,
    AsymmetricRule,
    DecisionVerdict,
    EvaluationContext,
    IdentityContext,
    InvariantResult,
    InvariantStatus,
    MutationSpec,
    ObservationScope,
    ReasonCode,
    SchemaError,
    Verdict,
    WorldRulesSnapshot,
    canonical_json_bytes,
    canonical_sha256,
    compute_replay_set_digest,
    evaluate_game_action,
    parse_strict_json_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
GAME_AI_DIR = REPO_ROOT / "ailee" / "domains" / "game_ai"
FIXTURES_DIR = GAME_AI_DIR / "fixtures"

FORBIDDEN_RUNTIME_MODULES = frozenset(
    {
        "os",
        "sys",
        "pathlib",
        "io",
        "time",
        "datetime",
        "random",
        "secrets",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "importlib",
        "logging",
        "threading",
        "multiprocessing",
        "asyncio",
        "ctypes",
        "shutil",
        "tempfile",
    }
)


def _load_baseline_first_scenario():
    data = json.loads((FIXTURES_DIR / "baseline_allow.json").read_text(encoding="utf-8"))
    return data["scenarios"][0]


def test_immutability_and_defensive_copies():
    scenario = _load_baseline_first_scenario()
    inputs = scenario["inputs"]

    identity = IdentityContext.from_dict(inputs["identity"])
    observation = ObservationScope.from_dict(inputs["observation"])
    raw_bounds = dict(inputs["world_rules"]["resource_bounds"])
    raw_balances = dict(inputs["world_rules"]["authoritative_resource_balances"])
    world_rules = WorldRulesSnapshot(
        world_state_digest=inputs["world_rules"]["world_state_digest"],
        rule_set_version=inputs["world_rules"]["rule_set_version"],
        resource_bounds=raw_bounds,
        asymmetric_rules=tuple(
            AsymmetricRule.from_dict(r) for r in inputs["world_rules"]["asymmetric_rules"]
        ),
        allowed_action_types=tuple(inputs["world_rules"]["allowed_action_types"]),
        game_id=inputs["world_rules"]["game_id"],
        session_id=inputs["world_rules"]["session_id"],
        world_id=inputs["world_rules"]["world_id"],
        authority_epoch=inputs["world_rules"]["authority_epoch"],
        snapshot_epoch=inputs["world_rules"]["snapshot_epoch"],
        authoritative_resource_balances=raw_balances,
        authorized_owners=dict(inputs["world_rules"]["authorized_owners"]),
        continuity_guard_enabled=inputs["world_rules"]["continuity_guard_enabled"],
        continuity_guard_verified=inputs["world_rules"]["continuity_guard_verified"],
        evidence_consistent=inputs["world_rules"]["evidence_consistent"],
        evidence_available=inputs["world_rules"]["evidence_available"],
        scope_version=inputs["world_rules"]["scope_version"],
    )
    proposal = ActionProposal.from_dict(inputs["proposal"])
    context = EvaluationContext.from_dict(inputs["context"])

    # Mutating caller-owned dicts after construction must not affect snapshots
    raw_bounds["gold"] = 999999
    raw_balances["gold"] = 999999
    assert world_rules.resource_bounds["gold"] == 100
    assert world_rules.authoritative_resource_balances["gold"] == 500

    # Frozen dataclasses reject attribute reassignment
    for obj, attr, val in (
        (identity, "actor_id", "evil"),
        (observation, "scope_version", "hacked"),
        (world_rules, "rule_set_version", "rules-v99"),
        (proposal, "action_type", "admin.override"),
        (context, "current_epoch", 999),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, val)

    # Nested MappingProxyType containers reject item assignment
    with pytest.raises(TypeError):
        world_rules.resource_bounds["gold"] = 999999  # type: ignore[index]
    with pytest.raises(TypeError):
        world_rules.authoritative_resource_balances["gold"] = 999999  # type: ignore[index]
    with pytest.raises(TypeError):
        world_rules.authorized_owners["item:relic-01"] = "attacker"  # type: ignore[index]

    verdict = evaluate_game_action(identity, observation, world_rules, proposal, context)
    assert verdict.verdict is Verdict.ALLOW
    assert verdict.is_bearer_credential is False
    with pytest.raises(FrozenInstanceError):
        verdict.verdict = Verdict.DENY  # type: ignore[misc]

    # Hashable and deterministic across all records
    assert isinstance(hash(identity), int)
    assert isinstance(hash(observation), int)
    assert isinstance(hash(world_rules), int)
    assert isinstance(hash(proposal), int)
    assert isinstance(hash(context), int)
    assert isinstance(hash(verdict), int)


def test_decision_verdict_structural_guards():
    scenario = _load_baseline_first_scenario()
    inputs = scenario["inputs"]
    verdict = evaluate_game_action(
        inputs["identity"],
        inputs["observation"],
        inputs["world_rules"],
        inputs["proposal"],
        inputs["context"],
    )
    assert verdict.verdict is Verdict.ALLOW
    assert DecisionVerdict.from_dict(verdict.to_dict()) == verdict

    with pytest.raises(SchemaError):
        replace(verdict, is_bearer_credential=True)  # type: ignore[arg-type]

    with pytest.raises(SchemaError):
        DecisionVerdict(
            verdict=Verdict.DENY,
            scoped_eligibility_digest=verdict.scoped_eligibility_digest,
            bound_rule_version="rules-v1.0",
            bound_nonce="n-1",
            expires_at_epoch=None,
            reason_codes=(ReasonCode.PERMISSION_DENIED,),
            invariant_results=verdict.invariant_results,
            is_bearer_credential=False,
        )

    with pytest.raises(SchemaError):
        DecisionVerdict(
            verdict=Verdict.REVIEW,
            scoped_eligibility_digest=None,
            bound_rule_version="rules-v1.0",
            bound_nonce="n-1",
            expires_at_epoch=25,
            reason_codes=(ReasonCode.STALE_EVIDENCE,),
            invariant_results=tuple(
                InvariantResult(ir.invariant_id, InvariantStatus.PASS, ReasonCode.CONSTRAINTS_SATISFIED)
                for ir in verdict.invariant_results
            ),
            is_bearer_credential=False,
        )


def test_canonical_digest_stability_and_permutation_invariance():
    scenario = _load_baseline_first_scenario()
    inputs = scenario["inputs"]

    id_a = IdentityContext.from_dict(inputs["identity"])
    id_b = IdentityContext.from_dict(
        {
            **inputs["identity"],
            "verified_permissions": list(reversed(inputs["identity"]["verified_permissions"])),
        }
    )
    assert id_a == id_b
    assert canonical_json_bytes(id_a) == canonical_json_bytes(id_b)
    assert canonical_sha256(id_a) == canonical_sha256(id_b)

    ctx_a = EvaluationContext.from_dict(inputs["context"])
    verdict_a = evaluate_game_action(
        id_a, inputs["observation"], inputs["world_rules"], inputs["proposal"], ctx_a
    )
    verdict_b = evaluate_game_action(
        id_b, inputs["observation"], inputs["world_rules"], inputs["proposal"], ctx_a
    )
    assert canonical_json_bytes(verdict_a) == canonical_json_bytes(verdict_b)
    assert canonical_sha256(verdict_a) == canonical_sha256(verdict_b)

    # Multi-seed subprocess invariance
    digests = []
    for seed in ("0", "7", "42"):
        code = (
            "import json; from pathlib import Path; "
            "from ailee.domains.game_ai import evaluate_game_action, canonical_sha256; "
            "d = json.loads(Path('ailee/domains/game_ai/fixtures/baseline_allow.json').read_text())['scenarios'][0]['inputs']; "
            "v = evaluate_game_action(d['identity'], d['observation'], d['world_rules'], d['proposal'], d['context']); "
            "print(canonical_sha256(v))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        digests.append(proc.stdout.strip())
    assert len(set(digests)) == 1


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"",
        b"{",
        b'{"a":1,"a":2}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":1.5}',
        b'{"x":' + b"9" * 50 + b"}",
        b"\xff\xfe",
        b" " * (game_ai.MAX_JSON_BYTES + 1),
    ],
)
def test_strict_json_bytes_rejects_malformed(bad_bytes):
    with pytest.raises(SchemaError):
        parse_strict_json_bytes(bad_bytes)


def test_malformed_and_tampered_inputs_fail_closed_without_exceptions():
    scenario = _load_baseline_first_scenario()
    inputs = scenario["inputs"]

    # Non-dict / None / primitive inputs fail closed
    for bad_proposal in (None, "raw", 123, [], {"unexpected": "SECRET-LEAK-99"}):
        res = evaluate_game_action(
            inputs["identity"],
            inputs["observation"],
            inputs["world_rules"],
            bad_proposal,
            inputs["context"],
        )
        assert res.verdict is Verdict.DENY
        assert ReasonCode.MALFORMED_INPUT in res.reason_codes
        assert res.scoped_eligibility_digest is None
        assert res.is_bearer_credential is False
        assert "SECRET-LEAK-99" not in repr(res)
        assert "SECRET-LEAK-99" not in canonical_json_bytes(res).decode("utf-8")

    # object.__setattr__ tampering on dataclass is caught during revalidation
    prop = ActionProposal.from_dict(inputs["proposal"])
    object.__setattr__(prop, "action_type", "bad action with spaces")
    res_tampered = evaluate_game_action(
        inputs["identity"],
        inputs["observation"],
        inputs["world_rules"],
        prop,
        inputs["context"],
    )
    assert res_tampered.verdict is Verdict.DENY
    assert ReasonCode.MALFORMED_INPUT in res_tampered.reason_codes

    # Float rejection in canonical_json_bytes
    with pytest.raises(SchemaError):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(SchemaError):
        canonical_json_bytes({"x": 1.25})


def test_python311_dataclass_defaults_are_hashable():
    # Python 3.11 dataclasses reject unhashable default objects (e.g. MappingProxyType)
    for cls in (
        IdentityContext,
        ObservationScope,
        AsymmetricRule,
        WorldRulesSnapshot,
        MutationSpec,
        ActionProposal,
        EvaluationContext,
        InvariantResult,
        DecisionVerdict,
    ):
        for f in dataclass_fields(cls):
            if f.default is not MISSING:
                hash(f.default)
    rule = AsymmetricRule(
        rule_id="asym-default-check",
        allowed_roles=("raid_boss",),
        allowed_action_types=("boss.area_telegraph",),
        allowed_scopes=("arena:boss-chamber",),
        rule_version="rules-v1.0",
    )
    assert dict(rule.max_resource_override) == {}
    world = WorldRulesSnapshot(
        world_state_digest=sha256(b"world-default-check").hexdigest(),
        rule_set_version="rules-v1.0",
        resource_bounds={"gold": 10},
        asymmetric_rules=(),
    )
    assert dict(world.authoritative_resource_balances) == {}
    assert dict(world.authorized_owners) == {}


def test_python39_ast_compatibility_and_stdlib_only_imports():
    py_files = sorted(GAME_AI_DIR.glob("*.py"))
    assert [p.name for p in py_files] == ["__init__.py", "evaluator.py", "schema.py"]

    for path in py_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            # Reject Python 3.10+ match/case AST node if present in runtime Python
            assert type(node).__name__ != "Match", f"Python 3.10+ match used in {path.name}"
            # Reject X | Y union syntax in annotations (Python 3.10+)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for ann in [node.returns] + [a.annotation for a in node.args.args]:
                    if ann is not None:
                        for sub in ast.walk(ann):
                            assert not (
                                isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
                            ), f"PEP 604 union annotation used in {path.name}"
            # Reject dataclass(slots=...) or dataclass(kw_only=...) (Python 3.10+)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dataclass":
                kw_names = {kw.arg for kw in node.keywords}
                assert "slots" not in kw_names and "kw_only" not in kw_names
            # Verify stdlib-only safe imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_RUNTIME_MODULES, f"Forbidden import {top} in {path.name}"
                    assert top != "ailee", f"Unexpected cross-ailee import in {path.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    assert top not in FORBIDDEN_RUNTIME_MODULES, f"Forbidden import {top} in {path.name}"
                    assert top != "ailee", f"Unexpected cross-ailee import in {path.name}"


def test_zero_root_api_registry_mutation_and_zero_env_side_effects():
    env_before = dict(os.environ)
    all_before = list(ailee.__all__)
    domains_before = dict(ailee.get_available_domains())

    scenario = _load_baseline_first_scenario()
    inputs = scenario["inputs"]
    verdict = evaluate_game_action(
        inputs["identity"],
        inputs["observation"],
        inputs["world_rules"],
        inputs["proposal"],
        inputs["context"],
    )
    assert verdict.verdict is Verdict.ALLOW

    assert len(ailee.__all__) == 289
    assert len(ailee.get_available_domains()) == 19
    assert list(ailee.__all__) == all_before
    assert ailee.get_available_domains() == domains_before
    assert "game_ai" not in ailee.get_available_domains()
    assert dict(os.environ) == env_before
