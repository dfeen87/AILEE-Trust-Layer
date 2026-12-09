"""Canonical Boolean compromise-model interface, dependency provenance, and optimality certificates."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .models import (
    AndGate,
    GateExpr,
    NotGate,
    OrGate,
    ThresholdGate,
    TrustSystemModel,
    VarGate,
)


class DependencyProvenance(str, Enum):
    """Evidentiary classification for each dependency edge."""

    OBSERVED = "observed"
    INFERRED = "inferred"
    PROPOSED = "proposed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProvenancedEdge:
    source: str
    target: str
    provenance: DependencyProvenance
    note: str = ""


@dataclass(frozen=True)
class SemanticValidationReport:
    """Result of validating whether a model satisfies hitting-set / MOCUS assumptions."""

    is_valid_hitting_set: bool
    is_monotone: bool
    is_flat_to_roots: bool
    has_or_only_components: bool
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OptimalityCertificate:
    """Independently checkable witness and optimality certificate for min-cut results."""

    model_name: str
    solver_name: str
    kappa: int
    witness_assignment: Tuple[str, ...]  # roots set to True
    witness_satisfies_top_event: bool
    lower_bound_verified: bool
    lower_bound_method: str  # "z3_unsat_lt_kappa" | "bounded_oracle_lt_kappa" | "self_reported"
    certificate_valid: bool = False
    smt2_unsat_proof: str = ""
    independently_verified: bool = False


def validate_hitting_set_semantics(model: TrustSystemModel) -> SemanticValidationReport:
    """Strictly check whether `model` satisfies AILEE's hitting-set assumptions.

    Rejects models with:
      - empty components, empty roots, or empty bad_sets
      - empty M in bad_sets or M referencing unknown components
      - `top_event_override` (arbitrary Boolean structure not derived from S(c) & M_bad)
      - non-monotone gates (`NotGate`)
      - conjunctive (`AndGate`) or threshold (`ThresholdGate`) component expressions
      - unflattened intermediate nodes in `dependencies_by_component`
    """
    reasons: List[str] = []
    if not model.components:
        reasons.append("Model has empty components set.")
    if not model.roots:
        reasons.append("Model has empty roots set.")
    if not model.bad_sets:
        reasons.append("Model has empty bad_sets.")
    comp_set = set(model.components)
    bad_comp_ok = True
    for lbl, mset in model.bad_sets:
        if not mset:
            bad_comp_ok = False
            reasons.append(f"Minimal compromise set '{lbl}' is empty.")
        elif not mset.issubset(comp_set):
            bad_comp_ok = False
            reasons.append(f"Minimal compromise set '{lbl}' references unknown components: {sorted(mset - comp_set)}.")

    if not bad_comp_ok or not model.components or not model.roots or not model.bad_sets:
        return SemanticValidationReport(
            is_valid_hitting_set=False,
            is_monotone=False,
            is_flat_to_roots=False,
            has_or_only_components=False,
            reasons=tuple(reasons),
        )

    top = model.build_top_event()
    is_monotone = top.is_monotone()
    if not is_monotone:
        reasons.append("Top event contains non-monotone negation (NotGate).")

    if model.top_event_override is not None:
        reasons.append("Model uses top_event_override outside M_bad/S(c) hitting-set structure.")

    has_or_only = True
    if model.component_exprs is not None:
        for comp, expr in model.component_exprs.items():
            if isinstance(expr, (AndGate, ThresholdGate, NotGate)):
                has_or_only = False
                reasons.append(f"Component '{comp}' uses {type(expr).__name__}, violating OR-of-roots assumption.")

    root_set = set(model.roots)
    is_flat = True
    for comp in model.components:
        ds = model.dependencies_by_component.get(comp, frozenset())
        if not ds:
            is_flat = False
            reasons.append(f"Component '{comp}' has empty dependency set.")
        elif not ds.issubset(root_set):
            is_flat = False
            unknown = sorted(ds - root_set)
            reasons.append(f"Component '{comp}' references non-root/unflattened nodes: {unknown}.")

    valid = (
        bool(model.components)
        and bool(model.roots)
        and bool(model.bad_sets)
        and all(bool(m) and m.issubset(comp_set) for _, m in model.bad_sets)
        and is_monotone
        and (model.top_event_override is None)
        and has_or_only
        and is_flat
    )
    return SemanticValidationReport(
        is_valid_hitting_set=valid,
        is_monotone=is_monotone,
        is_flat_to_roots=is_flat,
        has_or_only_components=has_or_only,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class CanonicalCompromiseModel:
    """Canonical Boolean compromise model with provenance and deployment-independence guard."""

    name: str
    roots: Tuple[str, ...]
    top_event: GateExpr
    components: Tuple[str, ...] = ()
    bad_sets: Tuple[Tuple[str, FrozenSet[str]], ...] = ()
    dependencies_by_component: Mapping[str, FrozenSet[str]] = field(default_factory=dict)
    provenance_edges: Tuple[ProvenancedEdge, ...] = ()
    source_model: Optional[TrustSystemModel] = None

    @classmethod
    def from_trust_model(
        cls,
        model: TrustSystemModel,
        provenance_edges: Sequence[ProvenancedEdge] = (),
        flatten: bool = True,
    ) -> CanonicalCompromiseModel:
        if flatten and model.direct_dependencies is not None:
            flat_deps = model.flattened_dependencies()
            effective_model = TrustSystemModel(
                name=model.name,
                components=model.components,
                roots=model.roots,
                dependencies_by_component=flat_deps,
                direct_dependencies=model.direct_dependencies,
                bad_sets=model.bad_sets,
                component_exprs=model.component_exprs,
                top_event_override=model.top_event_override,
                assumptions_satisfied=model.assumptions_satisfied,
                assumption_notes=model.assumption_notes,
            )
        else:
            effective_model = model
        return cls(
            name=effective_model.name,
            roots=tuple(sorted(set(effective_model.roots) | set(effective_model.build_top_event().variables()))),
            top_event=effective_model.build_top_event(),
            components=effective_model.components,
            bad_sets=effective_model.bad_sets,
            dependencies_by_component=effective_model.dependencies_by_component,
            provenance_edges=tuple(provenance_edges),
            source_model=effective_model,
        )

    def has_unresolved_provenance(self) -> bool:
        """True if any edge is PROPOSED or UNKNOWN."""
        return any(
            e.provenance in (DependencyProvenance.PROPOSED, DependencyProvenance.UNKNOWN)
            for e in self.provenance_edges
        )

    def can_claim_verified_deployment_independence(self, kappa: Optional[int]) -> Tuple[bool, str]:
        """Prevent unresolved dependency assumptions from being claimed as verified independence."""
        if kappa is None or kappa < 2:
            return False, f"Minimum cut kappa={kappa} < 2."
        if self.has_unresolved_provenance():
            unresolved = [
                f"{e.source}->{e.target}({e.provenance.value})"
                for e in self.provenance_edges
                if e.provenance in (DependencyProvenance.PROPOSED, DependencyProvenance.UNKNOWN)
            ]
            return (
                False,
                f"Blocked: unresolved dependency provenance ({len(unresolved)} edges, e.g. {unresolved[:3]}).",
            )
        return True, "All dependency edges observed/inferred and kappa >= 2."


def verify_certificate(
    model: TrustSystemModel,
    cert: OptimalityCertificate,
    verify_lb_independently: bool = False,
) -> bool:
    """Verify `cert` against `model` without relying blindly on self-reported flags.

    Checks:
      1. `cert.kappa >= 0` and `cert.witness_assignment` has exact cardinality `cert.kappa`
         with no duplicates and all variables drawn from `model.roots | top.variables()`.
      2. Independent AST evaluation confirms `top.evaluate(witness) == True`.
      3. If `cert.smt2_unsat_proof` is provided, runs external `z3 -smt2 -in` to verify
         `(assert (< card kappa))` is `unsat` (or if `verify_lb_independently=True` and
         `|roots| <= 16`, verifies no subset of size `< kappa` satisfies `top`).
    """
    import itertools
    import subprocess

    if cert.kappa < 0:
        return False
    if len(cert.witness_assignment) != cert.kappa:
        return False
    if len(set(cert.witness_assignment)) != cert.kappa:
        return False
    top = model.build_top_event()
    allowed_vars = set(model.roots) | set(top.variables())
    if not set(cert.witness_assignment).issubset(allowed_vars):
        return False
    sat = top.evaluate(frozenset(cert.witness_assignment))
    if not (sat and cert.witness_satisfies_top_event and cert.lower_bound_verified):
        return False

    if cert.smt2_unsat_proof and cert.kappa > 0:
        try:
            proc = subprocess.run(
                ["z3", "-smt2", "-in"],
                input=cert.smt2_unsat_proof,
                text=True,
                capture_output=True,
                timeout=5.0,
            )
            if not proc.stdout.strip().startswith("unsat"):
                return False
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    if verify_lb_independently and cert.kappa > 0:
        all_roots = sorted(allowed_vars)
        if len(all_roots) <= 16:
            for k in range(0, cert.kappa):
                for comb in itertools.combinations(all_roots, k):
                    if top.evaluate(frozenset(comb)):
                        return False

    return True
