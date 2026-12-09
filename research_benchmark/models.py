"""Unified formal models for trust-domain, fault-tree, and dependency-graph analysis.

Supports:
1. Monotone component-root OR-dependencies S(c) <= R and minimal compromise sets M_bad <= 2^C
   (exact domain of AILEE's Definition 1 hitting-set formulation).
2. Multi-layer DAG dependencies (components -> intermediate nodes -> roots) with optional
   transitive flattening.
3. General Boolean fault-tree expressions (AND, OR, NOT, k-of-n Threshold) for testing
   equivalence conditions and explicit counterexamples outside hitting-set assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union


class GateExpr:
    """Base class for Boolean fault-tree expressions over root variables."""

    def evaluate(self, compromised_roots: FrozenSet[str]) -> bool:
        raise NotImplementedError

    def variables(self) -> FrozenSet[str]:
        raise NotImplementedError

    def is_monotone(self) -> bool:
        raise NotImplementedError

    def size(self) -> int:
        """Number of AST nodes in the Boolean expression."""
        raise NotImplementedError


@dataclass(frozen=True)
class VarGate(GateExpr):
    name: str

    def evaluate(self, compromised_roots: FrozenSet[str]) -> bool:
        return self.name in compromised_roots

    def variables(self) -> FrozenSet[str]:
        return frozenset({self.name})

    def is_monotone(self) -> bool:
        return True

    def size(self) -> int:
        return 1


@dataclass(frozen=True)
class OrGate(GateExpr):
    children: Tuple[GateExpr, ...]

    def evaluate(self, compromised_roots: FrozenSet[str]) -> bool:
        return any(ch.evaluate(compromised_roots) for ch in self.children)

    def variables(self) -> FrozenSet[str]:
        acc: Set[str] = set()
        for ch in self.children:
            acc.update(ch.variables())
        return frozenset(acc)

    def is_monotone(self) -> bool:
        return all(ch.is_monotone() for ch in self.children)

    def size(self) -> int:
        return 1 + sum(ch.size() for ch in self.children)


@dataclass(frozen=True)
class AndGate(GateExpr):
    children: Tuple[GateExpr, ...]

    def evaluate(self, compromised_roots: FrozenSet[str]) -> bool:
        return all(ch.evaluate(compromised_roots) for ch in self.children)

    def variables(self) -> FrozenSet[str]:
        acc: Set[str] = set()
        for ch in self.children:
            acc.update(ch.variables())
        return frozenset(acc)

    def is_monotone(self) -> bool:
        return all(ch.is_monotone() for ch in self.children)

    def size(self) -> int:
        return 1 + sum(ch.size() for ch in self.children)


@dataclass(frozen=True)
class NotGate(GateExpr):
    child: GateExpr

    def evaluate(self, compromised_roots: FrozenSet[str]) -> bool:
        return not self.child.evaluate(compromised_roots)

    def variables(self) -> FrozenSet[str]:
        return self.child.variables()

    def is_monotone(self) -> bool:
        return False

    def size(self) -> int:
        return 1 + self.child.size()


@dataclass(frozen=True)
class ThresholdGate(GateExpr):
    """True iff at least `k` of `children` evaluate to True."""

    k: int
    children: Tuple[GateExpr, ...]

    def evaluate(self, compromised_roots: FrozenSet[str]) -> bool:
        if self.k <= 0:
            return True
        if self.k > len(self.children):
            return False
        count = 0
        for ch in self.children:
            if ch.evaluate(compromised_roots):
                count += 1
                if count >= self.k:
                    return True
        return False

    def variables(self) -> FrozenSet[str]:
        acc: Set[str] = set()
        for ch in self.children:
            acc.update(ch.variables())
        return frozenset(acc)

    def is_monotone(self) -> bool:
        return all(ch.is_monotone() for ch in self.children)

    def size(self) -> int:
        return 1 + sum(ch.size() for ch in self.children)


@dataclass(frozen=True)
class TrustSystemModel:
    """Unified system model supporting both hitting-set and general fault-tree semantics.

    Attributes:
        name: Scenario/system identifier.
        components: Ordered tuple of logical component identifiers C.
        roots: Ordered tuple of root dependency identifiers R.
        direct_dependencies: Mapping node -> direct dependency nodes (for DAGs).
            If None, `dependencies_by_component` is used directly as flat S(c) <= R.
        dependencies_by_component: Flat mapping c -> S(c) <= R (or direct roots if unflattened).
        bad_sets: Tuple of (label, M) where M <= C is a minimal compromise set.
        component_exprs: Optional per-component Boolean compromise expressions over R.
            When omitted, defaults to OR_{d in S(c)} Var(d) (standard hitting-set assumption).
        top_event_override: Optional general Boolean expression over R for the top event T(x).
            When omitted, defaults to OR_{M in M_bad} AND_{c in M} comp_expr(c).
        assumptions_satisfied: Whether the model satisfies AILEE's hitting-set assumptions
            (monotone OR-of-roots component failure, flat root mapping, unweighted).
        assumption_notes: Human-readable notes on assumption status or violations.
    """

    name: str
    components: Tuple[str, ...]
    roots: Tuple[str, ...]
    dependencies_by_component: Mapping[str, FrozenSet[str]]
    bad_sets: Tuple[Tuple[str, FrozenSet[str]], ...]
    direct_dependencies: Optional[Mapping[str, FrozenSet[str]]] = None
    component_exprs: Optional[Mapping[str, GateExpr]] = None
    top_event_override: Optional[GateExpr] = None
    assumptions_satisfied: bool = True
    assumption_notes: str = "Monotone OR-of-roots flat hitting-set model"

    def flattened_dependencies(self) -> Dict[str, FrozenSet[str]]:
        """Return transitively flattened root dependencies S(c) <= R for each c in C."""
        if self.direct_dependencies is None:
            return {c: frozenset(self.dependencies_by_component[c]) for c in self.components}

        root_set = set(self.roots)
        memo: Dict[str, FrozenSet[str]] = {}

        def resolve(node: str, visiting: Set[str]) -> FrozenSet[str]:
            if node in memo:
                return memo[node]
            if node in root_set and node not in self.direct_dependencies:
                memo[node] = frozenset({node})
                return memo[node]
            if node in visiting:
                raise ValueError(f"Cycle detected at {node} in {self.name}")
            visiting.add(node)
            deps = self.direct_dependencies.get(node, frozenset())
            if not deps and node in root_set:
                res = frozenset({node})
            else:
                acc: Set[str] = set()
                for d in deps:
                    if d in root_set and d not in self.direct_dependencies:
                        acc.add(d)
                    else:
                        acc.update(resolve(d, visiting))
                res = frozenset(acc)
            visiting.remove(node)
            memo[node] = res
            return res

        return {c: resolve(c, set()) for c in self.components}

    def build_component_expr(self, comp: str) -> GateExpr:
        """Return the Boolean compromise expression for component `comp`."""
        if self.component_exprs is not None and comp in self.component_exprs:
            return self.component_exprs[comp]
        deps = sorted(self.dependencies_by_component[comp])
        if not deps:
            raise ValueError(f"Component {comp} has empty dependency set in {self.name}")
        if len(deps) == 1:
            return VarGate(deps[0])
        return OrGate(tuple(VarGate(d) for d in deps))

    def build_top_event(self) -> GateExpr:
        """Return the exact Boolean Top Event expression T(x) over roots R."""
        if self.top_event_override is not None:
            return self.top_event_override
        if not self.bad_sets:
            # Empty M_bad means no compromise set can trigger Top Event (unsatisfiable)
            return AndGate((VarGate(self.roots[0]), NotGate(VarGate(self.roots[0])))) if self.roots else OrGate(())
        clauses: List[GateExpr] = []
        for _, mset in self.bad_sets:
            if not mset:
                # Empty minimal compromise set {} is trivially covered (tautology)
                return ThresholdGate(0, ())
            comp_gates = [self.build_component_expr(c) for c in sorted(mset)]
            if len(comp_gates) == 1:
                clauses.append(comp_gates[0])
            else:
                clauses.append(AndGate(tuple(comp_gates)))
        if len(clauses) == 1:
            return clauses[0]
        return OrGate(tuple(clauses))

    def evaluate_compromise(self, compromised_roots: FrozenSet[str]) -> bool:
        """Ground-truth evaluation of whether `compromised_roots` induces Top Event."""
        return self.build_top_event().evaluate(compromised_roots)

    def is_monotone(self) -> bool:
        return self.build_top_event().is_monotone()
