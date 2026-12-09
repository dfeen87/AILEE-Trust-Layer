"""Independent implementations of six trust-domain, fault-tree, and dependency solvers.

Solvers implemented:
1. ExhaustiveOracleSolver: Ground-truth evaluation over GateExpr semantics.
2. FaultTreeMCSSolver: Classical MOCUS top-down minimal cut-set analysis (full & min-only).
3. BDDFTASolver: Pure-Python ROBDD fault-tree solver (O(|BDD|) min-cut & prime implicants).
4. DependencyGraphReachabilitySolver: NetworkX DAG reachability & pairwise overlap clustering.
5. CommonModeFailureSolver: Dependency-aware CMF/CCF screening & local-root-collapsed cut search.
6. AILEEHypergraphSolver: Existing AILEE Definition 1 solver (scripts/phase6_hypergraph_cut.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import sys
import time
import tracemalloc
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import networkx as nx

from .models import AndGate, GateExpr, NotGate, OrGate, ThresholdGate, TrustSystemModel, VarGate


@dataclass
class SolverResult:
    solver_name: str
    task: str  # "min_cut" | "all_mcs" | "screening"
    kappa: Optional[int]
    min_cuts: List[Tuple[str, ...]] = field(default_factory=list)
    all_mcs: Optional[List[Tuple[str, ...]]] = None
    single_root_collapse: Optional[bool] = None
    pairwise_false_collapse: Optional[bool] = None
    representation_size: int = 0
    runtime_ms: float = 0.0
    peak_memory_kb: float = 0.0
    timed_out: bool = False
    supported: bool = True
    notes: str = ""


def _measure_run(fn):
    """Run `fn()` while measuring wall-clock ms and peak traced Python memory KB."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        res = fn()
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    res.runtime_ms = round(elapsed_ms, 4)
    res.peak_memory_kb = round(peak_bytes / 1024.0, 2)
    return res


def _get_effective_deps(model: TrustSystemModel, flatten: bool = True) -> Dict[str, FrozenSet[str]]:
    if flatten and model.direct_dependencies is not None:
        return model.flattened_dependencies()
    return {c: frozenset(model.dependencies_by_component[c]) for c in model.components}


def _minimize_cut_sets(sets: Iterable[FrozenSet[str]]) -> List[FrozenSet[str]]:
    """Keep only subset-minimal sets."""
    ordered = sorted(set(sets), key=lambda s: (len(s), sorted(s)))
    minimal: List[FrozenSet[str]] = []
    for cand in ordered:
        if not any(m.issubset(cand) for m in minimal):
            minimal.append(cand)
    return minimal


# ---------------------------------------------------------------------------
# 1. Exhaustive Enumeration Oracle
# ---------------------------------------------------------------------------

class ExhaustiveOracleSolver:
    """Small-instance ground-truth oracle evaluating exact GateExpr semantics."""

    name = "exhaustive_oracle"

    def solve_min_cut(self, model: TrustSystemModel, timeout_s: float = 10.0) -> SolverResult:
        def _run() -> SolverResult:
            top = model.build_top_event()
            roots = sorted(set(model.roots) | set(top.variables()))
            t0 = time.perf_counter()
            for k in range(0, len(roots) + 1):
                found: List[Tuple[str, ...]] = []
                for comb in itertools.combinations(roots, k):
                    if time.perf_counter() - t0 > timeout_s:
                        return SolverResult(
                            solver_name=self.name,
                            task="min_cut",
                            kappa=None,
                            timed_out=True,
                            notes=f"Timeout after {timeout_s}s at k={k}",
                        )
                    if top.evaluate(frozenset(comb)):
                        found.append(tuple(comb))
                if found:
                    return SolverResult(
                        solver_name=self.name,
                        task="min_cut",
                        kappa=k,
                        min_cuts=found,
                        single_root_collapse=(k == 1),
                        representation_size=top.size(),
                    )
            return SolverResult(
                solver_name=self.name,
                task="min_cut",
                kappa=None,
                representation_size=top.size(),
                notes="Top event unsatisfiable",
            )

        return _measure_run(_run)

    def solve_all_mcs(self, model: TrustSystemModel, timeout_s: float = 10.0) -> SolverResult:
        def _run() -> SolverResult:
            top = model.build_top_event()
            roots = sorted(model.roots)
            n = len(roots)
            if n > 20:
                return SolverResult(
                    solver_name=self.name,
                    task="all_mcs",
                    kappa=None,
                    supported=False,
                    notes=f"Exhaustive 2^n skipped for n={n} > 20",
                )
            t0 = time.perf_counter()
            monotone = top.is_monotone()
            minimal: List[FrozenSet[str]] = []
            for k in range(1, n + 1):
                for comb in itertools.combinations(roots, k):
                    if time.perf_counter() - t0 > timeout_s:
                        return SolverResult(
                            solver_name=self.name,
                            task="all_mcs",
                            kappa=None,
                            timed_out=True,
                            notes=f"Timeout after {timeout_s}s",
                        )
                    fs = frozenset(comb)
                    if monotone and any(m.issubset(fs) for m in minimal):
                        continue
                    if top.evaluate(fs):
                        if monotone or not any(m.issubset(fs) for m in minimal):
                            minimal.append(fs)
            if not minimal:
                return SolverResult(
                    solver_name=self.name,
                    task="all_mcs",
                    kappa=None,
                    all_mcs=[],
                    representation_size=top.size(),
                )
            min_k = min(len(m) for m in minimal)
            min_cuts = [tuple(sorted(m)) for m in minimal if len(m) == min_k]
            all_mcs = [tuple(sorted(m)) for m in minimal]
            return SolverResult(
                solver_name=self.name,
                task="all_mcs",
                kappa=min_k,
                min_cuts=sorted(min_cuts),
                all_mcs=sorted(all_mcs, key=lambda x: (len(x), x)),
                single_root_collapse=(min_k == 1),
                representation_size=len(all_mcs),
            )

        return _measure_run(_run)


# ---------------------------------------------------------------------------
# 2. Classical Fault-Tree Minimal Cut-Set Analysis (MOCUS)
# ---------------------------------------------------------------------------

class FaultTreeMCSSolver:
    """Classical top-down MOCUS fault-tree minimal cut-set solver."""

    name = "fault_tree_mcs"

    def _mocus_expand(
        self,
        expr: GateExpr,
        max_card: Optional[int],
        deadline: float,
    ) -> List[FrozenSet[str]]:
        if time.perf_counter() > deadline:
            raise TimeoutError("MOCUS timeout")

        if isinstance(expr, VarGate):
            if max_card is not None and max_card < 1:
                return []
            return [frozenset({expr.name})]

        if isinstance(expr, NotGate):
            raise ValueError("Classical MOCUS requires monotone fault tree (no NOT gate)")

        if isinstance(expr, OrGate):
            acc: List[FrozenSet[str]] = []
            for ch in expr.children:
                acc.extend(self._mocus_expand(ch, max_card, deadline))
            return _minimize_cut_sets(acc)

        if isinstance(expr, AndGate):
            current: List[FrozenSet[str]] = [frozenset()]
            for ch in expr.children:
                if time.perf_counter() > deadline:
                    raise TimeoutError("MOCUS timeout")
                ch_cuts = self._mocus_expand(ch, max_card, deadline)
                if not ch_cuts:
                    return []
                next_cuts: List[FrozenSet[str]] = []
                for c1 in current:
                    for c2 in ch_cuts:
                        merged = c1 | c2
                        if max_card is None or len(merged) <= max_card:
                            next_cuts.append(merged)
                current = _minimize_cut_sets(next_cuts)
                if not current:
                    return []
            return current

        if isinstance(expr, ThresholdGate):
            # k-of-n threshold gate expands to OR over all k-combinations of children
            if expr.k <= 0:
                return [frozenset()]
            if expr.k > len(expr.children):
                return []
            child_cut_lists = [self._mocus_expand(ch, max_card, deadline) for ch in expr.children]
            acc: List[FrozenSet[str]] = []
            for idxs in itertools.combinations(range(len(expr.children)), expr.k):
                sub_expr = AndGate(tuple(expr.children[i] for i in idxs))
                acc.extend(self._mocus_expand(sub_expr, max_card, deadline))
            return _minimize_cut_sets(acc)

        raise TypeError(f"Unsupported gate type: {type(expr)}")

    def solve_all_mcs(self, model: TrustSystemModel, timeout_s: float = 10.0) -> SolverResult:
        def _run() -> SolverResult:
            top = model.build_top_event()
            if not top.is_monotone():
                return SolverResult(
                    solver_name=self.name,
                    task="all_mcs",
                    kappa=None,
                    supported=False,
                    notes="Non-monotone fault tree outside classical MOCUS assumptions",
                )
            deadline = time.perf_counter() + timeout_s
            try:
                mcs = self._mocus_expand(top, max_card=None, deadline=deadline)
            except TimeoutError:
                return SolverResult(
                    solver_name=self.name,
                    task="all_mcs",
                    kappa=None,
                    timed_out=True,
                    notes=f"MOCUS timed out after {timeout_s}s",
                )
            if not mcs:
                return SolverResult(solver_name=self.name, task="all_mcs", kappa=None, all_mcs=[])
            min_k = min(len(s) for s in mcs)
            min_cuts = sorted([tuple(sorted(s)) for s in mcs if len(s) == min_k])
            all_mcs = sorted([tuple(sorted(s)) for s in mcs], key=lambda x: (len(x), x))
            return SolverResult(
                solver_name=self.name,
                task="all_mcs",
                kappa=min_k,
                min_cuts=min_cuts,
                all_mcs=all_mcs,
                single_root_collapse=(min_k == 1),
                representation_size=len(all_mcs),
            )

        return _measure_run(_run)

    def solve_min_cut(self, model: TrustSystemModel, timeout_s: float = 10.0) -> SolverResult:
        """Cardinality-bounded MOCUS for fair comparison on min-cut-only workload."""
        def _run() -> SolverResult:
            top = model.build_top_event()
            if not top.is_monotone():
                return SolverResult(
                    solver_name=self.name,
                    task="min_cut",
                    kappa=None,
                    supported=False,
                    notes="Non-monotone fault tree outside classical MOCUS assumptions",
                )
            deadline = time.perf_counter() + timeout_s
            try:
                for k in range(1, len(model.roots) + 1):
                    mcs = self._mocus_expand(top, max_card=k, deadline=deadline)
                    if mcs:
                        min_cuts = sorted([tuple(sorted(s)) for s in mcs if len(s) == k])
                        if min_cuts:
                            return SolverResult(
                                solver_name=self.name,
                                task="min_cut",
                                kappa=k,
                                min_cuts=min_cuts,
                                single_root_collapse=(k == 1),
                                representation_size=len(mcs),
                            )
            except TimeoutError:
                return SolverResult(
                    solver_name=self.name,
                    task="min_cut",
                    kappa=None,
                    timed_out=True,
                    notes=f"Bounded MOCUS timed out after {timeout_s}s",
                )
            return SolverResult(solver_name=self.name, task="min_cut", kappa=None)

        return _measure_run(_run)


# ---------------------------------------------------------------------------
# 3. BDD-Based Fault-Tree Analysis (Pure-Python ROBDD)
# ---------------------------------------------------------------------------

class _ROBDDManager:
    """Reduced Ordered Binary Decision Diagram manager with ITE cache."""

    def __init__(self, var_order: Sequence[str]):
        self.vars: Tuple[str, ...] = tuple(var_order)
        self.var_to_idx: Dict[str, int] = {v: i for i, v in enumerate(self.vars)}
        # Node 0 = FALSE, Node 1 = TRUE
        # Internal nodes: id >= 2 -> (var_idx, low_id, high_id)
        self.nodes: List[Optional[Tuple[int, int, int]]] = [None, None]
        self.unique: Dict[Tuple[int, int, int], int] = {}
        self.ite_cache: Dict[Tuple[int, int, int], int] = {}
        self.not_cache: Dict[int, int] = {0: 1, 1: 0}

    def mk(self, var_idx: int, low: int, high: int) -> int:
        if low == high:
            return low
        key = (var_idx, low, high)
        existing = self.unique.get(key)
        if existing is not None:
            return existing
        nid = len(self.nodes)
        self.nodes.append(key)
        self.unique[key] = nid
        return nid

    def var_node(self, name: str) -> int:
        return self.mk(self.var_to_idx[name], 0, 1)

    def negate(self, u: int) -> int:
        if u in self.not_cache:
            return self.not_cache[u]
        v, low, high = self.nodes[u]  # type: ignore[misc]
        res = self.mk(v, self.negate(low), self.negate(high))
        self.not_cache[u] = res
        return res

    def ite(self, f: int, g: int, h: int) -> int:
        if f == 1:
            return g
        if f == 0:
            return h
        if g == h:
            return g
        if g == 1 and h == 0:
            return f
        key = (f, g, h)
        cached = self.ite_cache.get(key)
        if cached is not None:
            return cached

        top_v = min(
            self.nodes[n][0]  # type: ignore[index]
            for n in (f, g, h)
            if n >= 2
        )

        def cofactor(n: int, val: int) -> int:
            if n < 2:
                return n
            nv, low, high = self.nodes[n]  # type: ignore[misc]
            if nv == top_v:
                return high if val == 1 else low
            return n

        low_res = self.ite(cofactor(f, 0), cofactor(g, 0), cofactor(h, 0))
        high_res = self.ite(cofactor(f, 1), cofactor(g, 1), cofactor(h, 1))
        res = self.mk(top_v, low_res, high_res)
        self.ite_cache[key] = res
        return res

    def bdd_and(self, u: int, v: int) -> int:
        return self.ite(u, v, 0)

    def bdd_or(self, u: int, v: int) -> int:
        return self.ite(u, 1, v)

    def compile_expr(self, expr: GateExpr, deadline: float) -> int:
        if time.perf_counter() > deadline:
            raise TimeoutError("BDD compilation timeout")
        if isinstance(expr, VarGate):
            return self.var_node(expr.name)
        if isinstance(expr, NotGate):
            return self.negate(self.compile_expr(expr.child, deadline))
        if isinstance(expr, OrGate):
            acc = 0
            for ch in expr.children:
                acc = self.bdd_or(acc, self.compile_expr(ch, deadline))
                if acc == 1:
                    break
            return acc
        if isinstance(expr, AndGate):
            acc = 1
            for ch in expr.children:
                acc = self.bdd_and(acc, self.compile_expr(ch, deadline))
                if acc == 0:
                    break
            return acc
        if isinstance(expr, ThresholdGate):
            # Dynamic programming in O(n * k) BDD operations
            k = expr.k
            if k <= 0:
                return 1
            if k > len(expr.children):
                return 0
            dp = [1] + [0] * k
            for ch in expr.children:
                c_bdd = self.compile_expr(ch, deadline)
                new_dp = [1] + [0] * k
                for j in range(1, k + 1):
                    # at least j = (at least j already) OR (c_bdd AND at least j-1)
                    new_dp[j] = self.bdd_or(dp[j], self.bdd_and(c_bdd, dp[j - 1]))
                dp = new_dp
            return dp[k]
        raise TypeError(f"Unsupported gate type: {type(expr)}")

    def min_ones_weight(self, root: int) -> Optional[int]:
        """Exact O(|BDD|) shortest-path DP for minimum number of 1-variables."""
        if root == 0:
            return None
        if root == 1:
            return 0
        memo: Dict[int, Optional[int]] = {0: None, 1: 0}

        def dp(u: int) -> Optional[int]:
            if u in memo:
                return memo[u]
            _, low, high = self.nodes[u]  # type: ignore[misc]
            w_low = dp(low)
            w_high = dp(high)
            cand: Optional[int] = None
            if w_low is not None:
                cand = w_low
            if w_high is not None:
                h_cost = 1 + w_high
                cand = h_cost if cand is None else min(cand, h_cost)
            memo[u] = cand
            return cand

        return dp(root)

    def all_min_weight_sets(self, root: int) -> Tuple[Optional[int], List[Tuple[str, ...]]]:
        """Extract all variable subsets of minimum cardinality achieving terminal 1."""
        if root == 0:
            return None, []
        if root == 1:
            return 0, [()]
        memo: Dict[int, Optional[int]] = {0: None, 1: 0}

        def dp(u: int) -> Optional[int]:
            if u in memo:
                return memo[u]
            _, low, high = self.nodes[u]  # type: ignore[misc]
            w_low = dp(low)
            w_high = dp(high)
            cand: Optional[int] = w_low
            if w_high is not None:
                h_cost = 1 + w_high
                cand = h_cost if cand is None else min(cand, h_cost)
            memo[u] = cand
            return cand

        min_w = dp(root)
        if min_w is None:
            return None, []

        results: List[Tuple[str, ...]] = []

        def backtrack(u: int, chosen: List[str]) -> None:
            if u == 1:
                results.append(tuple(sorted(chosen)))
                return
            if u == 0:
                return
            v_idx, low, high = self.nodes[u]  # type: ignore[misc]
            target = memo[u]
            if target is None:
                return
            if memo[low] == target:
                backtrack(low, chosen)
            if memo[high] is not None and 1 + memo[high] == target:
                chosen.append(self.vars[v_idx])
                backtrack(high, chosen)
                chosen.pop()

        backtrack(root, [])
        return min_w, sorted(set(results))

    def extract_monotone_mcs(self, root: int, deadline: float) -> List[FrozenSet[str]]:
        """Extract all minimal cut sets from a monotone BDD using Rauzy's `Without`."""
        without_cache: Dict[Tuple[int, int], int] = {}

        def bdd_without(f: int, g: int) -> int:
            """Subsets in f that do NOT contain any subset in g."""
            if f == 0 or g == 1:
                return 0
            if g == 0 or f == 1:
                return f
            key = (f, g)
            if key in without_cache:
                return without_cache[key]
            fv, fl, fh = self.nodes[f]  # type: ignore[misc]
            gv, gl, gh = self.nodes[g]  # type: ignore[misc]
            if fv < gv:
                res = self.mk(fv, bdd_without(fl, g), bdd_without(fh, g))
            elif fv > gv:
                res = bdd_without(f, gl)
            else:
                res_low = bdd_without(fl, gl)
                res_high = self.bdd_and(bdd_without(fh, gl), bdd_without(fh, gh))
                res = self.mk(fv, res_low, res_high)
            without_cache[key] = res
            return res

        sol_cache: Dict[int, List[FrozenSet[str]]] = {0: [], 1: [frozenset()]}

        def sol(u: int) -> List[FrozenSet[str]]:
            if time.perf_counter() > deadline:
                raise TimeoutError("BDD MCS extraction timeout")
            if u in sol_cache:
                return sol_cache[u]
            v_idx, low, high = self.nodes[u]  # type: ignore[misc]
            v_name = self.vars[v_idx]
            s_low = sol(low)
            # Filter high branch against solutions already in low
            high_filtered = bdd_without(high, low)
            s_high = [s | frozenset({v_name}) for s in sol(high_filtered)]
            res = s_low + s_high
            sol_cache[u] = res
            return res

        return sol(root)


class BDDFTASolver:
    """BDD-based Fault-Tree Analysis solver."""

    name = "bdd_fta"

    @staticmethod
    def _order_vars(model: TrustSystemModel, top: GateExpr) -> Tuple[str, ...]:
        # Static frequency-descending ordering heuristic (common in FTA)
        all_vars = set(model.roots) | set(top.variables())
        counts: Dict[str, int] = {r: 0 for r in all_vars}
        for c in model.components:
            for r in model.dependencies_by_component.get(c, ()):
                if r in counts:
                    counts[r] += 1
        return tuple(sorted(all_vars, key=lambda r: (-counts[r], r)))

    def solve_min_cut(self, model: TrustSystemModel, timeout_s: float = 10.0) -> SolverResult:
        def _run() -> SolverResult:
            top = model.build_top_event()
            mgr = _ROBDDManager(self._order_vars(model, top))
            deadline = time.perf_counter() + timeout_s
            try:
                root = mgr.compile_expr(top, deadline)
            except TimeoutError:
                return SolverResult(
                    solver_name=self.name,
                    task="min_cut",
                    kappa=None,
                    timed_out=True,
                    representation_size=len(mgr.nodes),
                )
            min_w, min_cuts = mgr.all_min_weight_sets(root)
            return SolverResult(
                solver_name=self.name,
                task="min_cut",
                kappa=min_w,
                min_cuts=min_cuts,
                single_root_collapse=(min_w == 1),
                representation_size=len(mgr.nodes),
            )

        return _measure_run(_run)

    def solve_all_mcs(self, model: TrustSystemModel, timeout_s: float = 10.0) -> SolverResult:
        def _run() -> SolverResult:
            top = model.build_top_event()
            if not top.is_monotone():
                return SolverResult(
                    solver_name=self.name,
                    task="all_mcs",
                    kappa=None,
                    supported=False,
                    notes="Rauzy monotone MCS extraction requires monotone BDD",
                )
            mgr = _ROBDDManager(self._order_vars(model, top))
            deadline = time.perf_counter() + timeout_s
            try:
                root = mgr.compile_expr(top, deadline)
                mcs = mgr.extract_monotone_mcs(root, deadline)
            except TimeoutError:
                return SolverResult(
                    solver_name=self.name,
                    task="all_mcs",
                    kappa=None,
                    timed_out=True,
                    representation_size=len(mgr.nodes),
                )
            if not mcs:
                return SolverResult(
                    solver_name=self.name,
                    task="all_mcs",
                    kappa=None,
                    all_mcs=[],
                    representation_size=len(mgr.nodes),
                )
            min_k = min(len(s) for s in mcs)
            min_cuts = sorted([tuple(sorted(s)) for s in mcs if len(s) == min_k])
            all_mcs = sorted([tuple(sorted(s)) for s in mcs], key=lambda x: (len(x), x))
            return SolverResult(
                solver_name=self.name,
                task="all_mcs",
                kappa=min_k,
                min_cuts=min_cuts,
                all_mcs=all_mcs,
                single_root_collapse=(min_k == 1),
                representation_size=len(mgr.nodes),
            )

        return _measure_run(_run)


# ---------------------------------------------------------------------------
# 4. Dependency Graph and Reachability Analysis
# ---------------------------------------------------------------------------

class DependencyGraphReachabilitySolver:
    """Directed dependency graph reachability + pairwise overlap clustering."""

    name = "dep_graph_reachability"

    def solve(
        self,
        model: TrustSystemModel,
        use_transitive_reachability: bool = True,
        ground_truth_kappa: Optional[int] = None,
    ) -> SolverResult:
        def _run() -> SolverResult:
            g = nx.DiGraph()
            for c in model.components:
                g.add_node(c, kind="component")
            for r in model.roots:
                g.add_node(r, kind="root")

            if model.direct_dependencies is not None:
                for node, deps in model.direct_dependencies.items():
                    for d in deps:
                        g.add_edge(node, d)
            else:
                for c in model.components:
                    for d in model.dependencies_by_component[c]:
                        g.add_edge(c, d)

            # Reachable roots per component
            comp_roots: Dict[str, FrozenSet[str]] = {}
            root_set = set(model.roots)
            for c in model.components:
                if use_transitive_reachability:
                    desc = nx.descendants(g, c)
                    comp_roots[c] = frozenset(d for d in desc if d in root_set)
                else:
                    comp_roots[c] = frozenset(d for d in g.successors(c) if d in root_set)

            # Blast radius per root via reachability
            root_blast: Dict[str, FrozenSet[str]] = {
                r: frozenset(c for c in model.components if r in comp_roots[c])
                for r in model.roots
            }

            # Single-root collapse screening (kappa == 1)
            single_cuts: List[Tuple[str, ...]] = []
            for r in sorted(model.roots):
                blast = root_blast[r]
                if any(mset.issubset(blast) for _, mset in model.bad_sets):
                    single_cuts.append((r,))

            # Pairwise overlap graph u ~ v and its transitive closure (connected components)
            overlap_g = nx.Graph()
            overlap_g.add_nodes_from(model.components)
            for u, v in itertools.combinations(model.components, 2):
                if comp_roots[u] & comp_roots[v]:
                    overlap_g.add_edge(u, v)

            # Transitive closure over-collapses if a connected component covers an M_bad
            # even when no single root covers that M_bad!
            cc_collapse = False
            for cc in nx.connected_components(overlap_g):
                cc_set = frozenset(cc)
                if any(mset.issubset(cc_set) for _, mset in model.bad_sets):
                    cc_collapse = True
                    break

            single_collapse = len(single_cuts) > 0
            pairwise_false_collapse = cc_collapse and not single_collapse

            # Graph reachability alone detects kappa = 1; for kappa >= 2 it cannot
            # determine exact kappa without combinatorial hitting-set search.
            kappa = 1 if single_collapse else None
            notes = (
                "Single-root reachability collapse detected"
                if single_collapse
                else "No single-root collapse; reachability alone does not solve kappa>=2"
            )
            if not model.assumptions_satisfied:
                notes += " (note: non-OR / non-monotone gates ignored by graph reachability)"

            return SolverResult(
                solver_name=self.name,
                task="screening",
                kappa=kappa,
                min_cuts=single_cuts,
                single_root_collapse=single_collapse,
                pairwise_false_collapse=pairwise_false_collapse,
                representation_size=g.number_of_nodes() + g.number_of_edges(),
                supported=True,
                notes=notes,
            )

        return _measure_run(_run)


# ---------------------------------------------------------------------------
# 5. Dependency-Aware Common-Mode Failure (CMF) Modeling
# ---------------------------------------------------------------------------

class CommonModeFailureSolver:
    """Dependency-aware Common-Mode Failure (CMF/CCF) solver."""

    name = "cmf_model"

    def solve_min_cut(
        self,
        model: TrustSystemModel,
        flatten: bool = True,
        timeout_s: float = 10.0,
    ) -> SolverResult:
        def _run() -> SolverResult:
            deps_by_comp = _get_effective_deps(model, flatten=flatten)
            roots = sorted({d for ds in deps_by_comp.values() for d in ds})
            phi: Dict[str, FrozenSet[str]] = {
                d: frozenset(c for c, ds in deps_by_comp.items() if d in ds)
                for d in roots
            }

            # Partition roots into shared common-mode roots (|Phi(d)| >= 2) vs local (|Phi(d)| == 1)
            cm_roots = [d for d in roots if len(phi[d]) >= 2]
            local_by_comp: Dict[str, List[str]] = {}
            for d in roots:
                if len(phi[d]) == 1:
                    comp = next(iter(phi[d]))
                    local_by_comp.setdefault(comp, []).append(d)

            # Stage 1: Common-mode single-root collapse check
            single_cm_cuts = [
                (d,)
                for d in cm_roots
                if any(mset.issubset(phi[d]) for _, mset in model.bad_sets)
            ]
            # Also check single-component bad_sets hit by local roots
            single_local_cuts = [
                (d,)
                for d in roots
                if len(phi[d]) == 1 and any(mset.issubset(phi[d]) for _, mset in model.bad_sets)
            ]
            if single_cm_cuts or single_local_cuts:
                all_s = sorted(set(single_cm_cuts + single_local_cuts))
                return SolverResult(
                    solver_name=self.name,
                    task="min_cut",
                    kappa=1,
                    min_cuts=all_s,
                    single_root_collapse=True,
                    representation_size=len(cm_roots) + len(local_by_comp),
                    notes="CMF single-cause screening detected kappa=1",
                )

            # Stage 2: Equivalence-class reduction for local roots (keep 1 rep per component
            # during search, then expand multiplicity at the end)
            reduced_roots = list(cm_roots)
            rep_to_group: Dict[str, List[str]] = {d: [d] for d in cm_roots}
            for comp, lroots in sorted(local_by_comp.items()):
                rep = lroots[0]
                reduced_roots.append(rep)
                rep_to_group[rep] = lroots

            # Order by descending blast radius |Phi(d)| for branch-and-bound
            reduced_roots.sort(key=lambda d: (-len(phi[d]), d))
            bad_list = [mset for _, mset in model.bad_sets]
            min_m_size = min(len(m) for m in bad_list)

            t0 = time.perf_counter()
            best_k: Optional[int] = None
            best_reduced_cuts: List[Tuple[str, ...]] = []

            def search(idx: int, chosen: List[str], blast: FrozenSet[str], max_k: int) -> None:
                if time.perf_counter() - t0 > timeout_s:
                    raise TimeoutError("CMF search timeout")
                if any(m.issubset(blast) for m in bad_list):
                    best_reduced_cuts.append(tuple(chosen))
                    return
                if len(chosen) >= max_k or idx >= len(reduced_roots):
                    return
                # Optimistic bound: remaining roots can each cover at most max_rem components
                rem_slots = max_k - len(chosen)
                # Simple upper bound on remaining coverage
                max_gain = sum(len(phi[reduced_roots[j]]) for j in range(idx, min(idx + rem_slots, len(reduced_roots))))
                min_missing = min(len(m - blast) for m in bad_list)
                if max_gain < min_missing:
                    return

                for j in range(idx, len(reduced_roots)):
                    d = reduced_roots[j]
                    new_blast = blast | phi[d]
                    if new_blast == blast:
                        continue
                    chosen.append(d)
                    search(j + 1, chosen, new_blast, max_k)
                    chosen.pop()

            try:
                for k in range(2, min(len(reduced_roots), max(len(m) for m in bad_list)) + 1):
                    best_reduced_cuts = []
                    search(0, [], frozenset(), k)
                    if best_reduced_cuts:
                        best_k = k
                        break
            except TimeoutError:
                return SolverResult(
                    solver_name=self.name,
                    task="min_cut",
                    kappa=None,
                    timed_out=True,
                    representation_size=len(reduced_roots),
                )

            if best_k is None:
                return SolverResult(
                    solver_name=self.name,
                    task="min_cut",
                    kappa=None,
                    representation_size=len(reduced_roots),
                )

            # Expand equivalence classes back to full root combinations
            expanded: Set[Tuple[str, ...]] = set()
            for rcut in best_reduced_cuts:
                groups = [rep_to_group[r] for r in rcut]
                for prod in itertools.product(*groups):
                    expanded.add(tuple(sorted(prod)))

            return SolverResult(
                solver_name=self.name,
                task="min_cut",
                kappa=best_k,
                min_cuts=sorted(expanded),
                single_root_collapse=False,
                representation_size=len(reduced_roots),
                notes=f"CMF reduced {len(roots)} roots to {len(reduced_roots)} equivalence classes",
            )

        return _measure_run(_run)


# ---------------------------------------------------------------------------
# 6. Existing AILEE Hypergraph-Based Minimum Trust-Domain Cut Analysis
# ---------------------------------------------------------------------------

class AILEEHypergraphSolver:
    """Wraps existing AILEE Definition 1 solver (scripts/phase6_hypergraph_cut.py)."""

    name = "ailee_hypergraph"

    def solve_min_cut(
        self,
        model: TrustSystemModel,
        flatten: bool = False,
        timeout_s: float = 10.0,
    ) -> SolverResult:
        def _run() -> SolverResult:
            deps_by_comp = _get_effective_deps(model, flatten=flatten)
            all_deps: Set[str] = set()
            for comp in model.components:
                ds = deps_by_comp[comp]
                if not ds:
                    raise ValueError(f"Component {comp} has empty dependency set in {model.name}")
                all_deps.update(ds)

            sorted_deps = sorted(all_deps)
            phi: Dict[str, FrozenSet[str]] = {
                dep: frozenset(comp for comp, ds in deps_by_comp.items() if dep in ds)
                for dep in sorted_deps
            }

            t0 = time.perf_counter()
            for k in range(1, len(sorted_deps) + 1):
                found_at_k: List[Tuple[str, ...]] = []
                for comb in itertools.combinations(sorted_deps, k):
                    if time.perf_counter() - t0 > timeout_s:
                        return SolverResult(
                            solver_name=self.name,
                            task="min_cut",
                            kappa=None,
                            timed_out=True,
                            representation_size=len(phi),
                            notes=f"AILEE iterative-deepening timed out at k={k}",
                        )
                    blast: Set[str] = set()
                    for d in comb:
                        blast.update(phi[d])
                    if any(mset.issubset(blast) for _, mset in model.bad_sets):
                        found_at_k.append(tuple(comb))
                if found_at_k:
                    return SolverResult(
                        solver_name=self.name,
                        task="min_cut",
                        kappa=k,
                        min_cuts=found_at_k,
                        single_root_collapse=(k == 1),
                        representation_size=len(phi),
                    )

            return SolverResult(
                solver_name=self.name,
                task="min_cut",
                kappa=None,
                representation_size=len(phi),
                notes="No covering cut found",
            )

        return _measure_run(_run)
