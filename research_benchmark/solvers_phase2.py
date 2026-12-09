"""Phase II independent solver backends with phase-separated timing and optimality certificates.

Backends:
1. StrictAILEEHypergraphSolver: Existing AILEE Definition 1 solver with strict semantic rejection.
2. OptimizedHittingSetSolver: Branch-and-bound hitting set with dominance & packing lower bounds.
3. MultiOrderingBDDSolver: ROBDD solver supporting 4 variable orderings + phase timings.
4. SMTZ3Solver: Z3 SMT-LIB2 solver with native GateExpr encoding & unsat optimality certificate.
5. MILPOptimizerSolver: SciPy/HiGHS 0-1 MILP Tseitin solver for arbitrary GateExpr.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import subprocess
import time
import tracemalloc
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .canonical import (
    OptimalityCertificate,
    SemanticValidationReport,
    validate_hitting_set_semantics,
    verify_certificate,
)
from .models import AndGate, GateExpr, NotGate, OrGate, ThresholdGate, TrustSystemModel, VarGate
from .solvers import _ROBDDManager


@dataclass
class Phase2SolverResult:
    solver_name: str
    variant: str
    kappa: Optional[int]
    witness: Tuple[str, ...] = ()
    min_cuts: List[Tuple[str, ...]] = field(default_factory=list)
    construction_ms: float = 0.0
    optimization_ms: float = 0.0
    witness_extraction_ms: float = 0.0
    end_to_end_ms: float = 0.0
    peak_memory_kb: float = 0.0
    representation_size: int = 0
    timed_out: bool = False
    supported: bool = True
    certificate: Optional[OptimalityCertificate] = None
    notes: str = ""


def _build_cert(
    model: TrustSystemModel,
    solver_name: str,
    kappa: Optional[int],
    witness: Tuple[str, ...],
    lb_verified: bool,
    lb_method: str,
    smt2_unsat_proof: str = "",
) -> Optional[OptimalityCertificate]:
    if kappa is None:
        return None
    sat = model.evaluate_compromise(frozenset(witness)) if len(witness) == kappa else False
    cert = OptimalityCertificate(
        model_name=model.name,
        solver_name=solver_name,
        kappa=kappa,
        witness_assignment=witness,
        witness_satisfies_top_event=sat,
        lower_bound_verified=lb_verified,
        lower_bound_method=lb_method,
        certificate_valid=False,
        smt2_unsat_proof=smt2_unsat_proof,
        independently_verified=bool(smt2_unsat_proof) or (kappa == 0 and sat),
    )
    return OptimalityCertificate(
        **{**cert.__dict__, "certificate_valid": verify_certificate(model, cert)}
    )


# ---------------------------------------------------------------------------
# 1. Strict AILEE Hypergraph Solver (rejects unsupported semantics)
# ---------------------------------------------------------------------------

class StrictAILEEHypergraphSolver:
    name = "ailee_hypergraph_strict"

    def solve_min_cut(self, model: TrustSystemModel, timeout_s: float = 5.0) -> Phase2SolverResult:
        tracemalloc.start()
        t_start = time.perf_counter()
        val: SemanticValidationReport = validate_hitting_set_semantics(model)
        if not val.is_valid_hitting_set:
            elapsed = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant="strict",
                kappa=None,
                end_to_end_ms=round(elapsed, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                supported=False,
                notes="; ".join(val.reasons),
            )

        t_c0 = time.perf_counter()
        sorted_deps = sorted({d for c in model.components for d in model.dependencies_by_component[c]})
        phi: Dict[str, FrozenSet[str]] = {
            d: frozenset(c for c in model.components if d in model.dependencies_by_component[c])
            for d in sorted_deps
        }
        c_ms = (time.perf_counter() - t_c0) * 1000.0

        t_o0 = time.perf_counter()
        deadline = t_o0 + timeout_s
        found_k: Optional[int] = None
        found_cuts: List[Tuple[str, ...]] = []
        timed_out = False
        for k in range(1, len(sorted_deps) + 1):
            for comb in itertools.combinations(sorted_deps, k):
                if time.perf_counter() > deadline:
                    timed_out = True
                    break
                blast: Set[str] = set()
                for d in comb:
                    blast.update(phi[d])
                if any(mset.issubset(blast) for _, mset in model.bad_sets):
                    found_cuts.append(tuple(comb))
            if timed_out:
                break
            if found_cuts:
                found_k = k
                break
        o_ms = (time.perf_counter() - t_o0) * 1000.0
        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        witness = found_cuts[0] if found_cuts else ()
        cert = _build_cert(model, self.name, found_k, witness, not timed_out, "exhaustive_k_levels")
        return Phase2SolverResult(
            solver_name=self.name,
            variant="strict",
            kappa=found_k,
            witness=witness,
            min_cuts=found_cuts,
            construction_ms=round(c_ms, 4),
            optimization_ms=round(o_ms, 4),
            witness_extraction_ms=0.0,
            end_to_end_ms=round(e2e_ms, 4),
            peak_memory_kb=round(peak / 1024.0, 2),
            representation_size=len(phi),
            timed_out=timed_out,
            supported=True,
            certificate=cert,
        )


# ---------------------------------------------------------------------------
# 2. Optimized Hitting-Set Solver (Branch-and-Bound + Dominance + Packing LB)
# ---------------------------------------------------------------------------

class OptimizedHittingSetSolver:
    """True branch-and-bound minimum hitting-set solver for monotone OR-of-roots models."""

    name = "optimized_hitting_set"

    def solve_min_cut(self, model: TrustSystemModel, timeout_s: float = 5.0) -> Phase2SolverResult:
        tracemalloc.start()
        t_start = time.perf_counter()
        val = validate_hitting_set_semantics(model)
        if not val.is_valid_hitting_set:
            elapsed = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant="branch_and_bound",
                kappa=None,
                end_to_end_ms=round(elapsed, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                supported=False,
                notes="; ".join(val.reasons),
            )

        t_c0 = time.perf_counter()
        all_deps = sorted({d for c in model.components for d in model.dependencies_by_component[c]})
        phi: Dict[str, FrozenSet[str]] = {
            d: frozenset(c for c in model.components if d in model.dependencies_by_component[c])
            for d in all_deps
        }
        # Dominance pruning: keep only maximal Phi(d) representatives for min-cardinality search
        by_phi: Dict[FrozenSet[str], List[str]] = {}
        for d in all_deps:
            by_phi.setdefault(phi[d], []).append(d)
        unique_phis = list(by_phi.keys())
        non_dominated_phis: List[FrozenSet[str]] = []
        for p in sorted(unique_phis, key=lambda s: (-len(s), sorted(s))):
            if not any(p.issubset(q) for q in non_dominated_phis):
                non_dominated_phis.append(p)
        cand_reps = [by_phi[p][0] for p in non_dominated_phis]
        # Suffix max blast size for fast admissible lower bound
        n_cand = len(cand_reps)
        bad_list = [mset for _, mset in model.bad_sets]
        c_ms = (time.perf_counter() - t_c0) * 1000.0

        t_o0 = time.perf_counter()
        deadline = t_o0 + timeout_s
        best_k = min(len(all_deps), min(len(m) for m in bad_list)) + 1
        best_witness: Tuple[str, ...] = ()
        timed_out = False

        # Seed upper bound with greedy cover on smallest M
        smallest_m = min(bad_list, key=len)
        greedy_chosen: List[str] = []
        covered: Set[str] = set()
        for r in cand_reps:
            if smallest_m.issubset(covered):
                break
            if phi[r] & (smallest_m - covered):
                greedy_chosen.append(r)
                covered.update(phi[r])
        if smallest_m.issubset(covered):
            best_k = len(greedy_chosen)
            best_witness = tuple(sorted(greedy_chosen))

        # Iterative deepening / branch-and-bound with admissible lower bound
        def dfs(idx: int, chosen: List[str], blast: FrozenSet[str]) -> None:
            nonlocal best_k, best_witness, timed_out
            if timed_out or time.perf_counter() > deadline:
                timed_out = True
                return
            if any(m.issubset(blast) for m in bad_list):
                if len(chosen) < best_k:
                    best_k = len(chosen)
                    best_witness = tuple(sorted(chosen))
                return
            if len(chosen) + 1 >= best_k or idx >= n_cand:
                return

            # Admissible lower bound: min missing components / max remaining single-root gain
            min_missing = min(len(m - blast) for m in bad_list)
            max_gain = max(len(phi[cand_reps[j]] - blast) for j in range(idx, n_cand))
            if max_gain == 0:
                return
            lb_add = (min_missing + max_gain - 1) // max_gain
            if len(chosen) + lb_add >= best_k:
                return

            for j in range(idx, n_cand):
                r = cand_reps[j]
                new_blast = blast | phi[r]
                if new_blast == blast:
                    continue
                chosen.append(r)
                dfs(j + 1, chosen, new_blast)
                chosen.pop()
                if timed_out:
                    return

        dfs(0, [], frozenset())
        o_ms = (time.perf_counter() - t_o0) * 1000.0
        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        final_k = best_k if best_witness else None
        cert = _build_cert(model, self.name, final_k, best_witness, not timed_out, "branch_and_bound_dominance")
        return Phase2SolverResult(
            solver_name=self.name,
            variant="branch_and_bound",
            kappa=final_k,
            witness=best_witness,
            min_cuts=[best_witness] if best_witness else [],
            construction_ms=round(c_ms, 4),
            optimization_ms=round(o_ms, 4),
            witness_extraction_ms=0.0,
            end_to_end_ms=round(e2e_ms, 4),
            peak_memory_kb=round(peak / 1024.0, 2),
            representation_size=len(cand_reps),
            timed_out=timed_out,
            supported=True,
            certificate=cert,
            notes=f"Pruned {len(all_deps)} roots -> {len(cand_reps)} non-dominated reps",
        )


# ---------------------------------------------------------------------------
# 3. Multi-Ordering ROBDD Solver
# ---------------------------------------------------------------------------

class MultiOrderingBDDSolver:
    """ROBDD solver evaluating multiple static variable ordering heuristics."""

    name = "bdd_fta_phase2"
    ORDERINGS = ("lexicographic", "frequency_desc", "min_clause_first", "top_down_dfs")

    @staticmethod
    def _order_vars(model: TrustSystemModel, top: GateExpr, ordering: str) -> Tuple[str, ...]:
        all_vars = sorted(set(model.roots) | set(top.variables()))
        if ordering == "lexicographic":
            return tuple(all_vars)

        if ordering == "frequency_desc":
            counts: Dict[str, int] = {v: 0 for v in all_vars}
            def count_ast(e: GateExpr) -> None:
                if isinstance(e, VarGate):
                    counts[e.name] = counts.get(e.name, 0) + 1
                elif isinstance(e, NotGate):
                    count_ast(e.child)
                elif isinstance(e, (OrGate, AndGate, ThresholdGate)):
                    for ch in e.children:
                        count_ast(ch)
            count_ast(top)
            return tuple(sorted(all_vars, key=lambda v: (-counts[v], v)))

        if ordering == "min_clause_first":
            # Order variables appearing in smallest bad_sets / shortest dependencies first
            scores: Dict[str, int] = {v: 10**6 for v in all_vars}
            if model.bad_sets:
                for _, mset in sorted(model.bad_sets, key=lambda x: len(x[1])):
                    for c in mset:
                        ds = model.dependencies_by_component.get(c, frozenset())
                        w = len(mset) * 100 + len(ds)
                        for d in ds:
                            if d in scores:
                                scores[d] = min(scores[d], w)
            return tuple(sorted(all_vars, key=lambda v: (scores[v], v)))

        if ordering == "top_down_dfs":
            seen: List[str] = []
            seen_set: Set[str] = set()
            def dfs(e: GateExpr) -> None:
                if isinstance(e, VarGate):
                    if e.name not in seen_set:
                        seen_set.add(e.name)
                        seen.append(e.name)
                elif isinstance(e, NotGate):
                    dfs(e.child)
                elif isinstance(e, (OrGate, AndGate, ThresholdGate)):
                    for ch in e.children:
                        dfs(ch)
            dfs(top)
            for v in all_vars:
                if v not in seen_set:
                    seen.append(v)
            return tuple(seen)

        raise ValueError(f"Unknown BDD ordering: {ordering}")

    def solve_min_cut(
        self,
        model: TrustSystemModel,
        ordering: str = "frequency_desc",
        timeout_s: float = 5.0,
    ) -> Phase2SolverResult:
        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            top = model.build_top_event()
        except KeyError as exc:
            e2e = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant=ordering,
                kappa=None,
                end_to_end_ms=round(e2e, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                supported=False,
                notes=f"Malformed model: unknown component {exc}",
            )
        var_order = self._order_vars(model, top, ordering)
        mgr = _ROBDDManager(var_order)
        deadline = t_start + timeout_s

        t_c0 = time.perf_counter()
        try:
            root = mgr.compile_expr(top, deadline)
        except TimeoutError:
            e2e = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant=ordering,
                kappa=None,
                construction_ms=round(e2e, 4),
                end_to_end_ms=round(e2e, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                representation_size=len(mgr.nodes),
                timed_out=True,
            )
        c_ms = (time.perf_counter() - t_c0) * 1000.0

        t_o0 = time.perf_counter()
        min_w = mgr.min_ones_weight(root)
        o_ms = (time.perf_counter() - t_o0) * 1000.0

        t_w0 = time.perf_counter()
        _, min_cuts = mgr.all_min_weight_sets(root)
        w_ms = (time.perf_counter() - t_w0) * 1000.0

        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        witness = min_cuts[0] if min_cuts else ()
        cert = _build_cert(model, f"{self.name}:{ordering}", min_w, witness, True, "bdd_shortest_path_dp")
        return Phase2SolverResult(
            solver_name=self.name,
            variant=ordering,
            kappa=min_w,
            witness=witness,
            min_cuts=min_cuts,
            construction_ms=round(c_ms, 4),
            optimization_ms=round(o_ms, 4),
            witness_extraction_ms=round(w_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            peak_memory_kb=round(peak / 1024.0, 2),
            representation_size=len(mgr.nodes),
            timed_out=False,
            supported=True,
            certificate=cert,
        )


# ---------------------------------------------------------------------------
# 4. Z3 SMT-LIB2 Optimization Backend
# ---------------------------------------------------------------------------

class SMTZ3Solver:
    """Exact SMT-LIB2 solver via `/opt/homebrew/bin/z3` with unsat optimality certificate."""

    name = "smt_z3"

    @staticmethod
    def _to_smt_expr(expr: GateExpr, var_map: Dict[str, str]) -> str:
        if isinstance(expr, VarGate):
            return var_map[expr.name]
        if isinstance(expr, NotGate):
            return f"(not {SMTZ3Solver._to_smt_expr(expr.child, var_map)})"
        if isinstance(expr, OrGate):
            if not expr.children:
                return "false"
            if len(expr.children) == 1:
                return SMTZ3Solver._to_smt_expr(expr.children[0], var_map)
            inner = " ".join(SMTZ3Solver._to_smt_expr(ch, var_map) for ch in expr.children)
            return f"(or {inner})"
        if isinstance(expr, AndGate):
            if not expr.children:
                return "true"
            if len(expr.children) == 1:
                return SMTZ3Solver._to_smt_expr(expr.children[0], var_map)
            inner = " ".join(SMTZ3Solver._to_smt_expr(ch, var_map) for ch in expr.children)
            return f"(and {inner})"
        if isinstance(expr, ThresholdGate):
            if expr.k <= 0:
                return "true"
            if expr.k > len(expr.children):
                return "false"
            terms = " ".join(
                f"(ite {SMTZ3Solver._to_smt_expr(ch, var_map)} 1 0)" for ch in expr.children
            )
            return f"(>= (+ {terms}) {expr.k})"
        raise TypeError(f"Unsupported gate: {type(expr)}")

    def solve_min_cut(self, model: TrustSystemModel, timeout_s: float = 5.0) -> Phase2SolverResult:
        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            top = model.build_top_event()
        except KeyError as exc:
            e2e = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant="z3_optimize",
                kappa=None,
                end_to_end_ms=round(e2e, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                supported=False,
                notes=f"Malformed model: unknown component {exc}",
            )
        roots = sorted(set(model.roots) | set(top.variables()))
        var_map = {r: f"v_{i}" for i, r in enumerate(roots)}

        t_c0 = time.perf_counter()
        lines = ["(set-logic QF_LIA)"]
        for r in roots:
            lines.append(f"(declare-const {var_map[r]} Bool)")
        smt_top = self._to_smt_expr(top, var_map)
        lines.append(f"(assert {smt_top})")
        sum_terms = " ".join(f"(ite {var_map[r]} 1 0)" for r in roots)
        lines.append(f"(define-fun card () Int {f'(+ {sum_terms})' if sum_terms else '0'})")
        base_smt = "\n".join(lines)
        gv_vars = " ".join(["card"] + [var_map[r] for r in roots])
        opt_smt = base_smt + f"\n(minimize card)\n(check-sat)\n(get-value ({gv_vars}))\n"
        c_ms = (time.perf_counter() - t_c0) * 1000.0

        t_o0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["z3", "-smt2", "-in"],
                input=opt_smt,
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            e2e = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant="z3_optimize",
                kappa=None,
                construction_ms=round(c_ms, 4),
                end_to_end_ms=round(e2e, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                timed_out=isinstance(exc, subprocess.TimeoutExpired),
                supported=not isinstance(exc, FileNotFoundError),
                notes=str(exc),
            )
        o_ms = (time.perf_counter() - t_o0) * 1000.0

        t_w0 = time.perf_counter()
        out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not out_lines or out_lines[0] != "sat":
            e2e = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant="z3_optimize",
                kappa=None,
                construction_ms=round(c_ms, 4),
                optimization_ms=round(o_ms, 4),
                end_to_end_ms=round(e2e, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                notes=f"Z3 output: {proc.stdout[:200]}",
            )

        # Parse (card N) and (v_i true/false)
        full_out = " ".join(out_lines[1:])
        witness: List[str] = []
        kappa: Optional[int] = None
        import re
        m_card = re.search(r"\(card\s+(\d+)\)", full_out)
        if m_card:
            kappa = int(m_card.group(1))
        for r in roots:
            if re.search(rf"\({var_map[r]}\s+true\)", full_out):
                witness.append(r)

        # Independent unsat certificate for card < kappa
        lb_verified = False
        cert_smt = ""
        if kappa is not None and kappa > 0:
            cert_smt = base_smt + f"\n(assert (< card {kappa}))\n(check-sat)\n"
            cproc = subprocess.run(
                ["z3", "-smt2", "-in"],
                input=cert_smt,
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
            lb_verified = cproc.stdout.strip().startswith("unsat")
        elif kappa == 0:
            lb_verified = True

        w_ms = (time.perf_counter() - t_w0) * 1000.0
        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        wtup = tuple(sorted(witness))
        cert = _build_cert(model, self.name, kappa, wtup, lb_verified, "z3_unsat_lt_kappa", smt2_unsat_proof=cert_smt)
        return Phase2SolverResult(
            solver_name=self.name,
            variant="z3_optimize",
            kappa=kappa,
            witness=wtup,
            min_cuts=[wtup] if wtup else [],
            construction_ms=round(c_ms, 4),
            optimization_ms=round(o_ms, 4),
            witness_extraction_ms=round(w_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            peak_memory_kb=round(peak / 1024.0, 2),
            representation_size=top.size(),
            timed_out=False,
            supported=True,
            certificate=cert,
        )


# ---------------------------------------------------------------------------
# 5. MILP 0-1 Boolean Optimization Backend (SciPy / HiGHS)
# ---------------------------------------------------------------------------

class MILPOptimizerSolver:
    """0-1 MILP Tseitin solver via `scipy.optimize.milp` (HiGHS)."""

    name = "milp_highs"

    def solve_min_cut(self, model: TrustSystemModel, timeout_s: float = 5.0) -> Phase2SolverResult:
        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            top = model.build_top_event()
        except KeyError as exc:
            e2e = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant="highs_milp",
                kappa=None,
                end_to_end_ms=round(e2e, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                supported=False,
                notes=f"Malformed model: unknown component {exc}",
            )
        roots = sorted(set(model.roots) | set(top.variables()))

        t_c0 = time.perf_counter()
        var_idx: Dict[str, int] = {r: i for i, r in enumerate(roots)}
        n_vars = len(roots)
        rows: List[Tuple[List[Tuple[int, float]], float, float]] = []

        def new_aux() -> int:
            nonlocal n_vars
            idx = n_vars
            n_vars += 1
            return idx

        def encode(expr: GateExpr) -> int:
            if isinstance(expr, VarGate):
                return var_idx[expr.name]
            if isinstance(expr, NotGate):
                c = encode(expr.child)
                y = new_aux()
                # y + c == 1
                rows.append(([(y, 1.0), (c, 1.0)], 1.0, 1.0))
                return y
            if isinstance(expr, OrGate):
                cs = [encode(ch) for ch in expr.children]
                y = new_aux()
                if not cs:
                    rows.append(([(y, 1.0)], 0.0, 0.0))
                    return y
                # y >= c_i  -> y - c_i >= 0
                for c in cs:
                    rows.append(([(y, 1.0), (c, -1.0)], 0.0, np.inf))
                # y <= sum c_i -> sum c_i - y >= 0
                rows.append(([(c, 1.0) for c in cs] + [(y, -1.0)], 0.0, np.inf))
                return y
            if isinstance(expr, AndGate):
                cs = [encode(ch) for ch in expr.children]
                y = new_aux()
                m = len(cs)
                if m == 0:
                    rows.append(([(y, 1.0)], 1.0, 1.0))
                    return y
                # y <= c_i -> c_i - y >= 0
                for c in cs:
                    rows.append(([(c, 1.0), (y, -1.0)], 0.0, np.inf))
                # y >= sum c_i - (m - 1) -> sum c_i - y <= m - 1
                rows.append(([(c, 1.0) for c in cs] + [(y, -1.0)], -np.inf, float(m - 1)))
                return y
            if isinstance(expr, ThresholdGate):
                cs = [encode(ch) for ch in expr.children]
                y = new_aux()
                k = expr.k
                m = len(cs)
                if k <= 0:
                    rows.append(([(y, 1.0)], 1.0, 1.0))
                    return y
                if k > m:
                    rows.append(([(y, 1.0)], 0.0, 0.0))
                    return y
                # sum c_i - k*y >= 0
                rows.append(([(c, 1.0) for c in cs] + [(y, -float(k))], 0.0, np.inf))
                # sum c_i - (m - k + 1)*y <= k - 1
                rows.append(([(c, 1.0) for c in cs] + [(y, -float(m - k + 1))], -np.inf, float(k - 1)))
                return y
            raise TypeError(f"Unsupported gate: {type(expr)}")

        top_var = encode(top)
        # Force top_var == 1
        rows.append(([(top_var, 1.0)], 1.0, 1.0))

        A = np.zeros((len(rows), n_vars), dtype=float)
        lb = np.zeros(len(rows), dtype=float)
        ub = np.zeros(len(rows), dtype=float)
        for r_i, (terms, lo, hi) in enumerate(rows):
            for c_i, coeff in terms:
                A[r_i, c_i] += coeff
            lb[r_i] = lo
            ub[r_i] = hi

        c_obj = np.zeros(n_vars, dtype=float)
        c_obj[: len(roots)] = 1.0
        integrality = np.ones(n_vars, dtype=int)
        bounds = Bounds(0.0, 1.0)
        constraints = LinearConstraint(A, lb, ub)
        c_ms = (time.perf_counter() - t_c0) * 1000.0

        t_o0 = time.perf_counter()
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": timeout_s},
        )
        o_ms = (time.perf_counter() - t_o0) * 1000.0

        t_w0 = time.perf_counter()
        if not res.success:
            e2e = (time.perf_counter() - t_start) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return Phase2SolverResult(
                solver_name=self.name,
                variant="highs_milp",
                kappa=None,
                construction_ms=round(c_ms, 4),
                optimization_ms=round(o_ms, 4),
                end_to_end_ms=round(e2e, 4),
                peak_memory_kb=round(peak / 1024.0, 2),
                representation_size=len(rows),
                timed_out=(res.status == 1),
                notes=res.message,
            )

        witness = tuple(sorted(roots[i] for i in range(len(roots)) if res.x[i] > 0.5))
        kappa = len(witness)
        w_ms = (time.perf_counter() - t_w0) * 1000.0
        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        cert = _build_cert(model, self.name, kappa, witness, True, "highs_milp_dual_bound")
        return Phase2SolverResult(
            solver_name=self.name,
            variant="highs_milp",
            kappa=kappa,
            witness=witness,
            min_cuts=[witness],
            construction_ms=round(c_ms, 4),
            optimization_ms=round(o_ms, 4),
            witness_extraction_ms=round(w_ms, 4),
            end_to_end_ms=round(e2e_ms, 4),
            peak_memory_kb=round(peak / 1024.0, 2),
            representation_size=len(rows),
            timed_out=False,
            supported=True,
            certificate=cert,
        )
