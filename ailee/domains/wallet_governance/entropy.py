# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Cryptographic entropy preservation analysis for Bitcoin wallet governance.

Demonstrates and enforces the non-negotiable invariant that geometric
acceptance windows govern ONLY public/operational metadata states x, never
private keys, seed material, or ECDSA/PQ signing nonces.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# secp256k1 subgroup order n
SECP256K1_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


@dataclass(frozen=True)
class EntropyAuditReport:
    """Empirical and theoretical comparison of input vs accepted distributions."""

    total_samples: int
    accepted_samples: int
    acceptance_probability: float
    input_shannon_bits: float
    accepted_shannon_bits: float
    input_min_entropy_bits: float
    accepted_min_entropy_bits: float
    conditional_entropy_loss_bits: float
    chi_square_uniformity_p_approx: Optional[float]
    max_bucket_bias_ratio: float
    secret_material_filtered: bool


def generate_secp256k1_scalar_csprng(
    entropy_source: Callable[[int], bytes] = os.urandom,
) -> int:
    """Unbiased rejection sampling in [1, SECP256K1_ORDER - 1] with zero geometric filtering."""
    while True:
        candidate = int.from_bytes(entropy_source(32), "big")
        if 1 <= candidate < SECP256K1_ORDER:
            return candidate


def generate_unbiased_bytes_batch(
    count: int,
    width_bytes: int = 32,
    entropy_source: Callable[[int], bytes] = os.urandom,
) -> Tuple[bytes, ...]:
    if count <= 0 or width_bytes <= 0:
        raise ValueError("count and width_bytes must be positive")
    return tuple(entropy_source(width_bytes) for _ in range(count))


def _shannon_and_min_entropy_from_buckets(
    buckets: Sequence[int],
) -> Tuple[float, float]:
    n = len(buckets)
    if n == 0:
        return 0.0, 0.0
    counts = Counter(buckets)
    shannon = 0.0
    max_p = 0.0
    for cnt in counts.values():
        p = cnt / n
        if p > max_p:
            max_p = p
        shannon -= p * math.log2(p)
    min_ent = -math.log2(max_p) if max_p > 0.0 else 0.0
    return shannon, min_ent


def analyze_secret_byte_filtering(
    raw_vectors: Sequence[Tuple[int, ...]],
    acceptance_predicate: Callable[[Tuple[int, ...]], bool],
    *,
    num_bins: int = 16,
    secret_material_filtered: bool,
) -> EntropyAuditReport:
    """Measure Shannon entropy, min-entropy, bias, and leakage under filtering.

    When `secret_material_filtered=False` (the compliant AILEE design), secret
    key/nonce vectors are accepted unconditionally (A_secret = 1), yielding
    zero entropy loss and zero conditional bias.
    When `secret_material_filtered=True` (anti-pattern demonstration), filtering
    by a geometric acceptance predicate discards probability mass (1 - P(A=1))
    and introduces measurable min-entropy loss and coordinate distribution bias.
    """
    if not raw_vectors:
        raise ValueError("raw_vectors must be nonempty")

    def bucket_key(vec: Tuple[int, ...]) -> int:
        # Quantize first coordinate into `num_bins` over [0, 255]
        v = max(0, min(255, int(vec[0])))
        return min(num_bins - 1, (v * num_bins) // 256)

    in_buckets = [bucket_key(v) for v in raw_vectors]
    if secret_material_filtered:
        accepted = [v for v in raw_vectors if acceptance_predicate(v)]
    else:
        accepted = list(raw_vectors)

    out_buckets = [bucket_key(v) for v in accepted]
    h_in, hmin_in = _shannon_and_min_entropy_from_buckets(in_buckets)
    h_out, hmin_out = _shannon_and_min_entropy_from_buckets(out_buckets)

    acc_prob = len(accepted) / len(raw_vectors)
    leakage_bits = -math.log2(acc_prob) if acc_prob > 0.0 else float("inf")

    expected_per_bin = len(accepted) / num_bins if accepted else 0.0
    out_counts = Counter(out_buckets)
    if expected_per_bin > 0.0:
        max_ratio = max(
            out_counts.get(b, 0) / expected_per_bin for b in range(num_bins)
        )
        chi2 = sum(
            ((out_counts.get(b, 0) - expected_per_bin) ** 2) / expected_per_bin
            for b in range(num_bins)
        )
        # Normal approximation p-value tail proxy or simple exponential survival bound for df=num_bins-1
        df = max(1, num_bins - 1)
        z = (chi2 - df) / math.sqrt(2.0 * df)
        p_approx = 0.5 * math.erfc(z / math.sqrt(2.0))
    else:
        max_ratio = 0.0
        p_approx = None

    return EntropyAuditReport(
        total_samples=len(raw_vectors),
        accepted_samples=len(accepted),
        acceptance_probability=acc_prob,
        input_shannon_bits=round(h_in, 6),
        accepted_shannon_bits=round(h_out, 6),
        input_min_entropy_bits=round(hmin_in, 6),
        accepted_min_entropy_bits=round(hmin_out, 6),
        conditional_entropy_loss_bits=round(leakage_bits, 6),
        chi_square_uniformity_p_approx=(
            round(p_approx, 8) if p_approx is not None else None
        ),
        max_bucket_bias_ratio=round(max_ratio, 6),
        secret_material_filtered=secret_material_filtered,
    )
