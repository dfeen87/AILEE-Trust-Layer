"""Seeded falsification of the synthetic integrated boundary.

Mutations are deterministic relative to the fresh valid fixture, not to
the ephemeral PQ keys or clock. Each batch has its own fresh authorization.
"""
import copy
import json
import random

from tests.test_domain_c_rust_psbt import _assemble

SEEDS = (11, 37, 101, 271)
CLASSES = (
    "quorum_signature", "evidence_signature", "receipt_txid", "receipt_intent",
    "receipt_epoch", "receipt_nonce", "receipt_challenge", "operator_signature",
    "prevout_amount", "psbt_truncated", "duplicated_role", "missing_quorum",
)


def flip(raw, rng):
    data = bytearray(raw)
    data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
    return bytes(data)


def flip_hex(value, rng):
    return flip(bytes.fromhex(value), rng).hex()


def mutation(original, category, rng, glob, ins, outs):
    candidate = copy.deepcopy(original)
    auth = candidate["authorization"]
    receipt = auth["receipt"]
    if category == "quorum_signature":
        sig = rng.choice(auth["approvals"])
        sig["signature_hex"] = flip_hex(sig["signature_hex"], rng)
    elif category == "evidence_signature":
        sig = rng.choice(auth["evidence"])["approval"]
        sig["signature_hex"] = flip_hex(sig["signature_hex"], rng)
    elif category in ("receipt_txid", "receipt_intent", "receipt_challenge"):
        field = {"receipt_txid": "unsigned_txid", "receipt_intent": "intent_commitment_sha256",
                 "receipt_challenge": "domain_c_challenge"}[category]
        receipt[field] = flip_hex(receipt[field], rng)
    elif category == "receipt_epoch":
        receipt["policy_epoch"] = "1" if receipt["policy_epoch"] != "1" else "2"
    elif category == "receipt_nonce":
        receipt["reservation_nonce"] = str(int(receipt["reservation_nonce"]) + 1_000_000)
    elif category == "operator_signature":
        changed = copy.deepcopy(ins)
        index = rng.randrange(len(changed))
        entry = changed[index][2]
        changed[index][2] = entry[:-64] + flip(entry[-64:], rng)
        candidate["psbt_hex"] = _assemble(glob, changed, outs).hex()
    elif category == "prevout_amount":
        changed = copy.deepcopy(ins)
        index = rng.randrange(len(changed))
        entry = changed[index][0]
        changed[index][0] = entry[:-43] + flip(entry[-43:-35], rng) + entry[-35:]
        candidate["psbt_hex"] = _assemble(glob, changed, outs).hex()
    elif category == "psbt_truncated":
        candidate["psbt_hex"] = candidate["psbt_hex"][:-2 * rng.randint(1, 20)]
    elif category == "duplicated_role":
        auth["evidence"][1] = copy.deepcopy(auth["evidence"][0])
    elif category == "missing_quorum":
        auth["approvals"].pop()
    else:
        raise AssertionError(category)
    assert candidate != original
    return candidate


def record(path, item):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(item, sort_keys=True) + "\n")


def run_campaign(*, request, invoke, verify_release, snapshot, glob, ins, outs, report):
    for index, seed in enumerate(SEEDS):
        rng = random.Random(seed)
        original = request(100 + index)
        before = snapshot()
        for category in CLASSES:
            candidate = mutation(original, category, rng, glob, ins, outs)
            result = invoke("fixture_cosign", candidate)
            unchanged = snapshot() == before
            passed = result.returncode != 0 and not result.stdout and unchanged
            record(report, {"seed": seed, "class": category, "expected": "deny",
                            "exit_code": result.returncode, "output_bytes": len(result.stdout.encode()),
                            "state_and_anchor_unchanged": unchanged, "passed": passed})
            assert passed, (seed, category, result.stderr, unchanged)
        # Positive control after each batch: proves original request was still
        # fresh and the rejection campaign did not silently consume the nonce.
        result = invoke("fixture_cosign", original)
        try:
            verify_release(result)
            passed = snapshot() != before
        except Exception:
            passed = False
        record(report, {"seed": seed, "class": "positive_control", "expected": "release",
                        "exit_code": result.returncode, "passed": passed})
        assert passed, (seed, "positive_control", result.stderr)
        print(f"seed {seed}: {len(CLASSES)} mutations denied, positive control verified")
